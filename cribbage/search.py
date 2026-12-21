"""Playing by simulation: imagine the hands the other player could hold, play
every option out against all of them, and take the one that wins most often.
Discards and pegging both work this way.

It imagines players as well as hands. Simulating only opponents who play
like its own net, it beat that net 56.2% of the time and did no better than
the net alone against v3: much of its edge was knowing who it faced. So
each imagined hand is held by one of several nets, and the ones that fit the
plays so far count for more.

The nets answer from memory, and a net trained on these very simulations
only learned about half of what they say (README, Stage 5). This runs them
at the table instead. A net still does three jobs: it plays both seats once
the imagined rounds are under way, it says which hands fit what the opponent
has done so far, and it decides when nothing fits.

Everything here works from what one player can see: their own six cards, the
cut, the cards played and who played them, and the score.

    Search        many positions at once, in the batched simulator
    SearchPlayer  one at a time, on the engine
"""
from functools import lru_cache

import torch
from torch import nn

from cribbage import scoring
from cribbage.batch import KEEP, THROW, choose_discards, outcomes, play_rounds, split
from cribbage.players import NetPlayer, load_model, load_pegging_model, pegging_checkpoint
from cribbage.winprob import load_table
from ml.features import DECK

# Who might be across the table, besides the net doing the simulating. v3,
# v4_pool and v4_selfplay are left out so that there is someone to test on.
OTHERS = ('v4_ranks_all', 'v2', 'v1')
HANDS = 64          # opponent hands per decision
DRAWS = 128         # tried at a time
STRICT, LOOSE = 10, 4
# How likely an opponent is to make any one play the net would not. Hands are
# weighted by it rather than ruled out: nobody plays exactly like the net,
# least of all a person.
SURPRISE = 0.1
# How many standard errors better than the net's own card another has to look
# before it is played. A few dozen hands leave real noise in every estimate,
# and the net's pick is right more often than not. (pilot/search_tune.py)
CAUTION = 0.5
# Discards: all 15 splits meet FIRST deals, and the FINALISTS that win most
# meet SECOND more. (pilot/discard_tune.py)
FIRST, FINALISTS, SECOND = 64, 5, 192
THROW_CAUTION = 0.5


@lru_cache
def load_others():
    return [load_pegging_model(pegging_checkpoint(name)) for name in OTHERS]


class Search(nn.Module):
    """A pegging net that thinks past its first answer. Stands in for a
    PeggingNet anywhere in cribbage.batch, which calls improve()."""

    def __init__(self, net, discard_model, table=None, hands=HANDS, floor=0, generator=None,
                 caution=CAUTION, others=None, pegs=True, throws=True,
                 deals=(FIRST, FINALISTS, SECOND), throw_caution=THROW_CAUTION):
        """Simulates once either player has floor points; the nets alone
        play before that. pegs and throws turn each half off."""
        super().__init__()
        self.net, self.fc1, self.discard = net, net.fc1, discard_model
        self.table = torch.from_numpy(load_table()).float() if table is None else table
        self.hands, self.floor, self.generator = hands, floor, generator
        self.caution, self.throw_caution = caution, throw_caution
        self.pegs, self.throws, self.deals = pegs, throws, deals
        self.nets = [net, *(load_others() if others is None else others)]
        self.asked = self.answered = self.changed = 0

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def improve(self, slot, running, **seen):
        """The slot the net would play -> the slot to play."""
        slot = slot.clone()
        if not self.pegs:
            return slot
        seen.pop("before", None)
        for r in (running.amax(1) >= self.floor).nonzero().squeeze(1).split(150):
            if len(r):
                slot[r] = self.think(slot[r], **{k: v[r] for k, v in seen.items()})
        return slot

    def imagine(self, me, kept, thrown, cut, hist_seat, hist_slot, hist_card, now_slot, start):
        """Opponent hands that fit what each player has seen.

        Cards shown have to be in the hand, and a hand that could have
        played when they said go is out. Beyond that, hands are likelier the
        better they fit what their player would have kept and played.
        Returns (position, kept, thrown, script, who, weight), up to
        self.hands rows for each position, where script replays the round so
        far and who (rows, 2) says which of self.nets has each seat.
        """
        D, k, opp = len(me), hist_seat.shape[1], 1 - me
        theirs = hist_seat != me[:, None]
        mine = torch.zeros(D, 52).scatter_(1, torch.cat([kept, thrown, cut[:, None]], 1), 9.0)
        shown = torch.zeros(D, 53).scatter_(
            1, torch.where(theirs, hist_card, 52), 1.0)[:, :52] > 0
        turns = torch.cat([hist_seat, me[:, None]], 1)
        fit, total, parts = torch.zeros(D, dtype=torch.long), torch.zeros(D, dtype=torch.long), []

        for attempt in range(STRICT + LOOSE):
            # first hands the discard model would have kept; then, for
            # positions still short of those, any four with the right cards
            loose = attempt >= STRICT
            todo = (total < self.hands // 4 if loose else fit < self.hands).nonzero().squeeze(1)
            if not len(todo):
                if loose:
                    break
                continue
            i = todo.repeat_interleave(DRAWS)
            key = torch.rand(len(i), 52, generator=self.generator) + mine[i]    # never drawn
            key[shown[i]] -= 2.0                                                # always drawn
            six = key.topk(6, largest=False).indices
            if loose:
                theirs4, theirs2 = six[:, :4], six[:, 4:]
            else:
                six = six.gather(1, torch.rand(len(i), 6, generator=self.generator).argsort(1))
                theirs4, theirs2 = split(six, choose_discards(six, opp[i] == 0, self.discard))
                holds = torch.zeros(len(i), 52, dtype=torch.bool).scatter_(1, theirs4, True)
                ok = (holds | ~shown[i]).all(1)
                i, theirs4, theirs2 = i[ok], theirs4[ok], theirs2[ok]
            if not len(i):
                continue

            script = torch.full((len(i), 8), -1)
            for j in range(k):
                at = (theirs4 == hist_card[i, j, None]).long().argmax(1)
                script[:, j] = torch.where(theirs[i, j], at, hist_slot[i, j])
            script[:, k] = now_slot[i]
            misses = torch.full((len(i),), 2 if loose else 0)
            who = torch.zeros(len(i), 2, dtype=torch.long)
            who[torch.arange(len(i)), opp[i]] = torch.randint(
                len(self.nets), (len(i),), generator=self.generator)
            if k:
                both, throws = self.seat(me[i], kept[i], thrown[i], theirs4, theirs2)
                _, log = play_rounds(both, throws, cut[i], self.nets, forced=script,
                                     check_seat=opp[i], plays=k + 1, scores=start[i],
                                     who_plays=who)
                # A hand that could have played at a go gets a turn it never
                # had, or never sees the count go back to 0 and so cannot
                # play what came next.
                ok = (log["seat"][:, :k + 1] == turns[i]).all(1)
                ok &= log["legal"][:, :k + 1].gather(2, script[:, :k + 1, None]).all(2).all(1)
                misses += log["misses"]
                i, theirs4, theirs2, script, who, misses = (
                    x[ok] for x in (i, theirs4, theirs2, script, who, misses))
            parts.append((i, theirs4, theirs2, script, who, misses))
            fit += torch.bincount(i[misses == 0], minlength=D)
            total += torch.bincount(i, minlength=D)

        i, theirs4, theirs2, script, who, misses = (torch.cat(p) for p in zip(*parts))
        order = (i * 100 + misses).argsort(stable=True)
        i = i[order]
        first = torch.cat([torch.zeros(1, dtype=torch.long), total.cumsum(0)[:-1]])
        best = torch.arange(len(i)) - first[i] < self.hands
        order = order[best]
        return (i[best], theirs4[order], theirs2[order], script[order], who[order],
                SURPRISE ** misses[order])

    @staticmethod
    def seat(me, kept, thrown, theirs4, theirs2):
        """Both hands and both discards, in seat order."""
        row = torch.arange(len(me))
        both, throws = torch.empty(len(me), 2, 4).long(), torch.empty(len(me), 2, 2).long()
        both[row, me], throws[row, me] = kept, thrown
        both[row, 1 - me], throws[row, 1 - me] = theirs4, theirs2
        return both, throws

    def compare(self, slot, me, kept, thrown, cut, hist_seat, hist_slot, hist_card, legal, start):
        """How much likelier each card is to win the game than the one in
        slot, and the standard error of that, both (N, 4). -inf where there
        is no such option: suits peg alike, so one card speaks for its rank.
        """
        same = (kept[:, :, None] % 13 == kept[:, None, :] % 13) & legal[:, None, :]
        options = legal & ~same.tril(-1).any(2)
        i, theirs4, theirs2, script, who, weight = self.imagine(
            me, kept, thrown, cut, hist_seat, hist_slot, hist_card, slot, start)

        row, option = options[i].nonzero(as_tuple=True)
        d = i[row]
        both, throws = self.seat(me[d], kept[d], thrown[d], theirs4[row], theirs2[row])
        forced = script[row].clone()
        forced[:, hist_seat.shape[1]] = option
        played, _ = play_rounds(both, throws, cut[d], self.nets, forced=forced,
                                scores=start[d], who_plays=who[row])
        awards = torch.zeros(len(i), 4, played.shape[1], dtype=played.dtype)
        awards[row, option] = played
        win = outcomes(awards, torch.zeros_like(i), me[i], start[i], self.table)[0]

        # every card meets the same hands, so compare them hand by hand
        base = (options & (kept % 13 == kept.gather(1, slot[:, None]) % 13)).long().argmax(1)
        edge = win - win.gather(1, base[i, None])
        total = lambda x: torch.zeros(len(me), *x.shape[1:]).index_add_(0, i, x)
        weights = total(weight).clamp(min=1e-9)[:, None]
        mean = total(edge * weight[:, None]) / weights
        error = total((weight[:, None] * (edge - mean[i])) ** 2).sqrt() / weights
        real = options & (torch.bincount(i, minlength=len(me)) > 0)[:, None]
        return torch.where(real, mean, -torch.inf), error

    def think(self, slot, kept, **seen):
        edge, error = self.compare(slot, kept=kept, **seen)
        found = edge.amax(1) > -torch.inf
        better, best = (edge - self.caution * error).max(1)
        # when nothing separates them, as the net would have it
        out = torch.where(found & (better > 1e-6), best, slot)
        rank = lambda s: kept.gather(1, s[:, None]) % 13
        self.asked += len(slot)
        self.answered += int(found.sum())
        self.changed += int((rank(out) != rank(slot)).sum())
        return out


    @torch.no_grad()
    def improve_discard(self, choice, hands, is_dealer, scores):
        """The split the discard net would make of each six cards -> the one
        to make. Splits index batch.KEEP; scores are the dealer's, then
        pone's."""
        choice = choice.clone()
        if self.throws:
            for r in (scores.amax(1) >= self.floor).nonzero().squeeze(1).split(40):
                if len(r):
                    choice[r] = self.think_discard(choice[r], hands[r], is_dealer[r], scores[r])
        return choice

    def deal_around(self, hands, is_dealer, n):
        """n deals each: what the opponent keeps and throws, the cut, and
        which net they are."""
        i = torch.arange(len(hands)).repeat_interleave(n)
        key = torch.rand(len(i), 52, generator=self.generator)
        key.scatter_(1, hands[i], 9.0)                  # mine are not in the deck
        drawn = key.topk(7, largest=False).indices      # smallest first, so in random order
        theirs = drawn[:, :6]
        theirs4, theirs2 = split(theirs, choose_discards(theirs, ~is_dealer[i], self.discard))
        net = torch.randint(len(self.nets), (len(i),), generator=self.generator)
        return tuple(x.view(len(hands), n, *x.shape[1:]) for x in (theirs4, theirs2, drawn[:, 6], net))

    def discard_wins(self, hands, is_dealer, scores, splits, world):
        """(N, options, n) chance of winning after making each of splits
        (N, options), every one meeting the same n deals."""
        theirs4, theirs2, cut, net = world
        (N, M), n = splits.shape, cut.shape[1]
        d = torch.arange(N)[:, None, None].expand(N, M, n).reshape(-1)
        w = torch.arange(n).expand(N, M, n).reshape(-1)
        s = splits[:, :, None].expand(N, M, n).reshape(-1)
        me = (~is_dealer).long()[d]
        both, throws = self.seat(me, hands[d].gather(1, KEEP[s]), hands[d].gather(1, THROW[s]),
                                 theirs4[d, w], theirs2[d, w])
        who = torch.zeros(len(d), 2, dtype=torch.long)
        who[torch.arange(len(d)), 1 - me] = net[d, w]
        awards, _ = play_rounds(both, throws, cut[d, w], self.nets, scores=scores[d], who_plays=who)
        win = outcomes(awards[:, None], torch.zeros_like(d), me, scores[d], self.table)[0]
        return win.view(N, M, n)

    def rate_discards(self, choice, hands, is_dealer, scores):
        """The finalists (N, finalists + 1), the net's split first; how much
        likelier each is to win the game than that one; and the standard
        error of that."""
        first, finalists, second = self.deals
        N = len(hands)
        every = torch.arange(15).expand(N, 15)
        early = self.discard_wins(hands, is_dealer, scores, every,
                                  self.deal_around(hands, is_dealer, first))
        # the net's own split always goes through, in front
        rating = early.mean(2).scatter(1, choice[:, None], torch.inf)
        final = rating.topk(finalists + 1, dim=1).indices
        late = self.discard_wins(hands, is_dealer, scores, final,
                                 self.deal_around(hands, is_dealer, second))
        win = torch.cat([early.gather(1, final[:, :, None].expand(-1, -1, first)), late], 2)
        edge = win - win[:, :1]
        return final, edge.mean(2), edge.std(2) / win.shape[2] ** 0.5

    def think_discard(self, choice, hands, is_dealer, scores):
        final, edge, error = self.rate_discards(choice, hands, is_dealer, scores)
        better, best = (edge - self.throw_caution * error).max(1)
        return torch.where(better > 1e-6, final.gather(1, best[:, None])[:, 0], choice)


def pegged_so_far(history, count, cut, dealer):
    """Points each player has taken since the deal, from what is on the
    table. history is [player, card] pairs, count the count now."""
    points = [0, 0]
    if cut.startswith("J"):
        points[dealer] += 2
    pile, total = [], 0
    for player, card in history:
        value = scoring.get_value_of_card(card)
        if total + value > 31:          # so nobody could play: the go
            points[last] += 1
            pile, total = [], 0
        pile.append(card)
        total += value
        last = player
        points[player] += (scoring.peg_15(pile) + scoring.peg_31(pile)
                           + scoring.peg_straights(pile) + scoring.peg_duplicates(pile))
        if total == 31:
            pile, total = [], 0
    if total and not count:
        points[last] += 1
    return points


class SearchPlayer(NetPlayer):
    """NetPlayer that simulates each choice before making it."""

    def __init__(self, model=None, pegging_model=None, hands=HANDS, floor=0, seed=None,
                 others=None, **kwargs):
        model = load_model() if model is None else model
        net = load_pegging_model() if pegging_model is None else pegging_model
        super().__init__(model, net)
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        self.search = Search(net, model, hands=hands, floor=floor, generator=generator,
                             others=others, **kwargs)

    def choose_discard(self, hand, is_dealer, scores=None):
        thrown = super().choose_discard(hand, is_dealer, scores)
        if scores is not None:
            net = next(s for s, pair in enumerate(THROW.tolist())
                       if {hand[c] for c in pair} == set(thrown))
            split_ = self.search.improve_discard(
                torch.tensor([net]), torch.tensor([[DECK.index(c) for c in hand]]),
                torch.tensor([is_dealer]), torch.tensor([scores if is_dealer else scores[::-1]]))
            thrown = [hand[c] for c in THROW[int(split_)].tolist()]
            self.thrown = list(thrown)
        return thrown

    def choose_play(self, legal, state):
        card = super().choose_play(legal, state)
        if len({c.split("_")[0] for c in legal}) == 1:
            return card
        me = state["player"]
        dealer = me if state["is_dealer"] else 1 - me
        played = [c for who, c in state["history"] if who == me]
        cards = played + state["my_hand"]
        so_far = pegged_so_far(state["history"], state["count"], state["cut"], dealer)
        mine, theirs = (state["scores"][j] - so_far[p] for j, p in enumerate((me, 1 - me)))
        one = lambda x, shape=(1,): torch.tensor(x, dtype=torch.long).view(shape)
        k = len(state["history"])
        turn = iter(range(4))
        slot = self.search.improve(
            one(cards.index(card)),
            running=one(state["scores"], (1, 2)),
            me=one(int(me != dealer)),                              # the dealer is seat 0
            kept=one([DECK.index(c) for c in cards], (1, 4)),
            thrown=one([DECK.index(c) for c in self.thrown], (1, 2)),
            cut=one(DECK.index(state["cut"])),
            hist_seat=one([int(who != dealer) for who, _ in state["history"]], (1, k)),
            hist_slot=one([next(turn) if who == me else -1 for who, _ in state["history"]], (1, k)),
            hist_card=one([DECK.index(c) for _, c in state["history"]], (1, k)),
            legal=torch.tensor([[c in legal and c not in played for c in cards]]),
            start=one([mine, theirs] if me == dealer else [theirs, mine], (1, 2)))
        return cards[int(slot)]
