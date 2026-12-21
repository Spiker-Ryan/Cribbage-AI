"""Thousands of rounds in lockstep, for rollouts.

The engine plays one round at a time and spends nearly all of it calling
the net on two or three rows. Here every round plays its k-th card
together, so the net sees one large batch instead. Same rules, same nets,
same award log - tests/test_batch.py holds it to the engine's, round for
round. The engine stays the authority on the rules; this is only fast.

Cards are integers, 0-51 in ml.features.DECK order, so rank is card % 13
and suit is card // 13. Seat 0 is always the dealer. Rounds have no finish
line and come back as the signed award rows cribbage.winprob replays.
"""
from itertools import combinations

import torch

from cribbage.winprob import MAX_AWARDS
from ml.features import (DECK_SIZE, DISCARD_FEATURE_SIZE, LADDER, MAX_COUNT,
                         MAX_OPP_CARDS, MAX_PILE, NUM_RANKS, PEGGING_FEATURE_SIZE,
                         PEGGING_WIN_FEATURE_SIZE, TARGET_SCORE)

VALUE = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10])
JACK = 10

# the 15 ways to keep 4 of 6, in the order NetPlayer tries them
KEEP = torch.tensor(list(combinations(range(6), 4)))
THROW = torch.tensor([[i for i in range(6) if i not in kept]
                      for kept in combinations(range(6), 4)])

SUBSETS = {k: torch.tensor(list(combinations(range(5), k))) for k in (2, 3, 4, 5)}


@torch.no_grad()
def choose_discards(hands, is_dealer, model):
    """(B, 6) hands -> the index into KEEP/THROW the discard net picks."""
    B = len(hands)
    x = torch.zeros(B * 15, DISCARD_FEATURE_SIZE)
    x.scatter_(1, hands[:, KEEP].reshape(-1, 4), 1.0)
    x.scatter_(1, DECK_SIZE + hands[:, THROW].reshape(-1, 2), 1.0)
    out = model(x).view(B, 15, 2)
    sign = torch.where(is_dealer, 1.0, -1.0)[:, None]
    return (out[..., 0] + sign * out[..., 1]).argmax(1)


def split(hands, choice):
    """Hands and discard choices -> (kept, thrown), in hand order."""
    return hands.gather(1, KEEP[choice]), hands.gather(1, THROW[choice])


def score_show(hand, cut, is_crib):
    """scoring.score_hand for a batch: (B, 4) hands and (B,) cuts."""
    five = torch.cat([hand, cut[:, None]], 1)
    rank, suit = five % 13, five // 13
    value = VALUE[rank]

    points = torch.zeros(len(hand), dtype=torch.long)
    runs = torch.zeros_like(points)
    for k, idx in SUBSETS.items():
        points += 2 * (value[:, idx].sum(-1) == 15).sum(1)
        if k == 2:
            points += 2 * (rank[:, idx[:, 0]] == rank[:, idx[:, 1]]).sum(1)
        else:
            s = rank[:, idx].sort(-1).values
            ways = (s.diff(dim=-1) == 1).all(-1).sum(1)
            runs = torch.where(ways > 0, k * ways, runs)    # longest run wins

    flush = (suit[:, :4] == suit[:, :1]).all(1)
    five_flush = flush & (suit[:, 4] == suit[:, 0])
    points += runs + torch.where(five_flush, 5, torch.where(flush & (not is_crib), 4, 0))
    points += ((rank[:, :4] == JACK) & (suit[:, :4] == suit[:, 4:])).any(1)
    return points


def score_play(recent, length, count):
    """Pegging points for the card just played. recent[:, 0] is that card,
    recent[:, 1] the one before it, and so on back to the segment's start."""
    points = 2 * (count == 15) + 2 * (count == 31)

    same = torch.ones(len(recent), dtype=torch.bool)
    alike = torch.ones(len(recent), dtype=torch.long)
    for j in (1, 2, 3):
        same = same & (length > j) & (recent[:, j] == recent[:, 0])
        alike += same
    points = points + alike * (alike - 1)

    # a run of k is k different ranks spanning k - 1, longest counts
    run = torch.zeros_like(alike)
    low = high = recent[:, 0]
    bits = 1 << recent[:, 0]
    distinct = torch.ones(len(recent), dtype=torch.bool)
    for j in range(1, MAX_PILE):
        card = recent[:, j]
        inside = length > j
        distinct = distinct & inside & ((bits >> card.clamp(min=0)) & 1 == 0)
        bits = bits | (1 << card.clamp(min=0))
        low, high = torch.minimum(low, card), torch.maximum(high, card)
        if j >= 2:
            run = torch.where(distinct & (high - low == j), j + 1, run)
    return points + run


def encode_options(width, held, options, seen, recent, length, count, opp_left,
                   is_dealer, scores=None, show=None):
    """The ml.features pegging encoders for a batch of decisions.

    width says which encoder. held (N, 4) are the cards in hand, -1 for the
    ones already played; options (N, 4) marks the slots to evaluate; seen
    (N, 52) is every card this player knows of; scores (N, 2) are mine and
    theirs. Returns one row per marked slot, in nonzero() order.
    """
    n = len(held)
    by_card = width == PEGGING_FEATURE_SIZE
    size, unit = (DECK_SIZE, 1.0) if by_card else (NUM_RANKS, 0.25)
    name = (lambda c: c) if by_card else (lambda c: c % 13)

    x = torch.zeros(n, width)
    have = (held >= 0).float() * unit
    x.scatter_add_(1, name(held.clamp(min=0)), have)
    x[:, 2 * size:3 * size] = (seen if by_card
                               else seen.view(n, 4, NUM_RANKS).sum(1) * unit)
    at = 3 * size
    where, back = (torch.arange(MAX_PILE) < length[:, None]).nonzero(as_tuple=True)
    position = length[where] - 1 - back
    x[where, at + position * size + name(recent[where, back])] = 1.0
    at += size * MAX_PILE
    row = torch.arange(n)
    x[row, at + count] = 1.0
    at += MAX_COUNT
    x[row, at + opp_left] = 1.0
    at += MAX_OPP_CARDS
    x[:, at] = is_dealer.float()
    at += 1

    if width == PEGGING_WIN_FEATURE_SIZE:
        need = TARGET_SCORE - scores
        steps = torch.arange(LADDER)
        for points in (need[:, 0], need[:, 1], need[:, 0] - show):
            x[:, at:at + LADDER] = (steps < points[:, None]).float()
            at += LADDER
        x[:, at:at + 2] = need / TARGET_SCORE
        x[:, at + 2] = show / 29

    who, which = options.nonzero(as_tuple=True)
    out = x[who]
    out[torch.arange(len(who)), size + name(held[who, which])] = 1.0
    return out


@torch.no_grad()
def play_rounds(kept, thrown, cut, model, forced=None, check_seat=None, plays=8,
                who_plays=None, scores=None, explore=0.0, generator=None):
    """Pegs and counts a batch of rounds from the cut onward.

    kept (B, 2, 4) and thrown (B, 2, 2), seat 0 dealing; cut (B,). model is
    a PeggingNet that plays both seats, or a list of them with who_plays
    (B, 2) saying which one has each seat. scores (B, 2) is the game score at
    the deal, for nets that read it. explore is the chance of a random play.

    forced (B, 8) scripts the start of a round: the hand slot to play for
    each card in order, -1 where the net decides. check_seat (B,) names a
    seat whose forced plays the net is asked about anyway. plays < 8 stops
    after that many cards, before the last card and the show are counted.

    Returns awards (B, MAX_AWARDS), and a dict of
      seat, slot  (B, 8)  who played each card, and from which slot
      legal       (B, 8, 4)  which of their slots they could have played
      choices     (B, 8)  how many different ranks that was
      misses      (B,)    how many of check_seat's plays the net would not make
      agreed      (B,)    it would have made them all
      before      (B, 8)  how many awards came before each card was played
      pegged      (B,)    how many awards came before the show
      state       what the player could see at each card, for encode_options
    """
    B = len(cut)
    row = torch.arange(B)
    models = model if isinstance(model, (list, tuple)) else [model]
    rank = kept % 13
    value = VALUE[rank]
    alive = torch.ones(B, 2, 4, dtype=torch.bool)

    seen = torch.zeros(B, 2, DECK_SIZE)
    seen.scatter_(2, torch.cat([kept, thrown, cut[:, None, None].expand(B, 2, 1)], 2), 1.0)
    show = torch.stack([score_show(kept[:, s], cut, False) for s in (0, 1)], 1)
    running = torch.zeros(B, 2, dtype=torch.long) if scores is None else scores.clone()

    recent = torch.full((B, MAX_PILE), -1)
    length = torch.zeros(B, dtype=torch.long)
    count = torch.zeros(B, dtype=torch.long)
    turn = torch.ones(B, dtype=torch.long)      # pone leads
    last = torch.zeros(B, dtype=torch.long)

    awards = torch.zeros(B, MAX_AWARDS, dtype=torch.int8)
    n_awards = torch.zeros(B, dtype=torch.long)

    def award(seat, points):
        running[row, seat] += points
        rows = points.nonzero().squeeze(1)
        signed = torch.where(seat[rows] == 0, points[rows], -points[rows])
        awards[rows, n_awards[rows]] = signed.to(torch.int8)
        n_awards[rows] += 1

    def reset(mask):
        count[mask] = 0
        length[mask] = 0
        recent[mask] = -1
        turn[mask] = 1 - last[mask]

    log_seat = torch.zeros(B, 8, dtype=torch.long)
    log_slot = torch.zeros(B, 8, dtype=torch.long)
    log_legal = torch.zeros(B, 8, 4, dtype=torch.bool)
    log_choices = torch.zeros(B, 8, dtype=torch.long)
    misses = torch.zeros(B, dtype=torch.long)
    before = torch.zeros(B, 8, dtype=torch.long)
    state = {"held": torch.full((B, 8, 4), -1), "recent": torch.full((B, 8, MAX_PILE), -1),
             "length": torch.zeros(B, 8, dtype=torch.long),
             "count": torch.zeros(B, 8, dtype=torch.long),
             "opp_left": torch.zeros(B, 8, dtype=torch.long)}
    dealer = torch.zeros(B, dtype=torch.long)

    award(dealer, 2 * (cut % 13 == JACK).long())

    # every round has exactly eight cards to play, so all of them play
    # their k-th card on the same pass
    for k in range(plays):
        while True:
            legal = alive & (value + count[:, None, None] <= 31)
            can = legal.any(2)
            blocked = ~can[row, turn]
            if not blocked.any():
                break
            stuck = blocked & ~can[row, 1 - turn]
            award(last, stuck.long())               # the go
            turn = torch.where(blocked & ~stuck, 1 - turn, turn)
            reset(stuck)

        mine = legal[row, turn]
        ranks = rank[row, turn]
        slots = torch.arange(4)
        slot = torch.where(mine, slots, 9).amin(1)  # first legal card

        options = torch.zeros(B, NUM_RANKS, dtype=torch.bool)
        options[row[:, None].expand(B, 4)[mine], ranks[mine]] = True
        log_legal[:, k], log_choices[:, k] = mine, options.sum(1)
        before[:, k] = n_awards
        held = torch.where(alive[row, turn], kept[row, turn], -1)
        opp_left = alive[row, 1 - turn].sum(1)
        for field, now in (("held", held), ("recent", recent), ("length", length),
                           ("count", count), ("opp_left", opp_left)):
            state[field][:, k] = now

        script = forced[:, k] if forced is not None else torch.full((B,), -1)
        ask = (log_choices[:, k] > 1) & (script < 0)
        if check_seat is not None:
            ask |= (log_choices[:, k] > 1) & (script >= 0) & (turn == check_seat)

        for m, net in enumerate(models):
            theirs = ask if who_plays is None else ask & (who_plays[row, turn] == m)
            g = theirs.nonzero().squeeze(1)
            if not len(g):
                continue
            t = turn[g]
            x = encode_options(net.fc1.in_features, held[g], mine[g], seen[g, t], recent[g],
                               length[g], count[g], opp_left[g], t == 0,
                               torch.stack([running[g, t], running[g, 1 - t]], 1), show[g, t])
            out = net(x)
            worth = torch.full((len(g), 4), -torch.inf)
            worth[mine[g]] = out[:, 0] - out[:, 1]
            # cards of one rank tie exactly; take the first, as NetPlayer does
            best = worth == worth.amax(1, keepdim=True)
            slot[g] = torch.where(best, slots, 9).amin(1)
            if hasattr(net, "improve"):
                # a player that thinks past its net. It gets its own cards
                # and what has been played - never the other hand.
                past_seat, past_slot = log_seat[g, :k], log_slot[g, :k]
                slot[g] = net.improve(
                    slot[g], me=t, kept=kept[g, t], thrown=thrown[g, t], cut=cut[g],
                    hist_seat=past_seat,
                    hist_slot=torch.where(past_seat == t[:, None], past_slot, -1),
                    hist_card=kept[g[:, None], past_seat, past_slot],
                    legal=mine[g], before=n_awards[g], start=scores[g], running=running[g])

        if explore:
            stray = torch.rand(B, generator=generator) < explore
            anything = (torch.rand(B, 4, generator=generator) * mine).argmax(1)
            slot = torch.where(stray, anything, slot)

        if forced is not None:
            scripted = script >= 0
            if check_seat is not None:
                # by rank: cards of one rank peg alike, and the net always
                # names the first of them
                differ = rank[row, turn, slot] != rank[row, turn, script.clamp(min=0)]
                misses += scripted & (turn == check_seat) & differ
            slot = torch.where(scripted, script, slot)

        played = held[row, slot]
        log_seat[:, k], log_slot[:, k] = turn, slot
        alive[row, turn, slot] = False
        seen[row, 1 - turn, played] = 1.0
        recent = torch.cat([played[:, None], recent[:, :-1]], 1)
        length += 1
        count += VALUE[played % 13]
        last = turn.clone()

        award(turn, score_play(torch.where(recent < 0, -1, recent % 13), length, count))
        turn = 1 - turn
        reset(count == 31)

    if plays == 8:
        award(last, (count > 0).long())             # last card
    pegged = n_awards.clone()
    if plays == 8:
        award(1 - dealer, show[:, 1])
        award(dealer, show[:, 0])
        award(dealer, score_show(thrown.reshape(B, 4), cut, True))

    return awards, {"seat": log_seat, "slot": log_slot, "legal": log_legal,
                    "choices": log_choices, "misses": misses, "agreed": misses == 0,
                    "before": before, "pegged": pegged, "state": state}


def outcomes(awards, before, seat, start, table):
    """For (N, options) from (N, 2) scores at the deal, dealer's first:
    my chance of winning and my point differential, the score when I had to
    choose (mine, theirs), and whether the game was still going by then."""
    points = awards.long()
    dealer, pone = points.clamp(min=0).cumsum(2), (-points).clamp(min=0).cumsum(2)
    d = start[:, 0, None, None] + dealer
    p = start[:, 1, None, None] + pone
    d_end, p_end = d[..., -1], p[..., -1]

    onward = 1 - table[p_end.clamp(max=TARGET_SCORE - 1), d_end.clamp(max=TARGET_SCORE - 1)]
    d_step, p_step = (d < TARGET_SCORE).sum(2), (p < TARGET_SCORE).sum(2)
    over = (d_end >= TARGET_SCORE) | (p_end >= TARGET_SCORE)
    win = torch.where(over, (d_step < p_step).float(), onward)
    diff = (dealer[..., -1] - pone[..., -1]).float()

    # every option shares what came before the choice, so read it off any
    # real one - unused slots are all zeros, hence the max
    at = (before - 1).clamp(min=0)[:, None, None].expand(-1, awards.shape[1], 1)
    sofar = lambda t: t.gather(2, at)[..., 0].amax(1) * (before > 0)
    now = torch.stack([start[:, 0] + sofar(dealer), start[:, 1] + sofar(pone)], 1)
    live = (now < TARGET_SCORE).all(1)

    mine = seat == 0
    win = torch.where(mine[:, None], win, 1 - win)
    diff = torch.where(mine[:, None], diff, -diff)
    now = torch.where(mine[:, None], now, now.flip(1))
    return win, diff, now, live


def deal(n, generator=None):
    """n shuffled deals: (n, 2, 6) hands and (n,) cuts."""
    cards = torch.rand(n, 52, generator=generator).argsort(1)[:, :13]
    return cards[:, :12].view(n, 2, 6), cards[:, 12]


def play_deals(hands, cut, discard_model, pegging_model, **kwargs):
    """Whole rounds from the deal, the nets playing both seats. Anything
    else goes to play_rounds."""
    n = len(cut)
    dealing = torch.tensor([True, False]).repeat(n)
    six = hands.reshape(-1, 6)
    choice = choose_discards(six, dealing, discard_model)
    models = pegging_model if isinstance(pegging_model, (list, tuple)) else [pegging_model]
    who = kwargs.get("who_plays")
    for m, player in enumerate(models):
        if hasattr(player, "improve_discard"):
            # shown its own six cards, who deals and the score
            r = torch.arange(2 * n) if who is None else (who.reshape(-1) == m).nonzero().squeeze(1)
            choice[r] = player.improve_discard(choice[r], six[r], dealing[r],
                                               kwargs["scores"][r // 2])
    kept, thrown = split(six, choice)
    kept, thrown = kept.view(n, 2, 4), thrown.view(n, 2, 2)
    awards, log = play_rounds(kept, thrown, cut, pegging_model, **kwargs)
    return awards, dict(log, kept=kept, thrown=thrown)


@torch.no_grad()
def play_match(a, b, discard_model, n_deals, generator, batch=4000):
    """a against b over duplicate deals: each deal is played twice from 0-0
    with the seats swapped, as scripts/eval_pegging does on the engine.

    Returns a's results for every deal, averaged over the two games: share
    won, final margin, and pegging points more than b.
    """
    results = []
    for start in range(0, n_deals, batch):
        n = min(batch, n_deals - start)
        # game i and game n + i share every deal; a deals first in the first
        scores = torch.zeros(2 * n, 2, dtype=torch.long)        # a's, b's
        pegs = torch.zeros(2 * n, 2, dtype=torch.long)
        live = torch.arange(2 * n)
        a_deals = torch.arange(2 * n) < n
        while len(live):
            hands, cut = deal(n, generator)
            hands, cut = hands[live % n], cut[live % n]
            # seat 0 deals: a is player 0, b is player 1
            seats = torch.where(a_deals[live, None], torch.tensor([0, 1]), torch.tensor([1, 0]))
            awards, log = play_deals(hands, cut, discard_model, [a, b], who_plays=seats,
                                     scores=scores[live].gather(1, seats))
            points = awards.long()
            gained = torch.stack([points.clamp(min=0), (-points).clamp(min=0)], 2)
            reached = scores[live].gather(1, seats)[:, None] + gained.cumsum(1)
            over = (reached >= TARGET_SCORE).any(2)
            # count nothing after the award that ends the game
            counts = over.cumsum(1) - over.long() == 0
            gained = gained * counts[:, :, None]
            pegging = torch.arange(MAX_AWARDS) < log["pegged"][:, None]
            heels = (cut % 13 == JACK).long()       # paid first, but not pegged
            peg = (gained * pegging[:, :, None]).sum(1)
            peg[:, 0] -= 2 * heels
            scores[live] += gained.sum(1).gather(1, seats)
            pegs[live] += peg.gather(1, seats)
            a_deals[live] = ~a_deals[live]
            live = live[~over.any(1)]

        won = (scores[:, 0] >= TARGET_SCORE).float()
        rows = torch.stack([won, (scores[:, 0] - scores[:, 1]).float(),
                            (pegs[:, 0] - pegs[:, 1]).float()], 1)
        results.append((rows[:n] + rows[n:]) / 2)
    return torch.cat(results)
