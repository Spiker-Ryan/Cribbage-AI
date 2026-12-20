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
from ml.features import (DECK_SIZE, DISCARD_FEATURE_SIZE, MAX_PILE, MAX_COUNT,
                         MAX_OPP_CARDS, NUM_RANKS, PEGGING_RANK_FEATURE_SIZE)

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


@torch.no_grad()
def play_rounds(kept, thrown, cut, model, forced=None, check_seat=None, plays=8):
    """Pegs and counts a batch of rounds from the cut onward.

    kept (B, 2, 4) and thrown (B, 2, 2), seat 0 dealing; cut (B,). model is
    a suit-blind PeggingNet that plays both seats.

    forced (B, 8) scripts the start of a round: the hand slot to play for
    each card in order, -1 where the net decides. check_seat (B,) names a
    seat whose forced plays the net is asked about anyway. plays < 8 stops
    after that many cards, before the last card and the show are counted.

    Returns awards (B, MAX_AWARDS), and a dict of
      seat, slot  (B, 8)  who played each card, and from which slot
      legal       (B, 8, 4)  which of their slots they could have played
      choices     (B, 8)  how many different ranks that was
      agreed      (B,)    the net would have made all of check_seat's plays
    """
    B = len(cut)
    row = torch.arange(B)
    rank = kept % 13
    value = VALUE[rank]
    alive = torch.ones(B, 2, 4, dtype=torch.bool)

    # in quarters, as encode_rank_counts has them
    seen = torch.zeros(B, 2, NUM_RANKS)
    own = torch.cat([kept, thrown, cut[:, None, None].expand(B, 2, 1)], 2) % 13
    seen.scatter_add_(2, own, torch.full(own.shape, 0.25))

    recent = torch.full((B, MAX_PILE), -1)
    length = torch.zeros(B, dtype=torch.long)
    count = torch.zeros(B, dtype=torch.long)
    turn = torch.ones(B, dtype=torch.long)      # pone leads
    last = torch.zeros(B, dtype=torch.long)

    awards = torch.zeros(B, MAX_AWARDS, dtype=torch.int8)
    n_awards = torch.zeros(B, dtype=torch.long)

    def award(seat, points):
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
    agreed = torch.ones(B, dtype=torch.bool)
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

        script = forced[:, k] if forced is not None else torch.full((B,), -1)
        ask = (log_choices[:, k] > 1) & (script < 0)
        if check_seat is not None:
            ask |= (log_choices[:, k] > 1) & (script >= 0) & (turn == check_seat)

        g = ask.nonzero().squeeze(1)
        if len(g):
            t = turn[g]
            x = torch.zeros(len(g), PEGGING_RANK_FEATURE_SIZE)
            held = alive[g, t]
            x.scatter_add_(1, ranks[g], held.float() * 0.25)
            x[:, 26:39] = seen[g, t]
            at = 39
            j = torch.arange(MAX_PILE)
            there = j < length[g][:, None]
            where, back = there.nonzero(as_tuple=True)
            position = length[g][where] - 1 - back
            x[where, at + position * NUM_RANKS + recent[g][where, back]] = 1.0
            at += NUM_RANKS * MAX_PILE
            sub = torch.arange(len(g))
            x[sub, at + count[g]] = 1.0
            at += MAX_COUNT
            x[sub, at + alive[g, 1 - t].sum(1)] = 1.0
            at += MAX_OPP_CARDS
            x[:, at] = (t == 0).float()

            who, which = mine[g].nonzero(as_tuple=True)
            candidates = x[who]
            candidates[torch.arange(len(who)), 13 + ranks[g][who, which]] = 1.0
            out = model(candidates)
            scores = torch.full((len(g), 4), -torch.inf)
            scores[who, which] = out[:, 0] - out[:, 1]
            # cards of one rank tie exactly; take the first, as NetPlayer does
            best = scores == scores.amax(1, keepdim=True)
            slot[g] = torch.where(best, slots, 9).amin(1)

        if forced is not None:
            scripted = script >= 0
            if check_seat is not None:
                agreed &= ~(scripted & (turn == check_seat) & (slot != script))
            slot = torch.where(scripted, script, slot)

        played = ranks[row, slot]
        log_seat[:, k], log_slot[:, k] = turn, slot
        alive[row, turn, slot] = False
        seen[row, 1 - turn, played] += 0.25
        recent = torch.cat([played[:, None], recent[:, :-1]], 1)
        length += 1
        count += VALUE[played]
        last = turn.clone()

        award(turn, score_play(recent, length, count))
        turn = 1 - turn
        reset(count == 31)

    if plays == 8:
        award(last, (count > 0).long())             # last card
        pone = 1 - dealer
        award(pone, score_show(kept[:, 1], cut, False))
        award(dealer, score_show(kept[:, 0], cut, False))
        award(dealer, score_show(thrown.reshape(B, 4), cut, True))

    return awards, {"seat": log_seat, "slot": log_slot, "legal": log_legal,
                    "choices": log_choices, "agreed": agreed}


def deal(n, generator=None):
    """n shuffled deals: (n, 2, 6) hands and (n,) cuts."""
    cards = torch.rand(n, 52, generator=generator).argsort(1)[:, :13]
    return cards[:, :12].view(n, 2, 6), cards[:, 12]


def play_deals(hands, cut, discard_model, pegging_model):
    """Whole rounds from the deal, the nets playing both seats."""
    n = len(cut)
    dealing = torch.tensor([True, False]).repeat(n)
    choice = choose_discards(hands.reshape(-1, 6), dealing, discard_model)
    kept, thrown = split(hands.reshape(-1, 6), choice)
    kept, thrown = kept.view(n, 2, 4), thrown.view(n, 2, 2)
    awards, log = play_rounds(kept, thrown, cut, pegging_model)
    return awards, dict(log, kept=kept, thrown=thrown)
