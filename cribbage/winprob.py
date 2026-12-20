"""Win probability: what a position is worth in games, not points.

Everything here rests on one fact: the agent cannot see the score, so it
plays a round the same way at 0-0 as at 118-115. That separates playing
from scoring. Simulate rounds with no finish line, log every award in
order, and the same log can be replayed from any score to see who would
have reached 121 first.

Order matters as much as totals. Pone counts before the dealer, so at
118-118 a round where both make 12 belongs to whoever got there first.

A round is a row of signed points in the order they were awarded: positive
for the dealer, negative for pone, zero-padded on the right.

This stops being exact once a player looks at the score. The table then
describes the agent that generated the rounds, and has to be rebuilt.
"""
import numpy as np

from cribbage.engine import CribbageGame

TARGET = 121
MAX_AWARDS = 24         # 8 cards, the goes between them, heels, three counts
TABLE_PATH = '/Users/ryanwilliams/Coding/Cribbage AI/checkpoints/win_table.npy'


class OpenRound(CribbageGame):
    """A round with no finish line. Awards are logged, never totalled, so
    nothing ends early and the log can be replayed from any score."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.awards = []

    def award(self, player_idx, points):
        if points:
            self.awards.append(points if player_idx == self.dealer else -points)


def pack(rounds):
    """Award logs of different lengths -> one (rounds, MAX_AWARDS) array."""
    out = np.zeros((len(rounds), MAX_AWARDS), dtype=np.int8)
    for i, awards in enumerate(rounds):
        out[i, :len(awards)] = awards       # raises if one is ever longer
    return out


def running_totals(rounds):
    """Points each side has after every award. Returns (dealer, pone)."""
    r = rounds.astype(np.int16)
    return np.cumsum(np.maximum(r, 0), axis=1), np.cumsum(np.maximum(-r, 0), axis=1)


def steps_to_reach(totals, needed):
    """Which award takes each round's running total to `needed`. Totals never
    fall, so that is how many awards leave it short; MAX_AWARDS if none do."""
    return (totals < needed).sum(axis=1)


def replay(totals, dealer_score, pone_score, table):
    """P(the dealer wins the game) after each of these rounds, played from
    this score: 1 or 0 if someone got to 121, otherwise read from the table."""
    dealer, pone = totals
    d_end = dealer_score + dealer[:, -1].astype(np.int64)
    p_end = pone_score + pone[:, -1].astype(np.int64)

    # nobody out: the deal passes, so the old pone is the new dealer
    value = 1.0 - table[np.minimum(p_end, TARGET - 1), np.minimum(d_end, TARGET - 1)]

    over = (d_end >= TARGET) | (p_end >= TARGET)
    if over.any():
        d_step = steps_to_reach(dealer[over], TARGET - dealer_score)
        p_step = steps_to_reach(pone[over], TARGET - pone_score)
        value[over] = d_step < p_step
    return value


def build_table(rounds):
    """table[dealer_score, pone_score] = P(the dealer wins from this deal).

    Worked backwards from 121. Every round scores at least a point (the last
    card), so each position depends only on ones with a higher combined
    score, and those are already filled in.
    """
    n = len(rounds)
    dealer, pone = running_totals(rounds)
    d_total, p_total = dealer[:, -1], pone[:, -1]
    assert (d_total + p_total > 0).all(), "a round with no points never ends the game"
    d_max, p_max = int(d_total.max()), int(p_total.max())

    # how often a round ends with each pair of totals
    ends = np.zeros((d_max + 1, p_max + 1))
    np.add.at(ends, (d_total, p_total), 1.0 / n)

    # dealer_first[a, b] = P(the dealer makes a points before pone makes b).
    # Needing more than anyone ever scored is the same as needing one more
    # than that, hence the +2 and the min() below.
    d_steps = [steps_to_reach(dealer, a).astype(np.int8) for a in range(d_max + 2)]
    p_steps = [steps_to_reach(pone, b).astype(np.int8) for b in range(p_max + 2)]
    dealer_first = np.zeros((d_max + 2, p_max + 2))
    for a in range(1, d_max + 2):
        for b in range(1, p_max + 2):
            dealer_first[a, b] = np.count_nonzero(d_steps[a] < p_steps[b]) / n

    table = np.zeros((TARGET, TARGET))
    for combined in range(2 * (TARGET - 1), -1, -1):
        for d in range(max(0, combined - TARGET + 1), min(TARGET - 1, combined) + 1):
            p = combined - d
            a, b = TARGET - d, TARGET - p
            # rounds that end with both still short of 121
            short = ends[:a, :b]
            onward = 1.0 - table[p:p + short.shape[1], d:d + short.shape[0]].T
            table[d, p] = (dealer_first[min(a, d_max + 1), min(b, p_max + 1)]
                           + (short * onward).sum())
    return table


def load_table(path=TABLE_PATH):
    return np.load(path)
