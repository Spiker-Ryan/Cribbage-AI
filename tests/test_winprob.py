"""The win-probability table.

Toy rounds whose answer is obvious, a brute-force replay to check the
backward induction, and proof that an open-ended round replayed to 121 is
the same game the real engine plays.

    python3 -m pytest
"""
import random

import numpy as np
import pytest

from cribbage.engine import CribbageGame
from cribbage.players import load_score_blind, pegging_checkpoint, RandomPlayer
from cribbage.winprob import (TARGET, OpenRound, build_table, pack, replay,
                              running_totals)


def test_order_decides_when_both_get_out():
    # every round: pone makes 61, then the dealer makes 61
    table = build_table(pack([[-61, 61]]))
    assert table[120, 120] == 0     # both get there, pone first
    assert table[60, 59] == 1       # pone is one short, so the dealer makes it
    # from 0-0 the first dealer is pone in round two, and counts first
    assert table[0, 0] == 1


def test_a_coin_flip_round():
    # one side or the other makes 121 outright
    table = build_table(pack([[121], [-121], [121], [-121]]))
    assert np.all(table == 0.5)


def test_replay_reads_the_next_deal_from_the_other_side():
    table = np.zeros((TARGET, TARGET))
    table[7, 13] = 0.25     # new dealer (old pone) on 7, new pone (old dealer) on 13
    value = replay(running_totals(pack([[3, -2]])), 10, 5, table)
    assert value[0] == 0.75


def random_rounds(n, seed):
    rng = random.Random(seed)
    return [[rng.choice([-1, 1]) * rng.randint(1, 12) for _ in range(rng.randint(2, 9))]
            for _ in range(n)]


def test_table_matches_brute_force():
    """Play whole games by drawing rounds at random and see who wins."""
    rounds = random_rounds(50, seed=1)
    table = build_table(pack(rounds))
    rng = random.Random(2)

    def dealer_wins(d, p):
        scores, dealer = [d, p], 0      # seat 0 is the first dealer
        while True:
            for points in rng.choice(rounds):
                seat = dealer if points > 0 else 1 - dealer
                scores[seat] += abs(points)
                if scores[seat] >= TARGET:
                    return seat == 0
            dealer = 1 - dealer

    n = 8000
    for d, p in [(0, 0), (60, 80), (100, 95), (118, 112), (110, 120)]:
        rate = sum(dealer_wins(d, p) for _ in range(n)) / n
        assert abs(rate - table[d, p]) < 0.025, (d, p, rate, table[d, p])   # > 4 SE


def test_open_rounds_replay_to_the_real_game():
    """Same deck, same dice: log open rounds, stop at 121, and the result has
    to be the game the real engine played, to the point."""
    for seed in range(100):
        random.seed(seed)
        real = CribbageGame(RandomPlayer(), RandomPlayer(), rng=random.Random(seed))
        winner = real.play_game()

        random.seed(seed)
        rng = random.Random(seed)
        dealer, scores, done = rng.randrange(2), [0, 0], False
        while not done:
            game = OpenRound(RandomPlayer(), RandomPlayer(), rng=rng)
            game.dealer = dealer
            game.play_round()
            for points in game.awards:
                seat = dealer if points > 0 else 1 - dealer
                scores[seat] += abs(points)
                if scores[seat] >= TARGET:
                    done = True
                    break
            dealer = 1 - dealer

        assert scores == real.scores and scores[winner] >= TARGET, seed


def test_nets_that_read_the_score_are_refused():
    load_score_blind(pegging_checkpoint('v4_ranks_all'))
    with pytest.raises(ValueError, match="reads the score"):
        load_score_blind(pegging_checkpoint('v5_points'))
