"""Builds the win-probability table for a score-blind agent, then checks it.

Simulates rounds with no finish line, works the table out backwards from
121 (see cribbage/winprob.py), and compares it with whole games played on
the real engine from different deals. The table is computed, the games are
observed, and neither sees the other - if they disagree, the table is wrong.

    python3 -m scripts.build_win_table
"""
import argparse
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from cribbage.engine import CribbageGame
from cribbage.players import (ROOT, NetPlayer, load_model, load_score_blind,
                              pegging_checkpoint)
from cribbage.winprob import TABLE_PATH, OpenRound, build_table, pack

ROUNDS_PATH = f'{ROOT}/data/processed/open_rounds.npy'
STARTS_PATH = f'{ROOT}/data/processed/round_starts.npy'

_worker = {}


def _init_worker(pegging_path):
    torch.set_num_threads(1)
    _worker['discard'] = load_model()
    _worker['pegging'] = load_score_blind(pegging_path)


def _player():
    return NetPlayer(_worker['discard'], _worker['pegging'])


def _open_rounds(task):
    seed, n = task
    rng = random.Random(seed)
    rounds = []
    for _ in range(n):
        game = OpenRound(_player(), _player(), rng=rng)
        game.play_round()
        rounds.append(game.awards)
    return pack(rounds)


class WatchedGame(CribbageGame):
    """The real engine, noting the score every time the cards are dealt."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.starts = []

    def deal(self):
        self.starts.append((self.dealer, self.scores[self.dealer],
                            self.scores[1 - self.dealer]))
        super().deal()


def _real_games(task):
    """Rows of (game, dealer score, pone score, dealer won) at each deal."""
    first_id, n = task
    rows = []
    for game_id in range(first_id, first_id + n):
        game = WatchedGame(_player(), _player(), rng=random.Random(10**9 + game_id))
        winner = game.play_game()
        rows += [(game_id, d, p, winner == dealer) for dealer, d, p in game.starts]
    return np.array(rows, dtype=np.int32)


def spread(fn, total, size, pool, by_start=False):
    tasks = [(start if by_start else start // size, min(size, total - start))
             for start in range(0, total, size)]
    return np.concatenate(pool.map(fn, tasks, chunksize=1))


def check(table, starts):
    """Predicted against observed, by how close the leader is to 121."""
    game, d, p, won = starts.T
    predicted = table[d, p]
    first = np.r_[True, game[1:] != game[:-1]]
    n = first.sum()

    print(f"\nagainst {n:,} real games ({n and len(starts):,} deals)")
    print("                          predicted  observed      gap")

    def line(label, mask):
        # rounds of one game share a result, so average within each game
        # before taking a standard error
        miss = (won - predicted)[mask]
        _, idx = np.unique(game[mask], return_inverse=True)
        sums, counts = np.bincount(idx, miss), np.bincount(idx)
        gap = miss.mean()
        se = np.sqrt(((sums - gap * counts) ** 2).sum()) / counts.sum()
        print(f"  {label:22}  {predicted[mask].mean():8.1%}  {won[mask].mean():8.1%}"
              f"  {gap:+7.2%} ± {se:.2%}")

    line("first deal, 0-0", first)
    lead = np.maximum(d, p)
    for lo, hi in ((0, 60), (60, 90), (90, 105), (105, 115), (115, 121)):
        line(f"leader on {lo}-{hi - 1}", (lead >= lo) & (lead < hi))
    for lo in np.arange(0, 1, 0.2):
        line(f"predicted {lo:.0%}-{lo + .2:.0%}", (predicted >= lo) & (predicted < lo + .2))


def main():
    parser = argparse.ArgumentParser(description="Build the win-probability table")
    parser.add_argument('--pegging', default='v4_ranks_all')
    parser.add_argument('--rounds', type=int, default=600_000)
    parser.add_argument('--games', type=int, default=60_000)
    parser.add_argument('--out', default=TABLE_PATH)
    args = parser.parse_args()

    with Pool(initializer=_init_worker,
              initargs=(pegging_checkpoint(args.pegging),)) as pool:
        rounds = spread(_open_rounds, args.rounds, 2000, pool)
        d, p = np.maximum(rounds, 0).sum(1), np.maximum(-rounds.astype(int), 0).sum(1)
        print(f"{len(rounds):,} rounds: dealer {d.mean():.2f} points, pone {p.mean():.2f}")

        table = build_table(rounds)
        np.save(args.out, table)
        print(f"table -> {args.out}")

        starts = spread(_real_games, args.games, 500, pool, by_start=True)

    Path(ROUNDS_PATH).parent.mkdir(parents=True, exist_ok=True)
    np.save(ROUNDS_PATH, rounds)
    np.save(STARTS_PATH, starts)
    check(table, starts)


if __name__ == '__main__':
    main()
