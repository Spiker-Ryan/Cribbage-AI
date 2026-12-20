"""Does one pegging policy actually play better than another?

Validation MSE cannot answer that - the labels are realised outcomes, so
most of the remaining error is the inherent randomness of what happened,
not model error. The only honest test is to sit two policies down against
each other.

Both sides discard with the same Stage 1b model, so pegging is the only
thing that differs.

Duplicate format. Every deal is played twice from a seeded deck with the
seats swapped, so each policy holds exactly the cards the other held. The
discard model is shared, so the hands and cribs counted are identical too -
the only thing left to differ is pegging. Without this the card luck swamps
the signal: two consecutive self-play versions differ by a point or two a
game, and a 29 hand is worth 29.

    python3 -m scripts.eval_pegging                  # current model vs random pegging
    python3 -m scripts.eval_pegging v3 v2            # any two policies
    python3 -m scripts.eval_pegging v3 v2 --deals 5000

A policy is 'random', 'current' (checkpoints/pegging_net.pt), a version
tag like 'v2' (checkpoints/pegging_net_v2.pt), or a path to a checkpoint.
"""
import argparse
import math
import random
from multiprocessing import Pool

import torch

from cribbage.engine import CribbageGame, GameOver
from cribbage.players import (NetPlayer, load_model, load_pegging_model,
                              pegging_checkpoint)

NUM_DEALS = 4000


def play(seat0, seat1, seed):
    """One game from a deck stacked by seed.

    Returns the winning seat, final scores, and pegging points per seat.
    Plays round by round rather than calling play_game so pegging points
    can be counted apart from hand and crib points.
    """
    # the engine deals from its own generator; this one is for any player
    # that rolls dice, so random pegging also repeats across the seat swap
    random.seed(seed)
    game = CribbageGame(seat0, seat1, rng=random.Random(seed))
    game.dealer = game.rng.randrange(2)

    peg = [0, 0]
    try:
        while True:
            game.deal()
            game.collect_crib_cards()
            game.cut_card()

            before = list(game.scores)
            try:
                game.play_pegging()
            finally:
                # runs when someone pegs out too - those points still count
                for i in (0, 1):
                    peg[i] += game.scores[i] - before[i]

            game.count_cards()
            game.dealer = 1 - game.dealer
    except GameOver:
        pass

    return game.winner, game.scores, peg


# Worker state. Each process loads its own copies once, not once per game.
_models = {}


def _init_worker(path_a, path_b):
    # one thread per process: the batches are a handful of rows, where
    # torch's thread pool costs more than it saves, and ten processes are
    # already using every core
    torch.set_num_threads(1)
    _models['discard'] = load_model()
    _models['a'] = load_pegging_model(path_a) if path_a else None
    _models['b'] = load_pegging_model(path_b) if path_b else None


def _play_pair(seed):
    """One deal, both seatings. Returns A's results averaged over the two."""
    discard, a, b = _models['discard'], _models['a'], _models['b']
    win = margin = peg_diff = 0.0

    for a_seat in (0, 1):
        # fresh players each game - NetPlayer remembers its own discards
        players = [NetPlayer(discard, a), NetPlayer(discard, b)]
        if a_seat == 1:
            players.reverse()

        winner, scores, peg = play(players[0], players[1], seed)
        win += winner == a_seat
        margin += scores[a_seat] - scores[1 - a_seat]
        peg_diff += peg[a_seat] - peg[1 - a_seat]

    return win / 2, margin / 2, peg_diff / 2


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def match(name_a, name_b, n_deals, seed=0):
    """A against B over n_deals duplicate pairs.

    Deal pairs are independent, so the standard errors come from the spread
    of per-pair results - the two games inside a pair are deliberately as
    correlated as possible and must not be counted as separate samples.
    """
    seeds = [seed * 10_000_000 + i for i in range(n_deals)]
    paths = (pegging_checkpoint(name_a), pegging_checkpoint(name_b))

    with Pool(initializer=_init_worker, initargs=paths) as pool:
        results = pool.map(_play_pair, seeds, chunksize=50)

    wins, margins, pegs = zip(*results)
    return {
        "win_rate": mean_se(wins),
        "margin": mean_se(margins),
        "peg_diff": mean_se(pegs),
    }


def report(name_a, name_b, r):
    w, w_se = r["win_rate"]
    m, m_se = r["margin"]
    p, p_se = r["peg_diff"]

    print(f"{name_a} vs {name_b}")
    print(f"  win rate      {w:6.1%}  ± {w_se:.1%}")
    print(f"  final margin  {m:+6.2f}  ± {m_se:.2f}  points per game")
    print(f"  pegging diff  {p:+6.2f}  ± {p_se:.2f}  pegging points per game")

    # Two standard errors is roughly a 95% interval. Wins are the goal;
    # pegging points are reported too because they are far less noisy, so
    # a real edge shows there first.
    def verdict(diff, se, what):
        if abs(diff) < 2 * se:
            return f"no detectable difference in {what}"
        return f"{name_a if diff > 0 else name_b} ahead on {what}"

    print(f"  -> {verdict(w - 0.5, w_se, 'wins')}; {verdict(p, p_se, 'pegging')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('a', nargs='?', default='current')
    parser.add_argument('b', nargs='?', default='random')
    parser.add_argument('--deals', type=int, default=NUM_DEALS)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()

    print(f"{args.deals:,} deals, each played twice with seats swapped")
    print("both sides discard with the Stage 1b model - only pegging differs\n")

    report(args.a, args.b, match(args.a, args.b, args.deals, args.seed))

    # Harness check. A deterministic policy against itself over duplicate
    # deals must come out at exactly 50% and +0.00: both games of a pair
    # are the same game with the seat labels swapped. Anything else means
    # the two games were not dealt the same cards.
    c = match(args.a, args.a, min(args.deals, 200), args.seed)
    ok = c["win_rate"][0] == 0.5 and c["margin"][0] == 0 and c["peg_diff"][0] == 0
    print(f"\nharness check ({args.a} vs itself): "
          f"{c['win_rate'][0]:.1%}, {c['margin'][0]:+.2f} - "
          f"{'ok' if ok else 'FAILED - deals are not being duplicated'}")


if __name__ == '__main__':
    main()
