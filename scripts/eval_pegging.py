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
    python3 -m scripts.eval_pegging v3 v2 --engine   # one game at a time

Games run in the batched simulator (cribbage/batch.py), which plays them
exactly as the engine does. --engine uses the engine itself, as does any
match with random pegging.

A policy is 'random', 'current' (checkpoints/pegging_net.pt), a version
tag like 'v2' (checkpoints/pegging_net_v2.pt), or a path to a checkpoint.
'search' is the current net simulating each choice (cribbage/search.py),
'search90' does so only once someone has 90, and 'search:v3' uses v3.
It simulates discards too; 'searchpeg' and 'searchthrow' do half each.
Everyone else discards with the Stage 1b model.
"""
import argparse
import math
import os
import random
import re
from multiprocessing import Pool

import torch

from cribbage.batch import play_match
from cribbage.engine import CribbageGame, GameOver
from cribbage.players import (NetPlayer, load_model, load_pegging_model,
                              pegging_checkpoint)
from cribbage.search import Search, SearchPlayer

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


def policy(name):
    """A policy name -> (checkpoint or None, settings for Search or None)."""
    searching = re.fullmatch(r'search(peg|throw)?(\d*)(?::(.+))?', name)
    if not searching:
        return pegging_checkpoint(name), None
    half, floor, net = searching.groups()
    return (pegging_checkpoint(net or 'current'),
            dict(floor=int(floor or 0), pegs=half != 'throw', throws=half != 'peg'))


def _init_worker(*policies):
    # one thread per process: the batches are a handful of rows, where
    # torch's thread pool costs more than it saves, and ten processes are
    # already using every core
    torch.set_num_threads(1)
    os.nice(5)
    _models['discard'] = load_model()
    for side, (path, settings) in zip('ab', policies):
        net = load_pegging_model(path) if path else None
        _models[side] = net if settings is None else Search(net, _models['discard'], **settings)


def _player(model, seed):
    if isinstance(model, Search):
        return SearchPlayer(_models['discard'], model.net, floor=model.floor, seed=seed,
                            pegs=model.pegs, throws=model.throws)
    return NetPlayer(_models['discard'], model)


def _play_pair(seed):
    """One deal, both seatings. Returns A's results averaged over the two."""
    a, b = _models['a'], _models['b']
    win = margin = peg_diff = 0.0

    for a_seat in (0, 1):
        # fresh players each game - NetPlayer remembers its own discards
        players = [_player(a, seed), _player(b, seed)]
        if a_seat == 1:
            players.reverse()

        winner, scores, peg = play(players[0], players[1], seed)
        win += winner == a_seat
        margin += scores[a_seat] - scores[1 - a_seat]
        peg_diff += peg[a_seat] - peg[1 - a_seat]

    return win / 2, margin / 2, peg_diff / 2


def _play_batch(task):
    """A block of deals in the batched simulator, same results as above."""
    seed, n = task
    for model in (_models['a'], _models['b']):
        if isinstance(model, Search):
            model.generator = torch.Generator().manual_seed(seed + 1)
    r = play_match(_models['a'], _models['b'], _models['discard'], n,
                   torch.Generator().manual_seed(seed))
    return r.tolist()


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def match(name_a, name_b, n_deals, seed=0, engine=False, procs=4):
    """A against B over n_deals duplicate pairs.

    Deal pairs are independent, so the standard errors come from the spread
    of per-pair results - the two games inside a pair are deliberately as
    correlated as possible and must not be counted as separate samples.
    """
    policies = policy(name_a), policy(name_b)
    # simulating takes a few hundred times longer
    size = 500 if all(settings is None for _, settings in policies) else 100

    with Pool(procs, initializer=_init_worker, initargs=policies) as pool:
        if engine or None in [path for path, _ in policies]:
            seeds = [seed * 10_000_000 + i for i in range(n_deals)]
            results = pool.map(_play_pair, seeds, chunksize=50)
        else:
            blocks = [(seed * 1_000_000 + i, min(size, n_deals - start))
                      for i, start in enumerate(range(0, n_deals, size))]
            results = [row for block in pool.map(_play_batch, blocks, chunksize=1)
                       for row in block]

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
    parser.add_argument('--engine', action='store_true', help="play on the engine itself")
    parser.add_argument('--procs', type=int, default=4)
    args = parser.parse_args()

    print(f"{args.deals:,} deals, each played twice with seats swapped")
    halves = [(settings or {}).get('throws', False) for _, settings in map(policy, (args.a, args.b))]
    print("simulated discards: " + ", ".join(
        f"{name} {'yes' if on else 'no'}" for name, on in zip((args.a, args.b), halves)) + "\n")

    report(args.a, args.b, match(args.a, args.b, args.deals, args.seed,
                                 args.engine, args.procs))

    # Harness check. A deterministic policy against itself over duplicate
    # deals must come out at exactly 50% and +0.00: both games of a pair
    # are the same game with the seat labels swapped. Anything else means
    # the two games were not dealt the same cards. A simulating player rolls
    # dice, so there the net it is built on stands in for it.
    name = 'current' if policy(args.a)[1] is not None else args.a
    c = match(name, name, min(args.deals, 200), args.seed, args.engine, args.procs)
    ok = c["win_rate"][0] == 0.5 and c["margin"][0] == 0 and c["peg_diff"][0] == 0
    print(f"\nharness check ({name} vs itself): "
          f"{c['win_rate'][0]:.1%}, {c['margin'][0]:+.2f} - "
          f"{'ok' if ok else 'FAILED - deals are not being duplicated'}")


if __name__ == '__main__':
    main()
