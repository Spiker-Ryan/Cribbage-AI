"""Stage 5 data: every option at a decision, played out on the same deal.

gen_pegging_data logs what happened after the card that was played, so two
options are only ever compared across different deals, and the luck of the
deal lands in the label. Here each decision is replayed once per option
with everything else held fixed. Both hands stay as dealt, so the luck is
common to every option and drops out of the difference between them - and
since the hidden hand is the real one, it is a fair draw from what the
player could not see.

Opponents come from a pool of past versions, so the net learns to beat a
population rather than one agent. The player itself finishes the round as
the current agent, which makes the label "this card, then play as now".

No scores are stored. All of these players are blind to the score, so the
award log can be replayed from any of them, and training draws fresh ones
every epoch (ml/train_whatif.py).

Cards go to disk, not feature vectors, as everywhere else.

Written in shards, each from its own deals, so training can start on the
first while the rest are still coming and more can be added later.

    python3 -m scripts.gen_whatif_data --shards 6
    python3 -m scripts.gen_whatif_data --shards 6 --first 6     # six more
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from cribbage.batch import deal, play_deals, play_rounds
from cribbage.players import ROOT, load_model, load_pegging_model, pegging_checkpoint

OUT_DIR = Path(ROOT) / 'data/raw/whatif'
POOL = 'v4_ranks_all,v4_ranks_all,v4_ranks,v4_pool,v3,v2,v1'   # repeats are weights
ROUNDS_PER_TASK = 1000

_w = {}


def _init_worker(agent, pool, explore):
    torch.set_num_threads(1)
    os.nice(10)
    _w['discard'] = load_model()
    _w['models'] = [load_pegging_model(path) for path in (agent, *pool)]
    _w['explore'] = explore


@torch.no_grad()
def what_ifs(seed, n=ROUNDS_PER_TASK):
    """Deals n rounds and returns every real pegging choice in them."""
    gen = torch.Generator().manual_seed(seed)
    models = _w['models']
    hands, cut = deal(n, gen)
    seats = torch.randint(1, len(models), (n, 2), generator=gen)
    _, log = play_deals(hands, cut, _w['discard'], models, who_plays=seats,
                        explore=_w['explore'], generator=gen)

    r, k = (log["choices"] > 1).nonzero(as_tuple=True)
    me = log["seat"][r, k]
    kept, thrown = log["kept"][r], log["thrown"][r]
    mine = kept[torch.arange(len(r)), me]

    # one option for each rank - suits peg identically
    legal = log["legal"][r, k]
    same = (mine[:, :, None] % 13 == mine[:, None, :] % 13) & legal[:, None, :]
    options = legal & ~same.tril(-1).any(2)

    which, slot = options.nonzero(as_tuple=True)
    script = torch.where(torch.arange(8) < k[:, None], log["slot"][r], -1)[which]
    script[torch.arange(len(which)), k[which]] = slot
    players = seats[r].clone()
    players[torch.arange(len(r)), me] = 0               # finish as the agent
    played, _ = play_rounds(kept[which], thrown[which], cut[r][which], models,
                            forced=script, who_plays=players[which])
    awards = torch.zeros(len(r), 4, played.shape[1], dtype=torch.int8)
    awards[which, slot] = played

    # what I have seen: my six, the cut, and whatever they have played
    by_them = (torch.arange(8) < k[:, None]) & (log["seat"][r] != me[:, None])
    theirs = kept[torch.arange(len(r)), 1 - me].gather(1, log["slot"][r][:, :8].clamp(max=3))
    seen = torch.cat([kept[torch.arange(len(r)), me], thrown[torch.arange(len(r)), me],
                      cut[r][:, None], torch.where(by_them, theirs, -1)], 1)

    state = {name: column[r, k] for name, column in log["state"].items()}
    out = dict(state, options=options, seen=seen, kept=mine, cut=cut[r], seat=me,
               before=log["before"][r, k], awards=awards)
    return {name: column.to(torch.int8).numpy() for name, column in out.items()}


def main():
    parser = argparse.ArgumentParser(description="What-if pegging data")
    parser.add_argument('--agent', default='v4_ranks_all', help="plays the round out")
    parser.add_argument('--pool', default=POOL)
    parser.add_argument('--rounds', type=int, default=100_000, help="per shard")
    parser.add_argument('--shards', type=int, default=6)
    parser.add_argument('--first', type=int, default=0, help="number of the first shard")
    parser.add_argument('--explore', type=float, default=0.1,
                        help="chance of a random play on the way to each decision")
    parser.add_argument('--procs', type=int, default=4)
    parser.add_argument('--out', type=Path, default=OUT_DIR)
    args = parser.parse_args()

    blocks = args.rounds // ROUNDS_PER_TASK
    init = (pegging_checkpoint(args.agent),
            [pegging_checkpoint(name) for name in args.pool.split(',')], args.explore)
    args.out.mkdir(parents=True, exist_ok=True)
    with Pool(args.procs, initializer=_init_worker, initargs=init) as pool:
        for shard in range(args.first, args.first + args.shards):
            began = time.time()
            # a block's seed is its place in the whole sequence, so no two
            # shards ever share a deal
            seeds = range(shard * 10_000, shard * 10_000 + blocks)
            parts = pool.map(what_ifs, seeds, chunksize=1)
            path = args.out / f'{shard:03}.npz'
            # written whole, then renamed: training never sees half a shard
            partial = path.with_suffix('.partial.npz')
            np.savez(partial, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
            partial.rename(path)
            print(f"{path.name}: {sum(len(p['seat']) for p in parts):,} decisions "
                  f"in {time.time() - began:.0f}s", flush=True)


if __name__ == '__main__':
    main()
