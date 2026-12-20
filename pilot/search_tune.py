"""Pilot: how many hands, and how clear a lead, before overruling the net?

Picks are made from one set of imagined hands and judged on another, larger
one. This measures what noise costs, not how well the imagined opponent
matches a real one - only games do that.

    python3 -m pilot.search_tune DECISIONS [PROCS]
"""
import os
import sys
from multiprocessing import Pool

import torch

from cribbage.batch import deal, play_deals
from cribbage.players import load_model, load_pegging_model
from cribbage.search import Search
from ml.train_whatif import CHOICES_PER_GAME, Scores

SIZES, CAUTION, JUDGE = (32, 64, 128), (0.0, 0.5, 1.0, 1.5, 2.0), 384


@torch.no_grad()
def block(seed):
    torch.set_num_threads(1)
    os.nice(10)
    gen = torch.Generator().manual_seed(seed)
    net, discard = load_pegging_model(), load_model()
    n = 60
    hands, cut = deal(n, gen)
    start = Scores(gen).draw(n)
    _, log = play_deals(hands, cut, discard, net, scores=start)
    rows = []
    for k in range(7):
        r = (log["choices"][:, k] > 1).nonzero().squeeze(1)
        if not len(r):
            continue
        row = torch.arange(len(r))
        me, past, at = log["seat"][r, k], log["seat"][r, :k], log["slot"][r, :k]
        kept = log["kept"][r]
        seen = dict(slot=log["slot"][r, k], me=me, kept=kept[row, me], thrown=log["thrown"][r, me],
                    cut=cut[r], hist_seat=past, hist_slot=torch.where(past == me[:, None], at, -1),
                    hist_card=kept[row[:, None], past, at], legal=log["legal"][r, k], start=start[r])
        judge = Search(net, discard, hands=JUDGE, generator=gen).compare(**seen)[0]
        judge = torch.where(judge > -torch.inf, judge, 0.0)
        late = (start[r].amax(1) >= 90).float()
        cols = [late]
        for size in SIZES:
            edge, error = Search(net, discard, hands=size, generator=gen).compare(**seen)
            for c in CAUTION:
                better, best = (edge - c * error).max(1)
                cols.append(torch.where(better > 1e-6, judge.gather(1, best[:, None])[:, 0], 0.0))
        rows.append(torch.stack(cols, 1))
    return torch.cat(rows)


def main():
    n, procs = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3
    with Pool(procs) as pool:
        x = torch.cat(pool.map(block, range(5_000, 5_000 + n // 150), chunksize=1))
    late, x = x[:, 0] > 0, x[:, 1:] * CHOICES_PER_GAME
    print(f"{len(x):,} choices ({late.float().mean():.0%} late). Gain over the net per game, "
          f"by its own imagined opponents")
    for i, size in enumerate(SIZES):
        for j, c in enumerate(CAUTION):
            g = x[:, i * len(CAUTION) + j]
            print(f"  {size:>3} hands, caution {c:.1f}:  {g.mean():+.2%} ± {g.std() / len(g) ** .5:.2%}"
                  f"   early {(g * ~late).mean():+.2%}   late {(g * late).mean():+.2%}")


if __name__ == '__main__':
    main()
