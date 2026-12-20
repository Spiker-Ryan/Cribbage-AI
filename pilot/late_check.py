"""Pilot: what late-game picks win, judged on averaged decisions.

The simulation's own picks are made on one half of the opponent hands and
judged on the other, and then the reverse, so no pick is credited with its
own luck. Nets are judged on both.

    python3 -m pilot.late_check NET NET ...       gains are over the first
"""
import sys
from pathlib import Path

import numpy as np
import torch

from cribbage.players import load_pegging_model, pegging_checkpoint
from ml.train_whatif import CHOICES_PER_GAME, Scores, values
from pilot.late_train import DATA, batch_of


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    with np.load(DATA / 'check.npz') as f:
        raw = {k: torch.from_numpy(f[k]) for k in f.files}
    D, S = raw['win'].shape[:2]
    late = float((Scores(None).all.amax(1) >= 90).float().mean())
    b = batch_of(raw, torch.arange(D))
    o = b['options']
    nets = {n: load_pegging_model(n if '/' in n else pegging_checkpoint(n)) for n in sys.argv[1:]}
    best = lambda v: torch.where(o, v, -torch.inf).argmax(1)
    wins, points, differ, zone = {}, {}, {}, []
    for s in range(S):
        now, live = raw['now'][:, s].long(), raw['live'][:, s].bool()
        safe = torch.where(live[:, None], now, 0)
        picks = {n: best(values(net, b, safe)) for n, net in nets.items()}
        leader = torch.bucketize(now.amax(1), torch.tensor([105, 115]), right=True)
        zone.append(torch.where(live, leader, -1))
        for h in (0, 1):
            p = dict(picks, **{'sim: best points': best(raw['diff'][..., h]),
                               'sim: best wins': best(raw['win'][:, s, :, h])})
            base = p[sys.argv[1]][:, None]
            for n, c in p.items():
                gain = lambda x: (x.gather(1, c[:, None]) - x.gather(1, base))[:, 0] * live
                wins.setdefault(n, []).append(gain(raw['win'][:, s, :, 1 - h]))
                points.setdefault(n, []).append(gain(raw['diff'][..., 1 - h]))
                differ.setdefault(n, []).append((c != base[:, 0]).float())
    zone, k = torch.stack(zone, 1), CHOICES_PER_GAME * late
    print(f"{D:,} decisions x {S} scores. Gain over {sys.argv[1]} per game, "
          f"late play only ({late:.0%} of decisions)")
    for n in list(wins)[1:]:
        g, d, f = (torch.stack(x[n], 1).view(D, S, 2).mean(2) for x in (wins, points, differ))
        by = "  ".join(f"{z} {(g * (zone == i)).sum(1).mean() / S * k:+.2%}"
                       for i, z in enumerate(('<105', '105-114', '115+')))
        print(f"{n.split('/')[-1]:>18}  wins {g.mean() * k:+.2%} ± "
              f"{g.mean(1).std() / D ** .5 * k:.2%}  points {d.mean() * k:+.2f}  "
              f"differs {f.mean():.0%}  by leader: {by}", flush=True)


if __name__ == '__main__':
    main()
