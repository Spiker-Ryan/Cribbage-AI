"""Pilot: v5_points until anyone has 90 and a late net from there, against
v5_points throughout. Real games over duplicate deals.

    python3 -m pilot.late_match DEALS NET ...
"""
import os
import sys
from multiprocessing import Pool

import torch
from torch import nn

from cribbage.batch import play_match
from cribbage.players import load_model, load_pegging_model, pegging_checkpoint


class Switch(nn.Module):
    def __init__(self, early, late):
        super().__init__()
        self.early, self.late, self.fc1 = early, late, early.fc1

    def forward(self, x):               # the last inputs: my need, their need, my show
        late = x[:, -3:-1].amin(1) * 121 <= 31.5
        return torch.where(late[:, None], self.late(x), self.early(x))


def block(task):
    path, seed, n = task
    torch.set_num_threads(1)
    os.nice(5)
    early = load_pegging_model(pegging_checkpoint('v5_points'))
    late = load_pegging_model(path if '/' in path else pegging_checkpoint(path))
    return play_match(Switch(early, late), early, load_model(), n,
                      torch.Generator().manual_seed(seed))


def main():
    n = int(sys.argv[1])
    with Pool(3) as pool:
        for path in sys.argv[2:]:
            tasks = [(path, 7_000_000 + i, 500) for i in range(n // 500)]
            r = torch.cat(pool.map(block, tasks, chunksize=1))
            m, se = r.mean(0), r.std(0) / len(r) ** .5
            print(f"{path.split('/')[-1]:>18} late, vs v5_points, {len(r):,} deals: "
                  f"wins {m[0]:.2%} ± {se[0]:.2%}  pegging {m[2]:+.2f} ± {se[2]:.2f}", flush=True)


if __name__ == '__main__':
    main()
