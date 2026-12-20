"""Pilot: how much of the averaged label each net explains, on decisions it
trained on and on new ones, next to the most that could be explained.

    python3 -m pilot.late_fit NET NET ...
"""
import sys

import numpy as np
import torch

from cribbage.players import load_pegging_model, pegging_checkpoint
from cribbage.winprob import load_table
from ml.train_whatif import centre, point_value, values
from pilot.late_train import DATA, batch_of


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    table = torch.from_numpy(load_table()).float()
    for file in ('part_0', 'check'):
        with np.load(DATA / f'{file}.npz') as f:
            raw = {k: torch.from_numpy(f[k][:8000]) for k in f.files}
        D = len(raw['seat'])
        b = batch_of(raw, torch.arange(D))
        o = b['options']
        rows = {}
        for s in range(6):
            live = raw['live'][:, s].bool()
            now = torch.where(live[:, None], raw['now'][:, s].long(), 0)
            zone = torch.bucketize(now.amax(1), torch.tensor([105, 115]), right=True)
            worth = point_value(now, b['seat'], table)[:, None]
            h1, h2 = (centre(raw['win'][:, s, :, h], o) for h in (0, 1))
            y = (h1 + h2) / 2
            cols = {'ceiling': None}
            for n in sys.argv[1:]:
                net = load_pegging_model(n if '/' in n else pegging_checkpoint(n))
                cols[n.split('/')[-1]] = worth * centre(values(net, b, now), o)
            for z in range(3):
                m = live & (zone == z)
                # the halves share the truth and nothing else
                truth = (h1[m] * h2[m]).sum()
                rows.setdefault(('ceiling', z), []).append((truth, (y[m] ** 2).sum()))
                for n, p in list(cols.items())[1:]:
                    err = ((p[m] - y[m]) ** 2).sum() - ((y[m] ** 2).sum() - truth)
                    rows.setdefault((n, z), []).append((truth - err, truth))
        print(f"\n{'trained on' if file == 'part_0' else 'new'} decisions: share of the real "
              f"differences in win chance explained")
        print(f"{'':>20}{'<105':>10}{'105-114':>10}{'115+':>10}")
        for n in dict.fromkeys(k[0] for k in rows):
            if n == 'ceiling':
                continue
            r = [sum(a for a, _ in rows[n, z]) / sum(t for _, t in rows[n, z]) for z in range(3)]
            print(f"{n:>20}" + "".join(f"{float(v):>10.0%}" for v in r))


if __name__ == '__main__':
    main()
