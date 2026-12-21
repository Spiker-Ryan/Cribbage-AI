"""Pilot: a late-game net from averaged (avg) or single-deal (one) win labels.

    python3 -m pilot.late_train OUT avg|one plain|worth [LIMIT]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cribbage.batch import score_show
from cribbage.players import ROOT
from cribbage.winprob import load_table
from ml.train_whatif import centre, point_value, values, warm_start

DATA = Path(ROOT) / 'data/raw/late'
STATE = ('held', 'recent', 'length', 'count', 'opp_left', 'seat', 'kept', 'cut')
BATCH, EPOCHS, LR = 1024, 40, 5e-4


def batch_of(raw, idx):
    b = {k: raw[k][idx].long() for k in STATE}
    b['options'] = raw['options'][idx].bool()
    seen = raw['seen'][idx].long()
    b['seen'] = torch.zeros(len(idx), 53).scatter_(
        1, torch.where(seen < 0, 52, seen), 1.0)[:, :52]
    b['show'] = score_show(b['kept'], b['cut'], False)
    return b


def main():
    out, label, weight = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    if out.exists():
        return
    os.nice(10)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    parts = [dict(np.load(f)) for f in sorted(DATA.glob('part_?.npz'))]
    raw = {k: torch.from_numpy(np.concatenate([q[k] for q in parts])[:limit]) for k in parts[0]}
    D, S = raw['win'].shape[:2]
    target = raw['win'].mean(-1) if label == 'avg' else raw['one']
    table = torch.from_numpy(load_table()).float()
    net = warm_start('v5_points')
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    steps = EPOCHS * (D // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    began = time.time()
    for _ in range(EPOCHS):
        total, order = 0.0, torch.randperm(D)
        for i in range(D // BATCH):
            idx = order[i * BATCH:(i + 1) * BATCH]
            s = torch.randint(S, (BATCH,))
            b = batch_of(raw, idx)
            live = raw['live'][idx, s].bool()
            now = torch.where(live[:, None], raw['now'][idx, s].long(), 0)
            worth = point_value(now, b['seat'], table)[:, None]
            err = (worth * centre(values(net, b, now), b['options'])
                   - centre(target[idx, s], b['options'])) ** 2
            loss = (err / worth * 40 if weight == 'worth' else err * 1000).sum(1)
            loss = (loss * live).sum() / live.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
    print(f"{out.name}: {D:,} decisions, {steps:,} steps, last loss "
          f"{total / (D // BATCH):.3f}, {time.time() - began:.0f}s", flush=True)
    torch.save(net.state_dict(), out)


if __name__ == '__main__':
    main()
