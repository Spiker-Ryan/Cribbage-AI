"""Pilot: does the late net need longer training, more room, or to be told
whose cards it has seen?

The net's inputs count every seen card in one lump: my discards, the cut
and what the opponent has played. "who" adds those three separately.

    python3 -m pilot.late_inputs NAME lump|who WIDTH STEPS
"""
import os
import sys
import time

import numpy as np
import torch
from torch import nn

from cribbage.batch import encode_options
from cribbage.players import load_pegging_model, pegging_checkpoint
from cribbage.winprob import load_table
from ml.features import PEGGING_WIN_FEATURE_SIZE as BASE
from ml.models import PeggingNet
from ml.train_whatif import CHOICES_PER_GAME, Scores, centre, point_value
from pilot.late_train import DATA, batch_of

EXTRA = 39


class WideNet(nn.Module):
    def __init__(self, size, width):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(size, width), nn.Linear(width, width)
        self.fc3, self.fc4 = nn.Linear(width, width // 2), nn.Linear(width // 2, 2)

    forward = PeggingNet.forward


def whose_cards(seen):
    """Ranks of my discards, the cut, and the opponent's plays, apart.
    seen is as late_gen stores it: my four, my two thrown, the cut, theirs."""
    def ranks(cards):
        out = torch.zeros(len(cards), 14)
        return out.scatter_add_(1, torch.where(cards < 0, 13, cards % 13),
                                torch.ones(cards.shape))[:, :13]
    return torch.cat([ranks(seen[:, 4:6]) / 2, ranks(seen[:, 6:7]), ranks(seen[:, 7:]) / 4], 1)


def predict(net, raw, idx, b, now, who):
    x = encode_options(BASE, b['held'], b['options'], b['seen'], b['recent'], b['length'],
                       b['count'], b['opp_left'], b['seat'] == 0, now, b['show'])
    if who:
        x = torch.cat([x, whose_cards(raw['seen'][idx].long())[b['options'].nonzero()[:, 0]]], 1)
    out = net(x)
    v = torch.zeros(b['options'].shape)
    v[b['options']] = out[:, 0] - out[:, 1]
    return v


def main():
    name, who, width, steps = sys.argv[1], sys.argv[2] == 'who', int(sys.argv[3]), int(sys.argv[4])
    os.nice(10)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    load = lambda fs: [dict(np.load(f)) for f in fs]
    parts = load(sorted(DATA.glob('part_?.npz')))
    raw = {k: torch.from_numpy(np.concatenate([q[k] for q in parts])) for k in parts[0]}
    test = {k: torch.from_numpy(v) for k, v in load([DATA / 'check.npz'])[0].items()}
    table = torch.from_numpy(load_table()).float()
    late = float((Scores(None).all.amax(1) >= 90).float().mean())
    points = load_pegging_model(pegging_checkpoint('v5_points'))

    net = WideNet(BASE + EXTRA * who, width)
    if width == 256:            # start as the points net, extra inputs silent
        old = points.state_dict()
        old['fc1.weight'] = torch.cat([old['fc1.weight'], torch.zeros(256, EXTRA * who)], 1)
        net.load_state_dict(old)

    @torch.no_grad()
    def grade(data):
        D = 7900
        idx = torch.arange(D)
        b = batch_of(data, idx)
        o = b['options']
        best = lambda v: torch.where(o, v, -torch.inf).argmax(1)[:, None]
        gain, truth, missed = torch.zeros(D, 6), 0.0, 0.0
        for s in range(6):
            live = data['live'][:D, s].bool()
            now = torch.where(live[:, None], data['now'][:D, s].long(), 0)
            worth = point_value(now, b['seat'], table)[:, None]
            h = [centre(data['win'][:D, s, :, i], o) * live[:, None] for i in (0, 1)]
            y = (h[0] + h[1]) / 2
            v = predict(net, data, idx, b, now, who)
            real = (h[0] * h[1]).sum()
            truth += real
            missed += ((worth * centre(v, o) * live[:, None] - y) ** 2).sum() - ((y ** 2).sum() - real)
            base = best(predict(points, data, idx, b, now, False))
            gain[:, s] = (y.gather(1, best(v)) - y.gather(1, base))[:, 0]
        k = CHOICES_PER_GAME * late
        g = gain.mean(1)
        return f"explains {1 - missed / truth:.0%}, wins {g.mean() * k:+.2%} ± {g.std() / D ** .5 * k:.2%}"

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    began, D, S = time.time(), len(raw['seat']), raw['win'].shape[1]
    for i in range(1, steps + 1):
        idx, s = torch.randint(D, (1024,)), torch.randint(S, (1024,))
        b = batch_of(raw, idx)
        live = raw['live'][idx, s].bool()
        now = torch.where(live[:, None], raw['now'][idx, s].long(), 0)
        worth = point_value(now, b['seat'], table)[:, None]
        err = (worth * centre(predict(net, raw, idx, b, now, who), b['options'])
               - centre(raw['win'][idx, s].mean(-1), b['options'])) ** 2
        loss = (err.sum(1) * live).sum() / live.sum() * 1000
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i in (steps // 4, steps // 2, steps):
            print(f"{name:>12} {i:>6} steps  new: {grade(test)}   trained on: {grade(raw)}   "
                  f"{time.time() - began:.0f}s", flush=True)
    torch.save({'net': net.state_dict(), 'who': who, 'width': width}, DATA / f'in_{name}.pt')


if __name__ == '__main__':
    main()
