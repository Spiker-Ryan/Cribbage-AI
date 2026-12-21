"""Pilot: v5_points that simulates before it pegs, against v5_points.

From FLOOR points up (either player), every option is played out against 64
opponent hands that fit what has been seen, and the one that wins most
often is played. The simulated players are v4_ranks_all, so the opponent it
imagines is not the one it faces.

    python3 -m pilot.search_match FLOOR DEALS [PROCS]
"""
import sys
import time
from multiprocessing import Pool

import torch
from torch import nn

from cribbage.batch import play_match, play_rounds
from cribbage.players import load_pegging_model, pegging_checkpoint
from ml.train_whatif import outcomes
from pilot import late_gen
from pilot.late_gen import W, sample_worlds

BLOCK = 100


class Searcher(nn.Module):
    def __init__(self, net, floor, gen):
        super().__init__()
        self.net, self.fc1, self.floor, self.gen = net, net.fc1, floor, gen
        self.asked = self.searched = self.changed = 0

    def forward(self, x):
        return self.net(x)

    def improve(self, slot, running, **seen):
        slot = slot.clone()
        for r in (running.amax(1) >= self.floor).nonzero().squeeze(1).split(150):
            if len(r):
                slot[r] = self.think(slot[r], **{k: v[r] for k, v in seen.items()})
        return slot

    def think(self, slot, me, kept, thrown, cut, hist_seat, hist_slot, hist_card, legal,
              before, start):
        k = hist_seat.shape[1]
        i, k4, t2, script = sample_worlds(me, kept, thrown, cut, hist_seat, hist_slot,
                                          hist_card, slot, self.gen)
        found = i[::W]
        self.asked += len(slot)
        self.searched += len(found)
        if not len(found):
            return slot
        same = (kept[:, :, None] % 13 == kept[:, None, :] % 13) & legal[:, None, :]
        options = legal & ~same.tril(-1).any(2)
        w, option = options[i].nonzero(as_tuple=True)
        d, rows = i[w], torch.arange(len(w))
        both, throws = torch.empty(len(w), 2, 4).long(), torch.empty(len(w), 2, 2).long()
        both[rows, me[d]], throws[rows, me[d]] = kept[d], thrown[d]
        both[rows, 1 - me[d]], throws[rows, 1 - me[d]] = k4[w], t2[w]
        forced = script[w].clone()
        forced[:, k] = option
        played, _ = play_rounds(both, throws, cut[d], late_gen._w['agent'], forced=forced)
        awards = torch.zeros(len(i), 4, played.shape[1], dtype=played.dtype)
        awards[w, option] = played
        win = outcomes(awards, before[i], me[i], start[i], late_gen._w['table'])[0]
        win = torch.where(options[found], win.view(-1, W, 4).mean(1), -torch.inf)
        out = slot.clone()
        out[found] = win.argmax(1)
        rank = lambda s: kept.gather(1, s[:, None])[:, 0] % 13
        self.changed += int((rank(out) != rank(slot)).sum())
        return out


def block(task):
    floor, seed = task
    if not late_gen._w:
        late_gen.init()
        late_gen._w['points'] = load_pegging_model(pegging_checkpoint('v5_points'))
    points = late_gen._w['points']
    me = Searcher(points, floor, torch.Generator().manual_seed(seed + 1))
    r = play_match(me, points, late_gen._w['discard'], BLOCK, torch.Generator().manual_seed(seed))
    return r, torch.tensor([me.asked, me.searched, me.changed])


def main():
    floor, n = int(sys.argv[1]), int(sys.argv[2])
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    began, rows, counts = time.time(), [], 0
    tasks = [(floor, 8_000_000 + i) for i in range(n // BLOCK)]
    with Pool(procs) as pool:
        for i, (r, c) in enumerate(pool.imap(block, tasks), 1):
            rows.append(r)
            counts = counts + c
            if i % 10 == 0 or i == len(tasks):
                x = torch.cat(rows)
                m, se = x.mean(0), x.std(0) / len(x) ** .5
                print(f"search from {floor:>2}, {len(x):,} deals: wins {m[0]:.2%} ± {se[0]:.2%}  "
                      f"margin {m[1]:+.2f}  pegging {m[2]:+.2f} ± {se[2]:.2f}  "
                      f"({counts[0]:,} choices, {counts[1] / counts[0]:.0%} simulated, "
                      f"{counts[2] / counts[0]:.0%} changed, {time.time() - began:.0f}s)", flush=True)


if __name__ == '__main__':
    main()
