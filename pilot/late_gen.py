"""Pilot: pegging labels averaged over many opponent hands, at late scores.

For each decision, W opponent hands that fit everything seen so far; every
option played out against all of them; the results priced at S late scores.
Saved as two halves, so that one can pick and the other judge.

    python3 -m pilot.late_gen OUT DECISIONS FIRST_SEED SCORES PROCS
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from cribbage.batch import choose_discards, deal, play_deals, play_rounds, split
from cribbage.players import load_model, load_pegging_model, pegging_checkpoint
from cribbage.winprob import load_table
from ml.train_whatif import Scores, outcomes

W = 64
BLOCK = 300
_w = {}


def init():
    torch.set_num_threads(1)
    os.nice(10)
    _w.update(discard=load_model(),
              agent=load_pegging_model(pegging_checkpoint('v4_ranks_all')),
              table=torch.from_numpy(load_table()).float())


def sample_worlds(me, kept, thrown, cut, hist_seat, hist_slot, hist_card, now_slot, gen):
    """W opponent hands per decision that the agent would have kept, and
    played the way this opponent did, with nothing playable at a go. All
    decisions are k cards in. Returns (index, kept, thrown, script), W rows
    for each index found."""
    D, k = len(me), hist_seat.shape[1]
    opp = 1 - me
    theirs = hist_seat != me[:, None]
    known = torch.zeros(D, 52)
    known.scatter_(1, torch.cat([kept, thrown, cut[:, None]], 1), 9.0)      # never drawn
    shown = torch.zeros(D, 53).scatter_(1, torch.where(theirs, hist_card, 52), 1.0)[:, :52] > 0
    have, parts = torch.zeros(D, dtype=torch.long), []
    for _ in range(12):
        todo = (have < W).nonzero().squeeze(1)
        if not len(todo):
            break
        i = todo.repeat_interleave(128)
        key = torch.rand(len(i), 52, generator=gen) + known[i]
        key[shown[i]] = -1.0                                                # always drawn
        six = key.topk(6, largest=False).indices
        six = six.gather(1, torch.rand(len(i), 6, generator=gen).argsort(1))
        k4, t2 = split(six, choose_discards(six, opp[i] == 0, _w['discard']))
        holds = torch.zeros(len(i), 52, dtype=torch.bool).scatter_(1, k4, True)
        ok = (holds | ~shown[i]).all(1)
        i, k4, t2 = i[ok], k4[ok], t2[ok]
        script = torch.full((len(i), 8), -1)
        for j in range(k):
            at = (k4 == hist_card[i, j, None]).long().argmax(1)
            script[:, j] = torch.where(theirs[i, j], at, hist_slot[i, j])
        script[:, k] = now_slot[i]
        if k and len(i):
            both, throws = torch.empty(len(i), 2, 4).long(), torch.empty(len(i), 2, 2).long()
            row = torch.arange(len(i))
            both[row, me[i]], throws[row, me[i]] = kept[i], thrown[i]
            both[row, opp[i]], throws[row, opp[i]] = k4, t2
            _, log = play_rounds(both, throws, cut[i], _w['agent'], forced=script,
                                 check_seat=opp[i], plays=k + 1)
            turns = torch.cat([hist_seat[i], me[i, None]], 1)
            ok = log["agreed"] & (log["seat"][:, :k + 1] == turns).all(1)
            i, k4, t2, script = i[ok], k4[ok], t2[ok], script[ok]
        parts.append((i, k4, t2, script))
        have += torch.bincount(i, minlength=D)
    i, k4, t2, script = (torch.cat(p) for p in zip(*parts))
    order = i.argsort(stable=True)
    i, k4, t2, script = i[order], k4[order], t2[order], script[order]
    ends = torch.bincount(i, minlength=D).cumsum(0)
    first = torch.cat([torch.zeros(1, dtype=torch.long), ends[:-1]])
    keep = (torch.arange(len(i)) - first[i] < W) & (have[i] >= W)
    return i[keep], k4[keep], t2[keep], script[keep]


@torch.no_grad()
def work(task):
    seed, n_decisions, n_scores = task
    gen = torch.Generator().manual_seed(seed)
    n = max(50, n_decisions // 3)
    hands, cut = deal(n, gen)
    _, log = play_deals(hands, cut, _w['discard'], _w['agent'])
    faced = (log["choices"] > 1).nonzero()
    faced = faced[torch.randperm(len(faced), generator=gen)[:n_decisions]]
    scores, out, dropped = Scores(gen), [], 0
    for k in faced[:, 1].unique().tolist():
        r = faced[faced[:, 1] == k, 0]
        row = torch.arange(len(r))
        me = log["seat"][r, k]
        mine, thr = log["kept"][r, me], log["thrown"][r, me]
        hs, hl = log["seat"][r, :k], log["slot"][r, :k]
        hc = log["kept"][r][row[:, None], hs, hl]
        i, k4, t2, script = sample_worlds(me, mine, thr, cut[r], hs, hl, hc,
                                          log["slot"][r, k], gen)
        found = i[::W]
        dropped += len(r) - len(found)
        if not len(found):
            continue
        # one slot for each rank that could be played - suits peg identically
        legal = log["legal"][r, k]
        same = (mine[:, :, None] % 13 == mine[:, None, :] % 13) & legal[:, None, :]
        options = legal & ~same.tril(-1).any(2)
        w, slot = options[i].nonzero(as_tuple=True)
        d, rows = i[w], torch.arange(len(w))
        both, throws = torch.empty(len(w), 2, 4).long(), torch.empty(len(w), 2, 2).long()
        both[rows, me[d]], throws[rows, me[d]] = mine[d], thr[d]
        both[rows, 1 - me[d]], throws[rows, 1 - me[d]] = k4[w], t2[w]
        forced = script[w].clone()
        forced[:, k] = slot
        played, _ = play_rounds(both, throws, cut[r][d], _w['agent'], forced=forced)
        awards = torch.zeros(len(i), 4, played.shape[1], dtype=played.dtype)
        awards[w, slot] = played

        F, before = len(found), log["before"][r, k]
        halves = lambda x: torch.stack([x[:, :W // 2].mean(1), x[:, W // 2:].mean(1)], -1)
        wins, one, nows, lives = [], [], [], []
        for _ in range(n_scores):
            start = scores.draw(F, late=1.0).repeat_interleave(W, 0)
            win, diff, now, live = outcomes(awards, before[i], me[i], start, _w['table'])
            win = win.view(F, W, 4)
            assert (now.view(F, W, 2) == now[::W][:, None]).all()   # same history, same score
            wins.append(halves(win))
            one.append(win[:, 0])
            nows.append(now[::W])
            lives.append(live[::W])
        seen = torch.cat([mine, thr, cut[r][:, None],
                          torch.where(hs != me[:, None], hc, -1),
                          torch.full((len(r), 8 - k), -1)], 1)
        state = {name: c[r, k][found] for name, c in log["state"].items()}
        out.append(dict(state, options=options[found], seen=seen[found], kept=mine[found],
                        cut=cut[r][found], seat=me[found],
                        win=torch.stack(wins, 1), one=torch.stack(one, 1),
                        diff=halves(diff.view(F, W, 4)), now=torch.stack(nows, 1),
                        live=torch.stack(lives, 1)))
    return {k: torch.cat([o[k] for o in out]).numpy() for k in out[0]}, dropped


def main():
    path, total, first, n_scores, procs = Path(sys.argv[1]), *map(int, sys.argv[2:6])
    if path.exists():
        return
    began = time.time()
    with Pool(procs, initializer=init) as pool:
        got = pool.map(work, [(first + t, BLOCK, n_scores) for t in range(total // BLOCK)],
                       chunksize=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.partial.npz')
    np.savez(partial, **{k: np.concatenate([g[0][k] for g in got]) for k in got[0][0]})
    partial.rename(path)
    print(f"{path.name}: {sum(len(g[0]['seat']) for g in got):,} decisions, "
          f"{sum(g[1] for g in got):,} dropped, {time.time() - began:.0f}s", flush=True)


if __name__ == '__main__':
    main()
