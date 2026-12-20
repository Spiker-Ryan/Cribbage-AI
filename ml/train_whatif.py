"""Trains the pegging net on what-if data, for points or for wins.

    python3 -m ml.train_whatif points --out checkpoints/pegging_net_v5_points.pt
    python3 -m ml.train_whatif wins --start v5_points --out checkpoints/pegging_net_v5_wins_taught.pt

Only differences between options matter for choosing one, so only those are
trained: predictions and labels are both taken relative to the average over
the options at that decision. Whatever the options share - the cards, the
score, the luck of the deal - drops out of both.

Training starts as an exact copy of --start, with the score inputs wired to
zero if that net never had them.

The label for wins is replayed at a fresh score every time a decision comes
up. Its size swings from a fraction of a percent early on to a whole game
at 120-all, so the net predicts points and the score decides what they are
worth: label = change in win probability / what a point is worth here.

One deal says much less about wins than about points, so for wins the
starting net teaches the points part, and the data only has to say how the
score changes it:

    label = c * teacher's points + (wins label - c * points label)

Both labels come from the same deal, so most of its luck cancels in the
bracket. Any c that depends only on the score leaves the average where it
was, as far as the teacher is right about points; point_slopes picks the
one that cancels most.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from cribbage.batch import encode_options, score_show
from cribbage.players import ROOT, load_pegging_model, pegging_checkpoint
from cribbage.winprob import MAX_AWARDS, TARGET, load_table
from ml.features import PEGGING_RANK_FEATURE_SIZE, PEGGING_WIN_FEATURE_SIZE
from ml.models import PeggingNet

DATA = Path(ROOT) / 'data/raw/whatif'
STARTS = f'{ROOT}/data/processed/round_starts.npy'
CHOICES_PER_GAME = 23.2     # real pegging choices a player faces, measure_win_gap


def warm_start(name):
    """A saved net, rebuilt with inputs for the score that do nothing yet if
    it has none."""
    old = load_pegging_model(pegging_checkpoint(name)).state_dict()
    net = PeggingNet(input_size=PEGGING_WIN_FEATURE_SIZE)
    if old['fc1.weight'].shape[1] == PEGGING_WIN_FEATURE_SIZE:
        net.load_state_dict(old)
        return net
    weight = torch.zeros(old['fc1.weight'].shape[0], PEGGING_WIN_FEATURE_SIZE)
    weight[:, :PEGGING_RANK_FEATURE_SIZE] = old['fc1.weight']
    net.load_state_dict(dict(old, **{'fc1.weight': weight}))
    return net


class Scores:
    """Scores at the deal: as games produce them, or leaning late."""

    def __init__(self, gen):
        starts = torch.from_numpy(np.load(STARTS)[:, 1:3]).long()
        self.all, self.gen = starts, gen
        self.late = starts[starts.amax(1) >= 90]

    def draw(self, n, late=0.0):
        pick = lambda rows: rows[torch.randint(len(rows), (n,), generator=self.gen)]
        return torch.where(torch.rand(n, 1, generator=self.gen) < late,
                           pick(self.late), pick(self.all))


def outcomes(awards, before, seat, start, table):
    """For (N, 4) options from (N, 2) scores at the deal, dealer's first:
    my chance of winning and my point differential, the score when I had to
    choose (mine, theirs), and whether the game was still going by then."""
    points = awards.long()
    dealer, pone = points.clamp(min=0).cumsum(2), (-points).clamp(min=0).cumsum(2)
    d = start[:, 0, None, None] + dealer
    p = start[:, 1, None, None] + pone
    d_end, p_end = d[..., -1], p[..., -1]

    onward = 1 - table[p_end.clamp(max=TARGET - 1), d_end.clamp(max=TARGET - 1)]
    d_step, p_step = (d < TARGET).sum(2), (p < TARGET).sum(2)
    over = (d_end >= TARGET) | (p_end >= TARGET)
    win = torch.where(over, (d_step < p_step).float(), onward)
    diff = (dealer[..., -1] - pone[..., -1]).float()

    # every option shares what came before the choice, so read it off any
    # real one - unused slots are all zeros, hence the max
    at = (before - 1).clamp(min=0)[:, None, None].expand(-1, 4, 1)
    sofar = lambda t: t.gather(2, at)[..., 0].amax(1) * (before > 0)
    now = torch.stack([start[:, 0] + sofar(dealer), start[:, 1] + sofar(pone)], 1)
    live = (now < TARGET).all(1)

    mine = seat == 0
    win = torch.where(mine[:, None], win, 1 - win)
    diff = torch.where(mine[:, None], diff, -diff)
    now = torch.where(mine[:, None], now, now.flip(1))
    return win, diff, now, live


def point_value(now, seat, table, reach=4):
    """Roughly what a point is worth here, as win probability."""
    def chance(mine, theirs):
        m, t = mine.clamp(max=TARGET - 1), theirs.clamp(max=TARGET - 1)
        onward = torch.where(seat == 0, 1 - table[t, m], table[m, t])   # deal passes
        # getting there is the whole game, not one more point short of it
        return torch.where(mine >= TARGET, 1.0, torch.where(theirs >= TARGET, 0.0, onward))
    up = chance(now[:, 0] + reach, now[:, 1]) - chance(now[:, 0], now[:, 1] + reach)
    return (up / (2 * reach)).clamp(min=0.01)


def centre(x, options):
    """Relative to the average over the real options; zero elsewhere."""
    x = x * options
    return (x - x.sum(1, keepdim=True) / options.sum(1, keepdim=True)) * options


NEED_EDGES = torch.tensor([4, 7, 11, 16, 21, 31, 46, 61])


def score_cell(now, seat):
    """Scores grouped by how far each player has to go, finer near the end."""
    need = torch.bucketize(TARGET - now.clamp(max=TARGET - 1), NEED_EDGES, right=True)
    return seat * 81 + need[:, 0] * 9 + need[:, 1]


@torch.no_grad()
def point_slopes(data, scores, table, n_train, n=1_000_000, size=16384):
    """For each score cell, how much of the wins label moves with the points
    label: the c that cancels most luck. 0 where there is little to go on."""
    sums = torch.zeros(3, 162, dtype=torch.double)
    for _ in range(n // size):
        b = data.batch(torch.randint(n_train, (size,)))
        win, diff, now, live = outcomes(b["awards"], b["before"], b["seat"],
                                        scores.draw(size, late=0.5), table)
        w = centre(win, b["options"]) / point_value(now, b["seat"], table)[:, None]
        d = centre(diff, b["options"])
        cell = score_cell(now, b["seat"])
        for row, x in zip(sums, ((w * d).sum(1), (d * d).sum(1), torch.ones(size))):
            row.index_add_(0, cell[live], x[live].double())
    return torch.where(sums[2] > 300, sums[0] / sums[1].clamp(min=1e-9), 0).float()


class Data:
    """Every finished shard in a folder, in order."""

    def __init__(self, folder):
        files = sorted(f for f in Path(folder).glob('*.npz') if 'partial' not in f.name)
        shards = [dict(np.load(f)) for f in files]
        self.raw = {k: torch.from_numpy(np.concatenate([s[k] for s in shards]))
                    for k in shards[0]}
        self.n = len(self.raw["seat"])

    def batch(self, idx):
        b = {k: v[idx] for k, v in self.raw.items()}
        for k in b:
            if k not in ("awards", "options"):
                b[k] = b[k].long()
        b["options"] = b["options"].bool()
        seen = torch.zeros(len(idx), 53)
        seen.scatter_(1, torch.where(b["seen"] < 0, 52, b["seen"]), 1.0)
        b["seen"] = seen[:, :52]
        b["show"] = score_show(b["kept"], b["cut"], False)
        return b


def values(net, b, now):
    """(N, 4) predicted point differential, zero where there is no option."""
    x = encode_options(net.fc1.in_features, b["held"], b["options"], b["seen"], b["recent"],
                       b["length"], b["count"], b["opp_left"], b["seat"] == 0, now, b["show"])
    out = net(x)
    v = torch.zeros(b["options"].shape)
    v[b["options"]] = out[:, 0] - out[:, 1]
    return v


@torch.no_grad()
def grade(net, old, data, idx, scores, table, size=8192):
    """Held-out decisions, at scores as games produce them: how much more the
    net's choices win, and score, than the current agent's. The labels are
    unbiased, so this estimates the real gain against the pool."""
    gains = []
    for rows in idx.split(size):
        b = data.batch(rows)
        win, diff, now, live = outcomes(b["awards"], b["before"], b["seat"],
                                        scores.draw(len(rows)), table)
        pick = lambda n: torch.where(b["options"], values(n, b, now), -torch.inf).argmax(1)
        new, was = pick(net)[:, None], pick(old)[:, None]
        gain = lambda v: (v.gather(1, new) - v.gather(1, was))[:, 0] * live
        gains.append(torch.stack([gain(win), gain(diff), (new != was)[:, 0].float()], 1))
    g = torch.cat(gains)
    return g.mean(0), g.std(0) / len(g) ** 0.5


def main():
    parser = argparse.ArgumentParser(description="Train the pegging net on what-if data")
    parser.add_argument('goal', choices=('wins', 'points'))
    parser.add_argument('--out', required=True)
    parser.add_argument('--data', default=DATA)
    parser.add_argument('--start', default='v4_ranks_all')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=7e-4)
    parser.add_argument('--late', type=float, default=0.3,
                        help="share of scores drawn with someone past 90")
    parser.add_argument('--limit', type=int, help="use only this many decisions")
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()

    os.nice(10)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    table = torch.from_numpy(load_table()).float()
    data = Data(args.data)
    n = min(args.limit or data.n, data.n)
    # the last blocks of deals, so no held-out deal has a sibling in training
    # - and the same ones whatever --limit is, since --start may have trained
    # on anything before them
    held_out = torch.arange(data.n - min(data.n // 10, 150_000), data.n)
    n_train = min(n, int(held_out[0]))

    old = load_pegging_model(pegging_checkpoint(args.start))
    net = warm_start(args.start)
    scores = Scores(torch.Generator().manual_seed(1))
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps = args.epochs * (n_train // args.batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    print(f"{args.goal}: {n_train:,} decisions, {len(held_out):,} held out, {steps:,} steps",
          flush=True)

    if args.goal == 'wins':
        slopes = point_slopes(data, scores, table, n_train)

    def show(label):
        net.eval()
        fixed = Scores(torch.Generator().manual_seed(2))    # same scores every time
        m, se = grade(net, old, data, held_out, fixed, table)
        g = CHOICES_PER_GAME
        print(f"{label}  held out, per game: wins {m[0] * g:+.2%} ± {se[0] * g:.2%}  "
              f"points {m[1] * g:+.2f} ± {se[1] * g:.2f}  plays differently {m[2]:.0%}",
              flush=True)

    show("start  ")
    for epoch in range(args.epochs):
        net.train()
        began, total = time.time(), 0.0
        order = torch.randperm(n_train)
        for i in range(n_train // args.batch):
            b = data.batch(order[i * args.batch:(i + 1) * args.batch])
            start = scores.draw(args.batch, late=args.late)
            win, diff, now, live = outcomes(b["awards"], b["before"], b["seat"], start, table)
            # once the game is over there is nothing to learn, and no legal score
            now = torch.where(live[:, None], now, 0)
            pred = centre(values(net, b, now), b["options"])
            if args.goal == 'points':
                loss = ((pred - centre(diff, b["options"])) ** 2).sum(1)
            else:
                worth = point_value(now, b["seat"], table)[:, None]
                c = slopes[score_cell(now, b["seat"])][:, None]
                with torch.no_grad():
                    taught = centre(values(old, b, now), b["options"])
                label = (centre(win, b["options"]) / worth
                         + c * (taught - centre(diff, b["options"])))
                # weighted by what a point is worth: mistakes cost that much
                loss = (worth * (pred - label) ** 2).sum(1) * 40
            loss = (loss * live).sum() / live.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        show(f"epoch {epoch + 1}  loss {total / (n_train // args.batch):.3f}"
             f"  {time.time() - began:.0f}s")
        torch.save(net.state_dict(), args.out)
    print(f"-> {args.out}")


if __name__ == '__main__':
    main()
