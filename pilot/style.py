"""Pilot: where a player's pegging points come from, and what it does.

Every player gets the same seat, cards, scores and opponent (v4_selfplay,
which none of them imagines), so the differences are all in how they peg.

    python3 -m pilot.style DEALS [PROCS]
"""
import os
import sys
from collections import Counter
from multiprocessing import Pool

import torch

from cribbage import scoring
from cribbage.batch import deal, play_deals
from cribbage.players import load_model, load_pegging_model, pegging_checkpoint
from cribbage.search import Search
from ml.features import DECK
from ml.train_whatif import Scores

PLAYERS, BLOCK = ('v1', 'v5_points', 'search'), 100
KINDS = (('fifteens', scoring.peg_15), ('thirty-ones', scoring.peg_31),
         ('pairs', scoring.peg_duplicates), ('runs', scoring.peg_straights))


@torch.no_grad()
def block(seed):
    torch.set_num_threads(1)
    os.nice(10)
    gen = torch.Generator().manual_seed(seed)
    discard, rival = load_model(), load_pegging_model(pegging_checkpoint('v4_selfplay'))
    hands, cut = deal(BLOCK, gen)
    scores = Scores(gen).draw(BLOCK)
    mine = torch.arange(BLOCK) % 2          # seat 0 deals
    who = torch.ones(BLOCK, 2, dtype=torch.long)
    who[torch.arange(BLOCK), mine] = 0
    out = {}
    for name in PLAYERS:
        if name == 'search':
            player = Search(load_pegging_model(pegging_checkpoint('v5_points')), discard,
                            generator=torch.Generator().manual_seed(seed), throws=False)
        else:
            player = load_pegging_model(pegging_checkpoint(name))
        _, log = play_deals(hands, cut, discard, [player, rival], who_plays=who, scores=scores)
        c = out[name] = Counter()
        for r in range(BLOCK):
            me, late = int(mine[r]), int(scores[r].max()) >= 90
            role = 'dealer' if me == 0 else 'pone'
            c[role] += 1
            c['late' if late else 'early'] += 1
            pile, total, took = [], 0, [0, 0]
            for k in range(8):
                seat = int(log["seat"][r, k])
                card = DECK[int(log["kept"][r, seat, log["slot"][r, k]])]
                if int(log["state"]["length"][r, k]) == 0:
                    if pile and total != 31:
                        took[last] += 1
                        c['go', last == me] += 1
                    pile, total = [], 0
                pile.append(card)
                total += scoring.get_value_of_card(card)
                last = seat
                for kind, fn in KINDS:
                    points = fn(pile)
                    took[seat] += points
                    c[kind, seat == me] += points
                if k == 0 and seat == me:
                    held = [DECK[int(x)] for x in log["kept"][r, me]]
                    ranks = [x.split('_')[0] for x in held]
                    lead = card.split('_')[0]
                    c['leads'] += 1
                    if max(ranks.count(x) for x in ranks) > 1:
                        c['could lead a pair'] += 1
                        c['did lead a pair'] += ranks.count(lead) > 1
                    if any(x in 'A234' for x in ranks) and not all(x in 'A234' for x in ranks):
                        c['could lead low'] += 1
                        c['did lead low'] += lead in 'A234'
                    if '5' in ranks and set(ranks) != {'5'}:
                        c['could lead a 5'] += 1
                        c['did lead a 5'] += lead == '5'
            if total != 31:
                took[last] += 1
                c['go', last == me] += 1
            for side in (me, 1 - me):
                c['points', side == me] += took[side]
                c['points', side == me, role] += took[side]
                c['points', side == me, 'late' if late else 'early'] += took[side]
    return out


def main():
    n, procs = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3
    total = {name: Counter() for name in PLAYERS}
    with Pool(procs) as pool:
        for part in pool.imap_unordered(block, range(40_000, 40_000 + n // BLOCK)):
            for name in PLAYERS:
                total[name].update(part[name])
    deals = total['search']['dealer'] + total['search']['pone']
    print(f"{deals:,} deals, all against v4_selfplay")
    row = lambda label, f, fmt="{:>12.2f}": print(f"{label:<34}" + "".join(
        fmt.format(f(total[p])) for p in PLAYERS))
    print(f"{'per deal':<34}" + "".join(f"{p:>12}" for p in PLAYERS))
    row("points pegged", lambda c: c['points', True] / deals)
    row("points given up", lambda c: c['points', False] / deals)
    for role in ('dealer', 'pone', 'early', 'late'):
        row(f"net, {role}", lambda c: (c['points', True, role] - c['points', False, role]) / c[role],
            "{:>+12.2f}")
    for kind in [k for k, _ in KINDS] + ['go']:
        row(f"{kind}: taken", lambda c: c[kind, True] / deals)
        row(f"{kind}: given", lambda c: c[kind, False] / deals)
    for what in ('a pair', 'low', 'a 5'):
        row(f"leads {what} when it can", lambda c: c[f'did lead {what}'] / c[f'could lead {what}'],
            "{:>12.0%}")


if __name__ == '__main__':
    main()
