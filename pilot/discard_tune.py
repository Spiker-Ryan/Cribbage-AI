"""Pilot: how many deals, and how clear a lead, before overruling the
discard net? Picks are judged on deals of their own, so what is measured is
what noise costs, not how well the imagined opponent matches a real one.

    python3 -m pilot.discard_tune DECISIONS [PROCS]
"""
import os
import sys
from multiprocessing import Pool

import torch

from cribbage.batch import choose_discards, deal
from cribbage.players import load_model, load_pegging_model
from cribbage.search import Search
from ml.train_whatif import Scores

DEALS, CAUTION, JUDGE = ((64, 5, 64), (64, 5, 192), (64, 5, 448)), (0.0, 0.5, 1.0, 1.5), 1000
PER_BLOCK = 20
DEALS_PER_GAME = 9.0


@torch.no_grad()
def block(seed):
    torch.set_num_threads(1)
    os.nice(10)
    gen = torch.Generator().manual_seed(seed)
    net, discard = load_pegging_model(), load_model()
    hands = deal(PER_BLOCK, gen)[0][:, 0]
    scores = Scores(gen).draw(PER_BLOCK)
    is_dealer = torch.arange(PER_BLOCK) % 2 == 0
    choice = choose_discards(hands, is_dealer, discard)
    picks = [choice]
    for deals in DEALS:
        search = Search(net, discard, deals=deals, generator=gen)
        final, edge, error = search.rate_discards(choice, hands, is_dealer, scores)
        for c in CAUTION:
            better, best = (edge - c * error).max(1)
            picks.append(torch.where(better > 1e-6, final.gather(1, best[:, None])[:, 0], choice))
    picks = torch.stack(picks, 1)
    gains = torch.zeros(PER_BLOCK, picks.shape[1])
    for j in range(PER_BLOCK):
        one = slice(j, j + 1)
        options, at = picks[j].unique(return_inverse=True)
        win = search.discard_wins(hands[one], is_dealer[one], scores[one], options[None],
                                  search.deal_around(hands[one], is_dealer[one], JUDGE))[0].mean(1)
        gains[j] = win[at] - win[at[0]]
    return torch.cat([(scores.amax(1, keepdim=True) >= 90).float(), gains[:, 1:],
                      (picks[:, 1:] != choice[:, None]).float()], 1)


def main():
    n, procs = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3
    with Pool(procs) as pool:
        x = torch.cat(pool.map(block, range(6_000, 6_000 + n // PER_BLOCK), chunksize=1))
    late, configs = x[:, 0] > 0, len(DEALS) * len(CAUTION)
    print(f"{len(x):,} discards ({late.float().mean():.0%} late). Gain over the net per game, "
          f"by its own imagined opponents")
    for i, deals in enumerate(DEALS):
        for j, c in enumerate(CAUTION):
            k = i * len(CAUTION) + j
            g = x[:, 1 + k] * DEALS_PER_GAME
            print(f"  {deals[0]}+{deals[2]:<3} deals, caution {c:.1f}:  {g.mean():+.2%} ± "
                  f"{g.std() / len(g) ** .5:.2%}   early {(g * ~late).mean():+.2%}   "
                  f"late {(g * late).mean():+.2%}   changes {x[:, 1 + configs + k].mean():.0%}")


if __name__ == '__main__':
    main()
