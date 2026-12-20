"""How much win probability does the agent give up by maximising points?

Takes decisions the agent really faces, tries every option in simulation
with the agent playing out both seats, and compares three choices:

    agent    what the nets picked
    points   the option with the best average point differential
    wins     the option with the best average win probability at that score

agent -> points is what the nets get wrong about points. points -> wins is
the cost of the objective itself. Comparing agent with wins directly would
blame the objective for both.

Pricing an option on the same simulated deals that picked it would credit
it with its own luck, so this cross-validates: pick on four fifths of the
deals, price on the fifth left out, and rotate. Picking from finite samples
still costs a little, so the gaps are slight underestimates.

Hidden cards are drawn from what the player could actually infer: any hand
from which the agent, in the opponent's seat, would have kept the cards
they have shown and played them in that order, with nothing playable
whenever they said go.

Gaps are per game for one player making the better choice every time, to
first order: later decisions are still the agent's. The opponent simulated
is the agent too, so "points" is partly learning to beat this agent in
particular, not only playing better.

    python3 -m scripts.measure_win_gap
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

from cribbage.batch import (KEEP, THROW, choose_discards, deal, play_deals,
                            play_rounds, split)
from cribbage.players import load_model, load_score_blind, pegging_checkpoint
from cribbage.winprob import load_table, replay, running_totals
from scripts.build_win_table import STARTS_PATH

ZONES = ((0, 60), (60, 90), (90, 105), (105, 115), (115, 121))
SCREEN = 100            # separate deals for weeding out hopeless discards
FOLDS = 5
MAX_PROPOSALS = 40_000  # opponent hands tried before giving up on a position

_w = {}


def _init_worker(pegging_path, n_deals, per_zone):
    torch.set_num_threads(1)
    os.nice(10)         # minutes of every core: give way to whatever else is running
    starts = np.load(STARTS_PATH)
    lead = np.maximum(starts[:, 1], starts[:, 2])
    _w.update(discard=load_model(), pegging=load_score_blind(pegging_path),
              table=load_table(), n_deals=n_deals, per_zone=per_zone,
              zones=[starts[(lead >= lo) & (lead < hi), 1:3] for lo, hi in ZONES])


def simulate(kept, thrown, cut, forced, seat, scores):
    """Plays (options, worlds) rounds in one batch. Returns seat's point
    differential (options, worlds), and its chance of winning the game from
    each score (options, scores, worlds)."""
    o, m = kept.shape[:2]
    awards, _ = play_rounds(kept.flatten(0, 1), thrown.flatten(0, 1), cut.repeat(o),
                            _w['pegging'],
                            forced=None if forced is None else forced.flatten(0, 1))
    totals = running_totals(awards.numpy())
    diff = (totals[0][:, -1] - totals[1][:, -1]).reshape(o, m)
    win = np.stack([replay(totals, d, p, _w['table']).reshape(o, m) for d, p in scores], 1)
    return (diff, win) if seat == 0 else (-diff, 1.0 - win)


def compare(run, n_options, agent, n_worlds, scores):
    """run(options, worlds) -> diff (options, worlds), win (options, scores,
    worlds). Every option meets the same worlds, so the comparison is
    between plays, not deals.

    Returns, per score: what points gains over the agent, what wins gains
    over points, and how often those two chose differently. Also the points
    the agent's own choice averages."""
    options, start = np.arange(n_options), 0
    if n_options > 4:
        # most discards are never right at any score. Keep whatever is near
        # the top on points, or on wins at any one of these scores.
        start = SCREEN
        diff, win = run(options, slice(0, start))
        options = np.union1d(np.argsort(-diff.mean(1))[:4],
                             np.argsort(-win.mean(2), axis=0)[:3])
        options = np.union1d(options, [agent])

    diff, win = run(options, slice(start, n_worlds))
    agent = int(np.flatnonzero(options == agent)[0])
    fold = np.arange(diff.shape[1]) % FOLDS
    s = np.arange(len(scores))
    out = np.zeros((3, len(s)))
    for f in range(FOLDS):
        by_points = int(diff[:, fold != f].mean(1).argmax())
        by_wins = win[:, :, fold != f].mean(2).argmax(0)
        value = win[:, :, fold == f].mean(2)
        out += (value[by_points] - value[agent],
                value[by_wins, s] - value[by_points],
                by_wins != by_points)
    return out / FOLDS, diff[agent].mean()


def pick_scores(rng):
    """Scores at the deal, the same number from each zone, as they occur."""
    return np.concatenate([z[rng.integers(len(z), size=_w['per_zone'])] for z in _w['zones']])


def price_discard(gen, rng):
    seat = int(rng.integers(2))
    n = SCREEN + _w['n_deals']
    scores = pick_scores(rng)

    cards = torch.randperm(52, generator=gen)
    hand, unseen = cards[:6], cards[6:]
    drawn = unseen[torch.rand(n, 46, generator=gen).argsort(1)[:, :7]]
    theirs, cut = drawn[:, :6], drawn[:, 6]

    # what they throw depends only on their own cards, so once is enough
    k, t = split(theirs, choose_discards(theirs, torch.full((n,), seat == 1), _w['discard']))
    agent = int(choose_discards(hand[None], torch.tensor([seat == 0]), _w['discard']))

    def run(options, worlds):
        o, m = len(options), len(cut[worlds])
        kept, thrown = torch.empty(o, m, 2, 4).long(), torch.empty(o, m, 2, 2).long()
        kept[:, :, seat] = hand[KEEP[options]][:, None]
        thrown[:, :, seat] = hand[THROW[options]][:, None]
        kept[:, :, 1 - seat], thrown[:, :, 1 - seat] = k[worlds], t[worlds]
        return simulate(kept, thrown, cut[worlds], None, seat, scores)

    return compare(run, 15, agent, n, scores)[0]


def possible_opponents(mine, cut, seat, shown, history, slot, gen, need):
    """Opponent hands consistent with everything this player has seen.

    mine is (kept, thrown), shown the cards the opponent has played, and
    history the (seat, slot) of every play so far; slot is any card this
    player could now play. Returns kept, thrown and the script replaying
    that history, for each hand found.
    """
    opp = 1 - seat
    known = torch.cat([mine[0], mine[1], cut[None], shown])
    unseen = torch.ones(52, dtype=torch.bool)
    unseen[known] = False
    unseen = unseen.nonzero().squeeze(1)
    hidden = 6 - len(shown)

    found, have, tried, batch = [], 0, 0, need
    while have < need and tried < MAX_PROPOSALS:
        tried += batch
        draw = unseen[torch.rand(batch, len(unseen), generator=gen).argsort(1)[:, :hidden]]
        six = torch.cat([shown.expand(batch, -1), draw], 1)
        six = six.gather(1, torch.rand(batch, 6, generator=gen).argsort(1))

        # would they have kept every card they have shown?
        choice = choose_discards(six, torch.full((batch,), opp == 0), _w['discard'])
        kept, thrown = split(six, choice)
        ok = (kept[:, :, None] == shown).any(1).all(1)
        kept, thrown = kept[ok], thrown[ok]
        m = len(kept)
        if m == 0:
            batch = 4000
            continue

        forced = torch.full((m, 8), -1)
        forced[:, len(history)] = slot
        seen = 0
        for i, (who, slot) in enumerate(history):
            if who == seat:
                forced[:, i] = slot
            else:
                forced[:, i] = (kept == shown[seen]).long().argmax(1)
                seen += 1
        if len(shown):
            # and played them in that order? A hand that could have played
            # when they said go has the turns come out differently, up to and
            # including this one.
            turns = torch.tensor([who for who, _ in history] + [seat])
            both, throws = torch.empty(m, 2, 4).long(), torch.empty(m, 2, 2).long()
            both[:, seat], throws[:, seat] = mine[0], mine[1]
            both[:, opp], throws[:, opp] = kept, thrown
            _, log = play_rounds(both, throws, cut.expand(m), _w['pegging'],
                                 forced=forced, check_seat=torch.full((m,), opp),
                                 plays=len(turns))
            ok = log["agreed"] & (log["seat"][:, :len(turns)] == turns).all(1)
            kept, thrown, forced = kept[ok], thrown[ok], forced[ok]
        found.append((kept, thrown, forced))
        have += len(kept)
        # size the next batch by how often hands have fitted so far
        batch = int(np.clip(1.2 * (need - have) * tried / max(have, 1), 200, 8000))

    if not found:
        return None
    return [torch.cat(parts)[:need] for parts in zip(*found)]


def price_play(gen, rng):
    """One pegging decision with a real choice in it, drawn evenly from all
    the ones that come up. Returns None if too few hands fit the evidence."""
    if not _w.get('decisions'):
        hands, cuts = deal(500, gen)
        rounds, logs = play_deals(hands, cuts, _w['discard'], _w['pegging'])
        faced = (logs["choices"] > 1).nonzero()
        _w['played'] = rounds, logs, cuts
        _w['decisions'] = faced[torch.randperm(len(faced), generator=gen)[:250]].tolist()
    rounds, logs, cuts = _w['played']
    i, k = _w['decisions'].pop()
    awards, cut = rounds[i:i + 1], cuts[i:i + 1]
    log = {name: column[i:i + 1] for name, column in logs.items() if name != "state"}
    seat = int(log["seat"][0, k])
    history = list(zip(log["seat"][0, :k].tolist(), log["slot"][0, :k].tolist()))
    kept, thrown, cut = log["kept"][0], log["thrown"][0], cut[0]
    scores = pick_scores(rng)

    shown = torch.tensor([int(kept[who, slot]) for who, slot in history if who != seat],
                         dtype=torch.long)
    worlds = possible_opponents((kept[seat], thrown[seat]), cut, seat, shown, history,
                                int(log["slot"][0, k]), gen, _w['n_deals'])
    if worlds is None or len(worlds[0]) < 100:
        return None
    their_kept, their_thrown, script = worlds
    n = len(their_kept)

    # one slot for each rank that could be played - suits peg identically
    rank = (kept[seat] % 13).tolist()
    options = {}
    for slot in log["legal"][0, k].nonzero().squeeze(1).tolist():
        options.setdefault(rank[slot], slot)
    agent = list(options).index(rank[int(log["slot"][0, k])])
    slots = list(options.values())

    def run(options, part):
        o, m = len(options), len(their_kept[part])
        both, throws = torch.empty(o, m, 2, 4).long(), torch.empty(o, m, 2, 2).long()
        both[:, :, seat], throws[:, :, seat] = kept[seat], thrown[seat]
        both[:, :, 1 - seat], throws[:, :, 1 - seat] = their_kept[part], their_thrown[part]
        forced = script[part].repeat(o, 1, 1)
        forced[:, :, k] = torch.tensor(slots)[options][:, None]
        return simulate(both, throws, cut.expand(m), forced, seat, scores)

    result, expected = compare(run, len(slots), agent, n, scores)
    # what the agent's play was expected to bring, against what it did
    signed = awards[0].long().sum() * (1 if seat == 0 else -1)
    _w['audit'].append((expected, int(signed)))
    return result


def _work(task):
    """Prices decisions of one kind until the time is up."""
    kind, seed, seconds = task
    fn = {'discard': price_discard, 'play': price_play}[kind]
    gen, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    _w['audit'] = [] if kind == 'play' else None
    results, dropped, stop = [], 0, time.time() + seconds
    while time.time() < stop:
        r = fn(gen, rng)
        if r is None:
            dropped += 1
        else:
            results.append(r)
    return results, dropped, _w['audit']


def plays_per_deal(pool_models, n=20_000):
    """Pegging decisions with a real choice, per deal, both seats together."""
    hands, cut = deal(n, torch.Generator().manual_seed(0))
    _, log = play_deals(hands, cut, *pool_models)
    return (log["choices"] > 1).sum().item() / n


def main():
    parser = argparse.ArgumentParser(description="Win probability lost by maximising points")
    parser.add_argument('--pegging', default='v4_ranks_all')
    parser.add_argument('--seconds', type=float, default=60, help="spent on discards")
    parser.add_argument('--play-seconds', type=float, default=150,
                        help="spent on pegging, which varies far more")
    parser.add_argument('--deals', type=int, default=500, help="simulated deals per decision")
    parser.add_argument('--per-zone', type=int, default=20,
                        help="scores tried from each zone, per decision")
    parser.add_argument('--procs', type=int, default=4)
    args = parser.parse_args()

    path = pegging_checkpoint(args.pegging)
    starts = np.load(STARTS_PATH)
    games = len(np.unique(starts[:, 0]))
    lead = np.maximum(starts[:, 1], starts[:, 2])
    deals = np.array([((lead >= lo) & (lead < hi)).sum() / games for lo, hi in ZONES])

    # each deal gives a player one discard, and half the pegging decisions
    per_deal = {'discard': 1.0,
                'play': plays_per_deal((load_model(), load_score_blind(path))) / 2}

    with Pool(args.procs, initializer=_init_worker,
              initargs=(path, args.deals, args.per_zone)) as pool:
        grand = np.zeros((2, 2))
        for kind in ('discard', 'play'):
            out = pool.map(_work, [(kind, 1000 * (kind == 'play') + i,
                                    args.seconds if kind == 'discard' else args.play_seconds)
                                   for i in range(args.procs)], chunksize=1)
            r = np.stack([x for results, _, _ in out for x in results])
            dropped = sum(d for _, d, _ in out)
            n = len(r)
            r = r.reshape(n, 3, len(ZONES), args.per_zone).mean(3)      # by zone
            weight = deals * per_deal[kind]

            print(f"\n{kind}: {n:,} decisions, {per_deal[kind]:.2f} per player per deal"
                  + (f", {dropped} dropped for too few matching hands" if dropped else ""), flush=True)
            print("  leader on     agent -> points    points -> wins    differ"
                  "    per game: objective")
            for z, (lo, hi) in enumerate(ZONES):
                m, se = r[:, :, z].mean(0), r[:, :, z].std(0) / np.sqrt(n)
                print(f"  {lo:3}-{hi - 1:<3}     {m[0]:+7.3%} ± {se[0]:.3%}  {m[1]:+7.3%} ± {se[1]:.3%}"
                      f"   {m[2]:5.0%}     {m[1] * weight[z]:+6.2%}")
            per_game = r[:, :2] @ weight
            m, se = per_game.mean(0), per_game.std(0) / np.sqrt(n)
            print(f"  whole game: points errors {m[0]:+.2%} ± {se[0]:.2%}, "
                  f"objective {m[1]:+.2%} ± {se[1]:.2%}")
            grand += np.stack([m, se ** 2])

            audit = np.array([a for _, _, rows in out for a in (rows or [])], dtype=float)
            if len(audit):
                miss = audit[:, 1] - audit[:, 0]
                print(f"  check: actual minus expected points {miss.mean():+.3f} ± "
                      f"{miss.std() / np.sqrt(len(miss)):.3f}, "
                      f"slope {np.polyfit(audit[:, 0], audit[:, 1], 1)[0]:.3f}")

    m, se = grand[0], np.sqrt(grand[1])
    print(f"\nwin rate available per game: {m[0]:+.2%} ± {se[0]:.2%} from better points, "
          f"{m[1]:+.2%} ± {se[1]:.2%} from playing for wins")


if __name__ == '__main__':
    main()
