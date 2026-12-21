"""Everything the browser version needs from the Python one.

    python3 -m scripts.export_web            # nets, win table, test cases

web/models/ gets each net as raw float32 weights plus a manifest saying
where every layer starts, and the win table. web/test/fixtures.json gets
cases worked out here - scores, encodings, the nets' choices, whole rounds,
whole games and the simulation's sums - for web/test to hold the JavaScript
to. Nothing in the browser is trained or tuned: it only reruns these.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch

from cribbage import scoring, search as search_module
from cribbage.batch import KEEP, choose_discards, deal, play_rounds
from cribbage.engine import CribbageGame
from cribbage.players import NetPlayer, load_model, load_pegging_model, pegging_checkpoint
from cribbage.search import OTHERS, Search, SearchPlayer
from cribbage.winprob import load_table
from ml.features import (DECK, PEGGING_ENCODERS, encode_split)

ROOT = Path(__file__).resolve().parent.parent
MODELS, TESTS = ROOT / 'web' / 'models', ROOT / 'web' / 'test'
PEGGING = 'v5_points'


def nets():
    out = {'discard': load_model(), PEGGING: load_pegging_model(pegging_checkpoint(PEGGING))}
    out.update({name: load_pegging_model(pegging_checkpoint(name)) for name in OTHERS})
    return out


def export_models(models):
    MODELS.mkdir(parents=True, exist_ok=True)
    manifest = {'nets': {}, 'pegging': PEGGING, 'others': list(OTHERS),
                'settings': {k: getattr(search_module, k) for k in
                             ('HANDS', 'DRAWS', 'STRICT', 'LOOSE', 'SURPRISE', 'CAUTION',
                              'FIRST', 'FINALISTS', 'SECOND', 'THROW_CAUTION')}}
    for name, net in models.items():
        chunks, layers, at = [], [], 0
        for layer in (m for m in net.children() if isinstance(m, torch.nn.Linear)):
            w, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
            layers.append({'in': w.shape[1], 'out': w.shape[0], 'weight': at, 'bias': at + w.size})
            chunks += [w.ravel(), b]
            at += w.size + b.size
        (MODELS / f'{name}.bin').write_bytes(np.concatenate(chunks).astype('<f4').tobytes())
        manifest['nets'][name] = {'file': f'{name}.bin', 'layers': layers}
    table = load_table()
    (MODELS / 'win_table.bin').write_bytes(table.astype('<f4').tobytes())
    manifest['table'] = {'file': 'win_table.bin', 'size': table.shape[0]}
    (MODELS / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    return manifest


def card_ids(cards):
    return [DECK.index(c) for c in cards]


class Recorder(NetPlayer):
    """A NetPlayer that writes down every pegging decision it is asked."""

    def __init__(self, model, net, log):
        super().__init__(model, net)
        self.log = log

    def choose_play(self, legal, state):
        card = super().choose_play(legal, state)
        record = dict(state, my_thrown=self.thrown)
        self.log.append({'state': {**state, 'my_thrown': list(self.thrown)}, 'legal': legal,
                         'encodings': {str(w): [[c, *nonzero(enc(record, c))] for c in legal]
                                       for w, enc in PEGGING_ENCODERS.items()}})
        return card


def nonzero(vec):
    i = np.flatnonzero(vec)
    return [i.tolist(), vec[i].tolist()]


def pegging_values(net, entry):
    """What net makes of each legal card, from the recorded encodings."""
    width = net.fc1.in_features
    rows = []
    for card, idx, val in entry['encodings'][str(width)]:
        x = torch.zeros(width)
        x[idx] = torch.tensor(val)
        rows.append(x)
    with torch.no_grad():
        out = net(torch.stack(rows))
    return out.tolist()


def fixtures(models):
    rng = random.Random(7)
    torch.manual_seed(7)
    gen = torch.Generator().manual_seed(7)
    discard, peg = models['discard'], models[PEGGING]
    order = [PEGGING, *OTHERS]
    out = {'nets': order}

    # scoring, by the engine's own functions on card names
    shows = []
    for n in range(600):
        five = rng.sample(DECK, 5) if n % 4 else (
            rng.sample([c for c in DECK if c.endswith(rng.choice('SHDC'))], 4) + [rng.choice(DECK)])
        if len(set(five)) < 5:
            continue
        crib = n % 3 == 0
        shows.append([card_ids(five[:4]), DECK.index(five[4]), crib,
                      scoring.score_hand(five[:4], five[4], crib)])
    out['shows'] = shows
    pegs = []
    for _ in range(300):
        pile, deck = [], rng.sample(DECK, 52)
        for c in deck:
            if sum(scoring.get_value_of_card(x) for x in pile) + scoring.get_value_of_card(c) > 31:
                break
            pile.append(c)
            pegs.append([card_ids(pile), scoring.score_peg(pile)])
            if len(pile) == 8:
                break
    out['pegs'] = pegs

    # pegging decisions from whole games, with every encoding
    log = []
    for g in range(4):
        game = CribbageGame(Recorder(discard, peg, log), Recorder(discard, models['v1'], log),
                            rng=random.Random(g))
        game.play_game()
    picks = [e for e in log if len({c.split('_')[0] for c in e['legal']}) > 1][:150]
    for e in picks:
        e['values'] = {name: pegging_values(models[name], e) for name in order}
    out['decisions'] = picks

    # discards
    discards = []
    for n in range(150):
        hand = rng.sample(DECK, 6)
        player = NetPlayer(discard)
        thrown = player.choose_discard(hand, n % 2 == 0)
        with torch.no_grad():
            totals = discard(torch.tensor(np.array(
                [encode_split(list(k), [c for c in hand if c not in k])
                 for k in __import__('itertools').combinations(hand, 4)]))).tolist()
        discards.append([card_ids(hand), n % 2 == 0, card_ids(thrown), totals])
    out['discards'] = discards

    # whole rounds in the simulator, four nets in any seats, from any score
    B = 200
    hands, cut = deal(B, gen)
    dealing = torch.tensor([True, False]).repeat(B)
    six = hands.reshape(-1, 6)
    choice = choose_discards(six, dealing, discard)
    kept, thrown = six.gather(1, KEEP[choice]).view(B, 2, 4), six.gather(
        1, torch.tensor([[i for i in range(6) if i not in k] for k in KEEP.tolist()])[choice]).view(B, 2, 2)
    who = torch.randint(4, (B, 2), generator=gen)
    scores = torch.randint(0, 121, (B, 2), generator=gen)
    nets_ = [models[n] for n in order]
    awards, log_ = play_rounds(kept, thrown, cut, nets_, who_plays=who, scores=scores)
    # and with the start of the round scripted, as the simulation replays it
    _, wild = play_rounds(kept, thrown, cut, nets_, who_plays=who, scores=scores, explore=1.0,
                          generator=gen)
    upto = torch.randint(1, 8, (B,), generator=gen)
    forced = torch.where(torch.arange(8) < upto[:, None], wild['slot'], -1)
    check = torch.randint(2, (B,), generator=gen)
    fawards, flog = play_rounds(kept, thrown, cut, nets_, who_plays=who, scores=scores,
                                forced=forced, check_seat=check)
    out['rounds'] = [{'kept': kept[r].tolist(), 'thrown': thrown[r].tolist(), 'cut': int(cut[r]),
                      'who': who[r].tolist(), 'scores': scores[r].tolist(),
                      'awards': [a for a in awards[r].tolist() if a],
                      'seat': log_['seat'][r].tolist(), 'slot': log_['slot'][r].tolist(),
                      'forced': forced[r].tolist(), 'check': int(check[r]),
                      'forced_awards': [a for a in fawards[r].tolist() if a],
                      'forced_seat': flog['seat'][r].tolist(), 'forced_slot': flog['slot'][r].tolist(),
                      'misses': int(flog['misses'][r])} for r in range(B)]

    # the simulation's sums, on deals and hands imagined here
    table = torch.from_numpy(load_table()).float()
    s = Search(peg, discard, table=table, generator=gen)
    hands6 = deal(4, gen)[0][:, 0]
    is_dealer = torch.tensor([True, False, True, False])
    sc = torch.tensor([[0, 0], [100, 112], [115, 96], [60, 64]])
    world = s.deal_around(hands6, is_dealer, 12)
    wins = s.discard_wins(hands6, is_dealer, sc, torch.arange(15).expand(4, 15), world)
    out['discard_wins'] = {'hands': hands6.tolist(), 'is_dealer': is_dealer.tolist(),
                           'scores': sc.tolist(), 'world': [w.tolist() for w in world],
                           'wins': wins.tolist()}

    compares = []
    player = SearchPlayer(discard, peg, hands=16, seed=3)
    imagine, compare = player.search.imagine, player.search.compare

    def recording_compare(slot, **seen):
        got = {}
        def recording_imagine(*a, **k):
            got['imagined'] = imagine(*a, **k)
            return got['imagined']
        player.search.imagine = recording_imagine
        edge, error = compare(slot, **seen)
        player.search.imagine = imagine
        i, t4, t2, script, who_, weight = got['imagined']
        compares.append({'slot': slot.tolist(), **{k: v.tolist() for k, v in seen.items()},
                         'imagined': {'i': i.tolist(), 'theirs4': t4.tolist(), 'theirs2': t2.tolist(),
                                      'script': script.tolist(), 'who': who_.tolist(),
                                      'weight': weight.tolist()},
                         'edge': edge.tolist(), 'error': error.tolist()})
        return edge, error
    player.search.compare = recording_compare
    rival = NetPlayer(discard, models['v2'])
    for g in range(3):
        CribbageGame(player, rival, rng=random.Random(100 + g)).play_game()
        if len(compares) > 24:
            break
    out['compares'] = compares[:24]

    # whole games on the engine: the browser must end each one the same way
    games = []
    for g in range(12):
        rounds = []

        class Logged(CribbageGame):
            def play_round(self):
                self.round_history = []
                self.deal()
                dealt = [list(h) for h in self.hands]
                entry = {'dealer': self.dealer, 'hands': [card_ids(h) for h in dealt]}
                rounds.append(entry)
                try:
                    self.collect_crib_cards()
                    self.cut_card()
                    entry['cut'] = DECK.index(self.cut)
                    self.play_pegging()
                    self.count_cards()
                finally:
                    entry['cut'] = DECK.index(self.cut)
                    entry['scores'] = list(self.scores)
                    entry['plays'] = [[p, DECK.index(c)] for p, c in self.round_history]

        players = [NetPlayer(discard, models[order[g % 4]]), NetPlayer(discard, models['v1'])]
        game = Logged(*players, rng=random.Random(500 + g))
        winner = game.play_game()
        games.append({'nets': [order[g % 4], 'v1'], 'rounds': rounds, 'winner': winner})
    out['games'] = games
    return out


def finite(x):
    """JSON has no infinity: options that do not exist become null."""
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return x


def main():
    models = nets()
    manifest = export_models(models)
    TESTS.mkdir(parents=True, exist_ok=True)
    fx = fixtures(models)
    (TESTS / 'fixtures.json').write_text(json.dumps(finite(fx), separators=(',', ':')))
    size = sum(p.stat().st_size for p in MODELS.iterdir())
    print(f"models: {', '.join(manifest['nets'])} ({size / 1e6:.1f} MB)")
    print(f"fixtures: {(TESTS / 'fixtures.json').stat().st_size / 1e6:.1f} MB, "
          + ", ".join(f"{k} {len(v)}" for k, v in fx.items() if isinstance(v, list)))


if __name__ == '__main__':
    main()
