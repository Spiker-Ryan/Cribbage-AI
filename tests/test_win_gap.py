"""The gap measurement's opponent hands have to fit what was seen.

    python3 -m pytest
"""
import numpy as np
import torch

from cribbage.batch import deal, play_deals, play_rounds
from cribbage.players import load_model, load_pegging_model, pegging_checkpoint
from cribbage.winprob import load_table
from scripts import measure_win_gap as gap


def setup():
    gap._w.update(discard=load_model(), table=load_table(), n_deals=100, per_zone=2,
                  pegging=load_pegging_model(pegging_checkpoint('v4_ranks_all')),
                  zones=[np.array([[100, 100], [90, 110]])], audit=[], decisions=None)
    return torch.Generator().manual_seed(4)


def test_sampled_hands_replay_the_history():
    """Same cards out, same turns - so nothing playable at a go - and the
    same points on the board by the time of the choice."""
    gen = setup()
    hands, cuts = deal(60, gen)
    _, log = play_deals(hands, cuts, gap._w['discard'], gap._w['pegging'])
    goes = 0
    for i, k in (log["choices"] > 1).nonzero().tolist():
        seats, slots = log["seat"][i, :k + 1], log["slot"][i, :k + 1]
        if k < 3 or not (seats[1:] == seats[:-1]).any():
            continue                                    # nobody has said go
        goes += 1
        seat = int(seats[k])
        kept, thrown = log["kept"][i], log["thrown"][i]
        history = list(zip(seats[:k].tolist(), slots[:k].tolist()))
        shown = torch.tensor([int(kept[w, s]) for w, s in history if w != seat])
        found = gap.possible_opponents((kept[seat], thrown[seat]), cuts[i], seat, shown,
                                       history, int(slots[k]), gen, 40)
        their_kept, their_thrown, script = found
        n = len(their_kept)
        both, throws = kept.repeat(n, 1, 1), thrown.repeat(n, 1, 1)
        both[:, 1 - seat], throws[:, 1 - seat] = their_kept, their_thrown
        _, replay = play_rounds(both, throws, cuts[i].expand(n), gap._w['pegging'], forced=script)
        assert (replay["seat"][:, :k + 1] == seats).all()
        assert (replay["before"][:, k] == log["before"][i, k]).all()
    assert goes >= 3


def test_both_kinds_of_decision_can_be_priced():
    gen, rng = setup(), np.random.default_rng(0)
    assert gap.price_discard(gen, rng).shape == (3, 2)
    assert any(gap.price_play(gen, rng) is not None for _ in range(5))
