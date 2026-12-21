"""Feature encodings.

The suit-blind pegging encoder has to be exactly that: blind to suit, and
to nothing else. And every saved pegging checkpoint has to keep meeting the
encoding it was trained on - the width of its first layer decides which.

    python3 -m pytest
"""
import numpy as np
import torch

from cribbage.players import NetPlayer, load_pegging_model, pegging_checkpoint
from ml.features import (PEGGING_FEATURE_SIZE, PEGGING_RANK_FEATURE_SIZE,
                         RANK_INDEX, encode_pegging, encode_pegging_ranks)
from ml.models import PeggingNet

# pone led the 7, dealer answered with the 8 for fifteen; pone to play
RECORD = {
    "player": 1,
    "is_dealer": False,
    "my_hand": ["5_of_S", "10_of_H", "J_of_D"],
    "my_thrown": ["2_of_C", "K_of_S"],
    "cut": "4_of_H",
    "count": 15,
    "pile": ["7_of_C", "8_of_D"],
    "history": [[1, "7_of_C"], [0, "8_of_D"]],
}

SUIT_SWAP = {"S": "H", "H": "D", "D": "C", "C": "S"}


def reshuffle_suits(card):
    value, _, suit = card.split("_")
    return f"{value}_of_{SUIT_SWAP[suit]}"


def with_suits_swapped(record):
    r = dict(record)
    for key in ("my_hand", "my_thrown", "pile"):
        r[key] = [reshuffle_suits(c) for c in record[key]]
    r["cut"] = reshuffle_suits(record["cut"])
    r["history"] = [[who, reshuffle_suits(c)] for who, c in record["history"]]
    return r


def test_rank_encoding_ignores_suit():
    swapped = with_suits_swapped(RECORD)
    for card in RECORD["my_hand"]:
        a = encode_pegging_ranks(RECORD, card)
        b = encode_pegging_ranks(swapped, reshuffle_suits(card))
        assert np.array_equal(a, b), card

    # the card encoding, by contrast, does see suits
    assert not np.array_equal(encode_pegging(RECORD, "5_of_S"),
                              encode_pegging(swapped, "5_of_H"))


def test_rank_encoding_sees_rank():
    vectors = [encode_pegging_ranks(RECORD, c) for c in RECORD["my_hand"]]
    assert not np.array_equal(vectors[0], vectors[1])
    assert not np.array_equal(vectors[1], vectors[2])   # a ten is not a jack


def test_rank_encoding_layout():
    v = encode_pegging_ranks(RECORD, "5_of_S")
    assert len(v) == PEGGING_RANK_FEATURE_SIZE == 181

    hand, candidate, seen = v[0:13], v[13:26], v[26:39]
    five, ten, jack = RANK_INDEX["5"], RANK_INDEX["10"], RANK_INDEX["J"]

    assert hand[five] == hand[ten] == hand[jack] == 0.25 and hand.sum() == 0.75
    assert candidate[five] == 1 and candidate.sum() == 1
    # seen: my 3 cards, my 2 throws, the cut, and the two played = 8 cards
    assert seen.sum() == 8 * 0.25


def test_checkpoints_meet_their_encoding():
    # v1-v4 were trained on the card encoding
    for name in ("v1", "v2", "v3", "v4_pool"):
        model = load_pegging_model(pegging_checkpoint(name))
        assert model.fc1.in_features == PEGGING_FEATURE_SIZE
        assert NetPlayer(model=object(), pegging_model=model).encode is encode_pegging

    for name in ("v4_ranks", "v4_ranks_all"):
        model = load_pegging_model(pegging_checkpoint(name))
        assert model.fc1.in_features == PEGGING_RANK_FEATURE_SIZE
        assert NetPlayer(model=object(), pegging_model=model).encode is encode_pegging_ranks


def test_rank_model_plays_legally():
    torch.manual_seed(0)
    player = NetPlayer(model=object(),
                       pegging_model=PeggingNet(input_size=PEGGING_RANK_FEATURE_SIZE).eval())
    player.thrown = RECORD["my_thrown"]
    state = {k: v for k, v in RECORD.items() if k != "my_thrown"}
    assert player.choose_play(list(RECORD["my_hand"]), state) in RECORD["my_hand"]
