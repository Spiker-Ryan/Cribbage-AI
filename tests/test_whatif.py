"""What-if training: the labels, the warm start, and the features the trainer
builds from stored cards all have to agree with how the game is played.

    python3 -m pytest
"""
import numpy as np
import torch

from cribbage.batch import deal, play_deals
from cribbage.players import load_model, load_pegging_model, pegging_checkpoint
from cribbage.winprob import load_table, replay, running_totals
from ml.features import DECK, encode_pegging_win
from ml.train_whatif import Data, centre, outcomes, point_value, values, warm_start
from scripts import gen_whatif_data as gen


def small_data():
    path = pegging_checkpoint('v4_ranks_all')
    gen._w.update(discard=load_model(), explore=0.1,
                  models=[load_pegging_model(path), load_pegging_model(path)])
    data = Data.__new__(Data)
    data.raw = {k: torch.from_numpy(v) for k, v in gen.what_ifs(7, n=120).items()}
    data.n = len(data.raw["seat"])
    return data


def test_warm_start_is_the_current_agent():
    data = small_data()
    b = data.batch(torch.arange(data.n))
    old = load_pegging_model(pegging_checkpoint('v4_ranks_all'))
    scores = torch.randint(0, 121, (data.n, 2))
    with torch.no_grad():
        # to rounding: the zeroed inputs change the order things are summed in
        assert torch.allclose(values(warm_start('v4_ranks_all'), b, scores),
                              values(old, b, scores), atol=1e-4)


def test_warm_start_keeps_a_net_that_reads_the_score():
    data = small_data()
    b = data.batch(torch.arange(data.n))
    scores = torch.randint(0, 121, (data.n, 2))
    with torch.no_grad():
        assert torch.equal(values(warm_start('v5_points'), b, scores),
                           values(load_pegging_model(pegging_checkpoint('v5_points')), b, scores))


def test_options_share_everything_up_to_the_choice():
    raw = small_data().raw
    for i in range(len(raw["seat"])):
        prefix = raw["awards"][i][raw["options"][i].bool()][:, :raw["before"][i]]
        assert (prefix == prefix[0]).all()
        assert len(prefix) >= 2                         # a real choice


def test_labels_match_the_replay():
    """The batched torch replay against the tested one in winprob."""
    raw = small_data().raw
    table = load_table()
    rng = np.random.default_rng(0)
    start = torch.from_numpy(rng.integers(60, 121, (len(raw["seat"]), 2)))
    win, diff, _, _ = outcomes(raw["awards"], raw["before"].long(), raw["seat"].long(),
                               start, torch.from_numpy(table))
    for i in range(len(raw["seat"])):
        dealer_pov = replay(running_totals(raw["awards"][i].numpy()), *start[i].tolist(), table)
        mine = dealer_pov if raw["seat"][i] == 0 else 1 - dealer_pov
        real = raw["options"][i].bool().numpy()
        assert real.sum() >= 2
        assert np.allclose(win[i].numpy()[real], mine[real])


def test_stored_state_encodes_as_the_player_would():
    """Rebuild a record for each stored decision and encode it the way
    NetPlayer does; the net must see the same numbers in training and play."""
    discard, net = load_model(), load_pegging_model(pegging_checkpoint('v4_ranks_all'))
    torch.manual_seed(0)
    from cribbage.batch import encode_options, score_show
    hands, cut = deal(60, torch.Generator().manual_seed(3))
    _, log = play_deals(hands, cut, discard, net)
    for i in range(60):
        for k in range(8):
            seat = int(log["seat"][i, k])
            history = [[1 - int(s), DECK[log["kept"][i, s, c]]]      # engine seat: pone 0
                       for s, c in zip(log["seat"][i, :k], log["slot"][i, :k])]
            state = {name: v[i:i + 1, k] for name, v in log["state"].items()}
            length = int(state["length"])
            record = {
                "player": 1 - seat, "is_dealer": seat == 0,
                "my_hand": [DECK[c] for c in state["held"][0].tolist() if c >= 0],
                "my_thrown": [DECK[c] for c in log["thrown"][i, seat].tolist()],
                "cut": DECK[cut[i]], "count": int(state["count"]), "history": history,
                "pile": [c for _, c in history][k - length:], "scores": [97, 108],
            }
            seen = torch.zeros(1, 52)
            for c in (record["my_hand"] + record["my_thrown"] + [record["cut"]]
                      + [c for _, c in history]):
                seen[0, DECK.index(c)] = 1
            legal = log["legal"][i:i + 1, k]
            got = encode_options(304, state["held"], legal, seen, state["recent"],
                                 state["length"], state["count"], state["opp_left"],
                                 torch.tensor([seat == 0]), torch.tensor([[97, 108]]),
                                 score_show(log["kept"][i:i + 1, seat], cut[i:i + 1], False))
            cards = [DECK[c] for c in state["held"][0][legal[0]].tolist()]
            want = np.stack([encode_pegging_win(record, c) for c in cards])
            assert np.allclose(got.numpy(), want), (i, k)


def test_a_point_is_worth_more_the_nearer_the_end():
    table = torch.from_numpy(load_table()).float()
    tied = torch.tensor([0, 60, 100, 110, 115, 118, 120])
    for seat in (0, 1):
        worth = point_value(torch.stack([tied, tied], 1), torch.full((7,), seat), table)
        assert (worth.diff() >= 0).all(), worth
        assert worth[-1] == 1 / 8           # 4 points either way is the whole game


def test_centre():
    options = torch.tensor([[True, False, True, False]])
    assert centre(torch.tensor([[3.0, 99.0, 1.0, 99.0]]), options).tolist() == [[1, 0, -1, 0]]
