"""The batched simulator has to be the engine, only faster.

    python3 -m pytest
"""
import random

import torch

from cribbage.batch import deal, play_deals, play_rounds, score_show
from cribbage.players import NetPlayer, load_model, load_pegging_model, pegging_checkpoint
from cribbage.scoring import score_hand
from cribbage.winprob import OpenRound, pack
from ml.features import DECK


def models():
    return load_model(), load_pegging_model(pegging_checkpoint('v4_ranks_all'))


def engine_round(hands, cut, discard, pegging):
    """The same deal on the real engine, seat 0 dealing."""
    game = OpenRound(NetPlayer(discard, pegging), NetPlayer(discard, pegging),
                     rng=random.Random(0))
    game.hands = [[DECK[c] for c in hand] for hand in hands.tolist()]
    game.deck = [DECK[cut]]         # one card left, so this is the cut
    game.collect_crib_cards()
    game.cut_card()
    game.play_pegging()
    game.count_cards()
    return game.awards


def test_same_rounds_as_the_engine():
    discard, pegging = models()
    hands, cut = deal(1500, torch.Generator().manual_seed(0))
    awards, _ = play_deals(hands, cut, discard, pegging)
    expected = pack([engine_round(h, c, discard, pegging)
                     for h, c in zip(hands, cut.tolist())])
    wrong = (awards.numpy() != expected).any(1).nonzero()[0]
    assert len(wrong) == 0, (len(wrong), awards[wrong[0]], expected[wrong[0]])


def test_show_matches_the_scorer():
    cards = torch.rand(20_000, 52, generator=torch.Generator().manual_seed(1)).argsort(1)[:, :5]
    # random hands almost never flush, so force one suit on some of them
    cards[:4000, :4] %= 13
    cards[:2000, 4] %= 13
    distinct = (cards.sort(1).values.diff(dim=1) > 0).all(1)
    cards = cards[distinct]
    for crib in (False, True):
        got = score_show(cards[:, :4], cards[:, 4], crib).tolist()
        for c, points in zip(cards.tolist(), got):
            names = [DECK[i] for i in c]
            assert points == score_hand(names[:4], names[4], crib), names


def test_forced_plays():
    """Scripting a round with its own plays changes nothing, and the net
    agrees with every one; scripting a different play is noticed."""
    discard, pegging = models()
    hands, cut = deal(400, torch.Generator().manual_seed(2))
    awards, log = play_deals(hands, cut, discard, pegging)
    seat = torch.ones(400, dtype=torch.long)

    again, relog = play_rounds(log["kept"], log["thrown"], cut, pegging,
                               forced=log["slot"], check_seat=seat)
    assert torch.equal(again, awards) and relog["agreed"].all()

    # pone leads, every card is legal, so any other slot is a legal script
    forced = torch.full((400, 8), -1)
    forced[:, 0] = (log["slot"][:, 0] + 1) % 4
    _, relog = play_rounds(log["kept"], log["thrown"], cut, pegging,
                           forced=forced, check_seat=seat)
    led = log["kept"][:, 1].gather(1, log["slot"][:, :1]) % 13
    other = log["kept"][:, 1].gather(1, forced[:, :1]) % 13
    assert not relog["agreed"][(led != other).squeeze(1)].any()
