"""The batched simulator has to be the engine, only faster.

    python3 -m pytest
"""
import random

import torch

from cribbage.batch import deal, play_deals, play_match, play_rounds, score_show
from cribbage.engine import CribbageGame, GameOver
from cribbage.players import NetPlayer, load_model, load_pegging_model, pegging_checkpoint
from cribbage.scoring import score_hand
from cribbage.winprob import OpenRound, pack
from ml.features import DECK, PEGGING_WIN_FEATURE_SIZE
from ml.models import PeggingNet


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


def engine_match(a, b, discard, n, generator):
    """play_match on the real engine, from the same deals."""
    games = [CribbageGame(NetPlayer(discard, a), NetPlayer(discard, b), rng=random.Random(0))
             for _ in range(2 * n)]
    for i, game in enumerate(games):
        game.dealer = int(i >= n)       # a, in seat 0, deals first in the first half
    live = list(range(2 * n))
    while live:
        hands, cuts = deal(n, generator)
        for i in list(live):
            game = games[i]
            dealer = game.dealer
            game.hands = [None, None]
            game.hands[dealer] = [DECK[c] for c in hands[i % n, 0].tolist()]
            game.hands[1 - dealer] = [DECK[c] for c in hands[i % n, 1].tolist()]
            game.deck = [DECK[cuts[i % n]]]
            try:
                game.collect_crib_cards()
                game.cut_card()
                game.play_pegging()
                game.count_cards()
                game.dealer = 1 - dealer
            except GameOver:
                live.remove(i)
    return [(((games[i].winner == 0) + (games[n + i].winner == 0)) / 2,
             (games[i].scores[0] - games[i].scores[1]
              + games[n + i].scores[0] - games[n + i].scores[1]) / 2) for i in range(n)]


def test_matches_are_the_engines():
    """Whole games to 121 between a net that reads the score (untrained, so
    it reacts to everything) and one that reads suits."""
    discard, _ = models()
    torch.manual_seed(0)
    reads_score = PeggingNet(input_size=PEGGING_WIN_FEATURE_SIZE).eval()
    reads_suits = load_pegging_model(pegging_checkpoint('v4_pool'))
    args = reads_score, reads_suits, discard, 40
    fast = play_match(*args, torch.Generator().manual_seed(5))
    slow = engine_match(*args, torch.Generator().manual_seed(5))
    assert fast[:, :2].tolist() == [list(row) for row in slow]


def test_a_player_that_improves_on_its_net_sees_only_its_own_cards():
    discard, net = models()

    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.calls = net.fc1, 0

        def forward(self, x):
            return net(x)

        def improve(self, slot, me, kept, thrown, hist_seat, hist_slot, hist_card, legal, **_):
            self.calls += 1
            row = torch.arange(len(slot))
            assert legal[row, slot].all()
            mine = hist_seat == me[:, None]
            assert (hist_slot[~mine] == -1).all()
            held = (kept[:, :, None] == hist_card[:, None, :]).any(1)
            assert (held == mine).all()             # so kept is this player's hand
            return slot

    hands, cut = deal(200, torch.Generator().manual_seed(8))
    plain, _ = play_deals(hands, cut, discard, net)
    spy = Spy()
    scores = torch.zeros(200, 2, dtype=torch.long)
    spied, _ = play_deals(hands, cut, discard, spy, scores=scores)
    assert spy.calls and torch.equal(plain, spied)


def test_a_scripted_card_fits_if_its_rank_does():
    """Holding four 5s, leading any of them is what the net would do."""
    from cribbage.batch import play_rounds
    from cribbage.players import load_pegging_model
    net = load_pegging_model()
    fives = torch.tensor([4, 17, 30, 43])
    kept = torch.stack([torch.tensor([[0, 13, 26, 39], fives.tolist()])] * 4)
    thrown = torch.tensor([[[1, 2], [3, 5]]] * 4)
    forced = torch.full((4, 8), -1)
    forced[:, 0] = torch.arange(4)
    _, log = play_rounds(kept, thrown, torch.tensor([6] * 4), net, forced=forced,
                         check_seat=torch.ones(4, dtype=torch.long), plays=1)
    assert (log["misses"] == 0).all()
