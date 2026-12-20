"""The simulating player: it has to see only its own side of the table, and
the hands it imagines have to fit the round.

    python3 -m pytest
"""
import random

import torch

from cribbage.batch import deal, play_deals, play_rounds
from cribbage.engine import CribbageGame, GameOver
from cribbage.players import (NetPlayer, RandomPlayer, load_model, load_pegging_model,
                              pegging_checkpoint)
from cribbage.search import Search, SearchPlayer, pegged_so_far

DISCARD, NET = load_model(), load_pegging_model(pegging_checkpoint('v5_points'))


def test_points_so_far_match_the_scoreboard():
    """Read off the table alone, against what the engine really awarded."""
    class Checker(RandomPlayer):
        def choose_play(self, legal, state):
            me = state["player"]
            so_far = pegged_so_far(state["history"], state["count"], state["cut"],
                                   me if state["is_dealer"] else 1 - me)
            assert [state["scores"][0] - so_far[me],
                    state["scores"][1] - so_far[1 - me]] == [game.dealt[me], game.dealt[1 - me]]
            return super().choose_play(legal, state)

    class Game(CribbageGame):
        def deal(self):
            self.dealt = list(self.scores)
            super().deal()

    for seed in range(60):
        random.seed(seed)
        game = Game(Checker(), Checker(), rng=random.Random(seed))
        game.play_game()


def positions(n=40, seed=3):
    """Real mid-round choices, as improve() receives them."""
    hands, cut = deal(n, torch.Generator().manual_seed(seed))
    _, log = play_deals(hands, cut, DISCARD, load_pegging_model(pegging_checkpoint('v1')))
    for k in range(8):
        r = (log["choices"][:, k] > 1).nonzero().squeeze(1)
        if not len(r):
            continue
        me, past, at = log["seat"][r, k], log["seat"][r, :k], log["slot"][r, :k]
        kept = log["kept"][r]
        row = torch.arange(len(r))
        yield r, log, dict(
            slot=log["slot"][r, k], me=me, kept=kept[row, me], thrown=log["thrown"][r, me],
            cut=cut[r], hist_seat=past, hist_slot=torch.where(past == me[:, None], at, -1),
            hist_card=kept[row[:, None], past, at], legal=log["legal"][r, k],
            start=torch.full((len(r), 2), 80))


def test_imagined_hands_fit_the_round():
    """Against an opponent who does not play like the net: the same cards
    out in the same turns, no card in two places, and hardly ever nothing."""
    search = Search(NET, DISCARD, generator=torch.Generator().manual_seed(0))
    asked = found = 0
    for r, log, seen in positions():
        seen = dict(seen)
        seen.pop("legal")
        i, theirs4, theirs2, script, who, weight = search.imagine(
            now_slot=seen.pop("slot"), **seen)
        row = torch.arange(len(i))
        assert (who[row, seen["me"][i]] == 0).all()             # I am always my own net
        assert len(who[row, 1 - seen["me"][i]].unique()) == len(search.nets)
        asked, found = asked + len(r), found + len(i.unique())
        k = seen["hist_seat"].shape[1]
        both, throws = Search.seat(seen["me"][i], seen["kept"][i], seen["thrown"][i],
                                   theirs4, theirs2)
        everything = torch.cat([both.flatten(1), throws.flatten(1), seen["cut"][i, None]], 1)
        assert (everything.sort(1).values.diff(dim=1) > 0).all()
        _, replay = play_rounds(both, throws, seen["cut"][i], NET, forced=script)
        assert (replay["seat"][:, :k + 1] == log["seat"][r[i], :k + 1]).all()
        assert (replay["before"][:, k] == log["before"][r[i], k]).all()
        assert (weight > 0).all() and torch.bincount(i).max() <= search.hands
    assert found / asked > 0.98


def test_takes_the_point_that_wins():
    """120 all, 20 on the table after a jack and a king: pairing the king
    ends the game, and nothing else does."""
    player = SearchPlayer(DISCARD, NET, seed=0)
    player.thrown = ['2_of_S', '3_of_S']
    hand = ['5_of_S', '9_of_H', 'K_of_H']
    state = dict(player=1, is_dealer=False, my_hand=hand, cut='7_of_C', count=20,
                 pile=['J_of_H', 'K_of_D'], scores=[120, 120],
                 history=[[1, 'J_of_H'], [0, 'K_of_D']])
    assert player.choose_play(hand, state) == 'K_of_H'


def test_the_engine_player_is_the_batched_one():
    """The same position both ways, from the same random numbers."""
    net = load_pegging_model(pegging_checkpoint('v5_points'))
    from ml.features import DECK
    compared = 0
    for r, log, seen in positions(n=12, seed=9):
        k = seen["hist_seat"].shape[1]
        for j in range(len(r)):
            me, dealer = int(seen["me"][j]), 0
            kept = [DECK[c] for c in seen["kept"][j].tolist()]
            history = [[int(s), DECK[c]] for s, c in
                       zip(seen["hist_seat"][j], seen["hist_card"][j])]
            played = [c for s, c in history if s == me]
            count = int(log["state"]["count"][r[j], k])
            so_far = pegged_so_far(history, count, DECK[seen["cut"][j]], dealer)
            legal = [c for c, ok in zip(kept, seen["legal"][j].tolist()) if ok]
            state = dict(player=me, is_dealer=me == dealer, cut=DECK[seen["cut"][j]],
                         my_hand=[c for c in kept if c not in played], count=count,
                         pile=[c for _, c in history][k - int(log["state"]["length"][r[j], k]):],
                         history=history, scores=[80 + so_far[me], 80 + so_far[1 - me]])
            player = SearchPlayer(DISCARD, net, seed=5)
            player.thrown = [DECK[c] for c in seen["thrown"][j].tolist()]
            card = player.choose_play(legal, state)

            search = Search(net, DISCARD, generator=torch.Generator().manual_seed(5))
            base = NetPlayer(DISCARD, net)
            base.thrown = player.thrown
            row = {name: v[j:j + 1] for name, v in seen.items()}
            row["slot"] = torch.tensor([kept.index(base.choose_play(legal, state))])
            slot = search.improve(row.pop("slot"), running=torch.tensor([[80, 80]]), **row)
            assert DECK[row["kept"][0, int(slot)]].split("_")[0] == card.split("_")[0]
            compared += 1
    assert compared > 30


def test_plays_whole_games_against_anyone():
    for other in (RandomPlayer(), NetPlayer(DISCARD, NET)):
        player = SearchPlayer(DISCARD, NET, hands=16, seed=1)
        game = CribbageGame(player, other, rng=random.Random(2))
        assert game.play_game() in (0, 1)
        assert player.search.answered / player.search.asked > 0.95


def test_discards_meet_whole_fair_deals():
    """No card twice, the opponent's six split as their net would, and the
    cut as likely to be any card I cannot see."""
    search = Search(NET, DISCARD, generator=torch.Generator().manual_seed(0))
    hands = torch.tensor([[0, 1, 2, 3, 4, 5], [8, 21, 34, 47, 12, 25]])
    theirs4, theirs2, cut, net = search.deal_around(hands, torch.tensor([True, False]), 4000)
    for j in range(2):
        everything = torch.cat([hands[j].expand(4000, 6), theirs4[j], theirs2[j], cut[j][:, None]], 1)
        assert (everything.sort(1).values.diff(dim=1) > 0).all()
        counts = torch.bincount(cut[j], minlength=52).float()
        assert (counts[hands[j]] == 0).all()
        assert counts.max() < 2 * 4000 / 46
    assert len(net.unique()) == len(search.nets)


def test_keeps_the_hand_that_wins_at_once():
    """Pone needs 12. Holding 5 5 10 J is 12 or more before the dealer gets to
    count, whatever is cut; the net alone is not asked to care."""
    player = SearchPlayer(DISCARD, NET, seed=0)
    hand = ['5_of_S', '5_of_H', '10_of_D', 'J_of_C', 'A_of_S', '9_of_D']
    thrown = player.choose_discard(hand, False, [109, 119])
    assert set(thrown) == {'A_of_S', '9_of_D'} and set(player.thrown) == set(thrown)


def test_simulated_discards_are_priced_like_real_rounds():
    """The chance of winning a split is credited with, against the same
    deals scored by hand: whole rounds from the simulator, priced by replay."""
    from cribbage.batch import KEEP, THROW
    from cribbage.winprob import load_table, replay, running_totals
    net = load_pegging_model(pegging_checkpoint('v4_ranks_all'))
    search = Search(net, DISCARD, generator=torch.Generator().manual_seed(1), others=[])
    hands = torch.tensor([[4, 17, 9, 23, 37, 44]])
    for deals in (True, False):
        world = search.deal_around(hands, torch.tensor([deals]), 50)
        splits = torch.tensor([[0, 7, 14]])
        got = search.discard_wins(hands, torch.tensor([deals]), torch.tensor([[95, 102]]),
                                  splits, world)
        for j, s in enumerate(splits[0].tolist()):
            mine = hands[0, KEEP[s]].expand(50, 4), hands[0, THROW[s]].expand(50, 2)
            theirs = world[0][0], world[1][0]
            sides = (mine, theirs) if deals else (theirs, mine)
            awards, _ = play_rounds(torch.stack([x[0] for x in sides], 1),
                                    torch.stack([x[1] for x in sides], 1), world[2][0], net)
            dealer = torch.from_numpy(replay(running_totals(awards.numpy()), 95, 102, load_table()))
            assert torch.allclose(got[0, j], (dealer if deals else 1 - dealer).float(), atol=1e-5)
