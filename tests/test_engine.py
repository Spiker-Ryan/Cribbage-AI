"""Engine invariants.

Scripted pegging rounds with hand-worked scores, the end-of-game rules, a
spy player that checks everything the engine hands it over hundreds of
games, and the seeded-deal guarantee that duplicate evaluation relies on.

    python3 -m pytest
"""
import random

from cribbage.engine import CribbageGame, GameOver
from cribbage.players import NetPlayer, RandomPlayer, load_model
from cribbage.scoring import get_value_of_card, score_hand


def cards(spec):
    """'5S 10H JD' -> ['5_of_S', '10_of_H', 'J_of_D']."""
    return [f"{c[:-1]}_of_{c[-1]}" for c in spec.split()]


def card(spec):
    return cards(spec)[0]


def raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    return False


class FirstLegal:
    """Plays its cards in the order it holds them. Makes rounds scriptable."""

    def choose_discard(self, hand, is_dealer, scores=None):
        return hand[:2]

    def choose_play(self, legal, state):
        return legal[0]


def scripted(dealer_hand, pone_hand, scores=(0, 0)):
    """A game set up to peg from fixed hands. Seat 0 deals, so seat 1 leads."""
    game = CribbageGame(FirstLegal(), FirstLegal())
    game.dealer = 0
    game.scores = list(scores)
    game.hands = [cards(dealer_hand), cards(pone_hand)]
    game.cut = card("KC")       # irrelevant to pegging, but the state carries it
    return game


def scripted_pegging(dealer_hand, pone_hand):
    game = scripted(dealer_hand, pone_hand)
    game.play_pegging()
    return game


# ===============================================
# Pegging, worked by hand
# ===============================================

def test_go_and_last_card():
    # pone K (10), dealer J (20), pone Q (30): J-Q-K run, pone 3.
    # Nobody can play under 31, so pone takes 1 for the go. Dealer leads
    # again: 9, 3, 2, 5 (19), then dealer's 4 makes 2-3-4-5 for 4 - the run
    # is out of order and the 9 in front of it does not spoil it. Dealer
    # played the last card: 1 more.
    game = scripted_pegging("JD 9S 2H 4C", "KS QH 3D 5C")
    assert game.scores == [5, 4]


def test_31_resets_without_a_go_point():
    # pone K, dealer J, pone Q (run, pone 3). Dealer's ace makes exactly 31
    # for 2 - and only 2, no extra point for the go. The count resets and
    # pone leads: 5, dealer 10 for fifteen (2), pone 2, dealer 3, and dealer
    # takes 1 for the last card.
    game = scripted_pegging("JD AS 10H 3C", "KS QH 5D 2C")
    assert game.scores == [5, 3]


def test_last_card_on_31_scores_2_not_3():
    # Q, K, 5, 6: the last card of the round lands on 31
    game = scripted_pegging("KH 6S", "QS 5D")
    assert game.scores == [2, 0]


def test_go_lets_the_other_player_keep_playing():
    # pone K, dealer Q (20), pone 9 (29). Dealer holds 8 7 6 and says go;
    # pone's 2 still fits and makes 31 for 2. Dealer leads 8, pone 4,
    # dealer 7, and with pone out of cards dealer plays on: 6 (25), and the
    # last card for 1.
    game = scripted_pegging("QD 8S 7H 6C", "KS 9H 2D 4C")
    assert game.scores == [1, 2]


# ===============================================
# Ending the game
# ===============================================

def test_pegging_out_stops_the_round():
    # pone at 118 makes the J-Q-K run for 3 and wins on the spot - the go,
    # the dealer's run and the last card are never played
    game = scripted("JD 9S 2H 4C", "KS QH 3D 5C", scores=(0, 118))
    assert raises(GameOver, game.play_pegging)
    assert game.scores == [0, 121]
    assert game.winner == 1


def test_pone_counts_first():
    # pone needs 2 and has 4 in fifteens; the dealer is holding 14 points
    # and a crib, and never gets to count them
    game = CribbageGame(FirstLegal(), FirstLegal())
    game.dealer = 0
    game.scores = [0, 119]
    game.hands = [cards("5C 5D 5H JS"), cards("AS 4H KD 7C")]
    game.crib = cards("2S 3S 9D QC")
    game.cut = card("8H")

    assert raises(GameOver, game.count_cards)
    assert game.scores == [0, 123]
    assert game.winner == 1


def test_his_heels():
    class Stacked:
        def shuffle(self, deck):
            pass

        def randrange(self, n):
            return 0

    game = CribbageGame(FirstLegal(), FirstLegal(), rng=Stacked())
    game.dealer = 1
    game.deck = cards("JH 2S")
    game.cut_card()
    assert game.cut == "J_of_H"
    assert game.scores == [0, 2]    # 2 to the dealer

    game.deck = cards("QH 2S")
    game.cut_card()
    assert game.scores == [0, 2]    # any other cut is worth nothing


# ===============================================
# Illegal moves fail loudly
# ===============================================

def test_illegal_play_raises():
    class Cheat(FirstLegal):
        def choose_play(self, legal, state):
            return "A_of_S"     # not in either hand

    game = CribbageGame(Cheat(), Cheat())
    game.hands = [cards("KS QS JS 10S"), cards("KH QH JH 10H")]
    game.cut = card("2C")
    assert raises(ValueError, game.play_pegging)


def test_bad_discards_raise():
    class Discards(FirstLegal):
        def __init__(self, throw):
            self.throw = throw

        def choose_discard(self, hand, is_dealer, scores=None):
            return self.throw(hand)

    for throw in (lambda h: h[:3],              # three cards
                  lambda h: [h[0], "A_of_X"],   # one not in the hand
                  lambda h: [h[0], h[0]]):      # the same card twice
        game = CribbageGame(Discards(throw), Discards(throw), rng=random.Random(0))
        game.deal()
        assert raises(ValueError, game.collect_crib_cards)


# ===============================================
# Whole games, watched by a spy
# ===============================================

STATE_KEYS = {"player", "is_dealer", "my_hand", "cut", "count", "pile", "history", "scores"}


class Spy(RandomPlayer):
    """Plays at random and checks everything the engine hands it.

    Each spy keeps its own record of what it has played this round. What
    the opponent still holds is worked out from the opponent spy's record,
    never from the state - a leak planted in the state would otherwise
    vouch for itself.
    """

    def __init__(self, idx):
        self.idx = idx
        self.game = None
        self.played = []

    def choose_discard(self, hand, is_dealer, scores=None):
        g = self.game
        self.played = []        # a new round
        assert len(hand) == 6
        assert is_dealer == (g.dealer == self.idx)
        assert scores == [g.scores[self.idx], g.scores[1 - self.idx]]
        assert sorted(hand) == sorted(g.hands[self.idx])
        # nobody holds a card twice, and nobody holds the other's
        assert len(set(g.hands[0]) | set(g.hands[1])) == len(g.hands[0]) + len(g.hands[1])
        return super().choose_discard(hand, is_dealer)

    def choose_play(self, legal, state):
        g = self.game
        opp = 1 - self.idx

        # exactly these keys. Anything added to the state has to be
        # argued for here, since anything in it can end up a feature.
        assert set(state) == STATE_KEYS
        assert state["player"] == self.idx
        assert state["is_dealer"] == (g.dealer == self.idx)
        assert state["scores"] == [g.scores[self.idx], g.scores[opp]]

        assert len(g.crib) == 4
        assert state["cut"] not in g.hands[0] + g.hands[1] + g.crib

        # the count is the pile, and the legal list is every card that
        # fits under 31 - nothing withheld, nothing over
        values = [get_value_of_card(c) for c in state["pile"]]
        assert state["count"] == sum(values) <= 31
        fits = {c for c in state["my_hand"] if state["count"] + get_value_of_card(c) <= 31}
        assert set(legal) == fits and legal

        # my hand and the history agree with what was actually played
        opp_played = g.players[opp].played
        assert sorted(state["my_hand"]) == sorted(set(g.hands[self.idx]) - set(self.played))
        assert [c for who, c in state["history"] if who == self.idx] == self.played
        assert [c for who, c in state["history"] if who == opp] == opp_played

        # and nothing visible is a card the opponent is still holding
        opp_hidden = set(g.hands[opp]) - set(opp_played)
        visible = (set(state["my_hand"]) | set(state["pile"]) | {state["cut"]}
                   | {c for _, c in state["history"]})
        assert not visible & opp_hidden, "state leaks the opponent's hand"

        card = super().choose_play(legal, state)
        self.played.append(card)
        return card


def play_watched_game(seed):
    random.seed(seed)
    p0, p1 = Spy(0), Spy(1)
    game = CribbageGame(p0, p1, rng=random.Random(seed))
    p0.game = p1.game = game

    awards = []
    real_award = game.award

    def award(idx, points):
        awards.append((idx, points, list(game.scores)))
        real_award(idx, points)

    game.award = award
    winner = game.play_game()
    return game, winner, awards


def test_whole_games():
    for seed in range(300):
        game, winner, awards = play_watched_game(seed)

        # award() is the only thing that ever moves a score
        for idx in (0, 1):
            assert sum(p for who, p, _ in awards if who == idx) == game.scores[idx]

        # the game ends the moment someone reaches 121: one award crosses
        # the line, it is the last one, and the loser never got there
        assert winner == game.winner
        assert game.scores[winner] >= 121 > game.scores[1 - winner]
        last_idx, last_points, before = awards[-1]
        assert last_idx == winner and before[winner] < 121
        for idx, points, before in awards[:-1]:
            assert before[idx] + points < 121


# ===============================================
# Seeded deals
# ===============================================

def test_seeded_deals_ignore_player_randomness():
    """Duplicate evaluation deals the same seed twice with the seats swapped.
    That only works if the players' own dice rolls cannot shift the deck."""
    def deal(seed, noise):
        random.seed(noise)      # random discards draw from the global generator
        game = CribbageGame(RandomPlayer(), RandomPlayer(), rng=random.Random(seed))
        game.dealer = 0
        game.deal()
        hands = [list(h) for h in game.hands]
        game.collect_crib_cards()
        game.cut_card()
        return hands, game.cut

    assert deal(7, noise=1) == deal(7, noise=2)
    assert deal(7, noise=1) != deal(8, noise=1)


# ===============================================
# Statistics
# ===============================================

def deal_many(make_player0, make_player1, n, seed=0):
    """Deals n rounds without playing them. Yields the game after each cut."""
    random.seed(seed)
    game = CribbageGame(make_player0(), make_player1(), rng=random.Random(seed))
    for i in range(n):
        game.scores = [0, 0]    # his heels would otherwise add up
        game.dealer = i % 2
        game.deal()
        game.collect_crib_cards()
        game.cut_card()
        yield game


def test_random_discards_keep_average_hands():
    """Four cards kept at random from six are four random cards, so they
    should average the all-positions mean of 4.7692. Off means dealing is
    not uniform or the wrong cards are being counted."""
    scores = []
    for game in deal_many(RandomPlayer, RandomPlayer, 10_000):
        for hand in game.hands:
            scores.append(score_hand(hand, game.cut, False))
    # sd ~3.1 over 20k hands: standard error ~0.022
    assert abs(sum(scores) / len(scores) - 4.7692) < 0.1


def test_model_discards_through_the_engine():
    """The discard model keeps hands averaging ~8.1, and fills its own crib
    while starving the opponent's.

    The crib test is the one that matters: the engine tells each player
    whether they deal, the model adds or subtracts crib value on that alone,
    and a flag passed backwards would barely move hand scores while
    wrecking every crib.
    """
    model = load_model()
    net = lambda: NetPlayer(model)

    hands = []
    for game in deal_many(net, net, 1000):
        for hand in game.hands:
            hands.append(score_hand(hand, game.cut, False))
    assert 7.5 < sum(hands) / len(hands) < 9

    # the model in seat 0 against random discards, dealing every other round
    own, theirs = [], []
    for game in deal_many(net, RandomPlayer, 2000):
        crib = score_hand(game.crib, game.cut, True)
        (own if game.dealer == 0 else theirs).append(crib)
    own_avg, theirs_avg = sum(own) / len(own), sum(theirs) / len(theirs)
    assert own_avg > theirs_avg + 1, (own_avg, theirs_avg)
