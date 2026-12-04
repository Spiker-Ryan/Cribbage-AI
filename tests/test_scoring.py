"""Known-answer tests for score_hand and the pegging scorers.

Every expected value here was worked out by hand from the rules, not read
off the scorer - a test that copies the code's output only proves the code
agrees with itself. Each case says where its points come from, so a failure
points at the rule that broke.

    python3 -m pytest
"""
import random

from cribbage.cards import gen_deck
from cribbage.scoring import (hand_15s, hand_duplicates, hand_flush, hand_Jack,
                              hand_straights, score_hand, score_peg)


def cards(spec):
    """'5S 10H JD' -> ['5_of_S', '10_of_H', 'J_of_D']. Keeps the tables readable."""
    return [f"{c[:-1]}_of_{c[-1]}" for c in spec.split()]


def card(spec):
    return cards(spec)[0]


# ===============================================
# Hands
# ===============================================

# hand, cut, points, where they come from
HANDS = [
    ("5C 5D 5H JS", "5S", 29, "the 29: 16 in fifteens, 12 in pairs, 1 for nobs"),
    ("5C 5D 5H 5S", "10H", 28, "four fives on a ten: 16 in fifteens, 12 in pairs"),
    ("5C 5D 5H 5S", "KH", 28, "a king counts ten, same as the ten"),
    ("3S 3H 3D 4C", "5S", 21, "triple run: 9 in runs, 6 in pairs, 6 in fifteens"),
    ("3S 3H 4D 4C", "5S", 20, "double double run: 12 in runs, 4 in pairs, 4 in fifteens"),
    ("3S 4H 4D 5C", "KS", 10, "double run: 6 in runs, 2 in pairs, 2 for K+5"),
    ("AS 2H 3D 4C", "5S", 7, "run of five, plus the one fifteen that takes all five cards"),
    ("2S 4D 6C 8H", "KS", 0, "all even values can never sum to fifteen"),
    ("JH 2S 4D 6C", "8H", 1, "nobs alone - the jack matches the cut's suit"),
    ("2H 4H 6H 8H", "KS", 4, "four-card flush in the hand"),
    ("2H 4H 6H 8H", "KH", 5, "five-card flush"),
]


def test_known_hands():
    for hand, cut, expected, why in HANDS:
        got = score_hand(cards(hand), card(cut), False)
        assert got == expected, f"{hand} + {cut}: got {got}, want {expected} ({why})"


def test_29_hand_breakdown():
    hand, cut = cards("5C 5D 5H JS"), card("5S")
    assert hand_15s(hand, cut) == 16        # J+5 four ways, 5+5+5 four ways
    assert hand_duplicates(hand, cut) == 12  # six pairs among four fives
    assert hand_Jack(hand, cut) == 1
    assert hand_straights(hand, cut) == 0
    assert hand_flush(hand, cut, False) == 0


def test_fifteens_count_aces_one_and_faces_ten():
    # A+4+K and 7+8, nothing else
    assert hand_15s(cards("AS 4H KD 7C"), card("8H")) == 4


def test_runs():
    assert hand_straights(cards("9S 10H JD QC"), card("KH")) == 5   # ten and faces in order
    assert hand_straights(cards("4S 5H 6D 9C"), card("7H")) == 4    # the cut extends the run
    assert hand_straights(cards("QS KH AD 2C"), card("5H")) == 0    # aces are low: no Q-K-A


def test_pairs():
    assert hand_duplicates(cards("7S 7H 7D 2C"), card("9H")) == 6   # pair royal
    assert hand_duplicates(cards("7S 7H 9D 9C"), card("KH")) == 4   # two pair


def test_crib_flush_needs_the_cut():
    # a hand scores four cards of one suit; a crib only scores all five
    assert hand_flush(cards("2H 4H 6H 8H"), card("KS"), True) == 0
    assert hand_flush(cards("2H 4H 6H 8H"), card("KH"), True) == 5
    assert score_hand(cards("2H 4H 6H 8H"), card("KS"), True) == 0


def test_the_cut_cannot_complete_a_flush():
    assert hand_flush(cards("2H 4H 6H 8S"), card("KH"), False) == 0


def test_nobs():
    assert hand_Jack(cards("JH 2S 4D 6C"), card("8H")) == 1
    assert hand_Jack(cards("JS 2S 4D 6C"), card("8H")) == 0   # wrong suit
    # a jack cut is his heels - 2 for the dealer, paid by the engine - not nobs
    assert hand_Jack(cards("2S 4D 6C 8H"), card("JH")) == 0


def test_hand_score_distribution():
    """A sampled stand-in for the exhaustive check in the README.

    All 12,994,800 positions take minutes; a seeded sample takes a second
    and still catches a scorer that produces a score no hand can make.
    """
    rng = random.Random(0)
    deck = gen_deck()
    scores = []
    for _ in range(40_000):
        drawn = rng.sample(deck, 5)
        scores.append(score_hand(drawn[:4], drawn[4], False))

    assert max(scores) <= 29
    assert not {19, 25, 26, 27} & set(scores), "scored a hand no cards can make"
    # exhaustive mean is 4.7692; sample sd is about 3.1, so the standard
    # error at 40k is ~0.016 and this tolerance is nearly four of them
    mean = sum(scores) / len(scores)
    assert abs(mean - 4.7692) < 0.06, mean


# ===============================================
# Pegging
# ===============================================

# the pile oldest card first; points are for the card just played (the last)
PEGS = [
    ("5S KH", 2, "fifteen"),
    ("5S 9H", 0, "nothing"),
    ("KS QH JD AC", 2, "thirty-one"),
    ("7S 7H", 2, "pair"),
    ("7S 7H 7D", 6, "pair royal"),
    ("7S 7H 7D 7C", 12, "double pair royal"),
    ("7S 7H 8D", 0, "a pair only scores while it is the last two cards"),
    ("7S 8D 7H", 0, "the pair has to be adjacent"),
    ("3S 4H 5D", 3, "run of three"),
    ("5S 3H 4D", 3, "runs score in any order"),
    ("3S 5H 4D 6C", 4, "run of four, out of order"),
    ("9S 3H 4D 5C", 3, "only the tail of the pile can be a run"),
    ("3S 4H 5D 5C", 2, "a repeated card breaks the run - only the pair scores"),
    ("QS KH AD", 0, "aces are low: Q-K-A is not a run"),
    ("JS QH KD", 3, "J-Q-K is a run"),
    ("5S 5H 5D", 8, "fifteen and a pair royal together"),
    ("AS 2H 3D 4C 5S", 7, "run of five that also makes fifteen"),
    ("AS 2H 3D 4C 5S 6H 7D", 7, "run of seven"),
]


def test_known_pegs():
    for pile, expected, why in PEGS:
        got = score_peg(cards(pile))
        assert got == expected, f"{pile}: got {got}, want {expected} ({why})"
