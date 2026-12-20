"""Raw logged state -> tensors.

Kept separate from data generation on purpose: features will change many
times, and re-encoding a saved dataset is cheap while regenerating
millions of games is not.
"""
import numpy as np

from cribbage.scoring import score_hand

# The canonical card order. Built here rather than imported from
# cribbage.cards because that module shuffles - and this order must never
# change. Every trained model depends on it: index 0 is A_of_S forever.
# Reorder this list and old checkpoints silently read the wrong cards.
SUITS = ['S', 'H', 'D', 'C']
VALUES = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']

DECK = []
for suit in SUITS:
    for val in VALUES:
        DECK.append(f'{val}_of_{suit}')

# card string -> its slot in a 52-length vector
CARD_INDEX = {card: i for i, card in enumerate(DECK)}

DECK_SIZE = len(DECK)          # 52
DISCARD_FEATURE_SIZE = DECK_SIZE * 2   # 104: kept block + thrown block

# Pegging. A segment caps at 31, and with only 8 cards in play the longest
# possible one is 8 cards (four aces and four 2s is 12). Runs of 5 and 6 do
# happen, so the pile window has to cover the whole segment - three cards
# would miss them.
MAX_PILE = 8
MAX_COUNT = 32                 # counts 0..31 inclusive
MAX_OPP_CARDS = 5              # 0..4 cards left

PEGGING_FEATURE_SIZE = (
    DECK_SIZE          # my remaining hand
    + DECK_SIZE        # the candidate card
    + DECK_SIZE        # every card I have seen
    + DECK_SIZE * MAX_PILE
    + MAX_COUNT
    + MAX_OPP_CARDS
    + 1                # is_dealer
)                      # 610


def one_hot(index, size):
    vec = np.zeros(size, dtype=np.float32)
    vec[index] = 1.0
    return vec


def encode_cards(cards):
    """A list of card strings -> a 52-length multi-hot vector.

    The reusable primitive. Later this also encodes seen cards, pegging
    piles, and anything else that is a set of cards.
    """
    vec = np.zeros(DECK_SIZE, dtype=np.float32)
    for card in cards:
        vec[CARD_INDEX[card]] = 1.0   # KeyError here means a malformed card string
    return vec


def encode_split(kept, thrown):
    """One discard decision -> a 104-length input vector.

    Takes card lists, not a CSV row, so the same function works during
    training and during actual play.
    """
    return np.concatenate([encode_cards(kept), encode_cards(thrown)])


def seen_cards(record):
    """Every card the acting player legally knows about.

    Their own six (four still held plus the two they threw), the cut, and
    everything either side has played. This is the whole basis for guessing
    what the opponent still holds - which is why gen_pegging_data logs the
    round history rather than a pre-digested summary.
    """
    seen = list(record["my_hand"]) + list(record["my_thrown"]) + [record["cut"]]
    seen += [card for _, card in record["history"]]
    return seen


def _pile_blocks(pile, encode_one, width):
    """The current segment, one block per position.

    Oldest card first, zero-padded on the right so position means "how far
    into this segment", not "how far from the end".
    """
    if len(pile) > MAX_PILE:
        raise ValueError(f"pile of {len(pile)} exceeds MAX_PILE={MAX_PILE}")
    blocks = [encode_one(c) for c in pile]
    blocks += [np.zeros(width, dtype=np.float32)] * (MAX_PILE - len(pile))
    return blocks


def _pegging_context(record):
    """The count, how many cards the opponent has left, and who deals -
    the same for every encoding."""
    opp = 1 - record["player"]
    opp_played = sum(1 for who, _ in record["history"] if who == opp)
    return [
        one_hot(record["count"], MAX_COUNT),
        one_hot(4 - opp_played, MAX_OPP_CARDS),
        np.array([float(record["is_dealer"])], dtype=np.float32),
    ]


def encode_pegging(record, candidate):
    """One pegging decision -> a 610-length input vector.

    `candidate` is the card being evaluated, kept separate from the record
    so the same function scores every legal option at play time. The net is
    a value net: run it once per legal card and take the best.

    Full 52-card encoding, which makes the net learn separately that the 5
    of hearts and the 5 of spades peg identically - see
    encode_pegging_ranks. Kept because pegging checkpoints v1-v4 read it.
    """
    return np.concatenate([
        encode_cards(record["my_hand"]),
        encode_cards([candidate]),
        encode_cards(seen_cards(record)),
        *_pile_blocks(record["pile"], lambda c: encode_cards([c]), DECK_SIZE),
        *_pegging_context(record),
    ])


# Pegging, suit-blind. No rule in pegging looks at suit - fifteens, 31,
# pairs and runs are all about rank - so the 52-card encoding makes the net
# learn four times over that the four 5s behave alike. Encoding by rank is
# under a third of the size and loses nothing that scores. It does lose one
# faint clue: an opponent playing several cards of one suit may have kept a
# flush, which says a little about which ranks they still hold.
NUM_RANKS = len(VALUES)                     # 13
RANK_INDEX = {v: i for i, v in enumerate(VALUES)}

PEGGING_RANK_FEATURE_SIZE = (
    NUM_RANKS          # my remaining hand, count per rank
    + NUM_RANKS        # the candidate card's rank
    + NUM_RANKS        # every card I have seen, count per rank
    + NUM_RANKS * MAX_PILE
    + MAX_COUNT
    + MAX_OPP_CARDS
    + 1                # is_dealer
)                      # 181


def rank_index(card):
    return RANK_INDEX[card.split('_')[0]]   # KeyError means a malformed card string


def encode_rank_counts(cards):
    """Card strings -> how many of each rank, scaled so four of a kind is 1.

    Counts rather than presence: three 5s seen means the opponent holds at
    most one, and that is most of what there is to reason about.
    """
    vec = np.zeros(NUM_RANKS, dtype=np.float32)
    for card in cards:
        vec[rank_index(card)] += 0.25
    return vec


def encode_pegging_ranks(record, candidate):
    """One pegging decision -> a 181-length, suit-blind input vector.

    The same information as encode_pegging, in the same order, with every
    card reduced to its rank. Two candidates of the same rank get identical
    vectors, which is correct: they peg identically.
    """
    rank = lambda c: one_hot(rank_index(c), NUM_RANKS)
    return np.concatenate([
        encode_rank_counts(record["my_hand"]),
        rank(candidate),
        encode_rank_counts(seen_cards(record)),
        *_pile_blocks(record["pile"], rank, NUM_RANKS),
        *_pegging_context(record),
    ])


# Pegging for wins. What a point is worth depends on the score, and so does
# what is about to be counted: pone needing 10 with 12 in hand has already
# won unless the dealer pegs out first. The show points are my own four
# cards and the cut, so nothing here is hidden information - but the rank
# encoding alone cannot recover them, since it never says which of the cards
# I have seen are the ones I kept.
LADDER = 40             # beyond this, nobody gets there this round
TARGET_SCORE = 121
SCORE_FEATURE_SIZE = 3 * LADDER + 3
PEGGING_WIN_FEATURE_SIZE = PEGGING_RANK_FEATURE_SIZE + SCORE_FEATURE_SIZE   # 304


def ladder(n):
    """n points needed -> that many ones. Each step is its own input because
    win probability turns on exact distances, not a smooth function of them."""
    vec = np.zeros(LADDER, dtype=np.float32)
    vec[:max(0, n)] = 1.0
    return vec


def encode_score(mine, theirs, show):
    need, they_need = TARGET_SCORE - mine, TARGET_SCORE - theirs
    return np.concatenate([
        ladder(need),
        ladder(they_need),
        ladder(need - show),        # still needed if I peg nothing more
        np.array([need / TARGET_SCORE, they_need / TARGET_SCORE, show / 29],
                 dtype=np.float32),
    ])


def encode_pegging_win(record, candidate):
    """One pegging decision -> a 304-length vector: the suit-blind encoding,
    then the score and what my hand will count."""
    me = record["player"]
    kept = record["my_hand"] + [c for who, c in record["history"] if who == me]
    return np.concatenate([
        encode_pegging_ranks(record, candidate),
        encode_score(*record["scores"], score_hand(kept, record["cut"], False)),
    ])


# Input width -> encoder. A checkpoint records its first layer's width, so
# this tells any saved pegging model which encoding it was trained on.
PEGGING_ENCODERS = {
    PEGGING_FEATURE_SIZE: encode_pegging,
    PEGGING_RANK_FEATURE_SIZE: encode_pegging_ranks,
    PEGGING_WIN_FEATURE_SIZE: encode_pegging_win,
}

# names for the command line
PEGGING_FEATURE_SETS = {
    'cards': PEGGING_FEATURE_SIZE,
    'ranks': PEGGING_RANK_FEATURE_SIZE,
}


if __name__ == '__main__':
    kept = ['5_of_H', '5_of_S', '5_of_C', 'J_of_D']
    thrown = ['2_of_H', '9_of_C']
    vec = encode_split(kept, thrown)

    print(f'vector length         {len(vec)}')
    print(f'dtype                 {vec.dtype}')
    print(f'ones in kept block    {vec[:DECK_SIZE].sum()}  (want 4)')
    print(f'ones in thrown block  {vec[DECK_SIZE:].sum()}  (want 2)')

    # decode back, to prove the mapping round-trips
    back_kept = [DECK[i] for i in np.flatnonzero(vec[:DECK_SIZE])]
    back_thrown = [DECK[i] for i in np.flatnonzero(vec[DECK_SIZE:])]
    print(f'kept round-trips      {sorted(back_kept) == sorted(kept)}')
    print(f'thrown round-trips    {sorted(back_thrown) == sorted(thrown)}')
