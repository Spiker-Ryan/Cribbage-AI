"""Player implementations.

Anything with choose_discard() and choose_play() is a player. The engine
never cares which is which.

    choose_discard(hand, is_dealer, scores) -> the 2 cards to throw to the
                                               crib. scores is mine, theirs
    choose_play(legal, state)       -> one card from legal

`state` carries only what the acting player may legally see: their own
remaining cards, the cut, the count, the current pile, the round history,
and whether they deal. Never the opponent's hand.
"""
import itertools
import random
from pathlib import Path

import numpy as np
import torch

from ml.features import encode_split, PEGGING_ENCODERS, PEGGING_WIN_FEATURE_SIZE
from ml.models import DiscardCribNet, PeggingNet

ROOT = '/Users/ryanwilliams/Coding/Cribbage AI'
CHECKPOINT = f'{ROOT}/checkpoints/discard_crib_net_epoch12.pt'
PEGGING_CHECKPOINT = f'{ROOT}/checkpoints/pegging_net.pt'


class RandomPlayer:
    """Uniform random. The baseline every other player has to beat."""

    def choose_discard(self, hand, is_dealer, scores=None):
        return random.sample(hand, 2)

    def choose_play(self, legal, state):
        return random.choice(legal)


def load_model(path=CHECKPOINT):
    model = DiscardCribNet()
    model.load_state_dict(torch.load(path))
    model.eval()
    return model


def load_pegging_model(path=PEGGING_CHECKPOINT):
    """Builds the net to fit the checkpoint. Its first layer's width says
    which encoding it was trained on, so old card-encoded checkpoints and
    suit-blind ones load the same way."""
    state = torch.load(path)
    model = PeggingNet(input_size=state['fc1.weight'].shape[1])
    model.load_state_dict(state)
    model.eval()
    return model


def load_score_blind(path):
    """A pegging net for work that replays one round from many scores, which
    only holds if the net would have played it the same way from each."""
    model = load_pegging_model(path)
    if model.fc1.in_features == PEGGING_WIN_FEATURE_SIZE:
        raise ValueError(f"{path} reads the score; this needs a net that does not")
    return model


def pegging_checkpoint(name):
    """A pegging policy name -> its checkpoint path, or None for random.

    'random' is random pegging, 'current' is checkpoints/pegging_net.pt, a
    version tag like 'v2' is checkpoints/pegging_net_v2.pt, and anything
    else is taken as a path.
    """
    if name == 'random':
        return None
    if name == 'current':
        return PEGGING_CHECKPOINT
    if Path(name).exists():
        return name
    path = f'{ROOT}/checkpoints/pegging_net_{name}.pt'
    if not Path(path).exists():
        raise FileNotFoundError(f"no checkpoint for {name!r} (looked for {path})")
    return path


class NetPlayer:
    """Discards with the Stage 1b model. Pegs with the Stage 3 model if one
    is supplied, otherwise at random.

    Random pegging is the bootstrap that generated Stage 3's first batch of
    training data, so leaving pegging_model=None reproduces that behaviour.

    Pass shared models when creating many of these. Loading a checkpoint
    costs far more than playing a game, so a generation run that builds one
    per player per game spends nearly all its time on disk.
    """

    def __init__(self, model=None, pegging_model=None, epsilon=0.0):
        self.model = load_model() if model is None else model
        self.pegging_model = pegging_model
        # the encoding the pegging model was trained on, read off its width
        if pegging_model is not None:
            self.encode = PEGGING_ENCODERS[pegging_model.fc1.in_features]
        self.epsilon = epsilon
        self.thrown = []            # my own discards - I saw them, they did not

    def choose_play(self, legal, state):
        # Exploration. A deterministic argmax plays the same card in the same
        # spot every time, so a self-play dataset ends up with thousands of
        # examples of the move the model already likes and none at all of the
        # alternatives - and the next generation inherits its predecessor's
        # mistakes with no evidence to overturn them. Playing at random some
        # of the time puts those alternatives in the data with real outcomes
        # attached.
        #
        # Off by default: generation wants it on, evaluation wants it off so
        # head-to-head results stay deterministic and comparable.
        if self.pegging_model is None or random.random() < self.epsilon:
            return random.choice(legal)

        # the encoders want the two cards I threw as part of what I have
        # seen; the engine cannot supply those without leaking them to the
        # other player, so I remember them myself
        record = dict(state, my_thrown=self.thrown)

        batch = np.array([self.encode(record, c) for c in legal],
                         dtype=np.float32)
        with torch.no_grad():
            out = self.pegging_model(torch.from_numpy(batch))
            values = PeggingNet.differential(out).numpy()

        return legal[int(np.argmax(values))]

    def choose_discard(self, hand, is_dealer, scores=None):
        splits = [(list(kept), [c for c in hand if c not in kept])
                  for kept in itertools.combinations(hand, 4)]

        batch = np.array([encode_split(kept, thrown) for kept, thrown in splits],
                         dtype=np.float32)
        with torch.no_grad():
            out = self.model(torch.from_numpy(batch)).numpy()

        # the crib is yours when you deal and theirs otherwise - a rule the
        # network was deliberately not asked to learn, so it cannot get the
        # sign backwards
        sign = 1 if is_dealer else -1
        totals = out[:, 0] + sign * out[:, 1]

        # the engine wants the cards thrown away, not the ones kept
        thrown = splits[int(np.argmax(totals))][1]
        self.thrown = list(thrown)      # remembered for pegging inference
        return thrown
