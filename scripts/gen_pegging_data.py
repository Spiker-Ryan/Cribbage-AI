"""Stage 3 data generation: one row per pegging decision.

Unlike the discard labels, these cannot be computed - the value of playing a
card depends on how the rest of the round unfolds. So we play real games and
label each decision afterwards with what actually happened.

Two rules this file exists to enforce:

  Only log what the player can legally see. The engine knows both hands;
  a record that leaks the opponent's cards trains a model that cannot be
  used at inference.

  Score differentially. The label is (my pegging points from here on) minus
  (theirs). Logging only your own points teaches the model to take a quick
  fifteen while handing back a run of five.

Raw card strings go to disk, not feature vectors - the encoding will change
several times and regenerating is far more expensive than re-encoding.

Self-play (Stage 4). With the default pool, both players peg with the
current checkpoint and the data describes what happens between two competent
peggers. Batch one had
to come from random play - a model trained on it is excellent at beating
random opponents and has never seen a good one. Each pass through
generate -> train -> regenerate closes that gap.

Opponent pool. Pure self-play labels every decision with what it is worth
against the previous version, so each generation learns to exploit its
predecessor and gives back some general strength - v3 beat v2 by more than
it beat v1, while v2 beat v1 by more than v3 did. Giving each seat a policy
drawn from several past versions labels decisions by what they are worth
against the whole population instead.

    python3 -m scripts.gen_pegging_data --pool random     # Stage 3 bootstrap
    python3 -m scripts.gen_pegging_data --pool v3 --out data/raw/pegging_selfplay_v3.jsonl
    python3 -m scripts.gen_pegging_data --pool v1,v2,v3 --out data/raw/pegging_pool_v3.jsonl

Pool names are those cribbage.players.pegging_checkpoint understands.
"""
import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import torch

from cribbage.engine import CribbageGame, GameOver
from cribbage.players import (ROOT, NetPlayer, load_model, load_pegging_model,
                              pegging_checkpoint)

OUT_PATH = f'{ROOT}/data/raw/pegging_decisions.jsonl'
NUM_GAMES = 150_000
EPSILON = 0.1
GAMES_PER_TASK = 500


class LoggingPlayer:
    """Wraps another player and records every pegging decision it makes.

    The wrapper only ever sees what the engine hands its inner player, plus
    the shared round history - so it cannot leak hidden information even by
    accident.
    """

    def __init__(self, inner, idx, policy):
        self.inner = inner
        self.idx = idx
        self.policy = policy    # which pool member is playing - metadata, never a feature
        self.game = None        # set once the game object exists
        self.records = None     # swapped in per round, shared by both players
        self.hand = []          # my 4 kept cards, shrinking as I play
        self.thrown = []        # my 2 discards - I know these, opponent does not

    def choose_discard(self, hand, is_dealer, scores=None):
        thrown = self.inner.choose_discard(hand, is_dealer, scores)
        self.thrown = list(thrown)
        self.hand = [c for c in hand if c not in thrown]
        return thrown

    def choose_play(self, legal, state):
        card = self.inner.choose_play(legal, state)

        # state is exactly what the engine judged this player may see, so
        # copying it wholesale cannot leak anything. The extras are things
        # only this wrapper knows: the score at decision time (needed to
        # work out the label afterwards), my own discards, and what I chose.
        record = dict(state)
        record["scores_at"] = list(self.game.scores)    # stripped after labelling
        record["my_thrown"] = list(self.thrown)
        record["legal"] = list(legal)
        record["action"] = card
        record["policy"] = self.policy
        self.records.append(record)

        self.hand.remove(card)
        return card


def label_round(records, scores_before, scores_after):
    """Back-fill each decision with the points it led to.

    A decision's value is what happened from that moment to the end of the
    round's pegging, counted as my points minus the opponent's.
    """
    for r in records:
        me = r["player"]
        them = 1 - me
        # logged separately, not just as their difference: the net predicts
        # both, so a bad prediction can be traced to overvaluing offence or
        # to underestimating what the play hands over
        r["gain"] = scores_after[me] - r["scores_at"][me]
        r["give"] = scores_after[them] - r["scores_at"][them]
        r["label"] = r["gain"] - r["give"]
        del r["scores_at"]      # was only needed to compute the labels

    # score situation is legal information and matters near 121
    for r in records:
        r["my_score"] = scores_before[r["player"]]
        r["opp_score"] = scores_before[1 - r["player"]]


def play_logged_game(make_player):
    """One full game. Returns the labelled decisions from it.

    make_player() is called once per seat and returns (player, policy name).
    """
    inner0, policy0 = make_player()
    inner1, policy1 = make_player()
    p0 = LoggingPlayer(inner0, 0, policy0)
    p1 = LoggingPlayer(inner1, 1, policy1)

    game = CribbageGame(p0, p1)
    p0.game = p1.game = game
    game.dealer = random.randrange(2)

    out = []
    try:
        while not game.win:
            round_records = []
            p0.records = p1.records = round_records

            game.deal()
            game.collect_crib_cards()
            game.cut_card()

            before = list(game.scores)
            game.play_pegging()
            after = list(game.scores)

            label_round(round_records, before, after)
            out.extend(round_records)

            game.count_cards()
            game.dealer = 1 - game.dealer
    except GameOver:
        # The round in progress never finished, so its decisions have no
        # labels. Dropping them costs about one round in twelve and is far
        # cleaner than inventing a partial label.
        pass

    return out


# Worker state, loaded once per process rather than once per game.
_worker = {}


def _init_worker(pool, epsilon):
    # one thread per process: each pegging decision is a batch of at most
    # four rows, too small for torch's thread pool to pay for itself
    torch.set_num_threads(1)
    _worker['discard'] = load_model()
    _worker['pool'] = [(name, load_pegging_model(path) if path else None)
                       for name, path in pool]
    _worker['epsilon'] = epsilon


def _play_games(task):
    """Plays one block of games. Returns (games played, decisions as JSON lines)."""
    seed, n_games = task
    random.seed(seed)       # each block reproducible, and distinct from the others

    discard = _worker['discard']
    pool = _worker['pool']
    epsilon = _worker['epsilon']

    def make_player():
        # each seat draws its own policy, so every pairing in the pool occurs
        name, pegging = random.choice(pool)
        return NetPlayer(discard, pegging, epsilon=epsilon), name

    lines = []
    for _ in range(n_games):
        for record in play_logged_game(make_player):
            lines.append(json.dumps(record))
    return n_games, lines


def main():
    parser = argparse.ArgumentParser(description="Stage 3/4 pegging data generation")
    parser.add_argument('--pool', default='current',
                        help="comma-separated pegging policies, e.g. v1,v2,v3 (default: current)")
    parser.add_argument('--games', type=int, default=NUM_GAMES)
    parser.add_argument('--epsilon', type=float, default=EPSILON,
                        help="chance of a random play, for exploration (default: %(default)s)")
    parser.add_argument('--out', default=OUT_PATH)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    names = args.pool.split(',')
    pool = [(name, pegging_checkpoint(name)) for name in names]
    print(f"pool: {', '.join(names)}   epsilon {args.epsilon}   {args.games:,} games")

    tasks = []
    for i, start in enumerate(range(0, args.games, GAMES_PER_TASK)):
        n = min(GAMES_PER_TASK, args.games - start)
        tasks.append((args.seed * 1_000_000 + i, n))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = games = 0
    with open(out, 'w') as f, Pool(initializer=_init_worker,
                                   initargs=(pool, args.epsilon)) as workers:
        # unordered: blocks finish at different speeds, and row order does
        # not matter since training shuffles
        for n, lines in workers.imap_unordered(_play_games, tasks):
            f.write('\n'.join(lines) + '\n')
            rows += len(lines)
            games += n
            if games % 10_000 < GAMES_PER_TASK:
                print(f"{games:,}/{args.games:,} games ({games / args.games:.0%}), "
                      f"{rows:,} decisions", flush=True)

    print(f"done: {rows:,} decisions from {args.games:,} games -> {out}")


if __name__ == '__main__':
    main()
