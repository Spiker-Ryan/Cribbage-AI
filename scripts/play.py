"""Play cribbage against the agent, in the terminal.

    python3 -m scripts.play                 # you against the simulating player
    python3 -m scripts.play --level net     # quicker and a little weaker
    python3 -m scripts.play --level random  # warm-up

Cards are typed as they are shown: 5S, 10H, JD. Capitals do not matter.
"""
import argparse

from cribbage import scoring
from cribbage.engine import CribbageGame
from cribbage.players import NetPlayer, RandomPlayer, load_model, load_pegging_model
from cribbage.search import SearchPlayer

SUITS = {"S": "\u2660", "H": "\u2665", "D": "\u2666", "C": "\u2663"}
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
YOU, AGENT = 0, 1


def show(cards, order=True):
    if order:
        cards = sorted(cards, key=lambda c: RANKS.index(c.split("_")[0]))
    return "  ".join(c.split("_of_")[0] + SUITS[c[-1]] for c in cards) or "-"


def read_cards(prompt, options, n):
    """Asks until it gets n different cards from options."""
    names = {c.replace("_of_", ""): c for c in options}
    while True:
        typed = input(prompt).upper().replace(",", " ").split()
        for suit, sign in SUITS.items():
            typed = [t.replace(sign, suit) for t in typed]
        if len(typed) == n == len(set(typed)) and all(t in names for t in typed):
            return [names[t] for t in typed]
        print(f"    type {n} of: {' '.join(names)}")


class Human:
    def choose_discard(self, hand, is_dealer, scores):
        print(f"\nYou {scores[0]}, them {scores[1]}.   "
              f"{'Your' if is_dealer else 'Their'} deal and crib.   Your hand:  {show(hand)}")
        return read_cards("  throw two: ", hand, 2)

    def choose_play(self, legal, state):
        print(f"  count {state['count']:>2}   your cards:  {show(state['my_hand'])}")
        if len(legal) == 1:
            print(f"  you can only play {show(legal)}")
            return legal[0]
        return read_cards("  play: ", legal, 1)[0]


class Narrated:
    """Passes everything through to the agent and says what it played."""

    def __init__(self, player):
        self.player, self.choose_discard = player, player.choose_discard

    def choose_play(self, legal, state):
        card = self.player.choose_play(legal, state)
        print(f"  count {state['count']:>2}   they play {show([card])}")
        return card


class Table(CribbageGame):
    """The engine, reading the score out as it goes."""

    def award(self, player_idx, points):
        if points:
            who = "you" if player_idx == YOU else "they"
            after = [s + points * (i == player_idx) for i, s in enumerate(self.scores)]
            print(f"      {who} take {points}   (you {after[YOU]}, them {after[AGENT]})")
        super().award(player_idx, points)

    def cut_card(self):
        # drawn inside, where his heels may end the game
        try:
            super().cut_card()
        finally:
            print(f"  cut:  {show([self.cut])}")

    def count_cards(self):
        print(f"\n  counting, cut {show([self.cut])}")
        for who in (1 - self.dealer, self.dealer):
            print(f"    {'yours' if who == YOU else 'theirs'}:  {show(self.hands[who])}")
            self.award(who, scoring.score_hand(self.hands[who], self.cut, False))
        print(f"    {'your' if self.dealer == YOU else 'their'} crib:  {show(self.crib)}")
        self.award(self.dealer, scoring.score_hand(self.crib, self.cut, True))


def main():
    parser = argparse.ArgumentParser(description="Play cribbage against the agent")
    parser.add_argument('--level', choices=('search', 'net', 'random'), default='search')
    args = parser.parse_args()

    if args.level == 'random':
        agent = RandomPlayer()
    elif args.level == 'net':
        agent = NetPlayer(load_model(), load_pegging_model())
    else:
        agent = SearchPlayer(hands=128)

    game = Table(Human(), Narrated(agent))
    print("First to 121. Ctrl-C to stop.")
    try:
        winner = game.play_game()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
        return
    you, them = game.scores
    print(f"\n{'You win' if winner == YOU else 'They win'}, {max(you, them)} to {min(you, them)}.")


if __name__ == '__main__':
    main()
