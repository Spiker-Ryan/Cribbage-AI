"""The terminal game, played through by typing cards at it.

    python3 -m pytest
"""
import random

from cribbage.players import RandomPlayer
from scripts import play


def test_a_whole_game_by_typing(monkeypatch, capsys):
    """Reads the cards off the screen like a person would, makes typing
    mistakes, and never sees the other hand before it is counted."""
    said = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: said.append(" ".join(map(str, a))))
    wrong = iter([True, False] * 10_000)

    def typed(prompt):
        if next(wrong):
            return "2X 99Q"
        options = next(line for line in reversed(said) if "type" in line).split("of: ")[1].split()
        return " ".join(random.sample(options, 2 if "throw" in prompt else 1)).lower()

    monkeypatch.setattr("builtins.input", typed)
    random.seed(3)
    game = play.Table(play.Human(), play.Narrated(RandomPlayer()), rng=random.Random(3))
    winner = game.play_game()
    assert game.scores[winner] >= 121
    # the engine's score is the one read out
    last = [line for line in said if "take" in line][-1]
    assert f"(you {game.scores[0]}, them {game.scores[1]})" in last


def test_counting_matches_the_engine(monkeypatch):
    """Table counts hands itself so it can show them; the points must not move."""
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)
    from cribbage.engine import CribbageGame
    for seed in range(40):
        ends = []
        for kind in (CribbageGame, play.Table):
            random.seed(seed)
            game = kind(RandomPlayer(), RandomPlayer(), rng=random.Random(seed))
            ends.append((game.play_game(), game.scores))
        assert ends[0] == ends[1]
