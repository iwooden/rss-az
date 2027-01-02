"""A position loaded from Ruby's snapshot, as live play does before each move, is to
the network the one it would have met by playing the game: the same inputs, legal
moves, and player to act."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import g1889.actions as A
import g1889.constants as K
from games import get_game
from nn import get_model_input_spec
from train.config import TrainingConfig

from tests.g1889.replay import harness
from tests.g1889.replay.extracts import load_fixture_extract, load_scraped_extract
from utils_18xx.g1889_live import load_position

MAX_PLAYERS = 5
HUMAN_GAMES = sorted((Path(__file__).parents[1] / "games/data").glob("*.json"))
CONFIG = TrainingConfig(
    game="1889", num_players=0, min_players=3, max_players=MAX_PLAYERS, model_path="nn/transformer-1889-v2.py",
    track_offers=True, planning_inputs=True, lay_distances=True,
)


def check_positions(label, extract, monkeypatch) -> int:
    """Replay the game through our engine, loading every position that agrees with Ruby's."""
    game, spec = get_game(CONFIG), get_model_input_spec(CONFIG)
    fill = game.fill_inputs
    assert fill is not None
    compare, seen = harness.compare, []

    def seen_by_network(state):
        ids, inputs = np.empty(K.MAX_ACTION_SIZE, np.uint16), np.empty(spec.input_size, np.float32)
        count = A.enumerate_legal_actions_py(state, ids)
        fill(state, inputs, max_players=MAX_PLAYERS, **spec.fill_options)
        return A.get_decision_phase_py(state), game.active_player(state), ids[:count].tolist(), inputs

    def check(state, snap):
        differences = compare(state, snap)
        if not differences and A.get_decision_phase_py(state) >= 0:
            (phase, player, ids, inputs), loaded = seen_by_network(state), seen_by_network(load_position(snap, MAX_PLAYERS))
            where = f"{label}, turn {snap['game']['turn']}, {snap['game']['step']}"
            assert (phase, player, ids) == loaded[:3], where
            assert np.flatnonzero(inputs != loaded[3]).tolist() == [], where
            seen.append(snap)
        return differences

    monkeypatch.setattr(harness, "compare", check)
    monkeypatch.setattr(harness, "new_game", lambda extract, new=harness.new_game: new(extract, MAX_PLAYERS))
    progress = harness.replay_extract(label, extract)
    assert progress.stop is None, str(progress)
    return len(seen)


@pytest.mark.parametrize("fixture", ["314", "962"])
def test_the_network_sees_the_game_it_would_have_played(fixture, monkeypatch):
    assert check_positions(fixture, load_fixture_extract(fixture), monkeypatch) > 200


@pytest.mark.slow
@pytest.mark.parametrize("path", HUMAN_GAMES[:3], ids=lambda path: path.stem)
def test_the_network_sees_a_human_game_as_if_it_had_played_it(path, monkeypatch):
    assert check_positions(path.stem, load_scraped_extract(path), monkeypatch) > 200
