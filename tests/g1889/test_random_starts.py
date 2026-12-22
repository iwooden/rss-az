"""Random start positions (``utils_18xx/g1889_random_starts.py``): a small build, the same with any worker count,
and the checked-in files."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

import g1889.constants as K
from g1889.entities.corp import CORPS
from g1889.entities.phase import PHASE
from g1889.entities.turn import TURN
from g1889.state import GameState
from games import RELATION_RECORD_WIDTH
from games.g1889_starts import StartPositions, engine_options, load_start_positions, save_start_positions
from utils_18xx.g1889_random_starts import CONFIG, GAME, MAX_PLAYERS, ROOT, build

from tests.g1889.phases.conftest import assert_invariants

DATA = Path(__file__).resolve().parents[2] / "g1889" / "data"
SR1, OR1, SR2 = (K.ROUND_STOCK, 1), (K.ROUND_OPERATING, 1), (K.ROUND_STOCK, 2)
PLACES = {"sr1": {SR1}, "econ": {OR1, SR2}}  # the rounds, and their numbers, that each file promises
SIZE = dict(auctions=60, sr1_rows=12, stock_rounds=2, econ_rows=5)


@pytest.fixture(scope="module")
def built() -> dict[str, StartPositions]:
    return build(**SIZE, workers=1)


def _check(name: str, positions: StartPositions, sample: np.ndarray) -> None:
    """Each sampled row is a choice at its file's rounds, sound and with fresh caches, as its columns describe it."""
    actions = np.empty(GAME.policy.max_action_size, np.uint16)
    records = np.empty((GAME.max_relation_edges, RELATION_RECORD_WIDTH), np.uint8)
    for i in sample.tolist():
        players, row = int(positions.num_players[i]), positions.rows[i]
        assert_invariants(GameState.from_array(row.copy(), players, max_players=MAX_PLAYERS), f"{name} {i}")
        state = GAME.scratch_state(ROOT, row.copy())
        assert GAME.enumerate_policy_actions(state, actions) >= 2, i
        assert (TURN.round(state), TURN.turn(state)) in PLACES[name], i
        assert (TURN.num_players(state), PHASE.current(state), GAME.decision_phase(state), TURN.round(state)) == (
            players, positions.game_phase[i], positions.decision_phase[i], positions.round_type[i]), i
        floated = sum(corp.floated(state) for corp in CORPS)
        if name == "sr1":
            assert GAME.decision_phase(state) == K.DPHASE_STOCK and not floated, i
        else:
            assert floated and (TURN.round(state) == K.ROUND_STOCK or TURN.or_num(state) == 1), i
        GAME.fill_relations_sparse(state, records, MAX_PLAYERS)
        assert np.array_equal(state._array, row), f"{name} {i}: extraction changed the row"


@pytest.mark.parametrize("name", ["sr1", "econ"])
def test_a_small_build(name, built, tmp_path):
    positions = built[name]
    count = {"sr1": 3 * SIZE["sr1_rows"], "econ": 3 * 2 * SIZE["econ_rows"]}[name]
    assert len(np.unique(positions.rows, axis=0)) == len(positions.rows) == count
    assert np.bincount(positions.num_players).tolist() == [0, 0, 0, count // 3, count // 3, count // 3]
    _check(name, positions, np.arange(count))
    save_start_positions(tmp_path / "starts.npz", positions)
    loaded = load_start_positions(tmp_path / "starts.npz", MAX_PLAYERS, engine_options(CONFIG))
    for field in fields(StartPositions):
        assert np.array_equal(getattr(loaded, field.name), getattr(positions, field.name)), field.name


def test_the_worker_count_does_not_matter(built):
    parallel = build(**SIZE, workers=2)
    for name, positions in built.items():
        for field in fields(StartPositions):
            assert np.array_equal(getattr(parallel[name], field.name), getattr(positions, field.name)), field.name


@pytest.mark.parametrize("name", ["sr1", "econ"])
def test_the_checked_in_files(name):
    positions = load_start_positions(DATA / f"random_starts_{name}.npz", MAX_PLAYERS, engine_options(CONFIG))
    _check(name, positions, np.random.default_rng(0).choice(len(positions.rows), 300, replace=False))
