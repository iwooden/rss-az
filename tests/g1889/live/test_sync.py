"""A position loaded from Ruby's snapshot, as live play does before each move, is to
the network the one it would have met by playing the game: the same inputs, legal
moves, and player to act. So it is for games between people, and under a checkpoint's
engine options for games as training plays them."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest

import g1889.actions as A
import g1889.constants as K
from g1889.state import GameState
from games import get_game
from games.g1889_starts import engine_options
from nn import get_model_input_spec
from train.config import TrainingConfig

from tests.g1889.replay import harness
from tests.g1889.replay.extracts import load_fixture_extract, load_scraped_extract
from tests.g1889.replay.test_selfplay_export import random_game
from utils_18xx.g1889_live import G1889LiveEngine, load_position
from utils_18xx.g1889_ruby import RubyEngine
from utils_18xx.g1889_selfplay_log import PlayedGame, compose, only_dr_or_mf_besides_pass, redrive

MAX_PLAYERS = 5
HUMAN_GAMES = sorted((Path(__file__).parents[1] / "games/data").glob("*.json"))
CONFIG = TrainingConfig(
    game="1889", num_players=0, min_players=3, max_players=MAX_PLAYERS, model_path="nn/transformer-1889-v2.py",
    track_offers=True, planning_inputs=True, lay_distances=True,
)
TRAINED = replace(  # as the v3 networks are
    CONFIG, private_sale_same_president=True, train_sale_same_president=True, auction_pass_limit=3,
    auction_no_self_raise=True, auction_minimum_bids=True, train_price_keep_one=True, no_voluntary_bankruptcy=True,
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


def check_trained_game(played: PlayedGame) -> int:
    """Write the game, played under training's options, as 18xx.games' log: at every
    decision that Ruby waits for, live play shows the network the same inputs and moves."""
    fill, spec, options = get_game(TRAINED).fill_inputs, get_model_input_spec(TRAINED), engine_options(TRAINED)
    assert fill is not None
    log, notes = compose(played, created_at=1)
    assert not notes, "the log is in another order than the game"
    assert log["players"][0]["id"] == 1, "the log lists the players from the first, which must be seat 0"
    log = {**log, "status": "active", "result": {}}
    trained = [event for event in redrive(played)[0] if event.searched is not None]
    before = [k for k, action in enumerate(log["actions"]) if action["type"] == "message"]  # one for each decision
    assert len(before) == len(trained)

    def seen_by_network(view):
        ids, inputs = np.empty(K.MAX_ACTION_SIZE, np.uint16), np.empty(spec.input_size, np.float32)
        count = A.enumerate_policy_actions_py(view, ids)
        fill(view, inputs, max_players=MAX_PLAYERS, **spec.fill_options)
        return ids[:count].tolist(), inputs

    def in_training(row):
        view = GameState.from_array(row.copy(), played.num_players, max_players=MAX_PLAYERS)
        for name, value in options.items():
            setattr(view, name, value)
        return view

    ruby = RubyEngine()
    engine = G1889LiveEngine(TRAINED, cast(Any, None), ruby)
    at = seen = 0

    def take():
        nonlocal at
        at += 1
        return trained[at - 1].action

    def pass_skipped_turn() -> bool:
        """Pass over the decision if Ruby skips its turn, and with it MF's choice of a tile."""
        skipped = trained[at].phase == K.DPHASE_STOCK and only_dr_or_mf_besides_pass(in_training(trained[at].row))
        if skipped and take() == K.STOCK_MF:
            take()
        return skipped

    def decide(state, synced, *_):
        """Check the decision, and take the game's move."""
        nonlocal seen
        ids, inputs = seen_by_network(engine._seen(state, synced["state"]["game"]["pass_payouts"][1]))
        if len(ids) == 1:  # training's driver makes it by itself
            return ids[0]
        event = trained[at]
        wanted_ids, wanted = seen_by_network(in_training(event.row))
        where = f"decision {at}, {K.DecisionPhase(event.phase).name}"
        assert ids == wanted_ids and np.flatnonzero(inputs != wanted).tolist() == [], where
        seen += 1
        return take()

    # ``_sooner`` would reorder the game's moves.
    with patch.object(engine, "_decide", decide), patch.object(engine, "_sooner", lambda *_: None):
        while at < len(trained):
            if not pass_skipped_turn():
                synced = engine._sync({**log, "actions": log["actions"][:before[at]]})
                engine._plan(engine._load(synced), synced, None)
    ruby.close()
    return seen


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("ruby") is None, reason="requires ruby")
@pytest.mark.parametrize("num_players, seed", [(3, 20), (4, 113), (5, 2)])  # payouts after a round of passes in two
def test_the_network_sees_what_training_shows_it(num_players, seed):
    assert check_trained_game(random_game(num_players, seed, TRAINED)) > 150
