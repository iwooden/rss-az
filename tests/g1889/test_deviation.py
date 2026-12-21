"""The deviation test (``utils_18xx/g1889_deviation.py``): its positions are where withholding,
and only withholding, buys the next train; its branches play out from them untouched;
and ``play`` resumes, with ``report`` pairing the branches by position."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
import torch

import g1889.actions as A
import g1889.constants as K
import g1889.data.tables as D
from g1889.driver import DRIVER, STATUS_GAME_OVER
from g1889.entities.bank import BANK
from g1889.entities.trains import TRAINS
from g1889.entities.turn import TURN
from g1889.routes.solver import max_route_revenue
from g1889.state import GameState
from games import get_game
from mcts.evaluator import NNEvaluator
from mcts.search import StatePool
from nn import create_model, get_model_input_spec
from train.checkpoint import save_checkpoint
from train.config import TrainingConfig
from utils_18xx.g1889_deviation import (
    BRANCHES,
    HUMAN_GAMES,
    Position,
    _apply_choice,
    branch_state,
    continuation_config,
    continue_game,
    find_positions,
    finance,
    finance_target,
    human_positions,
    load_buffer,
    main,
    paired,
    position_state,
    read_results,
    save_positions,
    summarize,
)

from tests.g1889.phases.test_random_playouts import _choose

MAX_PLAYERS = 5
CONFIG = TrainingConfig(
    game="1889", model_path="nn/transformer-1889.py", num_players=0, min_players=3, max_players=MAX_PLAYERS,
    d_model=32, num_heads=4, num_layers=1, num_simulations=2, search_batch_size=2, num_workers=0,
    zero_sum_values=True, private_sale_same_president=True, train_sale_same_president=True,
    auction_pass_payout_cap=1,
)
GAME = get_game(CONFIG)
# Random playouts with a finance position each, and one without.
GAMES = [(3, 23), (4, 8), (5, 1), (5, 6), (3, 0)]
# Scraped human games with a finance position each (sorted), and one without.
HUMAN_SAMPLE = ["261815", "261856", "262813", "263277"]


def random_rows(num_players: int, seed: int) -> list[np.ndarray]:
    """The rows of a random playout's decisions, as a buffer holds them."""
    rng, state = np.random.default_rng(seed), GAME.new_game(num_players, MAX_PLAYERS, seed)
    rows = []
    while True:
        rows.append(state._array.copy())
        if DRIVER.apply_action(state, _choose(state, rng, True)) == STATUS_GAME_OVER:
            return rows


@pytest.fixture(scope="module")
def buffer() -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """The games' rows in write order, after the tail of a game the ring overwrote; and
    each game's rows, as (start, end)."""
    games = [random_rows(*key) for key in GAMES]
    first = next(i for i, row in enumerate(games[0])
                 if finance_target(GameState.from_array(row, GAMES[0][0], max_players=MAX_PLAYERS)))
    tail = games[0][first:]  # starts at a finance position, but not at a game's start
    rows, counts, spans = list(tail), [GAMES[0][0]] * len(tail), []
    for (num_players, _), game_rows in zip(GAMES, games):
        spans.append((len(rows), len(rows) + len(game_rows)))
        rows += game_rows
        counts += [num_players] * len(game_rows)
    return np.stack(rows), np.array(counts, dtype=np.int8), spans


@pytest.fixture(scope="module")
def positions(buffer):
    states, counts, _ = buffer
    return find_positions(GAME, states, counts, MAX_PLAYERS, per_cell=10, rng=np.random.default_rng(0))


ROOT = GAME.new_game(MAX_PLAYERS, MAX_PLAYERS, 0)


def assert_only_withholding_buys_the_train(p):
    """Paying out leaves the corp no depot purchase; ``finance`` buys the train from the
    depot, and its withhold leaves the bank whole."""
    paid = position_state(GAME, ROOT, p)
    _apply_choice(GAME, paid, K.DPHASE_DIVIDEND, lambda info: info.type == A.ACTION_PAYOUT)
    if GAME.decision_phase(paid) == K.DPHASE_BUY_TRAIN and TURN.operating_corp(paid) == p.corp:
        actions = np.empty(GAME.policy.max_action_size, dtype=np.uint16)
        kinds = {A.decode_action_py(K.DPHASE_BUY_TRAIN, int(a)).type
                 for a in actions[:GAME.enumerate_policy_actions(paid, actions)]}
        assert A.ACTION_BUY_DEPOT_TRAIN not in kinds
    financed = position_state(GAME, ROOT, p)
    depot = TRAINS.depot(financed, p.train)
    finance(GAME, financed, p)  # asserts the corp holds one more of the train
    assert TRAINS.depot(financed, p.train) == depot - 1
    assert not BANK.broken(financed)  # the withhold left the game's end open


def test_positions_are_dividends_where_only_withholding_buys_the_train(buffer, positions):
    _, _, spans = buffer
    assert min(p.buffer_row for p in positions) >= spans[0][0]  # none from the overwritten tail
    games = [next(g for g, (start, end) in enumerate(spans) if start <= p.buffer_row < end) for p in positions]
    assert len(positions) == len(set(games)) == 4  # one a game; none in the game without
    for p, g in zip(positions, games):
        assert p.decisions_left == spans[g][1] - p.buffer_row
        assert_only_withholding_buys_the_train(p)


def test_human_positions_are_the_same_and_play_out(tmp_path):
    """From Ruby's snapshots: one a game, at the engine's best revenue, and playable to the end."""
    for stem in HUMAN_SAMPLE:
        shutil.copy(HUMAN_GAMES / f"{stem}.json", tmp_path)
    human = human_positions(tmp_path, MAX_PLAYERS, per_cell=10, rng=np.random.default_rng(0))
    assert sorted(p.source.split()[0] for p in human) == HUMAN_SAMPLE[:3]  # the last game has none
    for p in human:
        state = position_state(GAME, ROOT, p)
        assert p.revenue == TURN.route_revenue(state) == max_route_revenue(state, p.corp)
        assert_only_withholding_buys_the_train(p)
    torch.manual_seed(0)
    evaluator = NNEvaluator(GAME, create_model(CONFIG), torch.device("cpu"), num_players=MAX_PLAYERS,
                            terminal_rank_weight=CONFIG.terminal_blend, input_spec=get_model_input_spec(CONFIG))
    config = continuation_config(CONFIG)
    result = continue_game(GAME, evaluator, config, config.compute_epoch_config(0), position_state(GAME, ROOT, human[0]),
                           3, StatePool(GAME, 2 * (CONFIG.max_simulations + 1), GAME.state_size(MAX_PLAYERS)))
    assert result["started_at_start"] and len(result["net_worths"]) == human[0].num_players


@pytest.mark.slow
def test_a_branch_plays_to_the_end_and_leaves_its_start_alone(positions):
    torch.manual_seed(0)
    evaluator = NNEvaluator(GAME, create_model(CONFIG), torch.device("cpu"), num_players=MAX_PLAYERS,
                            terminal_rank_weight=CONFIG.terminal_blend, input_spec=get_model_input_spec(CONFIG))
    config = continuation_config(CONFIG)
    epoch_config = config.compute_epoch_config(0)
    pool = StatePool(GAME, 2 * (CONFIG.max_simulations + 1), GAME.state_size(MAX_PLAYERS))
    p = positions[0]
    position = position_state(GAME, ROOT, p)
    for branch in BRANCHES:
        start = branch_state(GAME, ROOT, p, branch)
        assert (start.private_sale_same_president, start.train_sale_same_president, start.auction_pass_payout_cap) \
            == (True, True, 1)
        before = start._array.copy()
        first = continue_game(GAME, evaluator, config, epoch_config, start, 7, pool, position)
        assert np.array_equal(start._array, before)
        assert continue_game(GAME, evaluator, config, epoch_config, start, 7, pool, position) == first
        assert first["started_at_start"]
        assert len(first["net_worths"]) == p.num_players and abs(sum(first["values"])) < 1e-3
        assert min(first["trains_after"].values()) >= 0
        if branch == "model":  # its first decision is the position's
            assert first["first_phase"] == "DPHASE_DIVIDEND"
        else:  # counted from the position, its own purchase is one more than from its start
            name = D.TRAIN_NAMES[p.train]
            from_start = continue_game(GAME, evaluator, config, epoch_config, start, 7, pool)
            assert first["trains_after"][name] == from_start["trains_after"][name] + 1
            assert first["ors_left"] >= from_start["ors_left"]


@pytest.mark.slow
def test_play_resumes_and_the_report_pairs_branches_by_position(tmp_path, positions):
    torch.manual_seed(0)
    checkpoint = tmp_path / "checkpoint_epoch_0001.pt"
    save_checkpoint(checkpoint, 0, create_model(CONFIG), {}, CONFIG, {}, {})
    positions_path, results = tmp_path / "positions.json", tmp_path / "results.jsonl"
    save_positions(positions_path, positions[:2], {})
    args = ["play", "--checkpoint", str(checkpoint), "--positions", str(positions_path), "--results", str(results),
            "--continuations", "2", "--deep", "2", "--device", "cpu"]
    main(args)
    lines = read_results(results)
    assert sorted((r["position"], r["kind"], r["k"]) for r in lines) == sorted(
        [(p.id, "readout", 0) for p in positions[:2]]
        + [(p.id, b, k) for p in positions[:2] for b in BRANCHES for k in range(2)])
    with results.open("a") as out:
        out.write('{"position": 0, "ki')  # a write cut off by a kill
    main(args)
    assert read_results(results) == lines  # nothing left to run, and the cut line gone

    rows = paired(positions[:2], lines)
    for row, p in zip(rows, positions[:2]):
        def mean(branch):
            return np.mean([r["values"][p.president] for r in lines if r["position"] == p.id and r["kind"] == branch])
        assert row["d_value"] == pytest.approx(mean("finance") - mean("model"))
        readout = next(r for r in lines if r["position"] == p.id and r["kind"] == "readout")
        assert row["predicted_deep"] == pytest.approx(readout["deep"]["finance"] - readout["deep"]["root"])
    assert paired(positions[:2], [r for r in lines if not (r["position"] == positions[0].id and r["kind"] == "finance")]) \
        == rows[1:]
    one_seed = paired(positions[:1], [r for r in lines if not (r["kind"] == "finance" and r["k"] == 1)])[0]
    p = positions[0]
    def value(branch, k):
        return next(r for r in lines if r["position"] == p.id and r["kind"] == branch and r["k"] == k)["values"][p.president]
    assert one_seed["continuations"] == 1
    assert one_seed["d_value"] == pytest.approx(value("finance", 0) - value("model", 0))  # pairs by seed
    with pytest.raises(ValueError, match="another positions file"):
        paired([replace(p, buffer_row=p.buffer_row + 1)], lines)
    summary = summarize(rows, resamples=200)
    mean, low, high = summary["groups"]["all"]["d_value"]
    assert low <= mean <= high and mean == pytest.approx(np.mean([r["d_value"] for r in rows]))
    main(["report", "--positions", str(positions_path), "--results", str(results), "--json", str(tmp_path / "s.json")])
    assert json.loads((tmp_path / "s.json").read_text())["summary"]["groups"]["all"]["positions"] == 2


def test_find_positions_splits_by_game_ids_preserving_human_started_games(tmp_path):
    """Human-started games lack an auction opening; ``game_ids.npy`` keeps them separate
    from the preceding opening game instead of merging their slices."""
    opening = random_rows(*GAMES[0])  # 3p game with a finance position
    first = next(
        i for i, row in enumerate(opening)
        if finance_target(GameState.from_array(row, GAMES[0][0], max_players=MAX_PLAYERS))
    )
    started = opening[first:]  # mid-game start (no auction opening row)
    states = np.stack(opening + started)
    counts = np.full(len(states), GAMES[0][0], dtype=np.int8)
    game_ids = np.array([0] * len(opening) + [1] * len(started), dtype=np.int32)

    # Save as a real buffer directory and reload via load_buffer.
    buf_dir = tmp_path / "buf"
    buf_dir.mkdir()
    (buf_dir / "metadata.json").write_text(json.dumps({
        "game": "1889", "size": len(states), "index": len(states),
        "capacity": len(states) + 10, "max_players": MAX_PLAYERS,
    }))
    np.save(buf_dir / "states.npy", states)
    np.save(buf_dir / "player_counts.npy", counts)
    np.save(buf_dir / "game_ids.npy", game_ids)

    loaded_states, loaded_counts, max_p, loaded_ids = load_buffer(buf_dir)
    assert loaded_ids is not None and np.array_equal(loaded_ids, game_ids)
    found = find_positions(
        GAME, loaded_states, loaded_counts, max_p, per_cell=10,
        rng=np.random.default_rng(0), game_ids=loaded_ids,
    )
    assert len(found) == 2  # one position from the opening game, one from the started game
    assert found[0].buffer_row < len(opening)
    assert found[0].decisions_left == len(opening) - found[0].buffer_row
    assert found[1].buffer_row >= len(opening)
    assert found[1].decisions_left == len(states) - found[1].buffer_row

    # Legacy buffer without game_ids.npy (or all -1) falls back cleanly to game_start_rows.
    (buf_dir / "game_ids.npy").unlink()
    _, _, _, missing_ids = load_buffer(buf_dir)
    assert missing_ids is None
    np.save(buf_dir / "game_ids.npy", np.full(len(states), -1, dtype=np.int32))
    _, _, _, unknown_ids = load_buffer(buf_dir)
    assert unknown_ids is None


def test_paired_deduplicates_results_and_awards_fractional_win_share_on_ties():
    pos = Position(
        id=0, num_players=3, phase="4", corp=0, president=0, cash=0, revenue=100,
        train=2, price=300, decisions_left=10, buffer_row=42, row=[],
    )

    def rec(kind: str, k: int, nw: list[int], val: float) -> dict[str, object]:
        return {
            "position": 0, "buffer_row": 42, "kind": kind, "k": k,
            "net_worths": nw, "values": [val, 0.0, 0.0],
            "ors_left": 2, "last_phase": "5", "trains_after": {"6": 0, "D": 0},
            "first_action": None,
        }

    # Duplicate (0, "model", 0) should be overwritten by the later entry (last-write-wins),
    # and ties for 1st award 1/tie_count (0.5 for 2-way tie, 1/3 for 3-way tie).
    results = [
        rec("model", 0, [500, 100, 100], 0.9),   # stale duplicate (outright win, val=0.9)
        rec("model", 0, [300, 300, 100], 0.2),   # latest (2-way tie -> win=0.5, val=0.2)
        rec("model", 1, [200, 200, 200], 0.0),   # 3-way tie -> win=1/3
        rec("finance", 0, [400, 300, 100], 0.8),  # outright win -> win=1.0
        rec("finance", 1, [100, 400, 200], -0.4),  # loss -> win=0.0
    ]
    rows = paired([pos], results)
    assert len(rows) == 1
    row = rows[0]
    assert row["continuations"] == 2
    assert row["model_value"] == pytest.approx((0.2 + 0.0) / 2)
    assert row["finance_value"] == pytest.approx((0.8 - 0.4) / 2)
    assert row["model_win"] == pytest.approx((0.5 + 1.0 / 3.0) / 2)
    assert row["finance_win"] == pytest.approx((1.0 + 0.0) / 2)
    assert row["d_win"] == pytest.approx(row["finance_win"] - row["model_win"])
