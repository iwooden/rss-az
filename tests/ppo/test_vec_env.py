"""``train.ppo.vec_env``: the parallel games equal the engine stepped directly."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

import g1889.constants as K
from g1889.actions import price_amount_py
from g1889.entities.corp import CORPS
from g1889.entities.player import PLAYERS
from g1889.entities.private import PRIVATES
from g1889.entities.turn import TURN
from g1889.token_data import get_input_parts
from games import get_game
from games.g1889_ppo import STAT_NAMES
from games.g1889_starts import load_start_positions
from mcts.evaluator import compute_terminal_values
from nn import get_model_input_spec
from train.ppo.vec_env import VecEnv

from tests.ppo.conftest import DATA, random_actions, tiny_config

STARTS = [(load_start_positions(DATA / f"{name}.npz").rows, 1.0) for name in ("human_starts_v2b", "random_starts_sr1")]
STAT = {name: i for i, name in enumerate(STAT_NAMES)}
MAX_PLAYERS = 5


def _policy_slots(game, state) -> np.ndarray:
    ids = np.zeros(game.policy.max_action_size, np.uint16)
    count = game.enumerate_policy_actions(state, ids)
    return game.policy.offsets[game.decision_phase(state)] + ids[:count].astype(int)


@pytest.mark.parametrize("changes", [{}, {"track_offers": True, "planning_inputs": True, "lay_distances": True},
                                     {"auction_minimum_bids": True, "auction_no_stalling": False, "auction_pass_limit": 3,
                                      "train_price_keep_one": True}])
def test_whole_games_equal_the_engine_and_do_not_depend_on_the_workers(config, changes):
    """Random games from the opening and from files, beside the engine stepped directly."""
    config = dataclasses.replace(config, **changes)
    rng, game, finished, kinds = np.random.default_rng(5), get_game(config), 0, set()
    options: dict[str, Any] = dict(num_envs=12, seed=6, starts=STARTS, opening_weight=2.0, inputs_dtype="float32")
    with VecEnv(config, num_workers=2, **options) as env, VecEnv(config, num_workers=5, **options) as other:
        references: dict[int, list] = {}
        while finished < 20:
            for g in range(env.groups):
                env.wait(g)
                other.wait(g)
                s = env.slice(g)
                for name in ("inputs", "legal", "states", "actor", "num_players", "phase", "done", "terminal_values",
                             "stats", "start_kind", "start_row"):
                    np.testing.assert_array_equal(getattr(env, name)[s], getattr(other, name)[s], err_msg=name)
                for i in range(s.start, s.stop):
                    if i in references:
                        state, moves, status, auction = references[i]
                        assert bool(env.done[i]) == (status == 1)
                        if status == 1:
                            _check_finished(config, game, env, i, state, moves, auction)
                            finished += 1
                            del references[i]
                    if i not in references:
                        kind, n = int(env.start_kind[i]), int(env.num_players[i])
                        kinds.add(kind)
                        assert env.decisions[i] == 0
                        if kind:
                            np.testing.assert_array_equal(env.states[i, :10], STARTS[kind - 1][0][env.start_row[i], :10])
                        root = game.new_game(MAX_PLAYERS, MAX_PLAYERS, 0)
                        state = game.scratch_state(root, env.states[i].copy())
                        opening = [PLAYERS[p].cash(state) for p in range(n)] if kind == 0 else None
                        references[i] = [state, 0, 0, dict(cash=opening, decisions=0, spent=0)]
                    state = references[i][0]
                    assert game.fill_inputs is not None
                    want = np.zeros(env.input_size, np.float32)
                    game.fill_inputs(game.scratch_state(state, state._array.copy()), want, MAX_PLAYERS,
                                     **get_model_input_spec(config).fill_options)
                    np.testing.assert_array_equal(env.inputs[i], want)
                    np.testing.assert_array_equal(np.flatnonzero(env.legal[i]), np.sort(_policy_slots(game, state)))
                    assert env.actor[i] == game.active_player(state) and env.phase[i] == game.decision_phase(state)
                actions = random_actions(env.legal[s], rng)
                env.actions[s] = other.actions[s] = actions
                for i in range(s.start, s.stop):
                    state, _, _, auction = entry = references[i]
                    entry[2] = game.apply_action(state, int(env.actions[i]) - game.policy.offsets[int(env.phase[i])])
                    entry[1] += 1
                    if auction["cash"] is not None:
                        auction["decisions"] += 1
                        if TURN.round(state) != K.ROUND_AUCTION:
                            auction["spent"] = max(a - PLAYERS[p].cash(state) for p, a in enumerate(auction["cash"]))
                            auction["cash"] = None
                env.send(g)
                other.send(g)
    assert kinds == {0, 1, 2}


def _check_finished(config, game, env, i, state, moves, auction) -> None:
    scores = game.final_scores(state)
    n = len(scores)
    assert env.net_worths[i].tolist() == scores + [0] * (MAX_PLAYERS - n)
    want = compute_terminal_values(scores, n, config.terminal_blend, config.terminal_rank_tau,
                                   config.terminal_margin_scale)
    np.testing.assert_array_equal(env.terminal_values[i], [*want, *[0] * (MAX_PLAYERS - n)])
    stats = env.stats[i]
    assert (stats[STAT["decisions"]], stats[STAT["num_players"]]) == (moves, n)
    assert stats[STAT["max_net_worth"]] == max(scores)
    assert stats[STAT["bank_broke"]] or stats[STAT["bankrupt"]]
    assert (stats[STAT["auction_decisions"]], stats[STAT["auction_max_spent"]]) == (
        (auction["decisions"], auction["spent"]))


def test_half_precision_inputs_round_the_full_ones(config):
    rng = np.random.default_rng(0)
    options: dict[str, Any] = dict(num_envs=8, num_workers=2, starts=STARTS, seed=1)
    with VecEnv(config, **options) as half, VecEnv(config, **options, inputs_dtype="float32") as full:
        for _ in range(30):
            for g in range(2):
                half.wait(g)
                full.wait(g)
                s = half.slice(g)
                np.testing.assert_array_equal(half.inputs[s], full.inputs[s].astype(np.float16))
                half.actions[s] = full.actions[s] = random_actions(full.legal[s], rng)
                half.send(g)
                full.send(g)


def test_player_count_weights_and_seed(config):
    with VecEnv(config, num_envs=40, num_workers=2, player_count_weights=(0, 1, 0), seed=1) as env, \
            VecEnv(config, num_envs=40, num_workers=2, player_count_weights=(0, 1, 0), seed="1/7") as other:
        for g in range(2):
            env.wait(g)
            other.wait(g)
        assert (env.num_players == 4).all() and (env.start_kind == 0).all() and (env.start_row == -1).all()
        assert not np.array_equal(env.actor, other.actor)  # who starts comes from the seed


def test_each_side_moves_under_its_own_options(config):
    """Side 1 plays without the training-only auction rules, in a game under the looser rules."""
    game_config = dataclasses.replace(config, auction_no_self_raise=False, auction_no_stalling=False)
    options = [dict(auction_no_self_raise=on, auction_no_stalling=on) for on in (True, False)]
    games = [get_game(dataclasses.replace(config, **side)) for side in options]
    sides = np.tile(np.array([0, 1, 0, 1, 0], np.uint8), (32, 1))
    sides[16:] ^= 1
    rng, differed = np.random.default_rng(3), [0, 0]
    with VecEnv(game_config, num_envs=32, num_workers=3, sides=sides, side_options=options) as env:
        for _ in range(60):
            for g in range(2):
                env.wait(g)
                s = env.slice(g)
                for i in range(s.start, s.stop):
                    side = sides[i, env.actor[i]]
                    slots = [_policy_slots(game, game.scratch_state(game.new_game(5, 5, 0), env.states[i].copy()))
                             for game in games]
                    np.testing.assert_array_equal(np.flatnonzero(env.legal[i]), np.sort(slots[side]))
                    differed[side] += len(slots[0]) != len(slots[1])
                env.actions[s] = random_actions(env.legal[s], rng)
                env.send(g)
    assert min(differed) > 20


def test_a_side_with_minimum_bids_makes_no_choice_of_an_amount(config):
    """Side 0 bids the minimum as it selects a private, where the game leaves side 1 the amount."""
    options = [dict(auction_no_self_raise=False, auction_no_stalling=False, auction_minimum_bids=on) for on in (True, False)]
    game_config = dataclasses.replace(config, **options[1])
    game, sides = get_game(game_config), np.tile(np.array([0, 1, 0, 1, 0], np.uint8), (32, 1))
    root, rng = game.new_game(MAX_PLAYERS, MAX_PLAYERS, 0), np.random.default_rng(4)
    drop, minimum = game.policy.offsets[int(K.DPHASE_BID)] + np.array([K.BID_DROP, K.BID_POINT])
    selected: dict[int, tuple[int, int, int]] = {}  # by environment: side 0's bidder, its private, and the minimum
    seen = {"amount": 0, "raise": 0, "bids": 0}
    with VecEnv(game_config, num_envs=32, num_workers=3, sides=sides, side_options=options) as env:
        for _ in range(60):
            for g in range(2):
                env.wait(g)
                s = env.slice(g)
                env.actions[s] = random_actions(env.legal[s], rng)
                for i in range(s.start, s.stop):
                    state, player, slots = game.scratch_state(root, env.states[i]), env.actor[i], np.flatnonzero(env.legal[i])
                    if i in selected and not env.done[i]:
                        bidder, private, amount = selected[i]
                        assert player != bidder and PLAYERS[bidder].bid(state, private) == amount
                        seen["bids"] += 1
                    selected.pop(i, None)
                    if env.phase[i] == K.DPHASE_BID and sides[i, player] == 0:
                        assert slots.tolist() == [drop, minimum]
                    elif env.phase[i] == K.DPHASE_BID:
                        seen["raise" if drop in slots else "amount"] += 1
                    elif env.phase[i] == K.DPHASE_AUCTION and env.actions[i] >= K.AUCTION_BID and sides[i, player] == 0:
                        private = int(env.actions[i]) - K.AUCTION_BID + 1
                        selected[i] = player, private, PRIVATES[private].min_bid(state)
                env.send(g)
    assert min(seen.values()) > 20


def _corp_cash(state) -> list[int]:
    return [corp.cash(state) for corp in CORPS]


def test_a_side_s_choice_of_a_train_s_price_is_paid_as_it_sees_it(config):
    """Side 0's top price leaves the buyer ¥1, side 1's nothing: after each purchase the corps have the cash they
    have in a game under the side's own options."""
    options = [dict(train_price_keep_one=on) for on in (True, False)]
    game_config = dataclasses.replace(config, **options[1])
    games = [get_game(dataclasses.replace(config, **side)) for side in options]
    roots = [game.new_game(MAX_PLAYERS, MAX_PLAYERS, 0) for game in games]
    sides, rng = np.tile(np.array([0, 1, 0, 1, 0], np.uint8), (48, 1)), np.random.default_rng(5)
    file = load_start_positions(DATA / "human_starts.npz")
    rows = file.rows[file.decision_phase == K.DPHASE_TRAIN_PRICE]
    top = games[0].policy.offsets[int(K.DPHASE_TRAIN_PRICE)] + K.TRAIN_PRICE_POINTS - 1
    left: list[set[int]] = [set(), set()]
    choices = next(part for part in get_input_parts(MAX_PLAYERS, layout_version=3) if part.name == "CHOICES")
    with VecEnv(game_config, num_envs=48, num_workers=3, sides=sides, side_options=options,
                starts=[(rows, 1.0)], opening_weight=0.0) as env:
        for _ in range(12):
            for g in range(2):
                env.wait(g)
                s = env.slice(g)
                env.actions[s] = random_actions(env.legal[s], rng)
                expected = {}
                for i in range(s.start, s.stop):
                    if env.phase[i] != K.DPHASE_TRAIN_PRICE:
                        continue
                    if env.legal[i, top]:
                        env.actions[i] = top
                    side = sides[i, env.actor[i]]
                    state = games[side].scratch_state(roots[side], env.states[i].copy())
                    if env.legal[i, top]:
                        cash = CORPS[TURN.operating_corp(state)].cash(state)
                        paid = price_amount_py(state, K.TRAIN_PRICE_POINTS - 1)
                        left[side].add(cash - paid)
                        shown = env.inputs[i, choices.offset:][(K.TRAIN_PRICE_POINTS - 1) * choices.shape[1] + 9]
                        assert shown == np.float16(paid / 1000)  # S6, what the point pays
                    if not games[side].apply_action(state, int(env.actions[i] - top) + K.TRAIN_PRICE_POINTS - 1):
                        expected[i] = _corp_cash(state)
                env.send(g)
                env.wait(g)
                for i, cash in expected.items():
                    assert _corp_cash(games[0].scratch_state(roots[0], env.states[i])) == cash
    assert left == [{1}, {0}]


def test_a_start_at_a_bid_s_amount_goes_on_past_it(config):
    """Under ``auction_minimum_bids`` the bid is made, as the driver would have; without it, the amount is a choice."""
    file = load_start_positions(DATA / "human_starts.npz")
    rows = file.rows[file.decision_phase == K.DPHASE_BID]
    for minimum_bids in (False, True):
        run = dataclasses.replace(config, auction_minimum_bids=minimum_bids)
        with VecEnv(run, num_envs=64, num_workers=2, starts=[(rows, 1.0)], opening_weight=0) as env:
            for g in range(2):
                env.wait(g)
            at_bid = env.phase == K.DPHASE_BID
            raises = env.legal[:, env.game.policy.offsets[int(K.DPHASE_BID)] + K.BID_DROP].astype(bool)
            assert at_bid.any() and (at_bid & ~raises).any() != minimum_bids
            assert (env.decisions == 0).all()


def test_an_illegal_action_and_a_dead_worker_raise(config, capfd):
    with VecEnv(config, num_envs=4, num_workers=2) as env:
        env.wait(0)
        env.actions[env.slice(0)] = env.legal.shape[1] - 1
        env.send(0)
        with pytest.raises(RuntimeError, match="an environment worker failed"):
            env.wait(0)
    assert "is not legal in phase" in capfd.readouterr().err
    with VecEnv(config, num_envs=4, num_workers=2) as env:
        env.wait(0)
        env.wait(1)
        env._workers[1].kill()
        env._workers[1].wait()
        env.actions[env.slice(0)] = env.legal[env.slice(0)].argmax(1)
        env.send(0)
        with pytest.raises(RuntimeError, match="worker 1 died"):
            env.wait(0)


def test_bad_options_raise(config):
    for changes, message in (
        (dict(num_envs=3), "multiple of groups"), (dict(inputs_dtype="float64"), "inputs_dtype"),
        (dict(player_count_weights=(1, 1)), "3 weights"), (dict(opening_weight=0.0), "not all 0"),
    ):
        with pytest.raises(ValueError, match=message):
            VecEnv(config, **{"num_envs": 4, "num_workers": 1, **changes})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="packed input layout"):
        VecEnv(tiny_config(model_path="nn/transformer-1889-v1.py", aux_nw_loss_weight=0.0), num_envs=4, num_workers=1)
    with pytest.raises(ValueError, match="1889 model"):
        rss = dataclasses.replace(config, game="rss", model_path="nn/transformer-v2.py", auction_no_self_raise=False,
                                  auction_no_stalling=False, no_voluntary_bankruptcy=False)
        VecEnv(rss, num_envs=4, num_workers=1)
