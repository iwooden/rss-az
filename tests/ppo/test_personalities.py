"""``games.g1889_personalities``: what each rule promises in played games, who has one,
and that their decisions don't train the policy."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import g1889.constants as K
import g1889.data.tables as D
from g1889.actions import lay_candidates_py, lay_hexes_py
from g1889.entities.bank import BANK, BANK_ACCOUNT
from g1889.entities.build import build_distances_py
from g1889.entities.corp import CORPS
from g1889.entities.hexmap import MAP
from g1889.entities.player import PLAYERS
from g1889.entities.private import PRIVATES
from g1889.entities.turn import TURN
from games import get_game
from games.g1889_personalities import PERSONALITIES
from games.g1889_ppo import STAT_NAMES
from games.g1889_starts import load_start_positions
from train.ppo.__main__ import train
from train.ppo.learner import Learner, Rollout, forward, personality_metrics
from train.ppo.vec_env import VecEnv

from tests.ppo.conftest import DATA, random_actions, tiny_config, tiny_ppo
from tests.ppo.test_opponents import _checkpoint

CPU = torch.device("cpu")
MAX_PLAYERS = 5
HUMANS, SR1 = ([(load_start_positions(DATA / f"{name}.npz").rows, 1.0)]
               for name in ("human_starts_v3_train", "random_starts_sr1"))
GAME = get_game(tiny_config())
ROOT_STATE = GAME.new_game(MAX_PLAYERS, MAX_PLAYERS, 0)
OFFSETS = [int(offset) for offset in GAME.policy.offsets]
STOCK, PAR, SELL_AMOUNT, TRACK, TILE, DIVIDEND = (int(phase) for phase in (
    K.DPHASE_STOCK, K.DPHASE_PAR, K.DPHASE_SELL_AMOUNT, K.DPHASE_TRACK, K.DPHASE_TILE, K.DPHASE_DIVIDEND))


def _copy(row: np.ndarray, like: Any = ROOT_STATE) -> Any:
    return GAME.scratch_state(like, row.copy())


def _engine_moves(state: Any) -> list[int]:
    ids = np.zeros(GAME.policy.max_action_size, np.uint16)
    return ids[:GAME.enumerate_policy_actions(state, ids)].tolist()


def _loses(state: Any, corp: int, *moves: int) -> bool:
    """Whether the actor, president of ``corp``, no longer is after ``moves``."""
    player, state = TURN.active_player(state), _copy(state._array)
    if CORPS[corp].president(state) != player:
        return False
    for move in moves:
        GAME.apply_action(state, move)
    return CORPS[corp].president(state) != player


def _decisions(env: VecEnv, rounds: int, seed: int = 0) -> Iterator[tuple[int, str, Any, int, list[int], list[int], int]]:
    """Random games: each decision's environment, the actor's personality, state, phase,
    phase-local moves by the engine and as offered, and the one chosen."""
    rng, root = np.random.default_rng(seed), env.game.new_game(MAX_PLAYERS, MAX_PLAYERS, 0)
    for _ in range(rounds):
        for g in range(env.groups):
            env.wait(g)
            s = env.slice(g)
            env.actions[s] = random_actions(env.legal[s], rng)
            for i in range(s.start, s.stop):
                state, phase, kind = _copy(env.states[i], root), int(env.phase[i]), int(env.personalities[i, env.actor[i]])
                offered = (np.flatnonzero(env.legal[i]) - OFFSETS[phase]).tolist()
                yield (i, env.cast[kind - 1][0] if kind else "", state, phase, _engine_moves(state), offered,
                       int(env.actions[i]) - OFFSETS[phase])
            env.send(g)


def test_each_rule_keeps_its_promise(config):
    """Every decision of random games, against what the engine says each sale would do."""
    cast = [("loyal", 1), ("payer", 1), ("dumper", 1, 1.0), ("withholder", 1, 0.3)]
    seen: Counter[str] = Counter()
    with VecEnv(config, num_envs=128, num_workers=4, seed=1, starts=HUMANS, opening_weight=0.1,
                personalities=cast, personality_share=0.8) as env:
        for i, name, state, phase, moves, offered, _ in _decisions(env, 250):
            assert env.trains[i] == (name == "")
            want = moves
            if name == "payer" and phase == DIVIDEND:
                want = [int(K.DIVIDEND_PAYOUT)]
            elif name == "withholder" and phase == DIVIDEND:
                assert offered in ([int(K.DIVIDEND_WITHHOLD)], moves)
                seen["withheld"] += offered != moves
                want = offered
            elif name in ("loyal", "dumper") and phase == STOCK:
                sales = {move: move - K.STOCK_SELL for move in moves if 0 <= move - K.STOCK_SELL < D.NUM_CORPS}
                # Selling one share, and all it may.
                least = [move for move, corp in sales.items() if _loses(state, corp, move, 0)]
                most = [move for move, corp in sales.items()
                        if _loses(state, corp, move, CORPS[corp].max_sale(state, env.actor[i]) - 1)]
                want = [move for move in moves if move not in least] if name == "loyal" else most
            elif name in ("loyal", "dumper") and phase == SELL_AMOUNT:
                costly = [n for n in moves if _loses(state, TURN.pending_corp(state), n)]
                want = [n for n in moves if n not in costly] if name == "loyal" else costly and [moves[-1]]
            want = want or moves
            assert offered == want, (name, phase)
            seen[name] += offered != moves
            seen[f"{name} dividends"] += phase == DIVIDEND
    assert min(seen[name] for name in ("loyal", "payer", "dumper", "withholder")) > 20, seen
    assert seen["withheld"] / seen["withholder dividends"] == pytest.approx(0.3, abs=0.1)


def _pieces(state: Any, hex: int) -> list[int]:
    """The lays at ``hex`` that leave Kouchi fewer lays from the nearest city across the map, by the reference search."""
    kouchi, *across = (D.HEX_RC[D.HEX_IDS.index(name)] for name in ("F9", "F3", "G4", "H7", "I4", "K8"))
    now = build_distances_py(state, cached=False)[kouchi]
    near = min((now[city] for city in across if now[city]), default=0)
    pieces = []
    for k, (tile, rotation) in enumerate(lay_candidates_py(state, hex)):
        after = _copy(state._array)
        MAP.lay(after, hex, tile, rotation)
        then = build_distances_py(after, cached=False)[kouchi]
        if any(then[city] < near for city in across if now[city] == near > 0):
            pieces.append(k)
    return pieces


def test_a_connector_lays_only_toward_the_nearest_city(config):
    """And withholds if it could but for the money."""
    seen: Counter[int] = Counter()
    with VecEnv(config, num_envs=64, num_workers=4, seed=5, starts=HUMANS, opening_weight=0,
                personalities=[("connector", 1)], seat_personalities=np.ones((64, MAX_PLAYERS), int)) as env:
        for i, _, state, phase, moves, offered, _ in _decisions(env, 80):
            want = moves
            if phase == TILE:
                want = _pieces(state, TURN.pending_hex(state))
            elif phase == TRACK:
                want = [move for move in moves if move and _pieces(state, D.TRACK_HEXES[move - K.TRACK_HEX])]
            elif phase == DIVIDEND:
                corp, rich = TURN.operating_corp(state), _copy(state._array)
                BANK.transfer(rich, BANK_ACCOUNT, K.OWNER_CORP + corp, 80)
                poor, able = ([hex for hex in lay_hexes_py(s) if _pieces(s, hex)] for s in (state, rich))
                assert not poor or able
                want = [int(K.DIVIDEND_WITHHOLD)] if able and not poor else moves
            assert offered == (want or moves) and not env.trains[i]
            seen[phase] += offered != moves
    assert min(seen[phase] for phase in (TRACK, TILE, DIVIDEND)) > 10, seen


def test_a_dumper_draws_its_chance_once_a_company_and_round(config):
    """At one half, it must sell in half of the rounds that let it, not at nearly all for having many turns."""
    drawn: dict[tuple[int, ...], set[bool]] = {}
    games: Counter[int] = Counter()
    with VecEnv(config, num_envs=128, num_workers=4, seed=2, starts=HUMANS, opening_weight=0,
                personalities=[("dumper", 1)], seat_personalities=np.ones((128, MAX_PLAYERS), int)) as env:
        for i, _, state, phase, moves, offered, _ in _decisions(env, 200):
            games[i] += env.decisions[i] == 0
            if phase == STOCK:
                can = {move for move in moves if 0 <= move - K.STOCK_SELL < D.NUM_CORPS and _loses(
                    state, corp := move - K.STOCK_SELL, move, CORPS[corp].max_sale(state, env.actor[i]) - 1)}
                assert offered == moves or set(offered) <= can
                for move in can:
                    key = i, games[i], TURN.turn(state), int(env.actor[i]), move
                    drawn.setdefault(key, set()).add(offered != moves and move in offered)
    # Where it must first sell another company, a draw shows only later.
    outcomes = [True in draws for draws in drawn.values()]
    assert len(outcomes) > 100 and np.mean(outcomes) == pytest.approx(0.5, abs=0.12)
    assert sum(len(draws) == 2 for draws in drawn.values()) < 0.05 * len(drawn)


def test_a_floater_starts_any_company_and_buys_it_until_it_floats(config):
    """From the first stock round's start, all seats floaters. Those who can't float a
    company alone have no personality."""
    alone = 5 * 65
    started: dict[tuple[int, int], int] = {}
    first: Counter[int] = Counter()
    floated, poor = 0, 0
    with VecEnv(config, num_envs=192, num_workers=4, seed=3, starts=SR1, opening_weight=0,
                personalities=[("floater", 1)], seat_personalities=np.ones((192, MAX_PLAYERS), int)) as env:
        for i, name, state, phase, moves, offered, chosen in _decisions(env, 60):
            seat = i, int(env.actor[i])
            cash, stock = PLAYERS[seat[1]].cash(state), TURN.round(state) == K.ROUND_STOCK and TURN.turn(state) == 1
            if env.decisions[i] == 0:
                started = {key: corp for key, corp in started.items() if key[0] != i}
                able = [PLAYERS[p].cash(state) >= alone for p in range(env.num_players[i])]
                assert env.personalities[i].tolist() == able + [0] * (MAX_PLAYERS - len(able))
                poor += able.count(False)
            corp, want = started.get(seat, -1), moves
            its_part = name == "floater" and stock and not (corp >= 0 and CORPS[corp].floated(state))
            floated += name == "floater" and corp >= 0 and stock and not its_part
            its_turn = its_part and phase == STOCK
            assert env.trains[i] == (not its_part)
            if its_part and phase == PAR:
                want = [k for k in moves if 5 * D.PAR_PRICE[k] <= cash]
            elif its_turn and corp >= 0:
                want = [move for move in moves if move == K.STOCK_IPO + corp] or moves
            elif its_turn and any(0 <= move - K.STOCK_PAR < D.NUM_CORPS for move in moves):
                want = [chosen]
                started[seat] = corp = chosen - K.STOCK_PAR
                assert chosen in moves and 0 <= corp < D.NUM_CORPS
                first[corp] += 1
            assert offered == want
    assert len(first) == D.NUM_CORPS and max(first.values()) < 2 * min(first.values()), first
    assert floated > 20 and poor > 20


def test_a_floater_keeps_the_cash_to_float_alone():
    """Through whole auctions in which the engine makes nobody buy: any bid it may make
    leaves that much, should it win all that it leads."""
    alone = 5 * 65

    def left(state: Any, player: int) -> int:
        bids = [(PLAYERS[player].bid(state, p.private_id), p.high_bid(state)) for p in PRIVATES]
        return PLAYERS[player].cash(state) - sum(bid for bid, highest in bids if bid == highest)

    config = tiny_config(auction_pass_payout_cap=0)
    bidding, ended, limited = set(), 0, 0
    with VecEnv(config, num_envs=128, num_workers=4, seed=6, personalities=[("floater", 1)],
                seat_personalities=np.tile([1, 0, 1, 0, 0], (128, 1))) as env:
        for i, name, state, _, moves, offered, _ in _decisions(env, 60):
            if TURN.round(state) != K.ROUND_AUCTION:
                if i in bidding:
                    assert min(PLAYERS[p].cash(state) for p in (0, 2)) >= alone
                    bidding.remove(i)
                    ended += 1
                continue
            bidding.add(i)
            want = moves
            if name:
                want = []
                for move in moves:
                    after = _copy(state._array, state)
                    GAME.apply_action(after, move)
                    if TURN.pending_private(after) >= 0:  # it named a private: the lowest bid
                        GAME.apply_action(after, int(K.BID_POINT))
                    if left(after, env.actor[i]) >= alone:
                        want.append(move)
            assert offered == want
            limited += offered != moves
    assert ended > 100 and limited > 100, (ended, limited)


def test_every_game_has_a_seat_without(config):
    """The others have one with the set chance, by weight, but for environments that have
    none: those, and all starts, are as without personalities."""
    share = np.where(np.arange(256) % 128 < 64, 0.7, 0)
    file = load_start_positions(DATA / "human_starts_v3_train.npz")
    late = file.rows[file.decisions_left < 60]
    options: dict[str, Any] = dict(num_envs=256, seed=4, starts=[(late, 1.0)], opening_weight=1)
    cast = [("payer", 3), ("floater", 1), ("loyal", 1), ("dumper", 0)]
    begun, players, acts = [], [], []
    with VecEnv(config, num_workers=3, **options, personalities=cast, personality_share=share) as env, \
            VecEnv(config, num_workers=2, **options) as other:
        assert env.cast == [("payer", 3, 1.0), ("floater", 1, 1.0), ("loyal", 1, 1.0), ("dumper", 0, 0.5)]
        rng, running, seen = np.random.default_rng(0), {}, set()
        for _ in range(200):
            for g in range(2):
                env.wait(g)
                other.wait(g)
                s, plain = env.slice(g), env.slice(g).start + np.arange(64, 128)
                for name in ("states", "legal", "inputs", "done", "trains", "stats", "terminal_values"):
                    np.testing.assert_array_equal(getattr(env, name)[plain], getattr(other, name)[plain], err_msg=name)
                assert not env.personalities[plain].any()
                for i in range(s.start, s.start + 64):
                    if env.done[i]:  # what its last game's were, although the next one has begun
                        np.testing.assert_array_equal(env.ended_personalities[i], running[i])
                        assert not env.rule_acts[i][running[i] == 0].any()
                        acts.append((running[i], env.rule_acts[i].copy()))
                    if not env.decisions[i]:
                        running[i] = env.personalities[i].copy()
                        begun.append((env.start_kind[i], running[i]))
                        players.append(int(env.num_players[i]))
                        assert i in seen or np.array_equal(env.states[i], other.states[i])
                        seen.add(i)
                env.actions[s] = random_actions(env.legal[s], rng)
                other.actions[s] = random_actions(other.legal[s], np.random.default_rng(0))
                other.actions[plain] = env.actions[plain]
                env.send(g)
                other.send(g)
    seated = np.arange(MAX_PLAYERS) < np.array(players)[:, None]
    late, of = (np.array(column) for column in zip(*begun))
    assert not of[~seated].any() and ((of == 0) & seated).any(1).all()
    for start in (0, 1):  # a game that starts late has no floaters
        games = late == start
        shares = np.bincount(of[games][seated[games]], minlength=5) / (seated[games].sum(1) - 1).sum()
        assert games.sum() > 50 and shares[1:] == pytest.approx([0.42, 0.14 * (start == 0), 0.14, 0], abs=0.08)
    kinds, counts = (np.array(column) for column in zip(*acts))
    assert len(kinds) > 50 and counts[kinds == 1].mean() > 0.5


def test_their_decisions_do_not_train_the_policy(config):
    """The rollout marks them, and ``withhold_probability`` leaves them out: a payer's is 0."""
    ppo = tiny_ppo(num_envs=32, rollout_steps=150, opening_weight=0, starts=[("g1889/data/human_starts_v3_train.npz", 1)],
                   personalities=[["payer", 1]], personality_share=1.0)
    torch.manual_seed(0)
    learner, rollout = Learner(config, ppo, CPU), Rollout(config, ppo, CPU, seed=0)
    try:
        finished, metrics = rollout.collect(learner.model)
    finally:
        rollout.close()
    legal, own = rollout.legal[:-1], rollout.own
    pays = legal[..., rollout.withhold_slot + 1]
    dividends = legal[..., rollout.withhold_slot] & pays
    assert (dividends & own).sum() > 20 and (pays & ~own).sum() > 20 and not (dividends & ~own).any()
    for i in range(32):  # one seat a game is its own
        start = 0
        for end in rollout.done[:, i].nonzero().flatten().tolist():
            game, start = slice(start, end + 1), end + 1
            assert len(set(rollout.actors[game, i][own[game, i]].tolist())) <= 1
    chosen = own & dividends
    with torch.no_grad():
        logits, _ = forward(learner.model, rollout.inputs[:-1][chosen], legal[chosen], None)
    assert metrics["withhold_probability"] == pytest.approx(
        float(logits.softmax(-1)[:, rollout.withhold_slot].mean()), abs=1e-5)
    assert len(finished) and metrics["payer_acts"] > 0
    assert {"payer_result", "payer_others_result"} <= set(metrics)


def test_personality_metrics():
    kinds = np.array([[1, 0, 2, 0, 0], [0, 1, 1, 0, 0], [2, 0, 0, 0, 0]])
    results = np.array([[0.5, 0.1, -0.6, 0, 0], [0.4, 0.2, 0, -0.6, 0], [-1, 0.6, 0.4, 0, 0]])
    acts = np.array([[2, 0, 1, 0, 0], [0, 0, 4, 0, 0], [0, 0, 0, 0, 0]])
    got = personality_metrics(["loyal", "payer", "dumper"], np.array([3, 4, 3]), kinds, results, acts)
    assert got == pytest.approx({
        "loyal_result": 0.7 / 3, "loyal_others_result": -0.1 / 3, "loyal_acts": 2,
        "payer_result": -0.8, "payer_others_result": 1.1 / 3, "payer_acts": 0.5})


@pytest.mark.parametrize("value_targets", ["gae", "final"])
def test_a_run_with_personalities_beside_opponents(tmp_path, capsys, value_targets):
    config = tiny_config(num_epochs=1, num_workers=2, checkpoint_dir=str(tmp_path / "run"), tensorboard_dir=str(tmp_path / "runs"))
    ppo = tiny_ppo(num_envs=16, rollout_steps=50, minibatch_size=64, iterations_per_epoch=6, value_targets=value_targets,
                   opening_weight=0, starts=[("g1889/data/human_starts_v3_train.npz", 1)], certainty_cap=100, withhold_floor=0.1,
                   opponents=[(_checkpoint(tmp_path, config), 1)], opponent_share=0.5,
                   personalities=[[name, 4 if name == "payer" else 1] for name in PERSONALITIES], personality_share=0.9)
    assert train(config, ppo, CPU).games > 0
    out = capsys.readouterr().out
    assert "withholder (weight 1, acts with chance 0.25)" in out and "personality with chance 0.9" in out
    events = EventAccumulator(config.tensorboard_dir)
    events.Reload()
    tags = {tag.removeprefix("games/") for tag in events.Tags()["scalars"]}
    assert {"payer_result", "payer_others_result", "payer_acts"} <= tags


def test_bad_personalities_are_refused():
    good = dict(personalities=[["loyal", 1], ["dumper", 2, 0.5]], personality_share=0.5)
    assert tiny_ppo(**good).personalities == [("loyal", 1.0), ("dumper", 2.0, 0.5)]
    for changes, message in (
        (dict(personalities=[["looter", 1]]), "unknown personalities"), (dict(personality_share=0), "need a personality_share"),
        (dict(personalities=[]), "need a personality_share"), (dict(personality_share=1.1), "need a personality_share"),
        (dict(personalities=[["loyal", 0]]), "not all 0"), (dict(personalities=[["loyal", 1], ["loyal", 2]]), "differ"),
        (dict(personalities=[["loyal", 1, 0]]), "chances"), (dict(personalities=[["loyal", 1, 1.5]]), "chances"),
        (dict(opponents=[["a.pt", 1]], opponent_share=1), "without opponents"),
    ):
        with pytest.raises(ValueError, match=message):
            tiny_ppo(**good | changes)
