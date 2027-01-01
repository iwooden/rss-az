"""Who has the seats of a game, by ``PPOConfig``'s opponents and personalities: the draws, whose
decisions train the policy, and what is reported of each."""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from typing import Any

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import g1889.constants as K
from g1889.entities.turn import TURN
from games.g1889_ppo import STAT_NAMES
from games.g1889_starts import load_start_positions, save_start_positions
from games.g1889_tournament import SEAT_OPTIONS
from mcts.evaluator import compute_terminal_values
from train.ppo.__main__ import train
from train.ppo.learner import Learner, Rollout, forward, opponent_metrics
from train.ppo.vec_env import VecEnv

from tests.ppo.conftest import DATA, random_actions, tiny_config, tiny_ppo
from tests.ppo.test_opponents import _checkpoint
from tests.ppo.test_personalities import MAX_PLAYERS, _copy, _decisions, _engine_moves

CPU = torch.device("cpu")
STAT = {name: k for k, name in enumerate(STAT_NAMES)}
HUMANS = "g1889/data/human_starts_v3_train.npz"


@pytest.fixture(scope="module")
def late(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A file of positions near the end of their games, so that short rollouts finish many."""
    file, path = load_start_positions(DATA / "human_starts_v3_train.npz"), tmp_path_factory.mktemp("starts") / "late.npz"
    rows = file.decisions_left < 60
    columns = {f.name: getattr(file, f.name) for f in dataclasses.fields(file)}
    save_start_positions(path, dataclasses.replace(
        file, **{name: column[rows] for name, column in columns.items() if np.shape(column)[:1] == rows.shape}))
    return str(path)


@pytest.mark.parametrize("draw", ["game", "seat"])
def test_the_draws_of_networks_and_personalities(config, draw):
    """In each game one seat has neither; the rest by their weights, together or each by itself.
    The draws change no start and don't depend on the workers."""
    opponents = [("self", 2), ("a.pt", 1), ("b.pt", 1, "payer"), ("c.pt", 0)][draw == "game":]
    options: dict[str, Any] = dict(num_envs=4096, seed=8, player_count_weights=(0, 1, 0))
    seats: dict[str, Any] = dict(opponents=opponents, opponent_share=0.5, opponent_draw=draw,
                                 personalities=[("loyal", 3), ("dumper", 1)], personality_share=0.4)
    with VecEnv(config, num_workers=3, **options, **seats) as env, VecEnv(config, num_workers=2, **options, **seats) as other, \
            VecEnv(config, num_workers=2, **options) as plain:
        for g in range(2):
            for each in (env, other, plain):
                each.wait(g)
        np.testing.assert_array_equal(env.states, plain.states)
        np.testing.assert_array_equal(env.networks, other.networks)
        np.testing.assert_array_equal(env.personalities, other.personalities)
        networks, kinds = env.networks[:, :4].copy(), env.personalities[:, :4].copy()
        actor = np.arange(4096), env.actor
        np.testing.assert_array_equal(env.trains, (networks[actor] == 0) & (kinds[actor] == 0))
        assert not env.networks[:, 4:].any() and not env.personalities[:, 4:].any() and plain.trains.all()
    tables = np.arange(4096) % 2048 < 1024
    assert ((networks == 0) & (kinds == 0)).any(1).all() and not networks[~tables].any()

    def shares(rows: np.ndarray) -> np.ndarray:
        """Of each network (rows) with each personality (columns), among the seats but the one that has neither."""
        counts = np.zeros((4, 4))
        np.add.at(counts, (networks[rows], kinds[rows]), 1)
        counts[0, 0] -= rows.sum()
        return counts / (3 * rows.sum())

    drawn = np.array([0.6, 0.3, 0.1, 0])  # none, loyal, dumper, and payer, which only an opponent brings
    of_self, zeros, payer = np.array([1.0, 0, 0, 0]), np.zeros(4), np.array([0, 0, 0, 1.0])
    np.testing.assert_allclose(shares(~tables), [drawn, zeros, zeros, zeros], atol=0.03)
    want = [0.5 * drawn, 0.25 * drawn, 0.25 * payer, zeros] if draw == "seat" else [zeros, 0.5 * of_self, 0.5 * payer, zeros]
    np.testing.assert_allclose(shares(tables), want, atol=0.03)

    def a_table(chosen: np.ndarray) -> np.ndarray:
        """How many of its seats are ``chosen``, as shares of the tables."""
        return np.bincount(chosen[tables].sum(1), minlength=5) / tables.sum()

    def binomial(chance: float) -> list[float]:
        return [math.comb(3, k) * chance ** k * (1 - chance) ** (3 - k) for k in range(4)] + [0]

    np.testing.assert_allclose(a_table(networks == 1), binomial(0.25) if draw == "seat" else [0.5, 0, 0, 0.5, 0], atol=0.04)
    np.testing.assert_allclose(a_table(kinds == 1), binomial(0.75 * 0.3) if draw == "seat" else [1, 0, 0, 0, 0], atol=0.04)
    np.testing.assert_allclose((networks[tables] > 0).mean(0), 0.75 * (0.5 if draw == "seat" else 1), atol=0.05)


@pytest.mark.parametrize("alike", [0.25, 1.0])
def test_a_share_of_the_tables_has_one_draw_for_all_other_seats(config, alike):
    """Those are as with "game", the others as with "seat", and the seats' shares stay the weights'."""
    opponents = [("self", 2), ("a.pt", 1), ("b.pt", 1, "payer")]
    with VecEnv(config, num_envs=4096, num_workers=3, seed=8, player_count_weights=(0, 1, 0), opponents=opponents,
                opponent_share=1.0, opponent_draw="seat", opponent_alike=alike) as env:
        for g in range(2):
            env.wait(g)
        networks, kinds = env.networks[:, :4].copy(), env.personalities[:, :4].copy()
    np.testing.assert_array_equal(kinds > 0, networks == 2)
    for network, share in ((1, 0.25), (2, 0.25)):
        seats = np.bincount((networks == network).sum(1), minlength=5) / 4096
        apart = np.array([math.comb(3, k) * share ** k * (1 - share) ** (3 - k) for k in range(4)] + [0])
        together = np.array([1 - share, 0, 0, share, 0])
        np.testing.assert_allclose(seats, alike * together + (1 - alike) * apart, atol=0.03)


def test_an_opponent_s_rule_and_options_hold_from_the_first_decision():
    """Network 1 may not stall and bids the minimum, network 2 is a payer, and both the run's
    own and network 2 move under the run's looser options."""
    config = tiny_config(auction_no_stalling=False)
    loose = {name: getattr(config, name) for name in SEAT_OPTIONS}
    options = [loose, loose | dict(auction_no_stalling=True, auction_minimum_bids=True), loose]
    file = load_start_positions(DATA / "human_starts.npz")
    starts = [(file.rows[file.decision_phase == phase], 1.0) for phase in (K.DPHASE_BID, K.DPHASE_DIVIDEND)]
    first: Counter[int] = Counter()
    later: Counter[int] = Counter()
    with VecEnv(config, num_envs=256, num_workers=4, seed=2, starts=starts, opening_weight=0.5, side_options=options,
                opponents=[("self", 1), ("a.pt", 1), ("b.pt", 1, "payer")], opponent_share=1.0, opponent_draw="seat") as env:
        roots = [env.game.new_game(MAX_PLAYERS, MAX_PLAYERS, 0) for _ in options]
        for root, side in zip(roots, options):
            for name, value in side.items():
                setattr(root, name, value)
        for i, name, state, phase, moves, offered, _ in _decisions(env, 60):
            network = int(env.networks[i, env.actor[i]])
            assert name == ("payer" if network == 2 else "") and env.trains[i] == (network == 0)
            want = _engine_moves(_copy(state._array, roots[network]))
            if network == 2 and phase == K.DPHASE_DIVIDEND and len(want) > 1:
                want = [int(K.DIVIDEND_PAYOUT)]
            assert offered == want, (network, phase)
            (later if env.decisions[i] else first)[network] += offered != moves
    assert min(first[1], first[2], later[1], later[2]) > 10 and not first[0] + later[0], (first, later)


def _recorded(rollout: Rollout, model: torch.nn.Module) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """A rollout's networks and personalities, (steps, envs, seats), and what ``collect`` returns."""
    env, rows = rollout.env, []
    send = env.send

    def recording(group: int) -> None:
        s = env.slice(group)
        rows.append((env.networks[s].copy(), env.personalities[s].copy()))
        send(group)

    env.send = recording  # type: ignore[method-assign]
    try:
        finished, metrics = rollout.collect(model)
    finally:
        rollout.close()
    networks, kinds = (np.stack(column).reshape(rollout.steps, env.num_envs, -1) for column in zip(*rows))
    return networks, kinds, finished, metrics


def _of_actor(rollout: Rollout, seats: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(seats).long().gather(2, rollout.actors[..., None]).squeeze(2)


def test_a_rollout_with_seats_drawn_one_by_one(config, tmp_path, late):
    """Each decision is by the network at its seat, under its rule, and trains the policy if it
    is the learner's own; the reports are of the seats they name."""
    paths = [_checkpoint(tmp_path, dataclasses.replace(config, planning_inputs=bool(i), lay_distances=bool(i)), i) for i in range(2)]
    ppo = tiny_ppo(num_envs=48, rollout_steps=80, opening_weight=0, starts=[(late, 1)], opponent_draw="seat",
                   opponents=[["self", 1], [paths[0], 1, "payer"], [paths[1], 1]], opponent_share=0.75,
                   personalities=[["loyal", 1], ["withholder", 1, 1.0]], personality_share=0.5)
    torch.manual_seed(0)
    learner, rollout = Learner(config, ppo, CPU), Rollout(config, ppo, CPU, seed=0)
    rollout.opponents.batch[0] = 5  # as if compiled: filled up, or played in parts
    networks, kinds, finished, metrics = _recorded(rollout, learner.model)
    network, kind = _of_actor(rollout, networks), _of_actor(rollout, kinds)
    assert torch.equal(rollout.own, (network == 0) & (kind == 0))
    assert (kind[network == 1] == 3).all() and set(kind[network == 2].tolist()) == {0, 1, 2}

    legal, inputs = rollout.legal[:-1], rollout.inputs[:-1]
    choice = legal.sum(2) > 1
    for k, model in enumerate((learner.model, *rollout.opponents.models)):
        rows = choice & (network == k)
        with torch.no_grad():
            policy, theirs = (forward(other, inputs[rows], legal[rows], None)[0].log_softmax(-1)
                              for other in (model, rollout.opponents.models[k % 2]))
        chosen, by_another = (chances.gather(1, rollout.actions[rows][:, None]).squeeze(1) for chances in (policy, theirs))
        if k:  # a policy's moves have a chance of the sum of its squares on average, here nearly 1
            assert float(chosen.exp().mean()) == pytest.approx(float(policy.exp().square().sum(1).mean()), abs=0.05)
            assert chosen.exp().mean() > 0.8 > 0.6 > by_another.exp().mean()
        else:
            torch.testing.assert_close(rollout.log_probs[rows], chosen, atol=1e-4, rtol=1e-4)
    pays, withholds = legal[..., rollout.withhold_slot + 1], legal[..., rollout.withhold_slot]
    ruled = (kind == 3, kind == 2)
    assert not (pays & withholds & (ruled[0] | ruled[1])).any() and all((pays | withholds)[rule].any() for rule in ruled)
    assert (pays & withholds & rollout.own).any()

    ended = rollout.done.numpy()
    networks, kinds, results = networks[ended], kinds[ended], rollout.terminal[rollout.done].numpy()
    seated = np.arange(MAX_PLAYERS) < rollout.num_players[rollout.done].numpy()[:, None]
    against = (networks > 0).any(1)
    assert 0 < len(finished) == (~against).sum() < len(ended.nonzero()[0])
    learns = seated & (networks == 0) & (kinds == 0)
    assert metrics["result_against_opponents"] == pytest.approx(results[against][learns[against]].mean())
    for name, seats in (("opponent_1", networks == 1), ("opponent_2", networks == 2), ("loyal", kinds == 1), ("withholder", kinds == 2)):
        assert metrics[f"{name}_result"] == pytest.approx(results[seats].mean())
    assert "opponent_3_result" not in metrics and "payer_result" not in metrics


def test_a_run_s_own_personality_trains_on_what_its_rule_leaves_open(config, tmp_path, late):
    """A payer among copies of itself and a network without the rule: every seat of its own
    pays and learns, but not from the decisions with one move left."""
    ppo = tiny_ppo(num_envs=48, rollout_steps=80, minibatch_size=256, opening_weight=0, starts=[(late, 1)], opponent_draw="seat",
                   opponents=[["self", 1], [_checkpoint(tmp_path, config), 1]], opponent_share=1.0, own_personality=["payer"])
    torch.manual_seed(0)
    learner, rollout = Learner(config, ppo, CPU), Rollout(config, ppo, CPU, seed=0)
    networks, kinds, _, metrics = _recorded(rollout, learner.model)
    seated = np.arange(MAX_PLAYERS) < rollout.num_players.numpy()[..., None]
    np.testing.assert_array_equal(kinds, seated & (networks == 0))
    network, legal = _of_actor(rollout, networks), rollout.legal[:-1]
    assert torch.equal(rollout.own, network == 0) and 0.55 < rollout.own.float().mean() < 0.75
    pays, withholds = legal[..., rollout.withhold_slot + 1], legal[..., rollout.withhold_slot]
    assert (pays & rollout.own).sum() > 20 < (pays & withholds & ~rollout.own).sum()
    assert not (pays & withholds & rollout.own).any() and metrics["withhold_probability"] == 0
    results, networks = rollout.terminal[rollout.done].numpy(), networks[rollout.done.numpy()]
    seated = seated[rollout.done.numpy()]
    assert metrics["payer_result"] == pytest.approx(results[seated & (networks == 0)].mean()) and metrics["payer_acts"] > 0
    both = (networks > 0).any(1, keepdims=True)
    assert metrics["result_against_opponents"] == pytest.approx(results[seated & (networks == 0) & both].mean())
    assert metrics["payer_others_result"] == pytest.approx(metrics["opponent_1_result"]) == pytest.approx(
        results[networks == 1].mean())

    def updated(own: torch.Tensor) -> torch.Tensor:
        torch.manual_seed(0)
        learner, rollout.own = Learner(config, ppo, CPU), own
        torch.manual_seed(1)
        learner.update(rollout)
        return torch.cat([p.detach().flatten() for p in learner.model.parameters()])

    own, forced = rollout.own.clone(), legal.sum(2) == 1
    assert (forced & own & pays).any()
    fewer = own & (forced | (torch.arange(48) % 4 > 0))
    assert [torch.equal(updated(own), updated(others)) for others in (own & ~forced, fewer)] == [True, False]


def test_a_run_s_own_floater_trains_before_and_after_it_floats(config):
    """Also where the rule leaves some moves but not all; its opponents have no rule."""
    seen: Counter[str] = Counter()
    with VecEnv(tiny_config(auction_pass_payout_cap=0), num_envs=128, num_workers=4, seed=6, own_personality=("floater",),
                opponents=[("self", 1), ("a.pt", 1)], opponent_share=1.0, opponent_draw="seat") as env:
        for i, name, state, _, moves, offered, _ in _decisions(env, 60):
            own = env.networks[i, env.actor[i]] == 0
            assert env.trains[i] == own and name == ("floater" if own else "")
            assert offered == moves or own and set(offered) < set(moves)
            seen["open"] += 1 < len(offered) < len(moves)
            seen["after"] += own and TURN.round(state) == K.ROUND_OPERATING
    assert min(seen["open"], seen["after"]) > 20, seen


def test_a_run_s_own_goal_is_what_its_results_count():
    """The same games either way, and only there: the config, which matches and searches read, keeps the usual results."""
    config = tiny_config()
    ended = []
    for goal in ("finish", "first", "not last"):
        with VecEnv(config, num_envs=32, num_workers=4, seed=3, own_goal=goal) as env:
            rng, games = np.random.default_rng(0), []
            while len(games) < 10:
                for g in range(env.groups):
                    env.wait(g)
                    s = env.slice(g)
                    for i in s.start + np.flatnonzero(env.done[s]):
                        n = int(env.stats[i][STAT["num_players"]])
                        scores = env.net_worths[i, :n].tolist()
                        want = compute_terminal_values(scores, n, config.terminal_blend, config.terminal_rank_tau,
                                                       config.terminal_margin_scale, goal)
                        np.testing.assert_array_equal(env.terminal_values[i, :n], want)
                        games.append(scores)
                    env.actions[s] = random_actions(env.legal[s], rng)
                    env.send(g)
        ended.append(games[:10])
    assert ended[0] == ended[1] == ended[2]


def test_opponent_metrics():
    networks = np.array([[0, 1, 0, 0, 0], [2, 0, 2, 0, 0], [0, 0, 0, 0, 0]])
    learns = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 1, 0], [1, 1, 1, 0, 0]], bool)
    results = np.array([[0.5, 0.1, -0.6, 0, 0], [0.4, 0.2, 0, -0.6, 0], [-1, 0.6, 0.4, 0, 0]])
    assert opponent_metrics(networks, learns, results) == pytest.approx(
        {"result_against_opponents": 0.1 / 3, "opponent_1_result": 0.1, "opponent_2_result": 0.2})
    assert opponent_metrics(networks[2:], learns[2:], results[2:]) == {} == opponent_metrics(networks[:0], learns[:0], results[:0])


@pytest.mark.slow
@pytest.mark.parametrize("side_run", [False, True])
def test_a_run_with_everything_resumes(tmp_path, capsys, side_run):
    """A main run with specialists, and a specialist's own, each pulled to another network."""
    config = tiny_config(num_epochs=1, num_workers=2, checkpoint_interval=1, checkpoint_dir=str(tmp_path / "run"),
                         tensorboard_dir=str(tmp_path / "runs"))
    paths = [_checkpoint(tmp_path, dataclasses.replace(config, track_offers=i == 2), i) for i in range(3)]
    seats: dict[str, Any] = dict(
        opponents=[["self", 0.5], [paths[0], 0.5]], own_personality=["payer"],
    ) if side_run else dict(
        opponents=[["self", 0.5], [paths[0], 0.25, "payer"], [paths[1], 0.25, "dumper", 0.8]],
        personalities=[["loyal", 1], ["floater", 2]], personality_share=0.5, opponent_temperature=[0.7, 1.4])
    ppo = tiny_ppo(num_envs=16, rollout_steps=50, minibatch_size=64, iterations_per_epoch=4, value_targets="final",
                   opening_weight=0.2, starts=[(HUMANS, 0.8)], certainty_cap=100, opponent_share=1.0, opponent_draw="seat",
                   anchor=paths[2], **seats)
    assert train(config, ppo, CPU, init=paths[0]).iteration == 4
    out = capsys.readouterr().out
    lines = ["In 100% of the environments one seat learns, and each other seat draws one of: self (weight 0.5), "
             f"1. {paths[0]} (weight 0.5)"] if side_run else [
        f"self (weight 0.5), 1. {paths[0]} (weight 0.25, payer, acts with chance 1), 2. {paths[1]} (weight 0.25, dumper, acts with chance 0.8)",
        "Every seat but one has a personality with chance 0.5, unless its opponent comes with one: loyal (weight 1, acts with chance 1)"]
    assert all(line in out for line in lines), out
    learner = train(dataclasses.replace(config, num_epochs=2), ppo, CPU, resume="latest")
    assert learner.iteration == 8 and "Resumed" in capsys.readouterr().out
    assert all(p.isfinite().all() for p in learner.model.parameters())
    events = EventAccumulator(config.tensorboard_dir)
    events.Reload()
    tags = {tag.removeprefix("games/") for tag in events.Tags()["scalars"]}
    assert {"ppo/anchor_kl", "result_against_opponents", "opponent_1_result"} <= tags
    assert ({"payer_result", "payer_others_result", "payer_acts"} if side_run else {"loyal_result", "opponent_2_result"}) <= tags
    assert [event.step for event in events.Scalars("ppo/anchor_kl")] == [*range(1, 9)]


def test_bad_seats_are_refused():
    seat = dict(opponents=[["self", 1], ["a.pt", 1, "payer"]], opponent_share=1, opponent_draw="seat")
    drawn = dict(personalities=[["loyal", 1]], personality_share=0.5)
    assert tiny_ppo(**seat, **drawn).frozen == ["a.pt"]
    assert tiny_ppo(**seat, own_personality=["payer", 0.5]).own_personality == ("payer", 0.5)
    for changes, message in (
        (dict(opponent_draw="table"), "opponent_draw must be"), (dict(opponent_draw="game"), 'needs opponent_draw "seat"'),
        (dict(opponents=[["a.pt", 1, "looter"]]), "unknown personalities"),
        (dict(opponents=[["a.pt", 1, "payer", 0]]), "chances"), (dict(own_personality=["payer", 2]), "chances"),
        (dict(own_personality=["looter"]), "unknown personalities"),
        (dict(own_personality=["payer"], **drawn), "can't be combined"),
        (dict(own_personality=["payer"], opponents=[["self", 1, "loyal"]]), "beside own_personality"),
        (dict(opponents=[["a.pt", 1, "payer"]], **drawn), "an opponent without one"),
        (dict(opponents=[["a.pt", 1]], opponent_draw="game", **drawn), "without opponents"),
        (dict(opponent_alike=1.5), "opponent_alike must be"),
        (dict(opponents=[["a.pt", 1]], opponent_draw="game", opponent_alike=0.5), "opponent_alike must be"),
        (dict(own_goal="second"), "own_goal must be"),
        (dict(anchor="a.pt", anchor_weight=0), "anchor_weight"), (dict(anchor_min_log_prob=0), "anchor_min_log_prob"),
    ):
        with pytest.raises(ValueError, match=message):
            tiny_ppo(**seat | changes)
