"""``train.ppo.opponents``: other networks at the table, what trains on their games, and the pull to one."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import g1889.constants as K
import g1889.data.tables as D
from g1889.entities.turn import TURN
from g1889.token_data import InputOffset3, TokenWidth3
from games import get_game
from nn import create_model
from train.checkpoint import save_checkpoint
from train.config import TrainingConfig
from train.ppo.__main__ import train
from train.ppo.learner import Learner, Rollout, forward
from train.ppo.opponents import Opponents
from train.ppo.vec_env import VecEnv

from tests.ppo.conftest import random_actions, tiny_config, tiny_ppo
from tests.ppo.test_learner import _fake_rollout

CPU = torch.device("cpu")
IN3_CORP, IN3_PRIVATE, TW3_CORP = int(InputOffset3.IN3_CORP), int(InputOffset3.IN3_PRIVATE), int(TokenWidth3.TW3_CORP)


def _checkpoint(directory: Path, config: TrainingConfig, seed: int = 0) -> str:
    """A new network that all but always plays its favorite move."""
    torch.manual_seed(seed)
    model = create_model(config)
    for name, parameter in model.named_parameters():
        if name == "choice_out.weight":
            torch.nn.init.normal_(parameter, std=1000)  # a new one hardly tells moves apart
    path = directory / f"checkpoint_epoch_{seed:04d}.pt"
    save_checkpoint(path, seed, model, {}, config, {}, {})
    return str(path)


@pytest.mark.slow
def test_an_opponent_plays_every_seat_but_one(config, tmp_path):
    """Each table's finished games, by the rollout's record of them: one seat is the
    learner's, and every other one's moves are one opponent's favorites. One
    opponent plays batches of a fixed size, one reads the dividend record and the
    optional inputs, which the run does not but its inputs hold for it, and one
    has no weight."""
    configs = [dataclasses.replace(config, dividend_record=read, track_offers=read, planning_inputs=read, lay_distances=read)
               for read in (False, True, False)]
    ppo = tiny_ppo(
        num_envs=48, rollout_steps=400, opening_weight=0.1, starts=[("g1889/data/human_starts_v3_train.npz", 0.9)],
        opponents=[(_checkpoint(tmp_path, c, i), weight) for i, (c, weight) in enumerate(zip(configs, (1, 1, 0)))],
        opponent_share=0.5)
    torch.manual_seed(0)
    learner, rollout = Learner(config, ppo, CPU), Rollout(config, ppo, CPU, seed=0)
    assert rollout.opponents.batch == [0, 0, 0]
    rollout.opponents.batch[0] = 3  # as if compiled: filled up, or played in parts
    try:
        finished, metrics = rollout.collect(learner.model)
    finally:
        rollout.close()
    corps = rollout.inputs[..., IN3_CORP:IN3_PRIVATE].unflatten(-1, (D.NUM_CORPS, TW3_CORP))
    assert (corps[..., 78:90] > 0).any((0, 1, 2)).all() and rollout.inputs[..., 5805:].any()
    tables = torch.arange(48) % 24 < 12
    assert rollout.own[:, ~tables].all()
    results, favorite, seats, played = [], [], set(), set()
    for i in tables.nonzero().flatten().tolist():
        start = 0
        for end in rollout.done[:, i].nonzero().flatten().tolist():
            game, start = slice(start, end + 1), end + 1
            own, actors = rollout.own[game, i], rollout.actors[game, i]
            seat, = set(actors[own].tolist())
            assert seat not in actors[~own]
            legal, actions = rollout.legal[game, i][~own], rollout.actions[game, i][~own]
            with torch.no_grad():
                chances = [forward(model, rollout.inputs[game, i][~own], legal, None)[0].softmax(-1).gather(
                    1, actions[:, None])[legal.sum(1) > 1].mean() for model in rollout.opponents.models]
            favorite.append(sorted(chances)[::-1])
            seats.add(seat)
            played.add(int(np.argmax(chances)))
            results.append(float(rollout.terminal[end, i, seat]))
    best, second, _ = np.mean(favorite, axis=0)
    assert best > 0.9 and second < 0.6
    assert played == {0, 1} and seats >= {0, 1, 2} and len(results) >= 12
    assert metrics["result_against_opponents"] == pytest.approx(np.mean(results))
    assert len(finished) == int(rollout.done[:, ~tables].sum()) > 0


@pytest.mark.parametrize("draw", ["game", "seat"])
def test_opponents_play_at_temperatures_of_their_own(config, tmp_path, draw):
    """Drawn with each opponent, once a game or once a seat, within the range and evenly in
    its logarithm; who sits where is as in a run at temperature 1. The compiled batches hold
    what they usually play."""
    options: dict[str, Any] = dict(num_envs=2048, opponents=[[_checkpoint(tmp_path, config, i), 1.0] for i in range(2)],
                                   opponent_share=1.0, opponent_draw=draw)
    if draw == "seat":
        options["opponents"].append(["self", 2.0])
    ppo = tiny_ppo(**options, opponent_temperature=(0.5, 2.0), compile=True)
    opponents, s = Opponents(config, ppo, CPU), slice(1024, 2048)
    taken = {name: options[name] for name in ("opponents", "opponent_share", "opponent_draw")}
    with VecEnv(config, num_envs=2048, num_workers=3, seed=3, **taken) as plain, \
            VecEnv(config, num_envs=2048, num_workers=3, seed=3, **taken, opponent_temperature=(0.5, 2.0)) as env:
        for g in range(2):
            plain.wait(g)
            env.wait(g)
        np.testing.assert_array_equal(plain.networks, env.networks)
        assert (plain.temperatures[plain.networks > 0] == 1).all()
        theirs = env.networks > 0
        drawn = env.temperatures[theirs]
        assert 0.5 <= drawn.min() < 0.51 and 1.96 < drawn.max() <= 2 and abs((drawn < 1).mean() - 0.5) < 0.05
        a_game = [len(set(row[mine])) for row, mine in zip(env.temperatures, theirs) if mine.sum() > 1]
        assert set(a_game) == {1} if draw == "game" else min(a_game) > 1
        turns = opponents.turns(env, s)
        at = np.arange(1024, 2048), env.actor[s]
        for k, ((rows, heat), size) in enumerate(zip(turns, opponents.batch, strict=True), 1):
            np.testing.assert_array_equal(rows, np.flatnonzero(env.networks[at] == k))
            np.testing.assert_array_equal(heat, env.temperatures[at][rows])
            assert size % 32 == 0 and 0.6 * size < len(rows) <= size

    logits = torch.tensor([0.0, 1.0, -torch.inf])
    opponents.forward = lambda model, inputs, legal, amp: (logits.expand(len(inputs), 3), None)  # type: ignore[assignment]
    actions = torch.full((1024, 1), -1)
    torch.manual_seed(0)
    opponents.play(turns, torch.zeros(1024, 1), torch.ones(1024, 3), actions, None)
    for part in (lambda heat: heat < 1, lambda heat: heat >= 1):
        moves = torch.cat([actions[rows][part(heat)] for rows, heat in turns])
        want = torch.cat([torch.sigmoid(1 / heat[part(heat)]) for _, heat in turns])
        assert set(moves.flatten().tolist()) == {0, 1} and abs(moves.float().mean() - want.mean()) < 0.1
    assert (actions >= 0).sum() == sum(len(rows) for rows, _ in turns)


def test_only_the_learner_s_decisions_train_the_policy(config):
    """An update does not depend on the opponents' moves, nor on how unlikely
    the learner finds them; the critic does learn from what followed them."""
    ppo = tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64, keep_fraction=0.5, entropy_weight=0.1,
                   withhold_floor=0.4)

    def moves(rollout: Rollout, theirs: torch.Tensor) -> None:
        rollout.actions[theirs] = rollout.withhold_slot
        rollout.log_probs[theirs], rollout.gradients[theirs] = -200.0, 9.0

    def outcomes(rollout: Rollout, theirs: torch.Tensor) -> None:
        rollout.terminal[theirs] = 0

    def everyone(rollout: Rollout, theirs: torch.Tensor) -> None:
        rollout.own[theirs] = True

    updates = []
    for change in (lambda *_: None, moves, outcomes, everyone):
        torch.manual_seed(0)
        learner = Learner(config, ppo, CPU)
        rollout, _ = _fake_rollout(8, learner)
        rollout.own = torch.arange(64).repeat(8, 1) % 4 == 0
        change(rollout, ~rollout.own)
        torch.manual_seed(1)
        metrics = learner.update(rollout)
        assert metrics["ppo/skipped_steps"] == 0
        updates.append((torch.cat([p.detach().flatten() for p in learner.model.parameters()]), metrics))
    (weights, metrics), *others = updates
    assert [torch.equal(weights, other) for other, _ in others] == [True, False, False]
    assert others[0][1] == metrics
    policy = ("ppo/policy_loss", "ppo/value_loss")
    assert [[other[name] == pytest.approx(metrics[name], abs=1e-3) for name in policy] for _, other in others[1:]] == [
        [True, False], [False, True]]


@pytest.mark.parametrize("value_targets, share", [("gae", 0.4), ("final", 0.25)])
def test_opponents_decisions_take_no_room_from_the_learner_s(config, value_targets, share):
    """On GAE targets the critic trains on them too: a quarter of the decisions, the
    learner's, and a fifth of the others. On final results it has rows of its own, and
    these are the learner's alone."""
    learner = Learner(config, tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=32, keep_fraction=0.5,
                                       value_targets=value_targets, final_share=0.25), CPU)
    rollout, _ = _fake_rollout(8, learner)
    rollout.own = torch.arange(64).repeat(8, 1) % 4 == 0
    metrics = learner.update(rollout)
    assert metrics["ppo/trained_share"] == pytest.approx(share, abs=0.1 if value_targets == "gae" else 0)
    assert metrics["ppo/skipped_steps"] == 0 and (metrics["ppo/final_rows"] > 0) == (value_targets == "final")


def test_an_opponent_that_does_not_fit_is_refused(config, tmp_path):
    for i, (changes, run, message) in enumerate((
        (dict(max_players=4), {}, "different inputs"),
        (dict(min_players=4), {}, r"games of \[3\] players"),
        (dict(auction_pass_payout_cap=2), {}, "auction_pass_payout_cap"),
        (dict(model_path="nn/transformer-1889-v1.py"), {}, "packed input layout"),
        ({}, dict(auction_no_stalling=False), dict(auction_no_stalling=True)),  # the options it moves under
        ({}, dict(auction_pass_limit=3), dict(auction_pass_limit=0)),
        (dict(auction_pass_limit=3), dict(auction_pass_limit=5), dict(auction_pass_limit=3)),
        (dict(auction_minimum_bids=True), {}, dict(auction_minimum_bids=True)),
        ({}, dict(auction_minimum_bids=True), None),  # the run's own, which only take moves away
        (dict(auction_no_stalling=False), {}, None),
    )):
        path = _checkpoint(tmp_path, dataclasses.replace(config, **changes), i)
        ppo = tiny_ppo(opponents=[[path, 1]], opponent_share=0.5)
        run_config = dataclasses.replace(config, **run)
        if not isinstance(message, str):
            sides = Opponents(run_config, ppo, CPU).side_options
            assert sides == ([] if message is None else [sides[0], sides[0] | message])
            assert not sides or all(getattr(run_config, name) == value for name, value in sides[0].items())
            continue
        with pytest.raises(ValueError, match=message):
            Rollout(run_config, ppo, CPU, seed=0)


def test_an_opponent_moves_as_it_was_trained_to(tmp_path):
    """The run may pass through three rounds of income in a row; its opponent, once
    one has paid out, buys if it can."""
    run = tiny_config(num_workers=2, min_players=3, max_players=5, auction_no_stalling=False, auction_minimum_bids=True,
                      auction_pass_limit=3)
    played = [(_checkpoint(tmp_path, dataclasses.replace(run, auction_no_stalling=True, auction_pass_limit=0)), 1)]
    options = Opponents(run, tiny_ppo(num_envs=64, opponents=played, opponent_share=0.5), CPU).side_options
    passes, buys, rng, seen = int(K.AUCTION_PASS), int(K.AUCTION_BUY), np.random.default_rng(0), {True: 0, False: 0}
    game = get_game(run)
    root = game.new_game(5, 5, 0)
    with VecEnv(run, num_envs=64, num_workers=2, seed=0, side_options=options, opponents=played, opponent_share=0.5) as env:
        for _ in range(60):
            for g in range(env.groups):
                env.wait(g)
                s = env.slice(g)
                for i in range(s.start, s.stop):
                    theirs = bool(env.networks[i, env.actor[i]])
                    state = game.scratch_state(root, env.states[i].copy())
                    paid = TURN.auction_pass_payouts(state)
                    if env.phase[i] == K.DPHASE_AUCTION and 0 < paid < 3 and env.legal[i, buys]:
                        assert env.legal[i].sum() == 1 if theirs else env.legal[i, passes]
                        seen[theirs] += 1
                actions = random_actions(env.legal[s], rng)
                keen = (env.phase[s] == K.DPHASE_AUCTION) & env.legal[s, passes].astype(bool) & (rng.random(len(actions)) < 0.8)
                env.actions[s] = np.where(keen, passes, actions)
                env.send(g)
    assert min(seen.values()) > 20, seen


def test_a_run_with_opponents(tmp_path, capsys):
    """End to end, reading the dividend record and the optional inputs, from a network that does not and against it."""
    reads = dict.fromkeys(("dividend_record", "track_offers", "planning_inputs", "lay_distances", "skip_repeats"), True)
    config = tiny_config(num_epochs=1, num_workers=2, checkpoint_interval=1, **reads, checkpoint_dir=str(tmp_path / "run"), tensorboard_dir=str(tmp_path / "runs"))
    path = _checkpoint(tmp_path, dataclasses.replace(config, **dict.fromkeys(reads, False)))
    ppo = tiny_ppo(num_envs=16, rollout_steps=50, minibatch_size=64, iterations_per_epoch=4, value_targets="final",
                   opening_weight=0, starts=[("g1889/data/human_starts_v3_train.npz", 1)],
                   opponents=[(path, 1)], opponent_share=0.5)
    learner = train(config, ppo, CPU, init=path)
    assert learner.iteration == 4 and learner.games > 0
    assert " against opponents" in capsys.readouterr().out
    # It has begun to read them: CORP 70-89, the last of its own slots, from 1.
    read = learner.model.get_parameter("row_proj.CORP.weight")[:, 69:89].detach().abs().amax(0)
    assert 0 < float(read.min()) and float(read.max()) < 0.1
    assert 0 < float(learner.model.get_parameter("lay_center_proj.weight").abs().max()) < 0.1
    refused = dataclasses.replace(config, skip_repeats=False, checkpoint_dir=str(tmp_path / "other"))
    with pytest.raises(ValueError, match="this run needs skip_repeats too"):
        train(refused, ppo, CPU, init=str(tmp_path / "run" / "checkpoint_epoch_0000.pt"))


def test_the_pull_s_loss_is_the_kl_to_the_anchor(config, tmp_path, monkeypatch):
    """At a decision between two moves the anchor all but rules one out: its log-probability counts as the lowest."""
    path = _checkpoint(tmp_path, config)
    ppo = tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64, anchor=path, anchor_weight=0.7, anchor_min_log_prob=-9)
    torch.manual_seed(0)
    learner = Learner(config, ppo, CPU)
    rollout, _ = _fake_rollout(8, learner)
    x, legal = rollout.inputs[0, :1], rollout.legal[0, :1]
    assert learner.anchor is not None
    with torch.no_grad():
        ours, theirs = (forward(model, x, legal, None)[0].log_softmax(-1)[legal] for model in (learner.model, learner.anchor))
    assert float(theirs.min()) < -9
    want = float((ours.exp() * (ours - theirs.clamp_min(-9))).sum())
    losses: list[float] = []
    monkeypatch.setattr(learner, "_step", lambda loss: losses.append(float(loss.detach())) or torch.zeros(()))
    torch.manual_seed(1)
    assert learner.update(rollout)["ppo/anchor_kl"] == pytest.approx(want, rel=1e-4)
    learner.anchor = None
    torch.manual_seed(1)
    assert "ppo/anchor_kl" not in learner.update(rollout)
    pulled, plain = losses[:len(losses) // 2], losses[len(losses) // 2:]
    assert np.subtract(pulled, plain) == pytest.approx(0.7 * want, rel=1e-3)


def test_a_strong_pull_brings_the_policy_to_the_anchor(config, tmp_path):
    """Against the results: the anchor plays the move that loses here with a chance of 0.93."""
    ppo = tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64, target_kl=0.1, anchor_weight=5.0,
                   anchor=_checkpoint(tmp_path, config, 2))
    torch.manual_seed(0)
    learner, kls = Learner(dataclasses.replace(config, learning_rate=0.003), ppo, CPU), []
    assert learner.anchor is not None
    before = [p.clone() for p in learner.anchor.parameters()]
    rollout, move = _fake_rollout(8, learner)
    for i in range(15):
        rollout, _ = _fake_rollout(8, learner, seed=i)
        rollout.terminal *= -1
        kls.append(learner.update(rollout)["ppo/anchor_kl"])
        learner.iteration += 1
    with torch.no_grad():
        theirs, ours = (float(forward(model, rollout.inputs[0, :1], rollout.legal[0, :1], None)[0].softmax(-1)[0, move])
                        for model in (learner.anchor, learner.model))
    assert kls[-1] < 0.2 * kls[0] and theirs > 0.9 and ours > 0.8
    assert all(torch.equal(a, b) for a, b in zip(before, learner.anchor.parameters()))


def test_the_games_inputs_serve_an_anchor_that_reads_more(config, tmp_path):
    options: dict[str, Any] = dict(opening_weight=0, starts=[("g1889/data/human_starts_v3_train.npz", 1)], num_envs=32)
    for reads in (False, True):
        anchor = _checkpoint(tmp_path, dataclasses.replace(config, planning_inputs=reads, lay_distances=reads), int(reads))
        rollout = Rollout(config, tiny_ppo(**options, anchor=anchor), CPU, seed=0)
        try:
            for g in range(2):
                rollout.env.wait(g)
            corps = rollout.env.inputs[:, IN3_CORP:IN3_PRIVATE].reshape(32, D.NUM_CORPS, TW3_CORP)
            assert (corps[..., 82:90] > 0).any() == reads == (rollout.env.input_size == 6955)
        finally:
            rollout.close()
    with pytest.raises(ValueError, match="different inputs"):
        Learner(config, tiny_ppo(anchor=_checkpoint(tmp_path, dataclasses.replace(config, max_players=4), 2)), CPU)
