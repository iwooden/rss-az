"""``train.ppo.opponents``: tables of other networks, and what trains on them."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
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
    configs = [dataclasses.replace(config, dividend_record=read, track_offers=read, planning_inputs=read)
               for read in (False, True, False)]
    ppo = tiny_ppo(
        num_envs=48, rollout_steps=400, opening_weight=0.1, starts=[("g1889/data/human_starts_v3_train.npz", 0.9)],
        opponents=[(_checkpoint(tmp_path, c, i), weight) for i, (c, weight) in enumerate(zip(configs, (1, 1, 0)))],
        opponent_share=0.5)
    torch.manual_seed(0)
    learner, rollout = Learner(config, ppo, CPU), Rollout(config, ppo, CPU, seed=0)
    assert rollout.opponents is not None and rollout.opponents.batch == [0, 0, 0]
    rollout.opponents.batch[0] = 3  # as if compiled: filled up, or played in parts
    try:
        finished, metrics = rollout.collect(learner.model)
    finally:
        rollout.close()
    corps = rollout.inputs[..., IN3_CORP:IN3_PRIVATE].unflatten(-1, (D.NUM_CORPS, TW3_CORP))
    assert (corps[..., 78:90] > 0).any((0, 1, 2)).all()
    tables = torch.from_numpy(rollout.opponents.tables)
    assert tables.reshape(2, 24).sum(1).tolist() == [12, 12] and rollout.own[:, ~tables].all()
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


def test_each_game_s_opponents_play_at_a_temperature_of_their_own(config, tmp_path):
    """Drawn when the game is seated, within the range and evenly in its logarithm;
    the seating is that of a run at temperature 1."""
    paths = [[_checkpoint(tmp_path, config, i), 1.0] for i in range(2)]
    plain, varied = (Opponents(config, tiny_ppo(num_envs=4096, opponents=paths, opponent_share=1.0, **extra), CPU, seed=3)
                     for extra in ({}, {"opponent_temperature": (0.5, 2.0)}))
    s = slice(2048, 4096)
    env: Any = SimpleNamespace(num_players=np.full(4096, 4), actor=np.random.default_rng(0).integers(0, 4, 4096))
    turns = [opponents.turns(env, s)[1] for opponents in (plain, varied)]
    np.testing.assert_array_equal(plain.seat, varied.seat)
    np.testing.assert_array_equal(plain.model, varied.model)
    assert (plain.temperature == 1).all() and all((heat == 1).all() for _, heat in turns[0])
    drawn = varied.temperature[s].copy()
    assert 0.5 <= drawn.min() < 0.51 and 1.96 < drawn.max() <= 2 and abs((drawn < 1).mean() - 0.5) < 0.05
    varied.starting[2048:2058] = True
    varied.turns(env, s)
    assert ((varied.temperature[s] != drawn).nonzero()[0] < 10).all() and varied.temperature[2048] != drawn[0]

    logits = torch.tensor([0.0, 1.0, -torch.inf])
    varied.forward = lambda model, inputs, legal, amp: (logits.expand(len(inputs), 3), None)  # type: ignore[assignment]
    actions = torch.full((2048, 1), -1)
    torch.manual_seed(0)
    varied.play(turns[1], torch.zeros(2048, 1), torch.ones(2048, 3), actions, None)
    for rows, heat in turns[1]:
        assert (heat == torch.from_numpy(drawn)[rows]).all() and set(actions[rows].flatten().tolist()) == {0, 1}
        for part in (heat < 1, heat >= 1):
            want = torch.sigmoid(1 / heat[part]).mean()
            assert abs(actions[rows][part].float().mean() - want) < 0.07
    assert (actions >= 0).sum() == sum(len(rows) for rows, _ in turns[1])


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
            sides = Opponents(run_config, ppo, CPU, seed=0).side_options
            assert sides == ([] if message is None else [sides[0], sides[0] | message])
            assert not sides or all(getattr(run_config, name) == value for name, value in sides[0].items())
            continue
        with pytest.raises(ValueError, match=message):
            Rollout(run_config, ppo, CPU, seed=0)


def test_an_opponent_moves_as_it_was_trained_to(tmp_path):
    """The run may pass through three rounds of income in a row; its opponent, once
    one has paid out, buys if it can. A game's first decision is offered as the run's."""
    run = tiny_config(num_workers=2, min_players=3, max_players=5, auction_no_stalling=False, auction_minimum_bids=True,
                      auction_pass_limit=3)
    path = _checkpoint(tmp_path, dataclasses.replace(run, auction_no_stalling=True, auction_pass_limit=0))
    opponents = Opponents(run, tiny_ppo(num_envs=64, opponents=[(path, 1)], opponent_share=0.5), CPU, seed=0)
    passes, buys, rng, seen = int(K.AUCTION_PASS), int(K.AUCTION_BUY), np.random.default_rng(0), {True: 0, False: 0}
    game = get_game(run)
    root = game.new_game(5, 5, 0)
    with VecEnv(run, num_envs=64, num_workers=2, seed=0, side_options=opponents.side_options) as env:
        for _ in range(60):
            for g in range(env.groups):
                env.wait(g)
                s = env.slice(g)
                opponents.finish(env, s)
                theirs, _ = opponents.turns(env, s)
                for i in range(s.start, s.stop):
                    state = game.scratch_state(root, env.states[i].copy())
                    paid = TURN.auction_pass_payouts(state)
                    if env.phase[i] == K.DPHASE_AUCTION and 0 < paid < 3 and env.legal[i, buys]:
                        assert env.legal[i].sum() == 1 if theirs[i - s.start] else env.legal[i, passes]
                        seen[bool(theirs[i - s.start])] += 1
                actions = random_actions(env.legal[s], rng)
                keen = (env.phase[s] == K.DPHASE_AUCTION) & env.legal[s, passes].astype(bool) & (rng.random(len(actions)) < 0.8)
                env.actions[s] = np.where(keen, passes, actions)
                env.send(g)
    assert min(seen.values()) > 20, seen


def test_a_run_with_opponents(tmp_path, capsys):
    """End to end, reading the dividend record and the optional inputs, from a network that does not and against it."""
    reads = dict.fromkeys(("dividend_record", "track_offers", "planning_inputs", "skip_repeats"), True)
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
    refused = dataclasses.replace(config, skip_repeats=False, checkpoint_dir=str(tmp_path / "other"))
    with pytest.raises(ValueError, match="this run needs skip_repeats too"):
        train(refused, ppo, CPU, init=str(tmp_path / "run" / "checkpoint_epoch_0000.pt"))
