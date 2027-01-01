"""``train.ppo.distill``: a new network copies another one, and PPO goes on from it."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from nn import create_model
from train.checkpoint import load_checkpoint, load_model_from_checkpoint, save_checkpoint
from train.config import TrainingConfig
from train.ppo.__main__ import train
from train.ppo.config import PPOConfig
from train.ppo.distill import DistillOptions, Rate, distill, with_floors

from tests.ppo.conftest import tiny_config, tiny_ppo

CPU = torch.device("cpu")
LATE_STARTS = dict(opening_weight=0.0, starts=[("g1889/data/human_starts_v3_train.npz", 1.0)])


def _teacher(directory: Path, config: TrainingConfig) -> str:
    """A new network, but one that tells moves and players apart."""
    torch.manual_seed(1)
    model = create_model(config)
    for name in ("choice_out.weight", "value_head.2.weight"):
        torch.nn.init.normal_(model.get_parameter(name), std=20 if "choice" in name else 5)
    path = directory / "teacher" / "checkpoint_epoch_0000.pt"
    save_checkpoint(path, 0, model, {}, config, {}, {})
    return str(path)


@pytest.mark.parametrize("cap", [3, 100])
def test_floors_raise_the_moves_below_them_and_keep_the_order(cap):
    torch.manual_seed(0)
    legal = torch.rand(500, 12) < torch.linspace(0.1, 1, 500)[:, None]
    legal[:, 0] = True
    policy = (10 * torch.randn(500, 12)).masked_fill(~legal, -1e9).softmax(1)
    policy[0], legal[0] = torch.tensor([0.4999, 0.5001] + [0] * 10), torch.arange(12) < 6  # all but a tie
    raised = with_floors(policy, legal, cap)
    moves = legal.sum(1)
    torch.testing.assert_close(raised.sum(1), torch.ones(500))
    assert not raised[~legal].any()
    floors = 1 / (cap * (moves - 1).clamp_min(1))
    assert ((raised >= floors[:, None] * (1 - 1e-5)) | ~legal).all()
    assert (raised.max(1).values >= 1 - 1 / cap - 1e-6)[policy.max(1).values > 1 - 1e-6].all()
    # What was below its floor is at it, and the rest keep their order: the favorite above all.
    low = legal & (policy < floors[:, None])
    assert low.any() and torch.allclose(raised[low], floors[:, None].expand_as(raised)[low], rtol=1e-4)
    assert (raised.argmax(1) == policy.argmax(1)).all()
    fine = ~low.any(1)
    assert fine.any()
    torch.testing.assert_close(raised[fine], policy[fine])


def _follow(options: DistillOptions, kl) -> tuple[list[int], int]:
    """The iterations at which the rate is cut and at which the run ends."""
    rate, cuts = Rate(options), []
    for iteration in range(options.max_iterations + 1):
        before = rate.cuts
        goes_on = rate.follow(iteration, math.nan if options.student_plays(iteration) else kl(iteration))
        cuts += [iteration] * (rate.cuts - before)
        assert rate.at(iteration + 1) == pytest.approx(options.learning_rate * options.lr_cut ** len(cuts))
        if not goes_on:
            return cuts, iteration
    raise AssertionError("past max_iterations")


def test_the_rate_is_cut_when_the_kl_stops_falling():
    options = DistillOptions(window=2, lr_cuts=2, max_iterations=40, student_from=0, min_gain=0.1)
    assert _follow(options, lambda i: 0.01) == ([3, 7], 11)
    # It falls until iteration 8.
    assert _follow(options, lambda i: 0.9 ** min(i, 8))[0][0] == 10
    # One that never stops gaining is still cut in time to train at every rate.
    assert _follow(options, lambda i: 0.5 ** i) == ([32, 36], 40)
    # The student starts to play at 10, and the KL is higher from then on: that is no stop,
    # and only the teacher's rollouts count, at 11, 13, and so on.
    plays = dataclasses.replace(options, student_from=10)
    assert _follow(plays, lambda i: 0.5 ** i if i < 10 else 1.0)[0][0] == 13
    assert Rate(dataclasses.replace(options, warmup_iterations=4)).at(1) == pytest.approx(options.learning_rate / 4)
    with pytest.raises(ValueError, match="room for two windows"):
        DistillOptions(max_iterations=79)


def _setup(directory: Path) -> tuple[TrainingConfig, PPOConfig, str]:
    """A student's config and its teacher, which reads the lays on offer, that the
    student does not, and none of the inputs that the student reads."""
    config = tiny_config(num_workers=2, num_epochs=1, weight_decay=0.0, checkpoint_interval=1, dividend_record=True,
                         planning_inputs=True, lay_distances=True, skip_repeats=True, auction_pass_limit=3,
                         checkpoint_dir=str(directory / "ppo"), tensorboard_dir=str(directory / "runs"))
    ppo = tiny_ppo(num_envs=32, rollout_steps=24, minibatch_size=48, iterations_per_epoch=1, certainty_cap=100,
                   eval_games=2, eval_positions=["q4"], **LATE_STARTS)
    return config, ppo, _teacher(directory, tiny_config(track_offers=True, auction_pass_limit=2))


def test_a_student_with_other_inputs_copies_its_teacher(tmp_path, monkeypatch, capsys):
    config, ppo, teacher = _setup(tmp_path)
    matches = []
    monkeypatch.setattr("train.ppo.distill.evaluate", lambda student, *_: matches.append(student.iteration))
    options = DistillOptions(learning_rate=4e-3, max_iterations=5, window=2, lr_cuts=0, student_from=2, save_every=2,
                             match_every=3)
    student, _ = distill(config, ppo, options, teacher, tmp_path / "student", CPU)
    assert matches == [3, 5]
    assert sorted(p.name for p in (tmp_path / "student").glob("*.pt")) == [
        f"checkpoint_epoch_000{i}.pt" for i in (2, 4, 5)]
    events = EventAccumulator(str(tmp_path / "student" / "runs"))
    events.Reload()
    scalars = {tag: {e.step: e.value for e in events.Scalars(tag)} for tag in events.Tags()["scalars"]}
    measured = {name: scalars[f"distill/teacher_games/{name}"]
                for name in ("kl", "averaged_kl", "value_error", "value_error_of_0")}
    assert list(measured["kl"]) == [0, 1, 3, 5] and list(scalars["distill/student_games/kl"]) == [2, 4]
    assert max(measured["kl"][5], measured["averaged_kl"][5]) < 0.25 * measured["kl"][0]
    assert measured["value_error"][5] < 0.1 * measured["value_error_of_0"][5]
    assert "auction_pass_limit 2, here 3" in capsys.readouterr().out

    # The targets are the teacher's own policy but for the cap.
    inputs, legal = torch.zeros(1, 1), torch.ones(1, 4, dtype=torch.bool)
    sure = torch.tensor([[20.0, 0.0, 0.0, 0.0]])
    student.forward = lambda *_: (sure, torch.zeros(1, 5))
    assert student.answers(inputs, legal)[0].tolist()[0] == pytest.approx([0.99] + [1 / 300] * 3)
    student.ppo = dataclasses.replace(ppo, certainty_cap=0)
    assert torch.equal(student.answers(inputs, legal)[0], sure.softmax(1))


@pytest.mark.slow
def test_ppo_goes_on_from_a_student(tmp_path, capsys):
    """Under the student's config, from the averaged weights in its last checkpoint, both at tables of several networks."""
    config, ppo, teacher = _setup(tmp_path)
    ppo = dataclasses.replace(ppo, opponents=[("self", 1.0), (teacher, 1.0, "payer")], opponent_share=0.5, opponent_draw="seat")
    options, out = DistillOptions(max_iterations=4, window=2, lr_cuts=0), tmp_path / "student"
    student, path = distill(config, ppo, options, teacher, out, CPU)
    assert "v teacher@0000, q4: " in capsys.readouterr().out  # the match at the end
    model, saved, _ = load_model_from_checkpoint(path, CPU)
    assert saved == config
    started = train(dataclasses.replace(config, learning_rate=1e-12), ppo, CPU, init=str(path))
    for a, b, c in zip(model.parameters(), student.average.parameters(), started.model.parameters(), strict=True):
        assert torch.equal(a, b)
        torch.testing.assert_close(a, c, atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="choose another folder"):
        distill(config, ppo, options, teacher, out, CPU)


@pytest.mark.parametrize("option, starts", [
    ("planning_inputs", LATE_STARTS), ("dividend_record", {"opening_weight": 1.0, "starts": []})])
def test_a_student_is_not_trained_on_blank_inputs(tmp_path, monkeypatch, option, starts):
    """Planning inputs that the games were not asked to fill, and a first rollout before any dividend."""
    config = tiny_config(num_workers=2, checkpoint_dir=str(tmp_path / "ppo"), **{option: True})
    monkeypatch.setattr("train.ppo.distill.optional_inputs", lambda *_: {"planning_inputs": False})
    ppo = tiny_ppo(eval_positions=["opening"], **starts)
    with pytest.raises(ValueError, match=f"the student reads {option}, all zero"):
        distill(config, ppo, DistillOptions(), _teacher(tmp_path, tiny_config()), tmp_path / "student", CPU)
    assert not list((tmp_path / "student").glob("*.pt"))


@pytest.mark.gpu
def test_a_student_learns_on_the_gpu(tmp_path):
    config = tiny_config(num_workers=2, planning_inputs=True, checkpoint_dir=str(tmp_path / "ppo"))
    ppo = tiny_ppo(num_envs=64, rollout_steps=32, minibatch_size=64, certainty_cap=100, amp_dtype="float16",
                   eval_games=2, eval_positions=["q4"], **LATE_STARTS)
    options = DistillOptions(learning_rate=3e-3, max_iterations=4, window=2, lr_cuts=0, match_every=0)
    student, path = distill(config, ppo, options, _teacher(tmp_path, tiny_config()), tmp_path / "student", torch.device("cuda"))
    metrics = load_checkpoint(path, CPU)["metrics"]
    assert metrics["distill/skipped_steps"] == 0 and all(p.isfinite().all() for p in student.average.parameters())
    assert metrics["distill/teacher_games/value_error"] < 0.2 * metrics["distill/teacher_games/value_error_of_0"]
