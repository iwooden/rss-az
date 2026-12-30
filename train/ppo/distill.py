"""Train a new network to copy a strong one, for PPO to go on from:

    python -m train.ppo.distill --config CONFIG --teacher CHECKPOINT --out FOLDER
    python -m train.ppo --config CONFIG --init FOLDER/checkpoint_epoch_NNNN.pt

The student is a network of random weights with CONFIG's size and inputs, which
the PPO run after it uses unchanged. So it can read inputs that the teacher does
not, and learns with them in place from its first step. The games are played under
CONFIG, with its starts and its opponents. Each iteration plays a rollout and
trains once on every decision in it: on the teacher's policy and values there.

FOLDER gets the checkpoints, numbered by iteration, and TensorBoard's ``runs``.
There is no resuming: a run takes less than an hour on a 5090.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from nn.model_contract import optional_inputs
from train.checkpoint import save_checkpoint
from train.config import TrainingConfig
from train.gpu import detect_gpu
from train.main import _start_shutdown_listener
from train.ppo.__main__ import Watchdog, check_evaluation, evaluate
from train.ppo.config import PPOConfig, load_config
from train.ppo.learner import Learner, Rollout
from train.ppo.match import Player
from train.ppo.opponents import load_opponent


def _option(default: float, meaning: str) -> Any:
    return field(default=default, metadata={"help": meaning})


@dataclass(frozen=True)
class DistillOptions:
    """The command line's options. ``Rate`` explains those of the learning rate."""

    learning_rate: float = _option(1e-3, "the highest learning rate; the config's is for the PPO run")
    warmup_iterations: float = _option(1.0, "iterations over which the rate rises to it")
    window: int = _option(10, "iterations whose mean KL is compared with that of as many before them")
    min_gain: float = _option(0.1, "cut the rate once the KL falls by less than this share from window to window")
    lr_cut: float = _option(0.3, "what a cut multiplies the rate by")
    lr_cuts: int = _option(3, "cuts before the run ends")
    max_iterations: int = _option(200, "end after this many at the latest")
    student_from: int = _option(10, "from this iteration on, the student plays every second rollout; 0 = never")
    unseen_rows: int = _option(16384, "decisions of each rollout to measure the student on before it trains on them")
    save_every: int = _option(20, "iterations between checkpoints; 0 = only at the end")
    match_every: int = _option(50, "iterations between matches against the teacher; 0 = only at the end")

    def __post_init__(self) -> None:
        def require(ok: bool, message: str) -> None:
            if not ok:
                raise ValueError(message)

        require(0 < self.learning_rate < float("inf") and self.warmup_iterations > 0,
                "learning_rate and warmup_iterations must be positive")
        require(self.window >= 2, f"window must be at least 2, got {self.window}")
        require(0 <= self.min_gain < 1, f"min_gain must be in [0, 1), got {self.min_gain}")
        require(0 < self.lr_cut < 1 and self.lr_cuts >= 0, "lr_cut must be between 0 and 1, and lr_cuts at least 0")
        require(self.max_iterations >= 2 * self.window * (self.lr_cuts + 1),
                "max_iterations must have room for two windows before each cut and after the last: "
                f"{2 * self.window * (self.lr_cuts + 1)}, got {self.max_iterations}")
        require(min(self.student_from, self.save_every, self.match_every) >= 0 and self.unseen_rows >= 1,
                "student_from, save_every, and match_every must be >= 0, and unseen_rows >= 1")

    def student_plays(self, iteration: int) -> bool:
        return 0 < self.student_from <= iteration and (iteration - self.student_from) % 2 == 0


class Rate:
    """The learning rate, and when to end the run.

    The rate rises to ``learning_rate`` and stays there while the student still
    gets closer to the teacher: while the mean KL of the last ``window``
    iterations is at least ``min_gain`` below that of the ``window`` before. Then
    it is cut, times ``lr_cut``, and two new windows begin. When the student gets
    no closer after ``lr_cuts`` cuts either, the run ends.

    A cut also comes when the iterations left are just enough for two windows at
    each lower rate, so a run that ends at ``max_iterations`` has had them all.

    The KL is measured on decisions the student has not trained on, and counts in the
    rollouts that the teacher played: the student's own change as it learns. The
    windows also begin anew when the student starts to play, as the games change then.
    ``window`` should span a game (some 8 iterations of 64 decisions): all games start
    at once, and the KL goes up and down with how far they are.
    """

    def __init__(self, options: DistillOptions) -> None:
        self.options = options
        self.cuts = 0
        self.kls: list[float] = []

    def at(self, iterations: float) -> float:
        """The rate after so many iterations; a fraction is partway through one."""
        o = self.options
        return o.learning_rate * o.lr_cut ** self.cuts * min(1.0, iterations / o.warmup_iterations)

    def follow(self, iteration: int, kl: float) -> bool:
        """Take in an iteration's KL, nan if the student played, and cut the rate if
        it is time. Returns whether to go on."""
        o = self.options
        if iteration == o.student_from:
            self.kls.clear()
        self.kls.append(kl)
        stalled = len(self.kls) >= 2 * o.window and (
            np.nanmean(self.kls[-o.window:]) > (1 - o.min_gain) * np.nanmean(self.kls[-2 * o.window:-o.window]))
        if not stalled and o.max_iterations - iteration > 2 * o.window * (o.lr_cuts - self.cuts):
            return True
        if self.cuts == o.lr_cuts:
            return False
        self.cuts += 1
        self.kls.clear()
        return True


def with_floors(policy: torch.Tensor, legal: torch.Tensor, certainty_cap: int) -> torch.Tensor:
    """``policy`` with each legal move raised to ``PPOConfig.certainty_cap``'s floor.
    The moves above the floor pay for it, each by its share of what they have above
    it: nearly all from the favorite, and their order stays."""
    floors = legal / (certainty_cap * (legal.sum(1, keepdim=True) - 1).clamp_min(1))
    raised = policy.maximum(floors)
    above = raised - floors
    return raised - above * (raised.sum(1, keepdim=True) - 1) / above.sum(1, keepdim=True)


def value_error(values: torch.Tensor, wanted: torch.Tensor, players: torch.Tensor) -> torch.Tensor:
    """Each row's mean squared error over the players in its game."""
    seated = torch.arange(values.shape[1], device=values.device) < players[:, None]
    return ((values - wanted).square() * seated).sum(1) / players


class Student(Learner):
    """A ``Learner`` that ``teach`` trains, on a teacher's answers, in place of ``update``."""

    def __init__(
        self, config: TrainingConfig, ppo: PPOConfig, options: DistillOptions, teacher: Player, device: torch.device,
    ) -> None:
        super().__init__(config, ppo, device)
        self.options, self.teacher, self.rate = options, teacher, Rate(options)

    def minibatches(self, rollout: Rollout) -> torch.Tensor:
        """Every decision of a rollout once, in random order: (batches, size)."""
        rows, size = torch.randperm(rollout.actions.numel(), device=self.device), self.ppo.minibatch_size
        return rows[:len(rows) // size * size].view(-1, size)

    def answers(self, inputs: torch.Tensor, legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The policy and values to copy."""
        with torch.no_grad():
            logits, values = self.forward(self.teacher.model, inputs, legal, self.amp_dtype)
            policy = logits.softmax(-1)
            return with_floors(policy, legal, cap) if (cap := self.ppo.certainty_cap) else policy, values

    def divergence(
        self, model: torch.nn.Module, inputs: torch.Tensor, legal: torch.Tensor, policy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Each row's KL from ``policy`` to ``model``'s, whose logits and values follow."""
        logits, values = self.forward(model, inputs, legal, self.amp_dtype)
        return F.kl_div(logits.log_softmax(-1), policy, reduction="none").sum(1), logits, values

    @torch.no_grad()
    def measure(self, rollout: Rollout, minibatches: torch.Tensor) -> dict[str, float]:
        """How close the student is to the teacher in the first ``unseen_rows`` of the
        minibatches, over the decisions with a choice."""
        inputs, legal, players = _decisions(rollout)
        self.model.eval()
        rows = []
        for i in minibatches[:max(1, self.options.unseen_rows // minibatches.shape[1])]:
            policy, wanted = self.answers(inputs[i], legal[i])
            kl, logits, values = self.divergence(self.model, inputs[i], legal[i], policy)
            averaged_kl, _, _ = self.divergence(self.average, inputs[i], legal[i], policy)
            same = (logits.argmax(1) == policy.argmax(1)).float()
            errors = [value_error(v, wanted, players[i]) for v in (values, torch.zeros_like(values))]
            rows.append(torch.stack([kl, averaged_kl, same, *errors], 1)[legal[i].sum(1) > 1])
        names = ("kl", "averaged_kl", "same_first_choice", "value_error", "value_error_of_0")
        return dict(zip(names, torch.cat(rows).mean(0).tolist(), strict=True))

    def teach(self, rollout: Rollout, minibatches: torch.Tensor) -> int:
        """Train on every minibatch. Returns the steps skipped for an overflow."""
        inputs, legal, players = _decisions(rollout)
        self.model.train()
        skipped = 0
        for n, i in enumerate(minibatches):
            for optimizer in self.optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = self.rate.at(self.iteration + (n + 1) / len(minibatches))
            policy, wanted = self.answers(inputs[i], legal[i])
            kl, _, values = self.divergence(self.model, inputs[i], legal[i], policy)
            choice = legal[i].sum(1) > 1
            policy_loss = (kl * choice).sum() / choice.sum().clamp_min(1)
            loss = policy_loss + self.config.value_loss_weight * value_error(values, wanted, players[i]).mean()
            skipped += not self._step(loss).isfinite()
        self._update_average()
        self.iteration += 1
        return skipped


def _decisions(rollout: Rollout) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The inputs, legal moves, and player counts of a rollout's decisions, whoever made them."""
    steps = rollout.steps
    return rollout.inputs[:steps].flatten(0, 1), rollout.legal[:steps].flatten(0, 1), rollout.num_players.flatten()


def check_inputs(name: str, model: torch.nn.Module, inputs: torch.Tensor) -> None:
    """Raises if a group of optional inputs that ``model`` reads is zero in all of a rollout."""
    filled: dict[str, tuple[int, int]] = cast(Any, model).optional_inputs_filled(inputs)
    if blank := [option for option, (count, _) in filled.items() if not count]:
        raise ValueError(f"the {name} reads {' and '.join(blank)}, all zero in the first rollout: either nothing fills "
                         "them, or no game got to where they matter (then give ppo.starts later positions)")
    if filled:
        print(f"Optional inputs of the {name} that are filled: "
              + ", ".join(f"{option} {count} of {of}" for option, (count, of) in filled.items()))


def _report(config: TrainingConfig, teacher: Player) -> None:
    """What the teacher was trained under that the games or their results differ in."""
    from games.g1889_starts import engine_options

    ours, theirs = ({**engine_options(c), **{name: getattr(c, name) for name in (
        "terminal_blend", "terminal_rank_tau", "terminal_margin_scale")}} for c in (config, teacher.config))
    if different := [f"{name} {theirs[name]}, here {ours[name]}" for name in ours if ours[name] != theirs[name]]:
        print(f"The teacher answers as it was trained, under other settings: {'; '.join(different)}")


def save(student: Student, folder: Path, metrics: dict[str, float]) -> Path:
    """The averaged weights, numbered by iteration."""
    path = folder / f"checkpoint_epoch_{student.iteration:04d}.pt"
    partial = path.with_suffix(".tmp")
    state: dict[str, object] = {"distill": dataclasses.asdict(student.options) | {"teacher": student.teacher.name}}
    save_checkpoint(partial, student.iteration, student.average, state, student.config, metrics, {})
    os.replace(partial, path)
    return path


def distill(
    config: TrainingConfig, ppo: PPOConfig, options: DistillOptions, teacher_path: str, folder: Path,
    device: torch.device,
) -> tuple[Student, Path]:
    """Train a student until ``Rate`` ends it, or ``q``. Returns it and its last checkpoint."""
    if folder.resolve() == Path(config.checkpoint_dir).resolve() or any(folder.glob("checkpoint_epoch_*.pt")):
        raise ValueError(f"{folder} already has checkpoints, or is the config's checkpoint_dir, which the PPO run needs "
                         "for its own: choose another folder")
    watchdog = Watchdog(ppo.stall_minutes)
    watchdog.pat()
    torch.manual_seed(config.seed)
    teacher, _ = load_opponent(teacher_path, config, device)
    student = Student(config, ppo, options, teacher, device)
    check_evaluation(student, [teacher])
    print(f"{sum(p.numel() for p in student.model.parameters()):,} parameters, to copy {teacher.name}'s "
          f"{sum(p.numel() for p in teacher.model.parameters()):,}")
    _report(config, teacher)

    stop = _start_shutdown_listener()
    print("Press q + Enter to save and quit")
    writer = SummaryWriter(str(folder / "runs"))
    writer.add_text("config", f"```\n{config.to_json()}\n{ppo}\n{options}\n{teacher_path}\n```", 0)
    # The games' inputs serve both networks.
    rollout = Rollout(dataclasses.replace(config, **optional_inputs(config, teacher.config)), ppo, device, config.seed)
    trained, skipped = 0.0, 0
    try:
        while True:
            watchdog.pat()
            start, iteration = time.perf_counter(), student.iteration
            student_plays = options.student_plays(iteration)
            rollout.collect(student.model if student_plays else teacher.model)
            played = time.perf_counter() - start
            if iteration == 0:
                for name, model in (("student", student.model), ("teacher", teacher.model)):
                    check_inputs(name, model, _decisions(rollout)[0])
            minibatches = student.minibatches(rollout)
            rates = student.measure(rollout, minibatches)
            player = "student" if student_plays else "teacher"
            metrics = {f"distill/{player}_games/{name}": value for name, value in rates.items()} | {
                "distill/learning_rate": student.rate.at(iteration), "distill/skipped_steps": skipped,
                "time/collect_seconds": played, "time/train_seconds": trained}
            for tag, value in metrics.items():
                writer.add_scalar(tag, value, iteration)
            print(f"iteration {iteration}, {player}'s games: KL {rates['kl']:.4f} (averaged weights "
                  f"{rates['averaged_kl']:.4f}), same first choice {rates['same_first_choice']:.1%}, value error "
                  f"{rates['value_error']:.4f} (guessing 0: {rates['value_error_of_0']:.4f}) | "
                  f"lr {metrics['distill/learning_rate']:.1e}, play {played:.1f} s, train {trained:.1f} s"
                  + (f" | {skipped} steps skipped" if skipped else ""), flush=True)

            goes_on = student.rate.follow(iteration, float("nan") if student_plays else rates["kl"])
            last = not goes_on or stop.is_set()
            path = None
            if last or options.save_every and iteration and iteration % options.save_every == 0:
                path = save(student, folder, metrics)
                print(f"Saved {path}", flush=True)
            if last or options.match_every and iteration and iteration % options.match_every == 0:
                evaluate(student, [teacher], writer, watchdog)
            if last:
                assert path is not None
                return student, path
            watchdog.pat()
            start = time.perf_counter()
            skipped = student.teach(rollout, minibatches)
            trained = time.perf_counter() - start
    finally:
        watchdog.pat()
        rollout.close()
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help='the student\'s: a JSON config with a "ppo" section')
    parser.add_argument("--teacher", required=True, help="a checkpoint, which may read other inputs than the student")
    parser.add_argument("--out", required=True, type=Path, help="a folder for the checkpoints")
    options = dataclasses.fields(DistillOptions)
    for option in options:
        parser.add_argument("--" + option.name.replace("_", "-"), type=type(option.default), default=option.default,
                            help=f"{option.metadata['help']} (default: {option.default})")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config, ppo = load_config(args.config)
    device = torch.device(args.device)
    gpu = detect_gpu(device.type)
    print(f"GPU optimizations ({gpu.vendor}): {gpu.apply_optimizations()}")
    _, path = distill(config, ppo, DistillOptions(**{o.name: getattr(args, o.name) for o in options}),
                      args.teacher, args.out, device)
    print(f"Go on with: python -m train.ppo --config {args.config} --init {path}")


if __name__ == "__main__":
    main()
