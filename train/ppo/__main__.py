"""PPO training: ``python -m train.ppo --config train_configs/1889-v3.json``.

An epoch is ``iterations_per_epoch`` iterations, and ends with a checkpoint and,
every ``eval_interval`` epochs, matches against ``eval_opponents``. Checkpoints
are ``train.checkpoint``'s, so tournaments, live play, and analysis load them;
the model in them is the average of the weights. ``--resume latest`` continues
from the newest one with new games, or starts afresh if there is none, so
this keeps a run going through crashes and hangs (``stall_minutes``):

    until python -m train.ppo --config CONFIG --resume latest; do sleep 5; done
"""

from __future__ import annotations

import argparse
import dataclasses
import faulthandler
import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.tensorboard import SummaryWriter

from train.checkpoint import cleanup_checkpoints, find_latest_checkpoint, load_checkpoint, save_checkpoint
from train.config import TrainingConfig
from train.gpu import detect_gpu
from train.main import _start_shutdown_listener
from train.ppo.config import PPOConfig, load_config
from train.ppo.learner import Learner, Rollout
from train.ppo.match import Player, load_player, play_match


class Watchdog:
    """Exits with every thread's traceback unless ``pat`` is called in time."""

    def __init__(self, minutes: float) -> None:
        self.minutes = minutes

    def pat(self) -> None:
        if self.minutes:
            faulthandler.dump_traceback_later(self.minutes * 60, exit=True)

    def stop(self) -> None:
        faulthandler.cancel_dump_traceback_later()


def save(learner: Learner, metrics: dict[str, float]) -> Path:
    """Write the checkpoint of the epoch in progress, over any earlier one of its own."""
    epoch = (learner.iteration - 1) // learner.ppo.iterations_per_epoch
    path = Path(learner.config.checkpoint_dir) / f"checkpoint_epoch_{epoch:04d}.pt"
    partial = path.with_suffix(".tmp")
    state: dict[str, Any] = {"ppo": learner.state_dict(), "ppo_config": dataclasses.asdict(learner.ppo)}
    save_checkpoint(partial, epoch, learner.average, state, learner.config, metrics, {})
    os.replace(partial, path)  # so that a crash leaves no half-written latest
    return path


def summary(learner: Learner, metrics: dict[str, float]) -> str:
    m = metrics
    line = (
        f"iteration {learner.iteration}: {learner.games:,} games, "
        f"{m['time/collect_seconds']:.1f} + {m['time/train_seconds']:.1f} s | "
        f"value loss {m['ppo/value_loss']:.4f}, entropy {m['ppo/entropy']:.3f}, KL {m['ppo/kl']:.4f}, "
        f"lr {m['ppo/learning_rate']:.1e}"
    )
    if "games/trains_5" in m:
        line += (f" | 5/6/D {m['games/trains_5']:.2f}/{m['games/trains_6']:.2f}/{m['games/trains_D']:.2f}, "
                 f"par {m['games/mean_par']:.0f}, {m['games/decisions']:.0f} decisions")
    if m["ppo/skipped_steps"]:
        line += f" | {m['ppo/skipped_steps']:.0f} steps skipped"
    return line


def evaluate(learner: Learner, opponents: list[Player], writer: SummaryWriter, watchdog: Watchdog) -> None:
    """Play the averaged weights against each opponent."""
    ppo = learner.ppo
    player = Player("current", learner.average, learner.config)
    for opponent in opponents:
        watchdog.pat()
        for position, result in play_match(
            player, opponent, games=ppo.eval_games, positions=ppo.eval_positions,
            positions_path=ppo.eval_positions_path, temperature=ppo.eval_temperature,
            num_workers=learner.config.num_workers, amp_dtype=learner.amp_dtype,
        ).items():
            print(f"  v {opponent.name}, {position}: {result}", flush=True)
            writer.add_scalar(f"match/{opponent.name}/{position}", result.value, learner.iteration)


def train(
    config: TrainingConfig, ppo: PPOConfig, device: torch.device, *, resume: str = "", init: str = "",
) -> Learner:
    torch.manual_seed(config.seed)
    learner = Learner(config, ppo, device)
    checkpoint = None
    if resume:
        checkpoint = find_latest_checkpoint(Path(config.checkpoint_dir)) if resume == "latest" else Path(resume)
    if checkpoint is not None:
        saved = load_checkpoint(checkpoint, device)
        state: Any = saved["trainer_state"]
        if "ppo" not in state:
            raise ValueError(f"{checkpoint} is not a PPO checkpoint: start from its weights with --init")
        learner.load_state_dict(saved["model_state_dict"], state["ppo"])
        torch.manual_seed(config.seed + learner.iteration)
        print(f"Resumed {checkpoint} at iteration {learner.iteration}")
    elif init:
        learner.start_from(load_checkpoint(Path(init), device)["model_state_dict"])
        print(f"Starting from the weights of {init}")
    # Before the games start: a bad path should fail now, not after an epoch.
    opponents = [load_player(path, device) for path in ppo.eval_opponents] if ppo.eval_interval else []
    total = config.num_epochs * ppo.iterations_per_epoch
    print(f"{sum(p.numel() for p in learner.model.parameters()):,} parameters; iterations {learner.iteration} to {total}")

    stop = _start_shutdown_listener()
    print("Press q + Enter to save and quit")
    watchdog = Watchdog(ppo.stall_minutes)
    watchdog.pat()
    # purge_step hides what a run logged after the checkpoint it resumes from.
    writer = SummaryWriter(config.tensorboard_dir, purge_step=learner.iteration + 1 if learner.iteration else None)
    writer.add_text("config", f"```\n{config.to_json()}\n{ppo}\n```", learner.iteration)
    rollout = Rollout(config, ppo, device, seed=f"{config.seed}/{learner.iteration}")
    metrics: dict[str, float] = {}
    saved_at = learner.iteration
    try:
        while learner.iteration < total and not stop.is_set():
            watchdog.pat()
            metrics = learner.iterate(rollout)
            for tag, value in metrics.items():
                writer.add_scalar(tag, value, learner.iteration)
            print(summary(learner, metrics), flush=True)
            epoch, partway = divmod(learner.iteration, ppo.iterations_per_epoch)
            if partway:
                continue
            if epoch % config.checkpoint_interval == 0:
                print(f"Saved {save(learner, metrics)}", flush=True)
                saved_at = learner.iteration
                cleanup_checkpoints(Path(config.checkpoint_dir), config.keep_last_n)
            if opponents and epoch % ppo.eval_interval == 0:
                evaluate(learner, opponents, writer, watchdog)
        if learner.iteration > saved_at:
            print(f"Saved {save(learner, metrics)}")
    finally:
        watchdog.stop()
        rollout.close()
        writer.close()
    return learner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help='a JSON config with a "ppo" section')
    parser.add_argument("--resume", default="", help='a checkpoint of this run, or "latest"')
    parser.add_argument("--init", default="", help="a checkpoint of the same architecture to take starting weights from")
    parser.add_argument("--num-epochs", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config, ppo = load_config(args.config)
    if args.num_epochs is not None:
        config.num_epochs = args.num_epochs
    device = torch.device(args.device)
    gpu = detect_gpu(device.type)
    print(f"GPU optimizations ({gpu.vendor}): {gpu.apply_optimizations()}")
    train(config, ppo, device, resume=args.resume, init=args.init)


if __name__ == "__main__":
    main()
