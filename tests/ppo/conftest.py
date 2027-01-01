"""PPO tests: small models and few, short games, on the CPU."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from train.config import TrainingConfig
from train.ppo.config import PPOConfig

DATA = Path(__file__).resolve().parents[2] / "g1889" / "data"
CONFIGS = Path(__file__).resolve().parents[2] / "train_configs"


def tiny_config(**changes: object) -> TrainingConfig:
    """v3's training config with a one-layer model, and without the options that tests turn on themselves."""
    config = TrainingConfig.from_json((CONFIGS / "1889-v3.json").read_text())
    plain = dict(auction_no_stalling=True, auction_minimum_bids=False, auction_pass_limit=0, train_price_keep_one=False,
                 track_offers=False, planning_inputs=False, lay_distances=False, skip_repeats=False)
    return dataclasses.replace(config, d_model=32, num_layers=1, num_heads=2, **plain | changes)  # type: ignore[arg-type]


@pytest.fixture(scope="session")
def config() -> TrainingConfig:
    return tiny_config()


def random_actions(legal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A uniform legal slot a row."""
    row, slot = np.nonzero(legal)
    counts = np.bincount(row, minlength=len(legal))
    first = np.cumsum(counts) - counts
    return slot[first + (rng.random(len(legal)) * counts).astype(int)]


def tiny_ppo(**changes: object) -> PPOConfig:
    """A few short rollouts, half of them from the opening, on the CPU."""
    options: dict[str, object] = dict(
        num_envs=8, rollout_steps=16, minibatch_size=16, opening_weight=0.5,
        starts=[("g1889/data/random_starts_sr1.npz", 0.5)], amp_dtype=None, eval_interval=0, stall_minutes=0,
    )
    return PPOConfig.from_dict(options | changes)
