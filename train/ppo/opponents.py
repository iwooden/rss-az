"""Tables of other networks: ``PPOConfig.opponents`` and ``opponent_share``.

In a fixed share of the environments each game seats the network being trained
once, at a seat drawn at random, and one opponent, drawn by weight, at every
other seat, where it plays its own move probabilities.
"""

from __future__ import annotations

import random
from typing import Any, cast

import numpy as np
import torch

from train.config import TrainingConfig
from train.ppo.config import PPOConfig
from train.ppo.learner import forward
from train.ppo.match import load_player
from train.ppo.vec_env import VecEnv, packed_layout


def load_opponent(path: str, config: TrainingConfig, device: torch.device) -> torch.nn.Module:
    """A checkpoint's network, refused unless it knows the games of ``config``'s run."""
    from games.g1889_tournament import SEAT_OPTIONS, resolve_game_rules

    player = load_player(path, device)
    theirs = player.config
    if (packed_layout(theirs), theirs.effective_max_players) != (packed_layout(config), config.effective_max_players):
        raise ValueError(f"opponent {path} reads different inputs than this run")
    if unknown := sorted(set(config.iter_player_counts()) - set(theirs.iter_player_counts())):
        raise ValueError(f"opponent {path} was not trained for games of {unknown} players")
    resolve_game_rules(["this run", path], [config, theirs])
    # A limit that only this run has just takes some of the opponent's moves away.
    if limits := [name for name in SEAT_OPTIONS if getattr(theirs, name) and not getattr(config, name)]:
        raise ValueError(f"opponent {path} was trained without moves this run allows: {', '.join(limits)}")
    return player.model


class Opponents:
    """The tables' seating, and their opponents' moves."""

    def __init__(self, config: TrainingConfig, ppo: PPOConfig, device: torch.device, seed: int | str) -> None:
        self.models = [load_opponent(path, config, device) for path, _ in ppo.opponents]
        self.weights = [weight for _, weight in ppo.opponents]
        self.track_offers = any(cast(Any, model).cfg.track_offers for model in self.models)
        self.rng = random.Random(f"{seed}/opponents")
        group = ppo.num_envs // 2
        # Which environments are such tables: as many of each half, which play in turn.
        self.tables = np.arange(ppo.num_envs) % group < round(ppo.opponent_share * group)
        self.starting = self.tables.copy()  # whose game is not seated yet
        self.seat = np.zeros(ppo.num_envs, int)  # the learning one
        self.model = np.zeros(ppo.num_envs, int)

    def finish(self, env: VecEnv, s: slice) -> np.ndarray:
        """The learning seats' results in the tables' games that the last actions ended."""
        over = np.flatnonzero(self.tables[s] & env.done[s].astype(bool)) + s.start
        self.starting[over] = True
        return env.terminal_values[over, self.seat[over]]

    def play(
        self, env: VecEnv, s: slice, inputs: torch.Tensor, legal: torch.Tensor, actions: torch.Tensor,
        amp_dtype: torch.dtype | None,
    ) -> np.ndarray:
        """Overwrite ``actions`` where an opponent is to move. Returns where it is."""
        for i in np.flatnonzero(self.starting[s]) + s.start:
            self.seat[i] = self.rng.randrange(int(env.num_players[i]))
            self.model[i] = self.rng.choices(range(len(self.models)), self.weights)[0]
        self.starting[s] = False
        theirs = self.tables[s] & (env.actor[s] != self.seat[s])
        for k, model in enumerate(self.models):
            rows = torch.from_numpy(np.flatnonzero(theirs & (self.model[s] == k))).to(actions.device)
            if len(rows):
                logits, _ = forward(model, inputs[rows], legal[rows], amp_dtype)
                actions[rows] = torch.multinomial(logits.softmax(-1), 1)
        return theirs
