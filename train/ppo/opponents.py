"""Tables of other networks: ``PPOConfig.opponents`` and ``opponent_share``.

In a fixed share of the environments each game seats the network being trained
once, at a seat drawn at random, and one opponent, drawn by weight, at every
other seat, where it plays its own move probabilities.
"""

from __future__ import annotations

import math
import random
from typing import Any, cast

import numpy as np
import torch
from torch.nn import functional as F

from train.config import TrainingConfig
from train.ppo.config import PPOConfig
from train.ppo.learner import compiles, make_forward
from train.ppo.match import load_player
from train.ppo.vec_env import VecEnv, packed_layout

Turns = tuple[torch.Tensor, torch.Tensor]  # an opponent's rows, and the temperature it plays each at


def load_opponent(path: str, config: TrainingConfig, device: torch.device) -> tuple[torch.nn.Module, dict[str, int]]:
    """A checkpoint's network, refused unless it knows the games of ``config``'s run,
    and the options it moves under: neither the run nor its own training allows more."""
    from games.g1889_tournament import SEAT_OPTIONS, resolve_game_rules, strictest

    player = load_player(path, device)
    theirs = player.config
    if (packed_layout(theirs), theirs.effective_max_players) != (packed_layout(config), config.effective_max_players):
        raise ValueError(f"opponent {path} reads different inputs than this run")
    if unknown := sorted(set(config.iter_player_counts()) - set(theirs.iter_player_counts())):
        raise ValueError(f"opponent {path} was not trained for games of {unknown} players")
    resolve_game_rules(["this run", path], [config, theirs])
    return player.model, {name: strictest(name, (getattr(theirs, name), getattr(config, name))) for name in SEAT_OPTIONS}


class Opponents:
    """The tables' seating, and their opponents' moves."""

    def __init__(self, config: TrainingConfig, ppo: PPOConfig, device: torch.device, seed: int | str) -> None:
        loaded = [load_opponent(path, config, device) for path, _ in ppo.opponents]
        self.models = [model for model, _ in loaded]
        # What the run, side 0, and each opponent, sides 1 and up, move under; none if all alike.
        own = {name: getattr(config, name) for name in loaded[0][1]}
        self.side_options = [own, *(options for _, options in loaded)] if any(o != own for _, o in loaded) else []
        self.weights = [weight for _, weight in ppo.opponents]
        self.track_offers = any(cast(Any, model).cfg.track_offers for model in self.models)
        self.rng = random.Random(f"{seed}/opponents")
        # Its own, so that the seating does not depend on the temperatures.
        self.temperature_rng = random.Random(f"{seed}/temperatures")
        self.log_range = [math.log(t) for t in ppo.opponent_temperature]
        self.device = device
        self.forward = make_forward(ppo, device)
        group = ppo.num_envs // 2
        # Which environments are such tables: as many of each half, which play in turn.
        self.tables = np.arange(ppo.num_envs) % group < round(ppo.opponent_share * group)
        # A compiled network plays batches of one size, about a fifth above what it
        # usually has to play, and the rows beyond that in another. 0 = any size.
        rows = round(ppo.opponent_share * group) * 0.75 * np.array(self.weights) / sum(self.weights)
        self.batch = [32 * math.ceil(1.2 * n / 32) if compiles(ppo, device) else 0 for n in rows]
        self.starting = self.tables.copy()  # whose game is not seated yet
        self.seat = np.zeros(ppo.num_envs, int)  # the learning one
        self.model = np.zeros(ppo.num_envs, int)
        self.temperature = np.ones(ppo.num_envs, np.float32)

    def finish(self, env: VecEnv, s: slice) -> np.ndarray:
        """The learning seats' results in the tables' games that the last actions ended."""
        over = np.flatnonzero(self.tables[s] & env.done[s].astype(bool)) + s.start
        self.starting[over] = True
        return env.terminal_values[over, self.seat[over]]

    def turns(self, env: VecEnv, s: slice) -> tuple[np.ndarray, list[Turns]]:
        """Where in ``s`` an opponent is to move, and each one's rows and temperatures, on the device."""
        for i in np.flatnonzero(self.starting[s]) + s.start:
            self.seat[i] = self.rng.randrange(int(env.num_players[i]))
            self.model[i] = self.rng.choices(range(len(self.models)), self.weights)[0]
            self.temperature[i] = math.exp(self.temperature_rng.uniform(*self.log_range))
            if self.side_options:  # a game's first move, which is behind us, was offered under the run's
                env.sides[i] = self.model[i] + 1
                env.sides[i, self.seat[i]] = 0
        self.starting[s] = False
        theirs = self.tables[s] & (env.actor[s] != self.seat[s])
        rows = [np.flatnonzero(theirs & (self.model[s] == k)) for k in range(len(self.models))]
        return theirs, [(torch.from_numpy(r).to(self.device), torch.from_numpy(self.temperature[s][r]).to(self.device))
                        for r in rows]

    def play(
        self, turns: list[Turns], inputs: torch.Tensor, legal: torch.Tensor, actions: torch.Tensor,
        amp_dtype: torch.dtype | None,
    ) -> None:
        """Overwrite ``actions`` in the rows that ``turns`` gave each opponent."""
        for model, (theirs, temperatures), size in zip(self.models, turns, self.batch, strict=True):
            part = size or max(len(theirs), 1)
            for rows, temperature in zip(theirs.split(part), temperatures.split(part)):
                if len(rows):
                    padded = F.pad(rows, (0, max(size - len(rows), 0)))  # with row 0
                    logits, _ = self.forward(model, inputs[padded], legal[padded], amp_dtype)
                    actions[rows] = torch.multinomial((logits[:len(rows)] / temperature[:, None]).softmax(-1), 1)
