"""Other networks at the table: the checkpoints among ``PPOConfig.opponents``.

``train.ppo.vec_env`` draws who has which seat of a game. At their seats these play
their own move probabilities, under the rule of the seat's personality if it has one.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from train.config import TrainingConfig
from train.ppo.config import SELF, PPOConfig
from train.ppo.learner import compiles, make_forward, second_choices
from train.ppo.match import Player, load_player
from train.ppo.vec_env import VecEnv, packed_layout

Turns = tuple[torch.Tensor, torch.Tensor]  # a network's rows, and the temperature it plays each at


def load_opponent(path: str, config: TrainingConfig, device: torch.device) -> tuple[Player, dict[str, int]]:
    """A checkpoint's player, refused unless it knows the games of ``config``'s run,
    and the options it moves under: neither the run nor its own training allows more."""
    from games.g1889_tournament import SEAT_OPTIONS, resolve_game_rules, strictest

    player = load_player(path, device)
    theirs = player.config
    if (packed_layout(theirs), theirs.effective_max_players) != (packed_layout(config), config.effective_max_players):
        raise ValueError(f"{path} reads different inputs than this run")
    if unknown := sorted(set(config.iter_player_counts()) - set(theirs.iter_player_counts())):
        raise ValueError(f"{path} was not trained for games of {unknown} players")
    resolve_game_rules(["this run", path], [config, theirs])
    return player, {name: strictest(name, (getattr(theirs, name), getattr(config, name))) for name in SEAT_OPTIONS}


class Opponents:
    """The checkpoints' networks, and their moves at the seats that ``VecEnv`` draws for them."""

    def __init__(self, config: TrainingConfig, ppo: PPOConfig, device: torch.device) -> None:
        from games.g1889_tournament import SEAT_OPTIONS

        loaded = [load_opponent(path, config, device) for path in ppo.frozen]
        self.models = [player.model for player, _ in loaded]
        # What the network being trained, 0, and each of these, from 1, move under; none if all alike.
        own = {name: getattr(config, name) for name in SEAT_OPTIONS}
        self.side_options = [own, *(options for _, options in loaded)] if any(o != own for _, o in loaded) else []
        self.device, self.second_floor = device, ppo.second_floor
        self.forward = make_forward(ppo, device)
        # A compiled network plays batches of one size, about a fifth above what it usually has
        # to play, and the rows beyond that in another: its share of the seats but the one that
        # learns, three in four, at the tables of the half of the environments whose turn it is.
        # 0 = any size.
        total = sum(weight for _, weight, *_ in ppo.opponents)
        seats = 0.75 * round(ppo.opponent_share * (ppo.num_envs // 2))
        self.batch = [32 * math.ceil(1.2 * seats * weight / total / 32) if compiles(ppo, device) else 0
                      for path, weight, *_ in ppo.opponents if path != SELF]

    def turns(self, env: VecEnv, s: slice) -> list[Turns]:
        """Each network's rows in ``s``, where it is to move, and their temperatures, on the device."""
        at = np.arange(s.start, s.stop), env.actor[s]
        networks, temperatures = env.networks[at], env.temperatures[at]
        rows = [np.flatnonzero(networks == k) for k in range(1, len(self.models) + 1)]
        return [(torch.from_numpy(r).to(self.device), torch.from_numpy(temperatures[r]).to(self.device)) for r in rows]

    def play(
        self, turns: list[Turns], inputs: torch.Tensor, legal: torch.Tensor, actions: torch.Tensor,
        amp_dtype: torch.dtype | None, second: torch.Tensor | None = None, acted: torch.Tensor | None = None,
    ) -> None:
        """Overwrite ``actions``, and with ``second_choices``'s chances ``second`` also ``acted``,
        in the rows that ``turns`` gave each network."""
        for model, (theirs, temperatures), size in zip(self.models, turns, self.batch, strict=True):
            part = size or max(len(theirs), 1)
            for rows, temperature in zip(theirs.split(part), temperatures.split(part)):
                if len(rows):
                    padded = F.pad(rows, (0, max(size - len(rows), 0)))  # with row 0
                    logits = self.forward(model, inputs[padded], legal[padded], amp_dtype)[0][:len(rows)]
                    actions[rows] = torch.multinomial((logits / temperature[:, None]).softmax(-1), 1)
                    if second is not None and acted is not None:
                        actions[rows], acted[rows] = second_choices(
                            logits, legal[rows], second[rows], actions[rows], self.second_floor)
