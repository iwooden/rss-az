"""Raw-policy matches between two models: ``python -m train.ppo.match A.pt B.pt``.

Two seats play one model and two the other, at 4 players, from the opening and
from positions of human games. A match's value is the mean terminal value of
A's seats, from -1 to 1, where 0 is even. Each model chooses among the moves
it was trained with. Unlike ``train.tournament``, there is no search, so 256
games take about a minute.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import g1889.constants as K
from games.g1889_starts import load_start_positions
from games.g1889_tournament import SEAT_OPTIONS, resolve_game_rules
from train.checkpoint import load_model_from_checkpoint
from train.config import TrainingConfig
from train.ppo.config import AMP_DTYPES, EVAL_POSITIONS, PPOConfig
from train.ppo.learner import forward
from train.ppo.vec_env import ROOT, STAT_NAMES, VecEnv, packed_layout

PLAYERS = 4


@dataclass
class Player:
    name: str
    model: torch.nn.Module
    config: TrainingConfig


@dataclass(frozen=True)
class MatchResult:
    games: int
    value: float  # mean terminal value of A's seats
    standard_error: float
    top_share: float  # of games in which one of A's seats came first; even is 0.5
    stats: dict[str, float]  # the games' mean vec_env.STAT_NAMES

    def __str__(self) -> str:
        s = self.stats
        return (
            f"{self.value:+.3f} ± {self.standard_error:.3f}, first in {self.top_share:.0%} of {self.games} games; "
            f"5/6/D {s['trains_5']:.2f}/{s['trains_6']:.2f}/{s['trains_D']:.2f}, "
            f"par {s['mean_par']:.0f}, {s['decisions']:.0f} decisions"
        )


def load_player(path: str | Path, device: torch.device) -> Player:
    path = Path(path)
    model, config, _ = load_model_from_checkpoint(path, device)
    return Player(f"{path.parent.name}@{path.stem.rpartition('_')[2]}", model.eval(), config)


def human_positions(path: str | Path, position: str, max_players: int) -> np.ndarray:
    """State rows of a start file's 4-player games: ``sr1``, each game's first
    position in the first stock round, or ``q1`` to ``q4``, a quarter of its decisions."""
    file = load_start_positions(Path(path), max_players)
    rows = file.num_players == PLAYERS
    if position == "sr1":
        order = np.lexsort((file.decision_index, file.source_game))
        order = order[rows[order]]
        first = order[np.unique(file.source_game[order], return_index=True)[1]]
        rows = first[(file.round_type[first] == int(K.ROUND_STOCK)) & (file.game_phase[first] == 0)]
    else:
        quarter = int(position[1:])
        share = file.decision_index / (file.decision_index + file.decisions_left)
        rows &= (share > (quarter - 1) / 4) & (share <= quarter / 4)
    return file.rows[rows]


def play_match(
    a: Player, b: Player, *,
    games: int, positions: Sequence[str] = ("opening",), positions_path: str = PPOConfig.eval_positions_path,
    temperature: float = 0.5, num_workers: int = 14, seed: int = 0, amp_dtype: torch.dtype | None = None,
) -> dict[str, MatchResult]:
    """About ``games`` games from each of ``positions``, all at once.

    Every game started counts, so short ones are not favored.
    """
    configs = [a.config, b.config]
    config = resolve_game_rules([a.name, b.name], configs).game_config(a.config)
    if packed_layout(a.config) != packed_layout(b.config) or len({c.effective_max_players for c in configs}) > 1:
        raise ValueError(f"{a.name} and {b.name} read different inputs; play them with train.tournament")
    device = next(a.model.parameters()).device
    num_games = games * len(positions)
    seats = list(itertools.combinations(range(PLAYERS), PLAYERS // 2))
    is_a = np.zeros((num_games, config.effective_max_players), bool)
    for i in range(num_games):
        is_a[i, list(seats[i // 2 % len(seats)])] = True
    humans = [p for p in positions if p != "opening"]
    counts = range(config.effective_min_players, config.effective_max_players + 1)
    env = VecEnv(
        config, num_envs=num_games, num_workers=num_workers, seed=seed,
        opening_weight=float("opening" in positions),
        starts=[(human_positions(ROOT / positions_path, p, config.effective_max_players), 1.0) for p in humans],
        player_count_weights=[float(n == PLAYERS) for n in counts],
        sides=np.where(is_a, 0, 1),
        side_options=[{name: getattr(c, name) for name in SEAT_OPTIONS} for c in configs],
    )
    generator = torch.Generator(device).manual_seed(seed)
    unfinished, values = np.ones(num_games, bool), np.zeros_like(is_a, np.float32)
    net_worths, stats = np.zeros(is_a.shape, int), np.zeros((num_games, len(STAT_NAMES)), np.float32)
    with env, torch.inference_mode():
        for g in range(env.groups):
            env.wait(g)
        kinds = env.start_kind.copy()
        while unfinished.any():
            for g in range(env.groups):
                env.wait(g)
                s = env.slice(g)
                over = np.flatnonzero(env.done[s].astype(bool) & unfinished[s]) + s.start
                values[over], net_worths[over] = env.terminal_values[over], env.net_worths[over]
                stats[over] = env.stats[over]
                unfinished[over] = False
                # A finished game's environment plays on, by its first legal move.
                actions = env.legal[s].argmax(1)
                a_moves = is_a[np.arange(s.start, s.stop), env.actor[s]]
                for player, turn in ((a, a_moves), (b, ~a_moves)):
                    rows = np.flatnonzero(turn & unfinished[s])
                    if len(rows):
                        inputs = torch.from_numpy(env.inputs[s][rows]).to(device)
                        legal = torch.from_numpy(env.legal[s][rows]).to(device).bool()
                        logits, _ = forward(player.model, inputs, legal, amp_dtype)
                        probs = (logits / temperature).softmax(-1)
                        actions[rows] = torch.multinomial(probs, 1, generator=generator).squeeze(1).cpu().numpy()
                env.actions[s] = actions
                env.send(g)
    score = (values * is_a).sum(1) / (PLAYERS // 2)
    first = is_a[np.arange(num_games), net_worths.argmax(1)]
    results = {}
    for position in positions:
        rows = kinds == (0 if position == "opening" else humans.index(position) + 1)
        n = max(int(rows.sum()), 1)
        results[position] = MatchResult(
            int(rows.sum()), float(score[rows].mean()), float(score[rows].std() / n ** 0.5),
            float(first[rows].mean()), dict(zip(STAT_NAMES, stats[rows].mean(0).tolist())))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--games", type=int, default=256, help="per position")
    parser.add_argument("--positions", nargs="+", default=["opening", "sr1", "q1", "q2"], choices=EVAL_POSITIONS)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp-dtype", default="float16", choices=[d for d in AMP_DTYPES if d] + ["none"])
    args = parser.parse_args()
    device = torch.device(args.device)
    dtype = None if args.amp_dtype == "none" or device.type != "cuda" else getattr(torch, args.amp_dtype)
    a, b = load_player(args.a, device), load_player(args.b, device)
    results = play_match(a, b, games=args.games, positions=args.positions, temperature=args.temperature,
                         num_workers=args.workers, seed=args.seed, amp_dtype=dtype)
    for position, result in results.items():
        print(f"{a.name} v {b.name}, {position}: {result}")


if __name__ == "__main__":
    main()
