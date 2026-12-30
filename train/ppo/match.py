"""Raw-policy matches between two models: ``python -m train.ppo.match A.pt B.pt``.

Two seats play one model and two the other, at 4 players, from the opening and
from positions of human games. A match's value is the mean terminal value of
A's seats, from -1 to 1, where 0 is even. Every position drawn is played once
with each of the six ways to seat the two, so the lead that some players
already have there cancels out. ``--a-seats 1`` seats A alone among three of B,
as a bot among people is: it can lose there to a model it is level with two
against two. ``--players`` plays at 3 or 5 instead; the default file of human
positions has 4-player games only. Each model chooses among the moves it was
trained with. Unlike ``train.tournament``, there is no search, so 256 games
take less than a minute.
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

from nn.model_contract import optional_inputs
from train.checkpoint import load_model_from_checkpoint
from train.config import TrainingConfig
from train.ppo.config import AMP_DTYPES, EVAL_POSITIONS, PPOConfig
from train.ppo.learner import forward
from train.ppo.vec_env import ROOT, VecEnv, packed_layout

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
    standard_error: float  # over the positions, each one's games averaged
    top_share: float  # of games in which one of A's seats came first; even is A's share of the seats
    stats: dict[str, float]  # the games' mean games.g1889_ppo.STAT_NAMES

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


def match_config(a: Player, b: Player, players: int = PLAYERS) -> TrainingConfig:
    """The config their games are played under; raises if they cannot meet."""
    from games.g1889_tournament import resolve_game_rules

    configs = [a.config, b.config]
    if packed_layout(a.config) != packed_layout(b.config) or len({c.effective_max_players for c in configs}) > 1:
        raise ValueError(f"{a.name} and {b.name} read different inputs; play them with train.tournament")
    config = resolve_game_rules([a.name, b.name], configs).game_config(a.config)
    # The inputs serve both networks.
    config = dataclasses.replace(config, **optional_inputs(*configs))
    if players not in config.iter_player_counts():
        raise ValueError(f"the match is at {players} players, which {a.name} was not trained for")
    return config


def play_match(
    a: Player, b: Player, *, players: int = PLAYERS, a_seats: int | None = None,
    games: int, positions: Sequence[str] = ("opening",), positions_path: str = PPOConfig.eval_positions_path,
    temperature: float = 0.5, num_workers: int = 14, seed: int = 0, amp_dtype: torch.dtype | None = None,
) -> dict[str, MatchResult]:
    """About ``games`` games from each of ``positions``, all at once.

    Every game started counts, so short ones are not favored.
    """
    from games.g1889_ppo import human_positions
    from games.g1889_tournament import SEAT_OPTIONS

    config = match_config(a, b, players)
    a_seats = a_seats or players // 2
    device = next(a.model.parameters()).device
    # Each block of games is one position, once with every seating.
    seatings = list(itertools.combinations(range(players), a_seats))
    block = len(seatings)
    num_games = -(-games * len(positions) // block) * block
    is_a = np.zeros((num_games, config.effective_max_players), bool)
    for i in range(num_games):
        is_a[i, list(seatings[i % block])] = True
    humans = [p for p in positions if p != "opening"]
    counts = range(config.effective_min_players, config.effective_max_players + 1)
    env = VecEnv(
        config, num_envs=num_games, num_workers=num_workers, seed=seed,
        opening_weight=float("opening" in positions),
        starts=[(human_positions(ROOT / positions_path, p, players, config.effective_max_players), 1.0) for p in humans],
        player_count_weights=[float(n == players) for n in counts],
        envs_per_start=block,
        sides=np.where(is_a, 0, 1),
        side_options=[{name: getattr(c, name) for name in SEAT_OPTIONS} for c in (a.config, b.config)],
    )
    generator = torch.Generator(device).manual_seed(seed)
    unfinished, values = np.ones(num_games, bool), np.zeros_like(is_a, np.float32)
    net_worths, stats = np.zeros(is_a.shape, int), np.zeros(env.stats.shape, np.float32)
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
    score = (values * is_a).sum(1) / a_seats
    first = is_a[np.arange(num_games), net_worths.argmax(1)]
    results = {}
    for position in positions:
        rows = kinds == (0 if position == "opening" else humans.index(position) + 1)
        means = score[rows].reshape(-1, block).mean(1)
        results[position] = MatchResult(
            int(rows.sum()), float(means.mean()), float(means.std() / max(len(means), 1) ** 0.5),
            float(first[rows].mean()), dict(zip(env.stat_names, stats[rows].mean(0).tolist())))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--games", type=int, default=256, help="per position")
    parser.add_argument("--players", type=int, default=PLAYERS, choices=(3, 4, 5))
    parser.add_argument("--a-seats", type=int, help="default: half the seats, rounded down")
    parser.add_argument("--positions", nargs="+", default=["opening", "sr1", "q1", "q2"], choices=EVAL_POSITIONS)
    parser.add_argument("--positions-path", default=PPOConfig.eval_positions_path, help="the human positions' file")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp-dtype", default="float16", choices=[d for d in AMP_DTYPES if d] + ["none"])
    args = parser.parse_args()
    a_seats = args.players // 2 if args.a_seats is None else args.a_seats
    if not 0 < a_seats < args.players:
        parser.error(f"--a-seats must be from 1 to {args.players - 1}")
    device = torch.device(args.device)
    dtype = None if args.amp_dtype == "none" or device.type != "cuda" else getattr(torch, args.amp_dtype)
    a, b = load_player(args.a, device), load_player(args.b, device)
    results = play_match(a, b, players=args.players, a_seats=a_seats, games=args.games, positions=args.positions,
                         positions_path=args.positions_path, temperature=args.temperature, num_workers=args.workers, seed=args.seed, amp_dtype=dtype)
    for position, result in results.items():
        print(f"{a_seats} {a.name} v {args.players - a_seats} {b.name}, {position}: {result}")


if __name__ == "__main__":
    main()
