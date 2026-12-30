"""1889 tournament rules: checkpoints trained with different move filters in one game.

``SEAT_OPTIONS`` only take moves away from the player to act, so each
checkpoint searches under its own, and the game itself drops only the moves
that every checkpoint was trained without (``loosest``). ``train_price_keep_one`` also moves
a price point by ¥1, so the game reads a seat's price under the seat's own. The
other engine options must match: a checkpoint free of the same-president limits
could buy a rival's private or train without consent, and the pass cap is what
ends an auction that players keep passing. ``EngineRules`` is a 1889
tournament's ``train.tournament.GameRules``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Sequence

from g1889.state import GameState
from games.g1889 import _scratch_state
from games.g1889_starts import engine_options

if TYPE_CHECKING:
    from train.config import TrainingConfig

SEAT_OPTIONS = (
    "auction_no_self_raise", "auction_no_stalling", "auction_minimum_bids", "train_price_keep_one",
    "no_voluntary_bankruptcy", "auction_pass_limit",
)


def loosest(option: str, values: Sequence[int]) -> int:
    """The one of these settings of a seat option that takes the fewest moves away."""
    if option == "auction_pass_limit":  # 0 leaves auction_pass_payout_cap, which every checkpoint has alike
        return max(values)
    return all(values)


def strictest(option: str, values: Sequence[int]) -> int:
    """The one that takes the most away."""
    return min(values) if option == "auction_pass_limit" else any(values)


def _describe(options: dict[str, Any]) -> str:
    return ", ".join(f"{name}={value}" for name, value in options.items())


@dataclass(frozen=True)
class EngineRules:
    """The engine options the games are played under."""
    options: dict[str, Any]

    def describe(self) -> str:
        return _describe(self.options)

    def game_config(self, config: TrainingConfig) -> TrainingConfig:
        """``config`` with these rules: its adapter's ``new_game`` plays under them."""
        return dataclasses.replace(config, **self.options)

    def seat(
        self, config: TrainingConfig, evaluator: Any, num_players: int, max_players: int,
    ) -> tuple[Any, Callable[[GameState], GameState], str]:
        """How a checkpoint trained under ``config`` plays a game under these
        rules: its evaluator, the game's state as it searches it, and how its
        rules differ from the game's."""
        del num_players, max_players
        own = {
            name: getattr(config, name) for name in SEAT_OPTIONS
            if getattr(config, name) != self.options[name]
        }

        def view(state: GameState) -> GameState:
            state.train_price_keep_one = config.train_price_keep_one  # the price this seat's choice stands for
            if not own:
                return state
            # The row doesn't depend on the options, so the view shares it.
            seen = _scratch_state(state, state._array)
            for name, value in own.items():
                setattr(seen, name, value)
            return seen

        return evaluator, view, f"searches with {_describe(own)}" if own else ""


def resolve_game_rules(names: list[str], configs: list[TrainingConfig]) -> EngineRules:
    """The rules for one game's checkpoints, called ``names`` in errors."""
    trained = [engine_options(config) for config in configs]
    differences = [
        f"{option}: " + ", ".join(f"{name} {t[option]}" for name, t in zip(names, trained, strict=True))
        for option in trained[0]
        if option not in SEAT_OPTIONS and len({t[option] for t in trained}) > 1
    ]
    if differences:
        raise ValueError(
            "checkpoints were trained under different 1889 engine options, "
            f"which a tournament does not mix: {'; '.join(differences)}"
        )
    return EngineRules({
        **trained[0], **{option: loosest(option, [t[option] for t in trained]) for option in SEAT_OPTIONS},
    })
