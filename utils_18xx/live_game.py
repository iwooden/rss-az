"""What live play needs of a game: the seam between the server (``live.py``,
``game_feed.py``) and the games it plays, Rolling Stock Stars (``live.py``
itself) and Shikoku 1889 (``g1889_live.py``)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from train.checkpoint import find_latest_checkpoint

logger = logging.getLogger(__name__)

RSS = "rss"


class StaleGameState(Exception):
    """The game changed while a live move was being searched."""


def raise_if_stale(should_stop: Callable[[], bool] | None) -> None:
    if should_stop is not None and should_stop():
        raise StaleGameState("game changed during search")


class NeedsPerson(Exception):
    """A turn that the bot leaves to a person, as it can't be sure of its move.
    ``position`` says where the game stands."""

    def __init__(self, reason: str, position: str = "") -> None:
        super().__init__(f"{reason} ({position})" if position else reason)
        self.reason = reason
        self.position = position


class LiveEngine(Protocol):
    """One checkpoint, playing live."""

    def process_turn(
        self, game_data: dict, bot_player_idx: int, *, bot_user_id: Any = None, bot_user_ids: set | None = None,
        acq_offer_rejection_counts: dict[str, int] | None = None,  # RSS's
        should_stop: Callable[[], bool] | None = None,
    ) -> list[dict]:
        """The actions to post now, in order; none when it isn't the bot's turn.
        Raises ``StaleGameState`` once ``should_stop`` finds the game changed."""
        ...

    def evaluate_turn(self, game_data: dict, request: Any) -> bool:
        """Print what the network makes of the position; False if there is nothing to."""
        ...


class EngineSource(Protocol):
    def get_engine(self, num_players: int) -> LiveEngine: ...


@dataclass(frozen=True)
class LiveGame:
    """How the move worker plays one game of 18xx.games."""

    engines: EngineSource
    max_posts: int = 50  # in one run of the worker, against an endless loop
    # Plays only games that are listened to, one action a plan, and never sends a
    # post twice: when a reply is lost, it looks in the feed for what happened.
    # Any trouble goes to a person, through the ``AttentionLog``.
    strict: bool = False
    max_lost_posts: int = 3  # in a row, before a strict game goes to a person


class CheckpointRegistry:
    """Finds a game's checkpoint for a player count in the runtime model config.

    ``models.json`` accepts exact player-count keys (``"3"``), range keys
    (``"3-5"``), or a fallback key (``"default"`` / ``"*"``). A single
    mixed-player checkpoint can therefore serve every game from 3 to 5
    players.
    """

    def __init__(self, models_config: dict[str, str], checkpoint_dir: Path | None = None) -> None:
        self._config = models_config
        self._checkpoint_dir = checkpoint_dir

    def _resolve_checkpoint_path(self, num_players: int) -> Path:
        cp_str = self._checkpoint_spec_for(num_players)
        if cp_str == "latest":
            if self._checkpoint_dir is None:
                raise FileNotFoundError(
                    "'latest' checkpoint requested but no checkpoint_dir is set"
                )
            found = find_latest_checkpoint(self._checkpoint_dir)
            if found is None:
                raise FileNotFoundError(f"No checkpoint in {self._checkpoint_dir}")
            return found
        return Path(cp_str)

    def _checkpoint_spec_for(self, num_players: int) -> str:
        exact = self._config.get(str(num_players))
        if exact is not None:
            return exact

        for key, value in self._config.items():
            if "-" not in key:
                continue
            lo_s, hi_s = key.split("-", 1)
            try:
                lo = int(lo_s)
                hi = int(hi_s)
            except ValueError:
                continue
            if lo <= num_players <= hi:
                return value

        for key in ("default", "*"):
            value = self._config.get(key)
            if value is not None:
                return value

        if len(self._config) == 1:
            return next(iter(self._config.values()))

        raise ValueError(
            f"No model configured for {num_players} players. "
            "Use an exact key like \"4\" or a range key like \"3-5\"."
        )


def game_models(models_config: dict[str, Any], game: str) -> dict[str, str]:
    """``game``'s part of ``models.json``: the object under its name, and for RSS
    also every key at the top level that maps to a checkpoint."""
    named = models_config.get(game, {})
    if not isinstance(named, dict):
        raise ValueError(f'models.json: "{game}" must map player counts to checkpoints, as {{"3-5": "latest"}}')
    top = {key: spec for key, spec in models_config.items() if isinstance(spec, str)} if game == RSS else {}
    return {**top, **named}


def resolve_eval_dtype(config, override: str | None) -> str | None:
    """Return CLI eval dtype override or checkpoint eval dtype."""
    if override is None:
        return config.eval_dtype
    return None if override == "float32" else override


class AttentionLog:
    """What a person should look at, for the control server's ``/attention``:
    turns that the bots left to one, until the game moves on, and notices."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._turns: dict[tuple[str, str], dict[str, Any]] = {}
        self._notices: list[dict[str, Any]] = []

    def hand_over(self, bot_name: str, game_id: Any, action_id: int | None, problem: Exception | str) -> None:
        """``bot_name`` won't play its turn after ``action_id``."""
        reason, position = (problem.reason, problem.position) if isinstance(problem, NeedsPerson) else (str(problem), "")
        logger.error("[%s] Game %s needs a person after action %s: %s%s", bot_name, game_id, action_id, reason,
                     f"\n  Position: {position}" if position else "", exc_info=getattr(problem, "__cause__", None))
        entry = {"game_id": str(game_id), "bot": bot_name, "after_action": action_id, "reason": reason,
                 "position": position, "time": time.time()}
        with self._lock:
            self._turns[bot_name, str(game_id)] = entry

    def resolve(self, bot_name: str, game_id: Any) -> bool:
        """The game has moved on; whether the bot's turn was left to a person."""
        with self._lock:
            return self._turns.pop((bot_name, str(game_id)), None) is not None

    def notice(self, game_id: Any, action_id: int | None, text: str) -> None:
        logger.warning("Game %s, action %s: %s", game_id, action_id, text)
        with self._lock:
            self._notices.append({"game_id": str(game_id), "action": action_id, "text": text, "time": time.time()})

    def status(self) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            return {"needs_person": list(self._turns.values()), "notices": list(self._notices)}
