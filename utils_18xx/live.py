"""Live play against humans on 18xx.games.

Each game followed via ``/listen/<game_id>`` is downloaded once and then kept
current from the 18xx.games MessageBus (see ``game_feed.py``), which also
detects the bots' turns. On a bot's turn the move worker runs MCTS search and
posts the selected move back through the 18xx.games API.

Usage:
    .venv/bin/python -m utils_18xx.live --runtime-dir runtime
    .venv/bin/python -m utils_18xx.live --runtime-dir runtime --simulations 800
    .venv/bin/python -m utils_18xx.live --runtime-dir runtime --no-compile
    .venv/bin/python -m utils_18xx.live --runtime-dir runtime --model-output
    .venv/bin/python -m utils_18xx.live --runtime-dir runtime --allow-cross-president-offers
    .venv/bin/python -m utils_18xx.live --runtime-dir runtime --determinization-count 4
"""

from __future__ import annotations

import argparse
import functools
import ipaddress
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, replace
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable, cast
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import torch

from core.actions import (
    ACTION_PASS_PY as ACTION_PASS,
)
from core.data import (
    COMPANY_NAME_TO_ID,
    COMPANY_NAMES,
    CorpIndices,
    CORP_NAME_TO_ID,
    CORP_NAMES,
    GamePhases,
)
from core.driver import (
    DRIVER,
    STATUS_GAME_OVER_PY as STATUS_GAME_OVER,
    STATUS_INVALID_PY as STATUS_INVALID,
)
from core.state import GameState, get_layout
from entities.company import COMPANIES, CompanyLocation
from entities.corp import CORPS
from entities.deck import DECK
from entities.market import MARKET
from entities.turn import TURN
from games import get_game
from games.rss_live import (
    CrossPresidentOfferPriorEvaluator,
    is_acq_offer_outside_v3_limits,
    is_cross_president_acq_offer_state,
)
from mcts.evaluator import NNEvaluator
from mcts.node import MCTSNode
from mcts.search import (
    StatePool,
    get_greedy_leaf_depth,
    get_greedy_leaf_value,
    prepare_reuse_root,
    run_search,
)
from nn import get_model_input_spec
from train.analyze_game import (
    _apply_player_names as _apply_analyze_player_names,
    _format_mcts_visits as _format_analyze_mcts_visits,
    _format_nn_eval as _format_analyze_nn_eval,
    _load_18xx_game_data,
)
from train.checkpoint import load_model_from_checkpoint
from train.config import MCTSConfig, _validate_max_acq_price_actions
from train.debug_trace import PHASE_NAMES, format_action, format_phase_context
from train.profile_stats import SearchStats

from . import g1889_live
from .action_mapper import engine_action_to_18xx
from .api_client import (
    ApiClient,
    PermanentError,
    RequestAborted,
    TransientError,
)
from .action_parser import find_legal_action, get_legal_actions, map_action
from .auto_actions import attach_expected_auto_actions
from .game_feed import FEED_DIR_NAME, GameFeedManager, is_valid_game_id
from .game_session import GameSession, format_state_mismatches
from .live_game import (
    RSS,
    AttentionLog,
    CheckpointRegistry,
    EngineSource,
    LiveGame,
    NeedsPerson,
    StaleGameState,
    game_models,
    raise_if_stale as _raise_if_stale,
    resolve_eval_dtype as _resolve_live_eval_dtype,
)
from .share_ledger import (
    build_share_ownership as _build_share_ownership,
    resolve_buyable_share as _resolve_buyable_share,
    resolve_issuable_share as _resolve_issuable_share,
    resolve_sellable_share as _resolve_sellable_share,
)

logger = logging.getLogger(__name__)

AUTOMATED_PHASES = (
    GamePhases.PHASE_WRAP_UP,
    GamePhases.PHASE_INCOME,
    GamePhases.PHASE_END_CARD,
)
ACQ_PHASES = (
    GamePhases.PHASE_ACQ_SELECT_CORP,
    GamePhases.PHASE_ACQ_SELECT_COMPANY,
    GamePhases.PHASE_ACQ_SELECT_PRICE,
    GamePhases.PHASE_ACQ_OFFER,
)
UNORDERED_PASS_PHASES = (
    GamePhases.PHASE_CLOSING,
)
GAME_BLACKLIST_FILE = "blacklisted_games.json"
ACQ_OFFER_TRACKING_FILE = "acq_offer_tracking.json"
ACQ_OFFER_REJECTION_LIMIT = 3
_INTERNAL_ACTION_METADATA_PREFIX = "_"
EVAL_FILE_DIR = Path("/tmp")


def default_api_min_interval(base_url: str) -> float:
    """Default to a conservative throttle only for the public 18xx.games host."""
    host = (urlparse(base_url).hostname or "").lower()
    if host in {"18xx.games", "www.18xx.games"}:
        return 10.0
    return 0.0


def prepare_live_decision_state(
    state,
    *,
    acq_same_president: bool,
    max_acq_price_actions: int,
) -> None:
    """Set model-side rule flags after 18xx replay synchronization."""
    # Replay accepts any recorded 18xx offer: cross-president offers, and
    # offers outside v3's limits. Decisions use the checkpoint's acquisition
    # scope and v3's limits.
    state.acq_same_president = acq_same_president
    state.acq_offer_limits = True
    # Search the ACQ prices the checkpoint trained on. Middle prices stay
    # engine-legal, so replay still accepts human ones.
    state.max_acq_price_actions = max_acq_price_actions
    state.allow_positive_income_closing = False


def _resolve_live_search_batch_size(config, override: int | None) -> int:
    """Return CLI override or checkpoint search batch size."""
    return int(override) if override is not None else int(config.search_batch_size)


def _resolve_live_max_acq_price_actions(config, override: int | None) -> int:
    """Return CLI override or checkpoint ACQ price action cap."""
    cap = int(override) if override is not None else int(config.max_acq_price_actions)
    _validate_max_acq_price_actions(cap)
    return cap


def _neutral_offer_prior_condition(
    config,
    allow_cross_president_offers: bool,
) -> Callable[[Any], bool] | None:
    """Return which pending offers live search answers from neutral priors.

    Same-president checkpoints never answered cross-president offers, and v3
    checkpoints answered only offers within v3's limits. Legacy
    cross-president checkpoints answered every offer.
    """
    if config.acq_same_president:
        return (
            is_cross_president_acq_offer_state
            if allow_cross_president_offers else None
        )
    return is_acq_offer_outside_v3_limits if config.v3_behavior else None


def _nonnegative_int(value: str) -> int:
    """Parse a CLI integer constrained to values >= 0."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer >= 0") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be an integer >= 0")
    return parsed


def _player_names_from_game_data(game_data: dict, num_players: int) -> list[str]:
    """Return canonical-order 18xx player display names."""
    names: list[str] = []
    players = game_data.get("players", [])
    for idx in range(num_players):
        raw_name = ""
        if idx < len(players):
            raw_name = str(players[idx].get("name") or "")
        name = raw_name.replace("\n", " ").replace("\r", " ").strip()
        names.append(name or f"P{idx}")
    return names


def _format_live_model_output(
    *,
    game_data: dict,
    state,
    priors: np.ndarray,
    values: np.ndarray,
    action_ids: np.ndarray,
    phase_id: int,
    num_players: int,
    root,
    action_idx: int,
    mcts_config: MCTSConfig | None = None,
    search_stats: SearchStats | None = None,
    elapsed_secs: float | None = None,
    top_n: int = 10,
) -> str:
    """Format one live decision using the analyzer's report style."""
    engine_phase = TURN.get_phase(state)
    phase_name = PHASE_NAMES.get(engine_phase, str(engine_phase))
    turn_number = int(TURN.get_turn_number(state))
    active_player = TURN.get_active_player(state)
    player_names = _player_names_from_game_data(game_data, num_players)
    phase_ctx = format_phase_context(state)

    noised_priors: dict[int, float] | None = None
    if (
        root is not None
        and mcts_config is not None
        and mcts_config.dirichlet_epsilon > 0
        and root.priors is not None
    ):
        assert root.legal_actions is not None
        noised_priors = {
            int(root.legal_actions[i]): float(root.priors[i])
            for i in range(len(root.legal_actions))
        }

    search_text = (
        f"{elapsed_secs:.1f}s"
        if elapsed_secs is not None
        else "skipped (single legal action)"
    )
    lines = [
        f"### Live Decision: P{active_player} [{phase_name}]",
        "",
        f"  Game: {game_data.get('id', '?')} | Turn: {turn_number} | "
        f"Search: {search_text}",
    ]
    if phase_ctx:
        lines.append(f"  {phase_ctx}")
    lines.append("")
    lines.extend(
        _format_analyze_nn_eval(
            priors,
            values,
            action_ids,
            phase_id,
            num_players,
            state,
            top_n,
            noised_priors=noised_priors,
        )
    )
    lines.append("")
    if root is None:
        lines.append("  MCTS: skipped (single legal action)")
        lines.append("  A0GB Value: skipped (single legal action)")
    else:
        lines.extend(_format_analyze_mcts_visits(root, phase_id, state, top_n))

        a0gb = get_greedy_leaf_value(root, num_players)
        a0gb_depth = get_greedy_leaf_depth(root)
        a0gb_parts = [f"P{i}={a0gb[i]:+.3f}" for i in range(num_players)]
        vb = search_stats.virtual_backups if search_stats is not None else 0
        lines.append(
            f"  A0GB Value: {', '.join(a0gb_parts)} "
            f"(depth: {a0gb_depth}{f', vbackups: {vb}' if vb > 0 else ''})"
        )
    lines.append("")
    lines.append(f"  **Action: {format_action(phase_id, action_idx, state)}**")

    return _apply_analyze_player_names("\n".join(lines), player_names)

# ---------------------------------------------------------------------------
# Request parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalRequest:
    game_id: str | None = None
    player: str | None = None
    player_id: str | None = None
    player_index: int | None = None
    bot_name: str | None = None
    filename: str | None = None


def parse_poke_game_id(path: str) -> str | None:
    """Extract a game id from /poke/<id> or /poke?game_id=<id>."""
    parsed = urlparse(path)
    path_parts = [part for part in parsed.path.strip("/").split("/") if part]

    if len(path_parts) == 2 and path_parts[0] == "poke":
        return path_parts[1]

    if len(path_parts) == 1 and path_parts[0] == "poke":
        query = parse_qs(parsed.query)
        for key in ("game_id", "game"):
            values = query.get(key)
            if values and values[0]:
                return values[0]

    return None


def parse_eval_request(path: str) -> EvalRequest | None:
    """Extract an evaluation request from a supported local eval route."""
    parsed = urlparse(path)
    path_parts = [part for part in parsed.path.strip("/").split("/") if part]
    if not path_parts or path_parts[0] != "eval":
        return None

    query = parse_qs(parsed.query)
    game_id: str | None = None
    filename: str | None = None
    if len(path_parts) == 3 and path_parts[1] == "file":
        filename = unquote(path_parts[2])
        if not _is_safe_eval_filename(filename):
            return None
    elif len(path_parts) == 2 and path_parts[1] != "file":
        game_id = path_parts[1]
    elif len(path_parts) == 1:
        game_id = _first_query_value(query, "game_id", "game")
    else:
        return None

    if not game_id and not filename:
        return None

    player_index = None
    player_index_s = _first_query_value(query, "player_index", "p")
    if player_index_s is not None:
        try:
            player_index = int(player_index_s)
        except ValueError:
            return None

    return EvalRequest(
        game_id=str(game_id) if game_id is not None else None,
        player=_first_query_value(query, "player"),
        player_id=_first_query_value(query, "player_id", "user_id"),
        player_index=player_index,
        bot_name=_first_query_value(query, "bot", "bot_name"),
        filename=filename,
    )


@dataclass(frozen=True)
class FeedRequest:
    command: str  # "listen", "unlisten", or "status"
    game_id: str | None = None
    resync: bool = False


def parse_feed_request(path: str) -> FeedRequest | None:
    """Parse /listen, /listen/<id>[?resync=1], and /unlisten/<id>."""
    parsed = urlparse(path)
    path_parts = [part for part in parsed.path.strip("/").split("/") if part]
    if not path_parts or path_parts[0] not in {"listen", "unlisten"}:
        return None
    command = path_parts[0]
    if len(path_parts) == 1:
        return FeedRequest("status") if command == "listen" else None
    if len(path_parts) != 2 or not is_valid_game_id(path_parts[1]):
        return None
    resync_s = _first_query_value(parse_qs(parsed.query), "resync")
    return FeedRequest(
        command,
        game_id=path_parts[1],
        resync=command == "listen" and resync_s in {"1", "true", "yes"},
    )


def _is_safe_eval_filename(filename: str) -> bool:
    """Return whether filename names one direct child of the eval file dir."""
    return (
        bool(filename)
        and "\x00" not in filename
        and filename not in {".", ".."}
        and Path(filename).name == filename
    )


def _load_eval_game_file(filename: str) -> dict:
    """Load an 18xx game export from EVAL_FILE_DIR without allowing escapes."""
    if not _is_safe_eval_filename(filename):
        raise ValueError(f"invalid eval filename: {filename!r}")

    eval_dir = EVAL_FILE_DIR.resolve()
    game_path = (eval_dir / filename).resolve(strict=True)
    try:
        game_path.relative_to(eval_dir)
    except ValueError as exc:
        raise ValueError(
            f"eval file must resolve inside {eval_dir}: {filename!r}"
        ) from exc
    if not game_path.is_file():
        raise ValueError(f"eval file is not a regular file: {game_path}")
    return _load_18xx_game_data(game_path)


def _first_query_value(query: dict[str, list[str]], *keys: str) -> str | None:
    for key in keys:
        values = query.get(key)
        if values and values[0]:
            return values[0]
    return None


def _parse_blacklisted_game_ids(data) -> set[str]:
    if not isinstance(data, list):
        raise ValueError("game blacklist must be a JSON list")

    game_ids: set[str] = set()
    for value in data:
        game_id = str(value).strip()
        if game_id:
            game_ids.add(game_id)
    return game_ids


class GameBlacklist:
    """Runtime-backed list of followed game IDs whose turns are never queued."""

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()
        self._loaded = False
        self._mtime_ns: int | None = None
        self._game_ids: set[str] = set()

    def contains(self, game_id) -> bool:
        self._refresh_if_needed()
        return str(game_id).strip() in self._game_ids

    def _refresh_if_needed(self) -> None:
        with self._lock:
            try:
                stat = self._path.stat()
            except FileNotFoundError:
                if self._loaded and self._game_ids:
                    logger.info(
                        "Game blacklist removed; clearing %d entries",
                        len(self._game_ids),
                    )
                self._loaded = True
                self._mtime_ns = None
                self._game_ids = set()
                return

            if self._loaded and stat.st_mtime_ns == self._mtime_ns:
                return

            try:
                with open(self._path) as f:
                    game_ids = _parse_blacklisted_game_ids(json.load(f))
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                logger.warning(
                    "Failed to load game blacklist from %s: %s",
                    self._path,
                    exc,
                )
                self._loaded = True
                self._mtime_ns = stat.st_mtime_ns
                return

            self._loaded = True
            self._mtime_ns = stat.st_mtime_ns
            self._game_ids = game_ids
            logger.info(
                "Loaded %d blacklisted game(s) from %s",
                len(game_ids),
                self._path,
            )


class AcqOfferTracker:
    """Runtime-backed ACQ offer rejection counts by game and turn."""

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()

    def rejection_counts(self, game_id, turn) -> dict[str, int]:
        """Return proposer rejection counts for this game turn."""
        game_key = str(game_id)
        turn_key = _turn_tracking_key(turn)
        with self._lock:
            data = self._load_locked()
            entry = data.get(game_key)
            if not isinstance(entry, dict):
                return {}
            if _turn_tracking_key(entry.get("turn")) != turn_key:
                return {}
            rejections = entry.get("rejections", {})
            if not isinstance(rejections, dict):
                return {}
            counts: dict[str, int] = {}
            for player_id, count in rejections.items():
                try:
                    counts[str(player_id)] = int(count)
                except (TypeError, ValueError):
                    continue
            return counts

    def record_rejection(self, game_id, turn, proposer_id) -> int:
        """Persist one rejected ACQ offer for ``proposer_id``."""
        game_key = str(game_id)
        turn_key = _turn_tracking_key(turn)
        proposer_key = str(proposer_id)
        with self._lock:
            data = self._load_locked()
            entry = data.get(game_key)
            if (
                not isinstance(entry, dict)
                or _turn_tracking_key(entry.get("turn")) != turn_key
            ):
                entry = {"turn": turn, "rejections": {}}
                data[game_key] = entry

            rejections = entry.setdefault("rejections", {})
            if not isinstance(rejections, dict):
                rejections = {}
                entry["rejections"] = rejections
            try:
                current = int(rejections.get(proposer_key, 0))
            except (TypeError, ValueError):
                current = 0
            rejections[proposer_key] = current + 1
            self._write_locked(data)
            return current + 1

    def _load_locked(self) -> dict:
        try:
            with open(self._path) as f:
                data = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Failed to load ACQ offer tracking from %s: %s",
                self._path,
                exc,
            )
            return {}
        if not isinstance(data, dict):
            logger.warning(
                "Ignoring ACQ offer tracking file with non-object root: %s",
                self._path,
            )
            return {}
        return data

    def _write_locked(self, data: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_name(f".{self._path.name}.tmp")
        with open(tmp_path, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
        tmp_path.replace(self._path)


def _turn_tracking_key(turn) -> str:
    return str(0 if turn is None else turn)


def _game_turn(game_data: dict):
    return game_data.get("turn", 0)


def _same_id(left, right) -> bool:
    return str(left) == str(right)


def is_local_request_host(host: str) -> bool:
    """Return whether an HTTP client address is local loopback."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_compatibility_surface_mismatch(
    mismatch,
    compatibility_action: dict,
) -> bool:
    """Return whether a mismatch is expected before a compatibility post."""
    if mismatch.field == "round":
        return True
    if (
        compatibility_action.get("type") == "pass"
        and mismatch.field == "active_player"
    ):
        return True
    return False


def _filter_compatibility_mismatches(
    mismatches: list,
    compatibility_action: dict,
) -> list:
    return [
        mismatch
        for mismatch in mismatches
        if not _is_compatibility_surface_mismatch(
            mismatch,
            compatibility_action,
        )
    ]


def _next_synthetic_action_id(game_data: dict) -> int:
    action_ids = [
        action.get("id")
        for action in game_data.get("actions", [])
        if isinstance(action.get("id"), int)
    ]
    return (max(action_ids) if action_ids else 0) + 1


def _strip_internal_action_metadata(action: dict) -> dict:
    """Remove live-server-only metadata before simulating or posting."""
    return {
        key: value
        for key, value in action.items()
        if not str(key).startswith(_INTERNAL_ACTION_METADATA_PREFIX)
    }


def _game_data_with_synthetic_post_actions(
    game_data: dict,
    planned_actions: list[dict],
) -> dict:
    """Return game data with planned POST actions applied for local replay."""
    synthetic = dict(game_data)
    actions = list(game_data.get("actions", []))
    next_id = _next_synthetic_action_id(game_data)

    for action in planned_actions:
        before_action = dict(synthetic)
        before_action["actions"] = actions
        enriched = attach_expected_auto_actions(
            before_action,
            _strip_internal_action_metadata(action),
        )
        enriched["id"] = next_id
        next_id += 1
        actions.append(enriched)

    synthetic["actions"] = actions
    return synthetic


def _game_data_with_synthetic_post_action(
    game_data: dict,
    posted_action: dict,
) -> dict:
    """Return game data with one just-posted action appended locally."""
    synthetic = dict(game_data)
    actions = list(game_data.get("actions", []))
    synthetic_action = _strip_internal_action_metadata(posted_action)
    synthetic_action.setdefault("id", _next_synthetic_action_id(game_data))
    actions.append(synthetic_action)
    synthetic["actions"] = actions
    return synthetic


def _validate_planned_post_state(
    game_data: dict,
    predicted_state,
    planned_actions: list[dict],
    *,
    num_players: int,
    max_players: int,
) -> list:
    """Validate predicted RSS state against 18xx after planned actions."""
    if not planned_actions:
        return []

    validation_state = _auto_advanced_validation_state(
        predicted_state,
        num_players=num_players,
        max_players=max_players,
    )
    synthetic_game_data = _game_data_with_synthetic_post_actions(
        game_data,
        planned_actions,
    )
    session = GameSession(num_players, max_players=max_players)
    replayed_state = session.sync(synthetic_game_data)
    for _ in range(len(COMPANY_NAMES)):
        company = _unparable_18xx_ipo_company(session, replayed_state)
        if company is None:
            break
        synthetic_game_data = _game_data_with_synthetic_post_action(
            synthetic_game_data,
            _ipo_pass_action(company),
        )
        replayed_state = session.sync(synthetic_game_data)
    if _apply_expected_post_auto_actions(
        validation_state,
        synthetic_game_data,
        len(game_data.get("actions", [])),
        session,
    ):
        validation_state = _auto_advanced_validation_state(
            validation_state,
            num_players=num_players,
            max_players=max_players,
        )

    validation_game_data = _planned_post_validation_game_data(
        synthetic_game_data,
        session,
    )

    return session.validate_against_18xx(
        validation_game_data,
        validation_state,
        context=f"planned_post game={game_data.get('id', '?')}",
    )


def _planned_post_validation_game_data(
    synthetic_game_data: dict,
    session: GameSession,
) -> dict:
    """Return game data with 18xx's round and acting list after planned actions."""
    validation_game_data = dict(synthetic_game_data)
    ref = session._last_extract_record
    validation_game_data["round"] = (
        ref.get("current_round") or synthetic_game_data.get("round", "")
    )
    validation_game_data["acting"] = list(ref.get("acting") or [])
    return validation_game_data


def _apply_expected_post_auto_actions(
    state,
    synthetic_game_data: dict,
    original_action_count: int,
    session: GameSession,
) -> bool:
    """Apply 18xx server-side auto-actions to a post-validation state."""
    applied = False
    for action in synthetic_game_data.get("actions", [])[original_action_count:]:
        for auto_action in action.get("auto_actions", []):
            applied |= _apply_expected_post_auto_action(
                state,
                auto_action,
                session,
            )
    return applied


def _apply_expected_post_auto_action(
    state,
    auto_action: dict,
    session: GameSession,
) -> bool:
    """Apply one expected 18xx auto-action when it is representable."""
    phase = TURN.get_phase(state)
    atype = auto_action.get("type")
    entity_type = auto_action.get("entity_type")

    player_idx = None
    if entity_type == "player":
        try:
            player_idx = session.player_index_for_user_id(auto_action.get("entity"))
        except ValueError:
            return False

    if atype == "pass" and player_idx is not None:
        # 18xx auto-passes come from Investment share-pass and Closing
        # close-pass programs. RSS skips Closing when no one must decide, so
        # a Closing pass may have no counterpart here.
        if phase == GamePhases.PHASE_CLOSING:
            TURN.set_active_player(state, player_idx)
        elif (
            phase != GamePhases.PHASE_INVEST
            or TURN.get_active_player(state) != player_idx
        ):
            return False

        try:
            action_idx = find_legal_action(state, action_type=ACTION_PASS)
        except ValueError:
            return False
        status = DRIVER.apply_action(state, action_idx)
        if status == STATUS_INVALID:
            raise RuntimeError(
                "Invalid expected auto pass during planned post validation "
                f"phase={phase}, entity={auto_action.get('entity')}"
            )
        return True

    if (
        phase == GamePhases.PHASE_CLOSING
        and atype in {"sell_company", "close"}
        and player_idx is not None
    ):
        TURN.set_active_player(state, player_idx)
        try:
            action_idx = map_action(state, auto_action, phase, None)
        except (KeyError, ValueError):
            return False
        if action_idx is None:
            return False
        status = DRIVER.apply_action(state, action_idx)
        if status == STATUS_INVALID:
            raise RuntimeError(
                "Invalid expected auto close during planned post validation "
                f"entity={auto_action.get('entity')}, "
                f"company={auto_action.get('company')}"
            )
        return True

    return False


def _auto_advanced_validation_state(
    state,
    *,
    num_players: int,
    max_players: int,
):
    """Clone state and fast-forward automated phase pauses for 18xx comparison."""
    validation_state = GameState.from_array(
        state._array,
        num_players,
        max_players=max_players,
    )
    validation_state.acq_same_president = state.acq_same_president
    validation_state.acq_offer_limits = state.acq_offer_limits
    validation_state.max_acq_price_actions = state.max_acq_price_actions
    validation_state.v3_behavior = state.v3_behavior
    validation_state.allow_positive_income_closing = (
        state.allow_positive_income_closing
    )
    if TURN.get_phase(validation_state) == GamePhases.PHASE_CLOSING:
        validation_state.allow_positive_income_closing = True
    validation_state.step_mode = False

    while _should_advance_post_validation_state(validation_state):
        status = DRIVER.advance_phase(validation_state)
        if status == STATUS_GAME_OVER:
            break
        if status == STATUS_INVALID:
            raise RuntimeError(
                "Invalid automated advance during planned post validation"
            )

    return validation_state


def _should_advance_post_validation_state(state) -> bool:
    phase = TURN.get_phase(state)
    if phase in AUTOMATED_PHASES:
        return True
    if phase == GamePhases.PHASE_IPO:
        return _has_single_legal_pass(state)
    if phase not in (GamePhases.PHASE_INVEST, GamePhases.PHASE_BID):
        return False

    return _has_single_legal_pass(state)


def _has_single_legal_pass(state) -> bool:
    legal_actions = get_legal_actions(state)
    return (
        len(legal_actions) == 1
        and legal_actions[0][1].action_type == ACTION_PASS
    )


def _is_18xx_acquisition_round(game_data: dict) -> bool:
    return "acquisition" in str(game_data.get("round", "")).lower()


def _is_18xx_closing_round(game_data: dict) -> bool:
    round_name = str(game_data.get("round", "")).lower()
    return "closing" in round_name or "close" in round_name


def _is_18xx_dividend_round(game_data: dict) -> bool:
    round_name = str(game_data.get("round", "")).lower()
    return "dividend" in round_name or round_name == "div"


def _bot_is_acting(game_data: dict, bot_user_id) -> bool:
    acting = game_data.get("acting", [])
    return bool(acting) and any(_same_id(bot_user_id, actor) for actor in acting)


def _open_acq_offers_to_wait_for(
    game_data: dict,
    session: GameSession,
    bot_user_id,
) -> list[dict]:
    """Return open 18xx ACQ offers the acting bot must not pass or offer past.

    18xx ends Acquisition once every player has passed, dropping unanswered
    offers. While the bot has not passed, the round stays open for responders.
    """
    if bot_user_id is None or not _is_18xx_acquisition_round(game_data):
        return []
    if not _bot_is_acting(game_data, bot_user_id):
        return []
    if _pending_acq_offers_for_user(session, bot_user_id):
        return []
    return list(session._last_extract_record.get("offers") or [])


def _pending_cross_president_offer_is_represented(
    state,
    pending_offer: dict,
    engine_player_idx: int,
) -> bool:
    """Return whether RSS is sitting at the exact pending cross-president offer."""
    if TURN.get_phase(state) != GamePhases.PHASE_ACQ_OFFER:
        return False
    if TURN.get_active_player(state) != engine_player_idx:
        return False

    try:
        corp_id = CORP_NAME_TO_ID[pending_offer["corporation"]]
        company_id = COMPANY_NAME_TO_ID[pending_offer["company"]]
    except (KeyError, TypeError):
        return False

    if TURN.get_active_company(state) != company_id:
        return False
    if TURN.get_acq_offer_corp(state) != corp_id:
        return False
    if TURN.get_active_corp(state) != corp_id:
        return False

    price = pending_offer.get("price")
    if price is not None:
        try:
            offer_price = int(price)
        except (TypeError, ValueError):
            return False
        if TURN.get_acq_offer_price(state) != offer_price:
            return False

    location = COMPANIES[company_id].get_location(state)
    return location in (
        int(CompanyLocation.LOC_PLAYER),
        int(CompanyLocation.LOC_CORP),
    )


def _pending_offer_sort_key(offer: dict) -> tuple[int, int, int, int, str]:
    """Return deterministic queue order: company, highest price, proposer, corp."""
    company_id = COMPANY_NAME_TO_ID.get(str(offer.get("company")), 9999)
    corp_id = CORP_NAME_TO_ID.get(str(offer.get("corporation")), 9999)
    try:
        price = int(offer.get("price", 0))
    except (TypeError, ValueError):
        price = 0
    try:
        proposer_id = int(offer.get("proposer_id", offer.get("entity", 0)) or 0)
    except (TypeError, ValueError):
        proposer_id = 0
    return (
        company_id,
        -price,
        proposer_id,
        corp_id,
        str(offer.get("corporation", "")),
    )


def _sorted_pending_acq_offers(offers: list[dict]) -> list[dict]:
    """Return pending offers grouped by company, best price first per company."""
    return sorted(offers, key=_pending_offer_sort_key)


def _pending_acq_offers_for_user(
    session: GameSession,
    user_id,
) -> list[dict]:
    """Return all pending 18xx ACQ offers for ``user_id``."""
    getter = getattr(session, "pending_offers_for_user_id", None)
    if callable(getter):
        return list(session.pending_offers_for_user_id(user_id))
    offer = session.pending_offer_for_user_id(user_id)
    return [offer] if offer is not None else []


def _user_id_sort_key(user_id) -> tuple[int, int, str]:
    """Sort numeric 18xx user IDs numerically, then other IDs as strings."""
    try:
        return (0, int(user_id), str(user_id))
    except (TypeError, ValueError):
        return (1, 0, str(user_id))


def _pending_offer_has_cross_president_target(state, pending_offer: dict) -> bool:
    try:
        company_id = COMPANY_NAME_TO_ID[pending_offer["company"]]
    except (KeyError, TypeError):
        return False
    return COMPANIES[company_id].get_location(state) in (
        int(CompanyLocation.LOC_PLAYER),
        int(CompanyLocation.LOC_CORP),
    )


def _represent_pending_cross_president_offer(
    state,
    pending_offer: dict,
    engine_player_idx: int,
) -> bool:
    """Set RSS state to a single pending cross-president ACQ offer."""
    try:
        corp_id = CORP_NAME_TO_ID[pending_offer["corporation"]]
        company_id = COMPANY_NAME_TO_ID[pending_offer["company"]]
        price = int(pending_offer["price"])
    except (KeyError, TypeError, ValueError):
        return False

    location = COMPANIES[company_id].get_location(state)
    if location not in (
        int(CompanyLocation.LOC_PLAYER),
        int(CompanyLocation.LOC_CORP),
    ):
        return False
    if (
        COMPANIES[company_id].is_owned_by_corp(state, corp_id)
        or COMPANIES[company_id].is_in_corp_acquisition(state, corp_id)
    ):
        return False

    TURN.clear_acquisition_context(state)
    TURN.enter_acq_offer(
        state,
        corp_id,
        company_id,
        price,
        corp_id,
        engine_player_idx,
    )
    return _pending_cross_president_offer_is_represented(
        state,
        pending_offer,
        engine_player_idx,
    )


def _response_accepts_offer(action: dict) -> bool:
    return (
        action.get("type") == "respond"
        and str(action.get("accept", "")).lower() == "true"
    )


def _pending_offer_proposer_id(offer: dict):
    return offer.get("proposer_id", offer.get("entity"))


def _offer_rejection_count(
    counts: dict[str, int],
    proposer_id,
) -> int:
    try:
        return int(counts.get(str(proposer_id), 0))
    except (TypeError, ValueError):
        return 0


def _increment_offer_rejection_count(
    counts: dict[str, int],
    proposer_id,
) -> int:
    proposer_key = str(proposer_id)
    count = _offer_rejection_count(counts, proposer_id) + 1
    counts[proposer_key] = count
    return count


def _acq_offer_response_action(
    offer: dict,
    *,
    bot_user_id,
    accept: bool,
) -> dict:
    return {
        "type": "respond",
        "entity": bot_user_id,
        "entity_type": "player",
        "corporation": offer.get("corporation"),
        "company": offer.get("company"),
        "accept": "true" if accept else "false",
    }


def _trackable_acq_offer_rejection_action(
    action: dict,
    offer: dict,
    game_data: dict,
) -> dict:
    proposer_id = _pending_offer_proposer_id(offer)
    if proposer_id is None:
        return action
    tracked = dict(action)
    tracked["_acq_offer_rejection_increment"] = True
    tracked["_acq_offer_proposer_id"] = proposer_id
    tracked["_acq_offer_turn"] = _game_turn(game_data)
    return tracked


def _should_track_acq_offer_rejection(action: dict) -> bool:
    return (
        action.get("_acq_offer_rejection_increment") is True
        and action.get("_acq_offer_proposer_id") is not None
    )


def _acquisition_compatibility_action(
    game_data: dict,
    session: GameSession,
    state,
    bot_user_id,
    engine_player_idx: int,
    *,
    allow_cross_president_offers: bool = False,
) -> dict | None:
    """Return an explicit 18xx ACQ action when RSS has already advanced.

    18xx keeps Acquisition as an unordered blocking step because cross-
    president and FI right-of-refusal choices are legal there. By default the
    RSS model searches only same-president acquisitions, so the replayed engine
    state can already be on the next RSS decision while 18xx still needs an
    explicit reject/pass from the currently acting bot. When enabled, an exact
    pending cross-president ACQ_OFFER root is handed to model/search instead.
    """
    if bot_user_id is None or not _is_18xx_acquisition_round(game_data):
        return None

    if not _bot_is_acting(game_data, bot_user_id):
        return None

    pending_offer = session.pending_offer_for_user_id(bot_user_id)
    if pending_offer is not None:
        if (
            allow_cross_president_offers
            and _pending_cross_president_offer_is_represented(
                state,
                pending_offer,
                engine_player_idx,
            )
        ):
            logger.info(
                "Evaluating pending cross-president ACQ offer with model: "
                f"{pending_offer}"
            )
            return None
        corporation = pending_offer.get("corporation")
        company = pending_offer.get("company")
        if not corporation or not company:
            return None
        return {
            "type": "respond",
            "entity": bot_user_id,
            "entity_type": "player",
            "corporation": corporation,
            "company": company,
            "accept": "false",
        }

    phase = TURN.get_phase(state)
    if phase not in ACQ_PHASES:
        return {
            "type": "pass",
            "entity": bot_user_id,
            "entity_type": "player",
        }

    return None


def _player_has_only_pass(state, player_idx: int) -> bool:
    """Return whether ``player_idx`` has only PASS in the current phase."""
    previous_active = TURN.get_active_player(state)
    TURN.set_active_player(state, player_idx)
    try:
        legal_actions = get_legal_actions(state)
    finally:
        TURN.set_active_player(state, previous_active)
    return (
        len(legal_actions) == 1
        and legal_actions[0][1].action_type == ACTION_PASS
    )


def _closing_compatibility_action(
    game_data: dict,
    state,
    bot_user_id,
    engine_player_idx: int,
) -> dict | None:
    """Return an explicit 18xx Closing pass when RSS has no model action."""
    if bot_user_id is None or not _is_18xx_closing_round(game_data):
        return None
    if not _bot_is_acting(game_data, bot_user_id):
        return None

    phase = TURN.get_phase(state)
    if phase != GamePhases.PHASE_CLOSING:
        return {
            "type": "pass",
            "entity": bot_user_id,
            "entity_type": "player",
        }

    active = TURN.get_active_player(state)
    if active != engine_player_idx and _player_has_only_pass(state, engine_player_idx):
        return {
            "type": "pass",
            "entity": bot_user_id,
            "entity_type": "player",
        }

    return None


def _dividend_compatibility_action(
    game_data: dict,
    session: GameSession,
    state,
    bot_user_id,
    engine_player_idx: int,
) -> dict | None:
    """Return an explicit 18xx dividend when RSS auto-applied the only choice."""
    if bot_user_id is None or not _is_18xx_dividend_round(game_data):
        return None
    if not _bot_is_acting(game_data, bot_user_id):
        return None

    active_corp_name = session._last_extract_record.get("active_corp")
    if not active_corp_name:
        return None

    corp_id = CORP_NAME_TO_ID.get(active_corp_name)
    if corp_id is None or not CORPS[corp_id].is_active(state):
        return None

    if CORPS[corp_id].get_president_id(state) != engine_player_idx:
        return None

    phase = TURN.get_phase(state)
    if phase == GamePhases.PHASE_DIVIDENDS and TURN.get_active_corp(state) == corp_id:
        return None

    if TURN.is_dividend_remaining(state, corp_id):
        return None

    return {
        "type": "dividend",
        "entity": active_corp_name,
        "entity_type": "corporation",
        "kind": "variable",
        "amount": 0,
    }


def _ipo_pass_action(company: str) -> dict:
    return {"type": "pass", "entity": company, "entity_type": "company"}


def _unparable_18xx_ipo_company(session: GameSession, state) -> str | None:
    """Return the IPO company 18xx waits on that RSS passed as forced.

    18xx.games waits for an explicit pass when a company's owner cannot
    afford any par price; RSS applies that forced pass automatically.
    """
    ref = session._last_extract_record
    company = ref.get("active_company")
    if ref.get("current_round") != "IPO" or company not in COMPANY_NAME_TO_ID:
        return None
    company_id = COMPANY_NAME_TO_ID[company]
    if (
        TURN.get_phase(state) == GamePhases.PHASE_IPO
        and TURN.get_active_company(state) == company_id
    ):
        return None
    if COMPANIES[company_id].get_location(state) != int(CompanyLocation.LOC_PLAYER):
        return None

    probe = _clone_live_state(state, TURN.get_num_players(state), state.max_players)
    TURN.set_phase(probe, int(GamePhases.PHASE_IPO))
    TURN.set_active_company(probe, company_id)
    TURN.set_active_player(probe, COMPANIES[company_id].get_owner_id(state))
    legal_actions = get_legal_actions(probe)
    if len(legal_actions) != 1 or legal_actions[0][1].action_type != ACTION_PASS:
        return None
    return company


def _ipo_compatibility_action(
    game_data: dict,
    session: GameSession,
    state,
    bot_user_id,
    engine_player_idx: int,
) -> dict | None:
    """Return the explicit 18xx IPO pass for a company RSS passed as forced."""
    if bot_user_id is None or not _bot_is_acting(game_data, bot_user_id):
        return None
    company = _unparable_18xx_ipo_company(session, state)
    if company is None:
        return None
    if COMPANIES[COMPANY_NAME_TO_ID[company]].get_owner_id(state) != engine_player_idx:
        return None
    return _ipo_pass_action(company)


def _acting_engine_player_indices(
    game_data: dict,
    session: GameSession,
) -> set[int]:
    """Return engine player indices currently listed as acting by 18xx."""
    indices: set[int] = set()
    for actor in game_data.get("acting") or []:
        try:
            indices.add(session.player_index_for_user_id(actor))
        except ValueError:
            continue
    if indices:
        return indices

    ref = session._last_extract_record
    ref_active_player = ref.get("active_player")
    if (
        ref_active_player is not None
        and GameSession._round_stage_key(str(ref.get("current_round", ""))) == 2
    ):
        try:
            return {session.player_index_for_user_id(ref_active_player)}
        except ValueError:
            pass

    return set()


def _player_user_id_for_index(game_data: dict, player_idx: int):
    players = game_data.get("players", [])
    if not 0 <= player_idx < len(players):
        raise ValueError(f"player index out of range: {player_idx}")
    return players[player_idx].get("id")


def _select_eval_player_index(
    game_data: dict,
    session: GameSession,
    state,
    request: EvalRequest | None = None,
) -> int:
    """Return the engine player index whose current decision should be evaluated."""
    request = request or EvalRequest(str(game_data.get("id", "")))
    players = game_data.get("players", [])
    num_players = len(players)

    if request.player_index is not None:
        idx = int(request.player_index)
        if not 0 <= idx < num_players:
            raise ValueError(f"player_index out of range: {idx}")
        return idx

    if request.player_id is not None:
        return session.player_index_for_user_id(request.player_id)

    if request.player:
        selector = str(request.player).strip()
        if not selector:
            raise ValueError("empty player selector")
        if selector.lower().startswith("p") and selector[1:].isdigit():
            idx = int(selector[1:])
            if not 0 <= idx < num_players:
                raise ValueError(f"player selector out of range: {selector}")
            return idx
        for idx, player in enumerate(players):
            if str(player.get("id")) == selector:
                return idx
        lowered = selector.lower()
        for idx, player in enumerate(players):
            if str(player.get("name", "")).strip().lower() == lowered:
                return idx
        if selector.isdigit():
            idx = int(selector)
            if 0 <= idx < num_players:
                return idx
        raise ValueError(f"unknown player selector: {selector}")

    if _is_18xx_acquisition_round(game_data):
        offer_responders = []
        for idx, player in enumerate(players):
            user_id = player.get("id")
            offers = _pending_acq_offers_for_user(session, user_id)
            if any(
                _pending_offer_has_cross_president_target(state, offer)
                for offer in offers
            ):
                offer_responders.append((_user_id_sort_key(user_id), idx))
        if offer_responders:
            return min(offer_responders)[1]

    if _is_18xx_acquisition_round(game_data) or _is_18xx_closing_round(game_data):
        acting_indices = _acting_engine_player_indices(game_data, session)
    else:
        acting_indices = set()
    if acting_indices:
        return min(acting_indices)
    return int(TURN.get_active_player(state))


def _clone_live_state(state, num_players: int, max_players: int):
    clone = GameState.from_array(
        state._array.copy(),
        num_players,
        max_players=max_players,
    )
    clone.step_mode = state.step_mode
    clone.v3_behavior = state.v3_behavior
    clone.acq_same_president = state.acq_same_president
    clone.acq_offer_limits = state.acq_offer_limits
    clone.max_acq_price_actions = state.max_acq_price_actions
    clone.allow_positive_income_closing = state.allow_positive_income_closing
    return clone


def _align_unordered_round_to_18xx_actor(
    game_data: dict,
    session: GameSession,
    state,
    *,
    bot_player_indices: set[int] | None = None,
) -> int:
    """Apply local non-bot Closing passes until RSS active matches 18xx acting.

    18xx Closing decisions are unordered: any eligible player can act. RSS has
    an ordered active-player pointer for the same decision. When 18xx says a bot
    is acting but RSS is waiting on an earlier non-bot player, consume a local
    replay-only pass before the active-player check.
    """
    acting_indices = _acting_engine_player_indices(game_data, session)
    if not acting_indices:
        return 0
    bot_player_indices = set(bot_player_indices or ())

    applied = 0
    max_passes = max(1, TURN.get_num_players(state) + 2)
    while applied < max_passes:
        phase = TURN.get_phase(state)
        if phase not in UNORDERED_PASS_PHASES:
            break

        active = TURN.get_active_player(state)
        if active in acting_indices:
            break
        if active in bot_player_indices:
            logger.info(
                "Not injecting unordered pass for bot player: "
                f"phase={phase}, active=P{active}, "
                f"acting={sorted(acting_indices)}"
            )
            break

        legal_actions = get_legal_actions(state)
        pass_action = next(
            (action_id for action_id, info in legal_actions if info.action_type == ACTION_PASS),
            None,
        )
        if pass_action is None:
            logger.info(
                "Cannot locally align unordered round: "
                f"phase={phase}, active=P{active}, "
                f"acting={sorted(acting_indices)}, "
                f"legal_count={len(legal_actions)}"
            )
            break

        previous_step_mode = state.step_mode
        state.step_mode = True
        try:
            status = DRIVER.apply_action(state, pass_action)
        finally:
            state.step_mode = previous_step_mode

        if status == STATUS_INVALID:
            raise RuntimeError(
                f"Invalid local unordered pass alignment in phase {phase}"
            )
        applied += 1
        if status == STATUS_GAME_OVER:
            break

    if applied >= max_passes:
        logger.warning(
            "Stopped unordered round alignment after max local passes: "
            f"acting={sorted(acting_indices)}"
        )

    return applied


def _retarget_acquisition_active_player_to_bot(
    game_data: dict,
    state,
    bot_user_id,
    engine_player_idx: int,
) -> bool:
    """Point RSS's ordered Acquisition selection at this 18xx acting bot."""
    if bot_user_id is None or not _is_18xx_acquisition_round(game_data):
        return False
    if TURN.get_phase(state) != GamePhases.PHASE_ACQ_SELECT_CORP:
        return False
    if TURN.get_active_player(state) == engine_player_idx:
        return False
    if not _bot_is_acting(game_data, bot_user_id):
        return False

    TURN.set_active_player(state, engine_player_idx)
    TURN.clear_acquisition_context(state)
    return True


def _retarget_closing_active_player_to_bot(
    game_data: dict,
    state,
    bot_user_id,
    engine_player_idx: int,
) -> bool:
    """Point RSS's ordered Closing turn at this 18xx acting bot."""
    if bot_user_id is None or not _is_18xx_closing_round(game_data):
        return False
    if TURN.get_phase(state) != GamePhases.PHASE_CLOSING:
        return False
    if TURN.get_active_player(state) == engine_player_idx:
        return False
    if not _bot_is_acting(game_data, bot_user_id):
        return False

    TURN.set_active_player(state, engine_player_idx)
    return True


def _should_continue_after_postable_action(
    pre_action_phase: int,
    state,
    bot_player_idx: int,
) -> bool:
    """Return whether live planning should keep selecting before posting."""
    current_phase = TURN.get_phase(state)
    if pre_action_phase == GamePhases.PHASE_ACQ_OFFER:
        return False
    if current_phase == GamePhases.PHASE_ACQ_OFFER:
        return False
    same_round = (
        pre_action_phase in ACQ_PHASES
        and current_phase in ACQ_PHASES
    ) or (
        pre_action_phase == GamePhases.PHASE_CLOSING
        and current_phase == GamePhases.PHASE_CLOSING
    )
    return same_round and TURN.get_active_player(state) == bot_player_idx


def _apply_live_planned_action(
    state,
    phase: int,
    action_idx: int,
    intent: dict,
) -> int:
    """Apply a chosen live action while preserving 18xx round progression."""
    del intent

    if phase != GamePhases.PHASE_CLOSING and phase not in ACQ_PHASES:
        return DRIVER.apply_action(state, action_idx)

    previous_allow_positive = state.allow_positive_income_closing
    state.allow_positive_income_closing = True
    try:
        return DRIVER.apply_action(state, action_idx)
    finally:
        state.allow_positive_income_closing = previous_allow_positive


# ---------------------------------------------------------------------------
# Action format translation
# ---------------------------------------------------------------------------


def intent_to_api_action(
    intent: dict,
    state,
    game_data: dict,
    bot_player_idx: int,
    committed_ids: set,
    bot_user_id=None,
) -> dict:
    """Convert an engine intent dict to the 18xx.games API action format.

    Maps entity/entity_type and adds fields the API expects.
    """
    if bot_user_id is None:
        player_ids = [p["id"] for p in game_data["players"]]
        bot_user_id = player_ids[bot_player_idx]
    phase = TURN.get_phase(state)
    itype = intent["type"]

    if itype == "pass":
        # Entity depends on which phase we're in.
        if phase == GamePhases.PHASE_DIVIDENDS:
            corp_id = TURN.get_active_corp(state)
            return {
                "type": "pass",
                "entity": CORP_NAMES[corp_id],
                "entity_type": "corporation",
            }
        if phase == GamePhases.PHASE_ISSUE_SHARES:
            corp_id = TURN.get_active_corp(state)
            return {
                "type": "pass",
                "entity": CORP_NAMES[corp_id],
                "entity_type": "corporation",
            }
        if phase == GamePhases.PHASE_IPO:
            # IPO pass entity is the company being considered
            company_id = TURN.get_active_company(state)
            return {
                "type": "pass",
                "entity": COMPANY_NAMES[company_id],
                "entity_type": "company",
            }
        # Player is acting (INVEST, BID, CLO)
        return {
            "type": "pass",
            "entity": bot_user_id,
            "entity_type": "player",
        }

    if itype == "bid":
        return {
            "type": "bid",
            "entity": bot_user_id,
            "entity_type": "player",
            "company": intent["company"],
            "price": intent["price"],
        }

    if itype == "buy_shares":
        corp_name = intent["corporation"]
        corp_id = CORP_NAME_TO_ID[corp_name]
        share_id = _resolve_buyable_share(
            game_data,
            corp_name,
            committed_ids,
            market_share_count=CORPS[corp_id].get_bank_shares(state),
            treasury_share_count=CORPS[corp_id].get_unissued_shares(state),
        )
        share_price = _get_invest_buy_share_price(state, corp_id)
        return {
            "type": "buy_shares",
            "entity": bot_user_id,
            "entity_type": "player",
            "shares": [share_id],
            "percent": 10,
            "share_price": share_price,
        }

    if itype == "sell_shares":
        corp_name = intent["corporation"]
        share_id = _resolve_sellable_share(
            game_data, corp_name, bot_user_id, committed_ids,
        )
        corp_id = CORP_NAME_TO_ID[corp_name]
        share_price = _get_invest_sell_share_price(state, corp_id)
        return {
            "type": "sell_shares",
            "entity": bot_user_id,
            "entity_type": "player",
            "shares": [share_id],
            "percent": 10,
            "share_price": share_price,
        }

    if itype == "par":
        return {
            "type": "par",
            "entity": intent["company"],
            "entity_type": "company",
            "corporation": intent["corporation"],
            "share_price": intent["share_price"],
        }

    if itype == "dividend":
        corp_id = TURN.get_active_corp(state)
        return {
            "type": "dividend",
            "entity": CORP_NAMES[corp_id],
            "entity_type": "corporation",
            "kind": "variable",
            "amount": intent["amount"],
        }

    if itype == "issue":
        corp_id = TURN.get_active_corp(state)
        corp_name = CORP_NAMES[corp_id]
        share_id = _resolve_issuable_share(
            game_data,
            corp_name,
            committed_ids,
            market_share_count=CORPS[corp_id].get_bank_shares(state),
            treasury_share_count=CORPS[corp_id].get_unissued_shares(state),
        )
        share_price = _get_issue_share_price(state, corp_id)
        return {
            "type": "sell_shares",
            "entity": corp_name,
            "entity_type": "corporation",
            "shares": [share_id],
            "percent": 10,
            "share_price": share_price,
        }

    if itype == "offer":
        # ACQ offers: entity is the president (player), not the corp
        return {
            "type": "offer",
            "entity": bot_user_id,
            "entity_type": "player",
            "corporation": intent["corporation"],
            "company": intent["company"],
            "price": intent["price"],
        }

    if itype == "respond":
        return {
            "type": "respond",
            "entity": bot_user_id,
            "entity_type": "player",
            "corporation": intent["corporation"],
            "company": intent["company"],
            "accept": intent["accept"],
        }

    if itype == "close":
        return {
            "type": "sell_company",
            "entity": bot_user_id,
            "entity_type": "player",
            "company": intent["company"],
            "price": 0,
        }

    if itype in {"select_corp", "select_company", "ipo_select", "par_price"}:
        raise ValueError(f"Internal intent {itype!r} cannot be posted directly")

    raise ValueError(f"Unknown intent type: {itype}")


class _LiveActionComposer:
    """Compose phase-local engine choices into postable 18xx actions."""

    def __init__(
        self,
        game_data: dict,
        bot_player_idx: int,
        committed_ids: set,
        bot_user_id=None,
    ) -> None:
        self.game_data = game_data
        self.bot_player_idx = bot_player_idx
        self.committed_ids = committed_ids
        self._bot_user_id = bot_user_id
        self.actions: list[dict] = []
        self._pending_bid: dict | None = None
        self._pending_par: dict | None = None
        self._pending_acq: dict | None = None

    @property
    def bot_user_id(self):
        if self._bot_user_id is not None:
            return self._bot_user_id
        return self.game_data["players"][self.bot_player_idx]["id"]

    def add_step(self, phase: int, intent: dict, state=None) -> None:
        """Add one pre-apply engine intent to the current 18xx action batch."""
        itype = intent["type"]

        if self._pending_bid is not None:
            if phase == GamePhases.PHASE_BID and itype == "bid":
                self._append_bid(intent)
                self._pending_bid = None
                return
            raise ValueError(f"Expected BID price after INVEST auction, got {intent}")

        if self._pending_par is not None:
            if phase == GamePhases.PHASE_PAR and itype == "par_price":
                self._append_par(intent)
                self._pending_par = None
                return
            raise ValueError(f"Expected PAR price after IPO selection, got {intent}")

        if self._pending_acq is not None:
            if itype == "select_company":
                self._pending_acq["company"] = intent["company"]
                self._pending_acq.setdefault("corporation", intent.get("corporation"))
                return
            if itype == "offer":
                self._append_offer(intent)
                self._pending_acq = None
                return
            raise ValueError(f"Expected ACQ company/price after corp selection, got {intent}")

        if phase == GamePhases.PHASE_INVEST and itype == "bid":
            self._pending_bid = {"company": intent["company"]}
            return

        if itype == "ipo_select":
            self._pending_par = {
                "company": intent["company"],
                "corporation": intent["corporation"],
            }
            return

        if itype == "select_corp":
            self._pending_acq = {"corporation": intent["corporation"]}
            return

        if itype == "select_company":
            self._pending_acq = {
                "company": intent["company"],
                "corporation": intent.get("corporation"),
            }
            return

        if itype == "offer":
            self._append_offer(intent)
            return

        if itype == "par_price":
            raise ValueError(f"PAR price without IPO selection: {intent}")

        if state is None:
            raise ValueError(f"Direct intent {intent} requires pre-action state")
        self.actions.append(
            intent_to_api_action(
                intent,
                state,
                self._game_data_with_planned_actions(),
                self.bot_player_idx,
                self.committed_ids,
                bot_user_id=self.bot_user_id,
            )
        )

    def finish(self) -> list[dict]:
        if self._pending_bid is not None:
            raise ValueError(f"Incomplete INVEST/BID action: {self._pending_bid}")
        if self._pending_par is not None:
            raise ValueError(f"Incomplete IPO/PAR action: {self._pending_par}")
        if self._pending_acq is not None:
            raise ValueError(f"Incomplete ACQ action: {self._pending_acq}")
        return list(self.actions)

    def _game_data_with_planned_actions(self) -> dict:
        if not self.actions:
            return self.game_data
        planned = []
        for action in self.actions:
            planned_action = dict(action)
            planned_action.setdefault("user", self.bot_user_id)
            planned.append(planned_action)
        game_data = dict(self.game_data)
        game_data["actions"] = list(self.game_data.get("actions", [])) + planned
        return game_data

    def _append_bid(self, intent: dict) -> None:
        company = intent.get("company")
        if not company:
            assert self._pending_bid is not None
            company = self._pending_bid["company"]
        self.actions.append({
            "type": "bid",
            "entity": self.bot_user_id,
            "entity_type": "player",
            "company": company,
            "price": intent["price"],
        })

    def _append_par(self, intent: dict) -> None:
        assert self._pending_par is not None
        self.actions.append({
            "type": "par",
            "entity": self._pending_par["company"],
            "entity_type": "company",
            "corporation": self._pending_par["corporation"],
            "share_price": intent["share_price"],
        })

    def _append_offer(self, intent: dict) -> None:
        pending = self._pending_acq or {}
        corporation = intent.get("corporation") or pending.get("corporation")
        company = intent.get("company") or pending.get("company")
        if corporation is None or company is None:
            raise ValueError(f"Incomplete ACQ offer intent: {intent}")
        self.actions.append({
            "type": "offer",
            "entity": self.bot_user_id,
            "entity_type": "player",
            "corporation": corporation,
            "company": company,
            "price": intent["price"],
        })


def _get_invest_buy_share_price(state, corp_id: int) -> int:
    """Return the transaction price 18xx should record for an INVEST buy."""
    price_index = CORPS[corp_id].get_price_index(state)
    buy_index = MARKET.find_next_higher_space(state, price_index)
    return MARKET.get_price_at_index(buy_index)


def _get_invest_sell_share_price(state, corp_id: int) -> int:
    """Return the transaction price 18xx should record for an INVEST sell."""
    price_index = CORPS[corp_id].get_price_index(state)
    sell_index = MARKET.find_next_lower_space(state, price_index)
    return MARKET.get_price_at_index(sell_index)


def _get_issue_share_price(state, corp_id: int) -> int:
    """Return the transaction price 18xx should record for an issue action."""
    if corp_id == int(CorpIndices.CORP_SM):
        return CORPS[corp_id].get_share_price(state)

    price_index = CORPS[corp_id].get_price_index(state)
    issue_index = MARKET.find_next_lower_space(state, price_index)
    return MARKET.get_price_at_index(issue_index)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


class ModelRegistry(CheckpointRegistry):
    """Lazy-load RSS search engines from the runtime model config."""

    def __init__(
        self,
        models_config: dict[str, str],
        device: torch.device,
        num_simulations: int,
        search_batch_size: int | None,
        checkpoint_dir: Path | None = None,
        compile_model: bool = False,
        model_output: bool = False,
        eval_dtype: str | None = None,
        allow_cross_president_offers: bool = False,
        determinization_count: int = 0,
        max_acq_price_actions: int | None = None,
    ):
        super().__init__(models_config, checkpoint_dir)
        self._device = device
        self._num_simulations = num_simulations
        self._search_batch_size = search_batch_size
        self._compile_model = compile_model
        self._model_output = model_output
        self._eval_dtype = eval_dtype
        self._allow_cross_president_offers = allow_cross_president_offers
        self._determinization_count = determinization_count
        self._max_acq_price_actions = max_acq_price_actions
        self._engines: dict[Path, _SearchEngine] = {}

    def get_engine(self, num_players: int) -> _SearchEngine:
        """Get or create a search engine for the given player count."""
        cp_path = self._resolve_checkpoint_path(num_players)
        engine = self._engines.get(cp_path)
        if engine is None:
            logger.info(f"Loading model for live play: {cp_path}")
            engine = _SearchEngine(
                cp_path,
                self._device,
                num_simulations=self._num_simulations,
                search_batch_size=self._search_batch_size,
                compile_model=self._compile_model,
                model_output=self._model_output,
                eval_dtype=self._eval_dtype,
                allow_cross_president_offers=self._allow_cross_president_offers,
                determinization_count=self._determinization_count,
                max_acq_price_actions=self._max_acq_price_actions,
            )
            self._engines[cp_path] = engine
        engine.validate_player_count(num_players)
        return engine


class _SearchEngine:
    """Wraps one checkpoint and runs MCTS for supported player counts."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: torch.device,
        num_simulations: int,
        search_batch_size: int | None,
        compile_model: bool = False,
        model_output: bool = False,
        eval_dtype: str | None = None,
        allow_cross_president_offers: bool = False,
        determinization_count: int = 0,
        max_acq_price_actions: int | None = None,
    ):
        self.device = device
        self.num_simulations = num_simulations
        self.model_output = model_output
        self.determinization_count = determinization_count

        model, self.config, cp = load_model_from_checkpoint(checkpoint_path, device)
        # Checkpoints trained with cross-president offers make and answer them.
        # Same-president checkpoints answer them only with
        # --allow-cross-president-offers. Search answers offers unlike any the
        # checkpoint trained on from neutral priors.
        self.allow_cross_president_offers = (
            allow_cross_president_offers or not self.config.acq_same_president
        )
        self.neutral_offer_condition = _neutral_offer_prior_condition(
            self.config,
            allow_cross_president_offers,
        )
        self.search_batch_size = _resolve_live_search_batch_size(
            self.config,
            search_batch_size,
        )
        self.eval_dtype = _resolve_live_eval_dtype(self.config, eval_dtype)
        self.max_acq_price_actions = _resolve_live_max_acq_price_actions(
            self.config,
            max_acq_price_actions,
        )
        model.eval()
        if compile_model and device.type == "cuda":
            from train.gpu import detect_gpu

            gpu = detect_gpu(device.type)
            compile_kwargs = gpu.get_compile_kwargs(
                for_training=False,
                eval_batch_shape_mode="dynamic",
            )
            logger.info(
                f"Compiling live model with torch.compile: {compile_kwargs}"
            )
            model = cast(torch.nn.Module, torch.compile(model, **compile_kwargs))
            model.eval()
        elif compile_model:
            logger.info(
                f"Skipping torch.compile for non-CUDA live device: {device}"
            )
        else:
            logger.info("torch.compile disabled for live model")

        self.min_players = self.config.effective_min_players
        self.max_players = self.config.effective_max_players
        input_spec = get_model_input_spec(self.config)

        self._game = get_game(self.config)
        self._evaluator = NNEvaluator(
            self._game,
            model,
            device,
            num_players=self.max_players,
            terminal_rank_weight=self.config.terminal_blend,
            terminal_rank_tau=self.config.terminal_rank_tau,
            terminal_margin_scale=self.config.terminal_margin_scale,
            eval_dtype=self.eval_dtype,
            input_spec=input_spec,
        )

        layout = get_layout(self.max_players)
        self._state_pool = StatePool(
            self._game, 2 * (num_simulations + 1), layout.total_size,
        )
        self._rng = np.random.default_rng()
        self._sessions: dict[str, GameSession] = {}

        epoch = cp.get("epoch", "?")
        acquisition_scope = (
            "same-president" if self.config.acq_same_president else "cross-president"
        )
        neutral_offers = {
            None: "none",
            is_cross_president_acq_offer_state: "cross-president",
            is_acq_offer_outside_v3_limits: "outside v3 limits",
        }[self.neutral_offer_condition]
        logger.info(
            f"Loaded model epoch {epoch}, supports "
            f"{self.min_players}-{self.max_players} players, "
            f"{num_simulations} sims/move, "
            f"search batch={self.search_batch_size}, "
            f"eval dtype={self.eval_dtype or 'float32'}, "
            f"ACQ price cap={self.max_acq_price_actions or 'none'}, "
            f"v3 behavior={self.config.v3_behavior}, "
            f"acquisition offers={acquisition_scope}, "
            f"answers cross-president offers={self.allow_cross_president_offers}, "
            f"neutral offer priors={neutral_offers}, "
            f"determinization_count={self.determinization_count}"
        )

    def validate_player_count(self, num_players: int) -> None:
        if not self.min_players <= num_players <= self.max_players:
            raise ValueError(
                f"Checkpoint supports {self.min_players}-{self.max_players} "
                f"players, got {num_players}"
            )

    def _session_for(self, game_data: dict) -> GameSession:
        gid = str(game_data.get("id", ""))
        num_players = len(game_data.get("players", []))
        session = self._sessions.get(gid)
        if session is None or session.num_players != num_players:
            session = GameSession(num_players, max_players=self.max_players,
                                  v3_behavior=self.config.v3_behavior)
            self._sessions[gid] = session
        return session

    def _mcts_config_for(self, num_players: int) -> MCTSConfig:
        # The checkpoint's search settings, with the live CLI overrides.
        return replace(
            self.config.to_mcts_config(
                num_simulations_override=self.num_simulations,
                num_players=num_players,
            ),
            search_batch_size=self.search_batch_size,
        )

    def _live_evaluator_for(self, num_players: int):
        condition = getattr(self, "neutral_offer_condition", None)
        if condition is None:
            return self._evaluator
        return CrossPresidentOfferPriorEvaluator(
            self._evaluator,
            num_players=num_players,
            max_players=self.max_players,
            applies_to=condition,
        )

    def evaluate_turn(
        self,
        game_data: dict,
        request: EvalRequest | None = None,
    ) -> bool:
        """Sync state and print one model/MCTS evaluation without posting."""
        num_players = len(game_data.get("players", []))
        self.validate_player_count(num_players)
        session = self._session_for(game_data)
        synced_state = session.sync(game_data)
        state = _clone_live_state(synced_state, num_players, self.max_players)
        prepare_live_decision_state(
            state,
            acq_same_president=self.config.acq_same_president,
            max_acq_price_actions=self.max_acq_price_actions,
        )

        if TURN.get_phase(state) == GamePhases.PHASE_GAME_OVER:
            logger.info("Game is over")
            return False

        eval_player_idx = _select_eval_player_index(
            game_data,
            session,
            state,
            request,
        )
        eval_user_id = _player_user_id_for_index(game_data, eval_player_idx)

        unordered_eval_round = (
            _is_18xx_acquisition_round(game_data)
            or _is_18xx_closing_round(game_data)
        )
        acting_indices = _acting_engine_player_indices(game_data, session)
        if (
            unordered_eval_round
            and acting_indices
            and eval_player_idx not in acting_indices
        ):
            raise ValueError(
                f"Selected player P{eval_player_idx} is not currently acting; "
                f"acting={sorted(acting_indices)}"
            )

        queued_offers = []
        if _is_18xx_acquisition_round(game_data):
            queued_offers = _sorted_pending_acq_offers(
                [
                    offer
                    for offer in _pending_acq_offers_for_user(
                        session,
                        eval_user_id,
                    )
                    if _pending_offer_has_cross_president_target(state, offer)
                ]
            )
        if queued_offers:
            mismatches = session.validate_against_18xx(
                game_data,
                state,
                context=f"eval game={game_data.get('id', '?')}",
            )
            if mismatches:
                logger.error(
                    "18xx/RSS replay mismatch before ACQ offer eval queue; "
                    "refusing to evaluate:\n%s",
                    format_state_mismatches(mismatches),
                )
                return False

            previous_step_mode = state.step_mode
            state.step_mode = True
            try:
                return self._print_pending_acq_offer_evaluations(
                    state,
                    game_data,
                    eval_player_idx,
                    num_players,
                    queued_offers,
                ) == len(queued_offers)
            finally:
                state.step_mode = previous_step_mode

        retargeted_acquisition = _retarget_acquisition_active_player_to_bot(
            game_data,
            state,
            eval_user_id,
            eval_player_idx,
        )
        aligned_passes = _align_unordered_round_to_18xx_actor(
            game_data,
            session,
            state,
            bot_player_indices={eval_player_idx},
        )
        retargeted_closing = _retarget_closing_active_player_to_bot(
            game_data,
            state,
            eval_user_id,
            eval_player_idx,
        )
        active = TURN.get_active_player(state)
        if aligned_passes:
            logger.info(
                "Applied local unordered pass alignment for eval: "
                f"passes={aligned_passes}, active=P{active}"
            )
        if retargeted_acquisition:
            logger.info(
                "Retargeted unordered Acquisition eval decision: "
                f"active=P{active}"
            )
        if retargeted_closing:
            logger.info(
                "Retargeted unordered Closing eval decision: "
                f"active=P{active}"
            )
        logger.info(
            "Evaluation mapping: "
            f"user_id={eval_user_id}, engine_idx={eval_player_idx}, "
            f"active=P{active}"
        )

        if active != eval_player_idx:
            logger.info(
                f"Cannot evaluate selected player yet: "
                f"active=P{active}, selected=P{eval_player_idx}"
            )
            return False

        mismatches = session.validate_against_18xx(
            game_data,
            state,
            context=f"eval game={game_data.get('id', '?')}",
        )
        if mismatches:
            logger.error(
                "18xx/RSS replay mismatch before eval; refusing to evaluate:\n%s",
                format_state_mismatches(mismatches),
            )
            return False

        previous_step_mode = state.step_mode
        state.step_mode = True
        try:
            return self._print_live_evaluation(
                state,
                game_data,
                eval_player_idx,
                num_players,
            )
        finally:
            state.step_mode = previous_step_mode

    def process_turn(
        self,
        game_data: dict,
        bot_player_idx: int,
        bot_user_id=None,
        bot_user_ids: set | None = None,
        acq_offer_rejection_counts: dict[str, int] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[dict]:
        """Sync state, run MCTS, return API-format actions to post.

        Raises ``StaleGameState`` when ``should_stop`` reports, during a
        search, that ``game_data`` no longer matches the live game.
        """
        num_players = len(game_data.get("players", []))
        self.validate_player_count(num_players)
        session = self._session_for(game_data)
        state = session.sync(game_data)
        prepare_live_decision_state(
            state,
            acq_same_president=self.config.acq_same_president,
            max_acq_price_actions=self.max_acq_price_actions,
        )

        if TURN.get_phase(state) == GamePhases.PHASE_GAME_OVER:
            logger.info("Game is over")
            return []

        engine_player_idx = bot_player_idx
        if bot_user_id is not None:
            engine_player_idx = session.player_index_for_user_id(bot_user_id)
        bot_player_indices = set()
        for user_id in bot_user_ids or ():
            try:
                bot_player_indices.add(session.player_index_for_user_id(user_id))
            except ValueError:
                continue
        if bot_user_id is not None:
            bot_player_indices.add(engine_player_idx)

        retargeted_acquisition = _retarget_acquisition_active_player_to_bot(
            game_data,
            state,
            bot_user_id,
            engine_player_idx,
        )
        aligned_passes = _align_unordered_round_to_18xx_actor(
            game_data,
            session,
            state,
            bot_player_indices=bot_player_indices,
        )
        retargeted_closing = _retarget_closing_active_player_to_bot(
            game_data,
            state,
            bot_user_id,
            engine_player_idx,
        )
        active = TURN.get_active_player(state)
        if aligned_passes:
            logger.info(
                "Applied local unordered pass alignment: "
                f"passes={aligned_passes}, active=P{active}"
            )
        if retargeted_acquisition:
            logger.info(
                "Retargeted unordered Acquisition decision to acting bot: "
                f"active=P{active}"
            )
        if retargeted_closing:
            logger.info(
                "Retargeted unordered Closing decision to acting bot: "
                f"active=P{active}"
            )
        logger.info(
            "Player mapping: "
            f"bot_user_id={bot_user_id}, api_idx={bot_player_idx}, "
            f"engine_idx={engine_player_idx}, active=P{active}"
        )

        queued_offers = []
        if self.allow_cross_president_offers and bot_user_id is not None:
            queued_offers = _sorted_pending_acq_offers(
                [
                    offer
                    for offer in _pending_acq_offers_for_user(session, bot_user_id)
                    if _pending_offer_has_cross_president_target(state, offer)
                ]
            )
        if queued_offers:
            mismatches = session.validate_against_18xx(
                game_data,
                state,
                context=f"game={game_data.get('id', '?')}",
            )
            if mismatches:
                logger.error(
                    "18xx/RSS replay mismatch before ACQ offer queue; "
                    "refusing to move:\n%s",
                    format_state_mismatches(mismatches),
                )
                return []

            previous_step_mode = state.step_mode
            state.step_mode = True
            try:
                return self._plan_pending_acq_offer_queue(
                    state,
                    game_data,
                    engine_player_idx,
                    num_players,
                    session.committed_ids,
                    bot_user_id=bot_user_id,
                    pending_offers=queued_offers,
                    offer_rejection_counts=acq_offer_rejection_counts,
                    should_stop=should_stop,
                )
            finally:
                state.step_mode = previous_step_mode

        open_offers = _open_acq_offers_to_wait_for(
            game_data,
            session,
            bot_user_id,
        )
        if open_offers:
            logger.info(
                "Holding Acquisition until open offers are answered: %s",
                open_offers,
            )
            return []

        compatibility_action = _acquisition_compatibility_action(
            game_data,
            session,
            state,
            bot_user_id,
            engine_player_idx,
            allow_cross_president_offers=self.allow_cross_president_offers,
        )
        if compatibility_action is None:
            compatibility_action = _closing_compatibility_action(
                game_data,
                state,
                bot_user_id,
                engine_player_idx,
            )
        if compatibility_action is None:
            compatibility_action = _dividend_compatibility_action(
                game_data,
                session,
                state,
                bot_user_id,
                engine_player_idx,
            )
        if compatibility_action is None:
            compatibility_action = _ipo_compatibility_action(
                game_data,
                session,
                state,
                bot_user_id,
                engine_player_idx,
            )
        if compatibility_action is not None:
            mismatches = session.validate_against_18xx(
                game_data,
                state,
                context=f"game={game_data.get('id', '?')}",
            )
            blocking_mismatches = _filter_compatibility_mismatches(
                mismatches,
                compatibility_action,
            )
            if blocking_mismatches:
                logger.error(
                    "18xx/RSS replay mismatch before compatibility action; "
                    "refusing to move:\n%s",
                    format_state_mismatches(blocking_mismatches),
                )
                return []
            logger.info(
                "18xx compatibility action: "
                f"{compatibility_action}"
            )
            return [compatibility_action]

        if active != engine_player_idx:
            logger.info(
                f"Not our turn yet: active=P{active}, bot=P{engine_player_idx}"
            )
            return []

        mismatches = session.validate_against_18xx(
            game_data,
            state,
            context=f"game={game_data.get('id', '?')}",
        )
        if mismatches:
            logger.error(
                "18xx/RSS replay mismatch before MCTS; refusing to move:\n%s",
                format_state_mismatches(mismatches),
            )
            return []

        previous_step_mode = state.step_mode
        state.step_mode = True
        try:
            return self._plan_live_actions(
                state, game_data, engine_player_idx, num_players,
                session.committed_ids, bot_user_id=bot_user_id,
                should_stop=should_stop,
            )
        finally:
            state.step_mode = previous_step_mode

    def _plan_pending_acq_offer_queue(
        self,
        state,
        game_data: dict,
        bot_player_idx: int,
        num_players: int,
        committed_ids: set,
        *,
        bot_user_id=None,
        pending_offers: list[dict],
        offer_rejection_counts: dict[str, int] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[dict]:
        """Plan responses to simultaneous 18xx ACQ offers without re-fetching."""
        queue = list(pending_offers)
        planned_actions: list[dict] = []
        planning_game_data = game_data
        working_rejections: dict[str, int] = {}
        for player_id, count in (offer_rejection_counts or {}).items():
            try:
                working_rejections[str(player_id)] = int(count)
            except (TypeError, ValueError):
                continue

        logger.info(
            "Planning pending ACQ offer queue: %s",
            [
                {
                    "corporation": offer.get("corporation"),
                    "company": offer.get("company"),
                    "price": offer.get("price"),
                    "proposer_id": offer.get("proposer_id"),
                }
                for offer in queue
            ],
        )

        while queue:
            offer = queue.pop(0)
            company = offer.get("company")
            proposer_id = _pending_offer_proposer_id(offer)
            if (
                proposer_id is not None
                and _offer_rejection_count(working_rejections, proposer_id)
                >= ACQ_OFFER_REJECTION_LIMIT
            ):
                logger.info(
                    "Auto-rejecting ACQ offer after proposer reached "
                    "rejection limit: proposer_id=%s, offer=%s",
                    proposer_id,
                    offer,
                )
                action = _acq_offer_response_action(
                    offer,
                    bot_user_id=bot_user_id,
                    accept=False,
                )
                planned_actions.append(action)
                planning_game_data = _game_data_with_synthetic_post_action(
                    planning_game_data,
                    action,
                )
                continue

            if not _represent_pending_cross_president_offer(
                state,
                offer,
                bot_player_idx,
            ):
                logger.info(
                    "Skipping unrepresentable pending ACQ offer: %s",
                    offer,
                )
                continue

            before_count = len(planned_actions)
            actions = self._plan_live_actions(
                state,
                planning_game_data,
                bot_player_idx,
                num_players,
                committed_ids,
                bot_user_id=bot_user_id,
                validate_post_state=False,
                should_stop=should_stop,
            )
            if not actions:
                break

            planned_actions.extend(actions)
            for action in actions:
                planning_game_data = _game_data_with_synthetic_post_action(
                    planning_game_data,
                    action,
                )

            new_actions = planned_actions[before_count:]
            accepted_company = None
            normalized_new_actions = []
            for action in new_actions:
                if _response_accepts_offer(action):
                    accepted_company = action.get("company")
                    normalized_new_actions.append(action)
                    continue
                if action.get("type") == "respond" and proposer_id is not None:
                    _increment_offer_rejection_count(
                        working_rejections,
                        proposer_id,
                    )
                    action = _trackable_acq_offer_rejection_action(
                        action,
                        offer,
                        game_data,
                    )
                    normalized_new_actions.append(action)
                else:
                    normalized_new_actions.append(action)
            planned_actions[before_count:] = normalized_new_actions

            if accepted_company is not None:
                queue = [
                    queued
                    for queued in queue
                    if queued.get("company") != accepted_company
                ]
            elif company is not None and not _pending_offer_has_cross_president_target(
                state,
                offer,
            ):
                queue = [
                    queued
                    for queued in queue
                    if queued.get("company") != company
                ]

        return planned_actions

    def _plan_live_actions(
        self,
        state,
        game_data: dict,
        bot_player_idx: int,
        num_players: int,
        committed_ids: set,
        bot_user_id=None,
        validate_post_state: bool = True,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[dict]:
        """Choose and apply engine steps until the bot no longer acts."""
        composer = _LiveActionComposer(
            game_data, bot_player_idx, committed_ids, bot_user_id=bot_user_id,
        )
        live_evaluator = None
        reuse_root = None
        max_steps = 100

        for _ in range(max_steps):
            phase = TURN.get_phase(state)
            if phase == GamePhases.PHASE_GAME_OVER:
                break

            if phase in AUTOMATED_PHASES:
                status = DRIVER.advance_phase(state)
                if status == STATUS_INVALID:
                    raise RuntimeError(f"Invalid automated advance in phase {phase}")
                if status == STATUS_GAME_OVER:
                    break
                continue

            active = TURN.get_active_player(state)
            if active != bot_player_idx:
                break

            legal_actions = get_legal_actions(state)
            if not legal_actions:
                raise RuntimeError(f"No legal actions in live phase {phase}")

            model_eval = None
            if self.model_output:
                if live_evaluator is None:
                    live_evaluator = self._live_evaluator_for(num_players)
                model_eval = live_evaluator.evaluate(state)

            if len(legal_actions) == 1:
                action_idx = legal_actions[0][0]
                if self.model_output:
                    assert model_eval is not None
                    priors, values, action_ids_arr, _, phase_id = model_eval
                    print(
                        _format_live_model_output(
                            game_data=game_data,
                            state=state,
                            priors=priors,
                            values=values,
                            action_ids=action_ids_arr,
                            phase_id=int(phase_id),
                            num_players=num_players,
                            root=None,
                            action_idx=action_idx,
                            elapsed_secs=None,
                        ),
                        flush=True,
                    )
            else:
                if self.determinization_count > 0:
                    search_reuse = None
                    reuse_root = None
                else:
                    search_reuse = (
                        reuse_root
                        if self._reuse_root_matches_state(reuse_root, state)
                        else None
                    )
                    if reuse_root is not None and search_reuse is None:
                        reuse_root = None
                if live_evaluator is None:
                    live_evaluator = self._live_evaluator_for(num_players)
                action_idx, root, elapsed, search_stats = self._search(
                    state,
                    num_players,
                    reuse_root=search_reuse,
                    evaluator=live_evaluator,
                    should_stop=should_stop,
                )
                if self.model_output:
                    assert model_eval is not None
                    assert search_stats is not None
                    priors, values, action_ids_arr, _, phase_id = model_eval
                    print(
                        _format_live_model_output(
                            game_data=game_data,
                            state=state,
                            priors=priors,
                            values=values,
                            action_ids=action_ids_arr,
                            phase_id=int(phase_id),
                            num_players=num_players,
                            root=root,
                            action_idx=action_idx,
                            mcts_config=self._mcts_config_for(num_players),
                            search_stats=search_stats,
                            elapsed_secs=elapsed,
                        ),
                        flush=True,
                    )
                if self.determinization_count > 0:
                    reuse_root = None
                else:
                    reuse_root = prepare_reuse_root(root, action_idx, self._state_pool)

            intent = engine_action_to_18xx(
                action_idx, state, self.max_players,
            )
            action_count_before = len(composer.actions)
            composer.add_step(phase, intent, state)

            status = _apply_live_planned_action(
                state,
                phase,
                action_idx,
                intent,
            )
            if status == STATUS_INVALID:
                raise RuntimeError(f"Invalid engine action {action_idx} in phase {phase}")
            if status == STATUS_GAME_OVER:
                break
            if len(composer.actions) > action_count_before:
                planned_actions = composer.finish()
                if validate_post_state and phase != GamePhases.PHASE_CLOSING:
                    post_mismatches = _validate_planned_post_state(
                        game_data,
                        state,
                        planned_actions,
                        num_players=num_players,
                        max_players=self.max_players,
                    )
                    if post_mismatches:
                        logger.error(
                            "18xx/RSS replay mismatch after planned action; "
                            "refusing to post:\n%s",
                            format_state_mismatches(post_mismatches),
                        )
                        return []
                if _should_continue_after_postable_action(
                    phase,
                    state,
                    bot_player_idx,
                ):
                    continue
                break

        else:
            raise RuntimeError("Exceeded live action step limit")

        return composer.finish()

    def _print_live_evaluation(
        self,
        state,
        game_data: dict,
        eval_player_idx: int,
        num_players: int,
    ) -> bool:
        """Print one live model-output block without applying the action."""
        live_evaluator = self._live_evaluator_for(num_players)
        max_steps = 100

        for _ in range(max_steps):
            phase = TURN.get_phase(state)
            if phase == GamePhases.PHASE_GAME_OVER:
                logger.info("Game is over")
                return False

            if phase in AUTOMATED_PHASES:
                status = DRIVER.advance_phase(state)
                if status == STATUS_INVALID:
                    raise RuntimeError(f"Invalid automated advance in phase {phase}")
                if status == STATUS_GAME_OVER:
                    logger.info("Game is over")
                    return False
                continue

            active = TURN.get_active_player(state)
            if active != eval_player_idx:
                logger.info(
                    f"Evaluation stopped before decision: "
                    f"active=P{active}, selected=P{eval_player_idx}"
                )
                return False

            legal_actions = get_legal_actions(state)
            if not legal_actions:
                raise RuntimeError(f"No legal actions in live phase {phase}")

            model_eval = live_evaluator.evaluate(state)
            priors, values, action_ids_arr, _, phase_id = model_eval

            if len(legal_actions) == 1:
                action_idx = int(legal_actions[0][0])
                print(
                    _format_live_model_output(
                        game_data=game_data,
                        state=state,
                        priors=priors,
                        values=values,
                        action_ids=action_ids_arr,
                        phase_id=int(phase_id),
                        num_players=num_players,
                        root=None,
                        action_idx=action_idx,
                        elapsed_secs=None,
                    ),
                    flush=True,
                )
                return True

            action_idx, root, elapsed, search_stats = self._search(
                state,
                num_players,
                evaluator=live_evaluator,
                collect_stats=True,
            )
            assert search_stats is not None
            print(
                _format_live_model_output(
                    game_data=game_data,
                    state=state,
                    priors=priors,
                    values=values,
                    action_ids=action_ids_arr,
                    phase_id=int(phase_id),
                    num_players=num_players,
                    root=root,
                    action_idx=action_idx,
                    mcts_config=self._mcts_config_for(num_players),
                    search_stats=search_stats,
                    elapsed_secs=elapsed,
                ),
                flush=True,
            )
            return True

        raise RuntimeError("Exceeded live evaluation step limit")

    def _print_pending_acq_offer_evaluations(
        self,
        state,
        game_data: dict,
        eval_player_idx: int,
        num_players: int,
        pending_offers: list[dict],
    ) -> int:
        """Print one fresh model/MCTS evaluation for every pending ACQ offer."""
        printed = 0
        total = len(pending_offers)
        for offer_idx, offer in enumerate(pending_offers, start=1):
            if not _represent_pending_cross_president_offer(
                state,
                offer,
                eval_player_idx,
            ):
                logger.info(
                    "Skipping unrepresentable pending ACQ eval offer: %s",
                    offer,
                )
                continue

            logger.info(
                "Evaluating pending ACQ offer %d/%d for P%d: %s",
                offer_idx,
                total,
                eval_player_idx,
                offer,
            )
            if self._print_live_evaluation(
                state,
                game_data,
                eval_player_idx,
                num_players,
            ):
                printed += 1

        return printed

    def _reuse_root_matches_state(self, reuse_root, state) -> bool:
        if reuse_root is None or reuse_root.state_idx < 0:
            return False
        return np.array_equal(
            self._state_pool.row(reuse_root.state_idx),
            state._array,
        )

    def _search(
        self,
        state,
        num_players: int,
        reuse_root=None,
        evaluator=None,
        collect_stats: bool | None = None,
        should_stop: Callable[[], bool] | None = None,
    ):
        """Run MCTS and return the best action index.

        Raises ``StaleGameState`` when ``should_stop`` ends the search.
        """
        if evaluator is None:
            evaluator = self._evaluator
        if collect_stats is None:
            collect_stats = self.model_output
        if self.determinization_count > 0:
            return self._search_determinized(
                state,
                num_players,
                evaluator=evaluator,
                collect_stats=collect_stats,
                should_stop=should_stop,
            )
        search_stats = SearchStats() if collect_stats else None
        t0 = time.monotonic()
        root = run_search(
            self._game,
            None if reuse_root is not None else state,
            evaluator,
            self._mcts_config_for(num_players),
            self._rng,
            state_pool=self._state_pool,
            reuse_root=reuse_root,
            profile=search_stats,
            should_stop=should_stop,
        )
        _raise_if_stale(should_stop)
        elapsed = time.monotonic() - t0

        assert root.legal_actions is not None and root.visit_counts is not None
        best_idx = int(np.argmax(root.visit_counts))
        action_idx = int(root.legal_actions[best_idx])
        top_visits = int(root.visit_counts[best_idx])
        total_visits = int(root.visit_counts.sum())

        logger.info(
            f"MCTS: action={action_idx}, visits={top_visits}/{total_visits}, "
            f"time={elapsed:.1f}s"
        )
        return action_idx, root, elapsed, search_stats

    def _search_determinized(
        self,
        state,
        num_players: int,
        evaluator=None,
        collect_stats: bool | None = None,
        should_stop: Callable[[], bool] | None = None,
    ):
        """Run independent hidden-deck determinizations and aggregate visits."""
        if evaluator is None:
            evaluator = self._evaluator
        if collect_stats is None:
            collect_stats = self.model_output
        search_stats = SearchStats() if collect_stats else None
        mcts_config = self._mcts_config_for(num_players)
        count = self.determinization_count
        t0 = time.monotonic()

        visit_counts: dict[int, int] = {}
        value_sums: dict[int, np.ndarray] = {}
        root_value_sum = np.zeros(num_players, dtype=np.float32)
        root_visit_count = 0

        for _ in range(count):
            det_state = DECK.determinize_remaining(state, self._rng)
            root = run_search(
                self._game,
                det_state,
                evaluator,
                mcts_config,
                self._rng,
                state_pool=self._state_pool,
                profile=search_stats,
                should_stop=should_stop,
            )
            _raise_if_stale(should_stop)
            self._accumulate_root_visits(
                root,
                visit_counts,
                value_sums,
                root_value_sum,
            )
            root_visit_count += int(root.visit_count)

        elapsed = time.monotonic() - t0
        aggregate_root = self._aggregate_root(
            state,
            num_players,
            visit_counts,
            value_sums,
            root_value_sum,
            root_visit_count,
        )
        assert (
            aggregate_root.legal_actions is not None
            and aggregate_root.visit_counts is not None
        )
        best_idx = int(np.argmax(aggregate_root.visit_counts))
        action_idx = int(aggregate_root.legal_actions[best_idx])
        top_visits = int(aggregate_root.visit_counts[best_idx])
        total_visits = int(aggregate_root.visit_counts.sum())

        logger.info(
            "MCTS determinized: "
            f"count={count}, action={action_idx}, "
            f"visits={top_visits}/{total_visits}, "
            f"sims={self.num_simulations * count}, time={elapsed:.1f}s"
        )
        return action_idx, aggregate_root, elapsed, search_stats

    def _accumulate_root_visits(
        self,
        root,
        visit_counts: dict[int, int],
        value_sums: dict[int, np.ndarray],
        root_value_sum: np.ndarray,
    ) -> None:
        assert root.legal_actions is not None and root.visit_counts is not None
        assert root.value_sums is not None

        root_value_sum += root.value_sum
        for idx, action_id_raw in enumerate(root.legal_actions):
            action_id = int(action_id_raw)
            visit_counts[action_id] = (
                visit_counts.get(action_id, 0)
                + int(root.visit_counts[idx])
            )
            if action_id in value_sums:
                value_sums[action_id] += root.value_sums[idx]
            else:
                value_sums[action_id] = root.value_sums[idx].astype(
                    np.float32,
                    copy=True,
                )

    def _aggregate_root(
        self,
        state,
        num_players: int,
        visit_counts: dict[int, int],
        value_sums: dict[int, np.ndarray],
        root_value_sum: np.ndarray,
        root_visit_count: int,
    ) -> MCTSNode:
        actions = np.array(sorted(visit_counts), dtype=np.int32)
        root = MCTSNode(
            active_player_id=TURN.get_active_player(state),
            num_players=num_players,
        )
        root.legal_actions = actions
        root.visit_counts = np.array(
            [visit_counts[int(action)] for action in actions],
            dtype=np.int32,
        )
        if len(actions) > 0:
            root.value_sums = np.vstack(
                [value_sums[int(action)] for action in actions],
            ).astype(np.float32, copy=False)
        else:
            root.value_sums = np.zeros((0, num_players), dtype=np.float32)
        root.value_sum = root_value_sum.astype(np.float32, copy=True)
        root.visit_count = root_visit_count
        if root_visit_count > 0:
            root.default_value = root.value_sum / root_visit_count
        return root


# ---------------------------------------------------------------------------
# Auth config
# ---------------------------------------------------------------------------


def load_auth(runtime_dir: Path) -> dict[str, dict]:
    """Load auth.json: {bot_name: {token: str, ...}}."""
    path = runtime_dir / "auth.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Auth config not found: {path}\n"
            f"Create it with format: "
            f'{{"rss-az-1": {{"token": "hex_session_token"}}, ...}}'
        )
    with open(path) as f:
        return json.load(f)


def load_models_config(runtime_dir: Path) -> dict[str, Any]:
    """Load models.json: RSS's exact count/range/fallback keys to checkpoint
    paths, and other games' under the game's name (see ``game_models``)."""
    path = runtime_dir / "models.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Models config not found: {path}\n"
            f"Create it with format: "
            f'{{"3-5": "checkpoints/checkpoint_epoch_0050.pt"}}'
        )
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Local control HTTP handler
# ---------------------------------------------------------------------------


class ControlHandler(BaseHTTPRequestHandler):
    """Serves the loopback-only listen, poke, eval, and attention endpoints."""

    work_queue: queue.Queue  # set by LiveService before serving
    auth: dict[str, dict]  # set by LiveService
    game_blacklist: GameBlacklist | None = None  # set by LiveService
    game_feeds: GameFeedManager  # set by LiveService
    attention: AttentionLog  # set by LiveService

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _route(self, method: str):
        logger.info(f"Incoming {method}: {self.path}")
        handler = {
            "listen": self._handle_feed,
            "unlisten": self._handle_feed,
            "poke": self._handle_poke,
            "eval": self._handle_eval,
            "attention": self._handle_attention,
        }.get(urlparse(self.path).path.strip("/").split("/", 1)[0])
        if handler is None:
            self._send_json(404, {"error": "not_found"})
        elif not is_local_request_host(str(self.client_address[0])):
            self._send_json(403, {"error": "local_only"})
        else:
            handler()

    def _handle_feed(self):
        request = parse_feed_request(self.path)
        if request is None:
            self._send_json(
                400,
                {
                    "error": "invalid_listen_request",
                    "usage": (
                        "/listen, /listen/<game_id>[?resync=1], "
                        "/unlisten/<game_id>"
                    ),
                },
            )
            return
        feeds = self.game_feeds
        if request.command == "status":
            self._send_json(200, {"games": feeds.status()})
            return

        assert request.game_id is not None
        if request.command == "unlisten":
            if not feeds.has_feed(request.game_id):
                self._send_json(
                    404, {"error": "not_listening", "game_id": request.game_id},
                )
                return
            feeds.unlisten(request.game_id)
            logger.info(f"Unlisten: game={request.game_id}")
            self._send_json(
                202, {"status": "unlistening", "game_id": request.game_id},
            )
            return

        feeds.listen(request.game_id, resync=request.resync)
        logger.info(f"Listen: game={request.game_id}, resync={request.resync}")
        response: dict = {
            "status": "listening",
            "game_id": request.game_id,
            "resync": request.resync,
        }
        if (
            self.game_blacklist is not None
            and self.game_blacklist.contains(request.game_id)
        ):
            response["blacklisted"] = True
        self._send_json(202, response)

    def _handle_attention(self):
        self._send_json(200, self.attention.status())

    def _handle_poke(self):
        game_id = parse_poke_game_id(self.path)
        if game_id is None:
            game_id = self._read_json_body_game_id()

        if not game_id:
            self._send_json(
                400,
                {"error": "missing_game_id", "usage": "/poke/<game_id>"},
            )
            return

        bot_names = list(self.auth.keys())
        for bot_name in bot_names:
            self.work_queue.put((bot_name, game_id))

        logger.info(
            f"Manual poke: game={game_id}, queued bots={', '.join(bot_names)}"
        )
        self._send_json(
            202,
            {"status": "queued", "game_id": game_id, "bots": bot_names},
        )

    def _handle_eval(self):
        request = parse_eval_request(self.path)
        if request is None:
            request = self._read_json_eval_request()

        if request is None:
            self._send_json(
                400,
                {
                    "error": "invalid_eval_request",
                    "usage": "/eval/<game_id> or /eval/file/<filename>",
                },
            )
            return

        self.work_queue.put(request)
        logger.info(
            "Manual eval: "
            f"game={request.game_id}, "
            f"player={request.player}, "
            f"player_id={request.player_id}, "
            f"player_index={request.player_index}, "
            f"bot={request.bot_name}, "
            f"filename={request.filename}"
        )
        response = {
            "status": "queued",
            "game_id": request.game_id,
            "player": request.player,
            "player_id": request.player_id,
            "player_index": request.player_index,
            "bot": request.bot_name,
        }
        if request.filename is not None:
            response["filename"] = request.filename
        self._send_json(202, response)

    def _read_json_body_game_id(self) -> str | None:
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            return None

        body = self.rfile.read(content_length).decode()
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            return None

        game_id = data.get("game_id") or data.get("game")
        return str(game_id) if game_id else None

    def _read_json_eval_request(self) -> EvalRequest | None:
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            return None

        body = self.rfile.read(content_length).decode()
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            return None

        game_id = data.get("game_id") or data.get("game")
        if not game_id:
            return None

        player_index = data.get("player_index")
        if player_index is not None:
            try:
                player_index = int(player_index)
            except (TypeError, ValueError):
                return None

        return EvalRequest(
            game_id=str(game_id),
            player=(
                str(data["player"])
                if data.get("player") is not None
                else None
            ),
            player_id=(
                str(data["player_id"])
                if data.get("player_id") is not None
                else (
                    str(data["user_id"])
                    if data.get("user_id") is not None
                    else None
                )
            ),
            player_index=player_index,
            bot_name=(
                str(data["bot"])
                if data.get("bot") is not None
                else (
                    str(data["bot_name"])
                    if data.get("bot_name") is not None
                    else None
                )
            ),
        )

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        """Suppress default HTTP logging — we use our own logger."""
        pass


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


class MoveWorker(threading.Thread):
    """Dequeues turn notifications and processes them."""

    def __init__(
        self,
        work_queue: queue.Queue,
        api: ApiClient,
        auth: dict[str, dict],
        registry: EngineSource,
        acq_offer_tracker: AcqOfferTracker | None = None,
        game_feeds: GameFeedManager | None = None,
        games: dict[str, LiveGame] | None = None,
        attention: AttentionLog | None = None,
    ):
        """``registry`` serves RSS, and ``games`` the others by their 18xx.games title."""
        super().__init__(daemon=True, name="move-worker")
        self._queue = work_queue
        self._api = api
        self._auth = auth
        self._rss = LiveGame(registry)
        self._games = games or {}
        self._acq_offer_tracker = acq_offer_tracker
        self._game_feeds = game_feeds
        self._attention = attention or AttentionLog()

    def _game_for(self, game_data: dict) -> LiveGame:
        return self._games.get(str(game_data.get("title")), self._rss)

    def _feed_game_data(self, game_id: str) -> dict | None:
        """Return the listened game's current data, or None if not listened."""
        if self._game_feeds is None or not self._game_feeds.is_listening(game_id):
            return None
        game_data = self._game_feeds.snapshot(game_id)
        if game_data is None:
            logger.warning(
                f"Game feed for {game_id} is not ready; downloading instead"
            )
        return game_data

    def _fetch_game_data(self, bot_name: str, game_id: str, token: str) -> dict | None:
        try:
            return self._api.fetch_game(game_id, token)
        except TransientError:
            logger.error(
                f"[{bot_name}] Failed to fetch game {game_id} after retries"
            )
            return None
        except PermanentError as e:
            logger.error(f"[{bot_name}] Cannot fetch game {game_id}: {e}")
            return None

    def run(self):
        logger.info("Move worker started")
        while True:
            try:
                item = self._queue.get()
                if isinstance(item, EvalRequest):
                    self._process_eval(item)
                else:
                    bot_name, game_id = item
                    self._process(bot_name, game_id)
            except Exception:
                logger.exception("Unhandled error in move worker")
            finally:
                self._queue.task_done()

    def _auth_for_eval(self, request: EvalRequest) -> tuple[str, dict] | None:
        if request.bot_name:
            auth_info = self._auth.get(request.bot_name)
            if auth_info is None:
                logger.error(f"[eval] Unknown bot for eval: {request.bot_name}")
                return None
            return request.bot_name, auth_info

        try:
            bot_name, auth_info = next(iter(self._auth.items()))
        except StopIteration:
            logger.error("[eval] Cannot evaluate without at least one auth token")
            return None
        return bot_name, auth_info

    def _process_eval(self, request: EvalRequest):
        if request.filename is not None:
            eval_name = "eval/file"
            try:
                game_data = _load_eval_game_file(request.filename)
            except (OSError, ValueError) as exc:
                logger.error(
                    f"[{eval_name}] Cannot load {request.filename!r}: {exc}"
                )
                return
        else:
            auth_pair = self._auth_for_eval(request)
            if auth_pair is None:
                return
            bot_name, auth_info = auth_pair
            eval_name = f"eval/{bot_name}"
            token = auth_info["token"]
            assert request.game_id is not None
            game_data = self._feed_game_data(request.game_id)
            if game_data is None:
                game_data = self._fetch_game_data(
                    eval_name, request.game_id, token,
                )
            if game_data is None:
                return

        game_id = str(
            game_data.get("id", request.game_id or request.filename)
        )

        players = game_data.get("players", [])
        num_players = len(players)
        try:
            engine = self._game_for(game_data).engines.get_engine(num_players)
        except (ValueError, FileNotFoundError) as e:
            logger.error(f"[{eval_name}] {e}")
            return

        try:
            printed = engine.evaluate_turn(game_data, request)
        except Exception:
            logger.exception(
                f"[{eval_name}] Error evaluating game {game_id}"
            )
            return

        if printed:
            logger.info(f"[{eval_name}] Evaluation complete for {game_id}")
        else:
            logger.info(
                f"[{eval_name}] No evaluation printed for {game_id}"
            )

    def _process(self, bot_name: str, game_id: str):
        token = self._auth[bot_name]["token"]
        if self._game_feeds is not None:
            self._game_feeds.claim_turn(bot_name, game_id)

        # Listened games come from the MessageBus feed; others are fetched.
        game_data = self._feed_game_data(game_id)
        from_feed = game_data is not None
        if game_data is None:
            game_data = self._fetch_game_data(bot_name, game_id, token)
        if game_data is None:
            return

        # Determine player count and our player index
        players = game_data.get("players", [])
        num_players = len(players)

        # Find which player slot is ours
        bot_player_idx = None
        bot_user_id = self._auth[bot_name].get("user_id")

        if bot_user_id is not None:
            for i, p in enumerate(players):
                if _same_id(p["id"], bot_user_id):
                    bot_player_idx = i
                    break
        else:
            # Try matching by name
            for i, p in enumerate(players):
                if p.get("name") == bot_name:
                    bot_player_idx = i
                    bot_user_id = p.get("id")
                    break

        if bot_player_idx is None:
            logger.error(
                f"[{bot_name}] Not found in game {game_id} players: "
                f"{[p.get('name') for p in players]}"
            )
            return

        # ``acting`` can lag round auto-actions in live RSS games; the replay
        # sync below is the authoritative turn check.
        acting = game_data.get("acting", [])
        if acting and not any(_same_id(bot_user_id, actor) for actor in acting):
            logger.info(
                f"[{bot_name}] Not in top-level acting list for game {game_id}; "
                "checking replay state"
            )

        live_game = self._game_for(game_data)
        strict = live_game.strict

        def fail(problem: Exception | str) -> None:
            """Leave the turn to a person, in a strict game."""
            if not strict:
                return
            action_id = _next_synthetic_action_id(game_data) - 1 if game_data else None
            self._attention.hand_over(bot_name, game_id, action_id, problem)

        if strict and not from_feed:
            fail("the bot plays this game only while it is listened to (/listen/<game_id>)")
            return

        # Get the right model for this player count
        try:
            engine = live_game.engines.get_engine(num_players)
        except (ValueError, FileNotFoundError) as e:
            logger.error(f"[{bot_name}] {e}")
            fail(e)
            return

        bot_user_ids = {
            auth_info.get("user_id")
            for auth_info in self._auth.values()
            if auth_info.get("user_id") is not None
        }

        # Loop: play moves until it's no longer our turn.
        # A single turn may require multiple actions (e.g. sequential
        # IPO decisions, ACQ offers, or Closing choices). In listened games,
        # another player's move or undo during the search or before a post
        # abandons the plan, which is re-made from the new state.
        lost_posts = 0
        for _ in range(live_game.max_posts):
            last_seen_action_id = _next_synthetic_action_id(game_data) - 1
            game_changed = None
            post_kwargs = {}
            if from_feed:
                assert self._game_feeds is not None
                game_changed = functools.partial(
                    self._game_feeds.changed_by_others,
                    game_id,
                    last_seen_action_id,
                    # A strict game's plan is one action, so the bot's own
                    # account has moved only if a person used it.
                    None if strict else bot_user_id,
                )
                post_kwargs["abort_if"] = game_changed
                if strict:
                    post_kwargs["retries"] = 1
            stale = False
            try:
                acq_offer_rejection_counts = None
                if self._acq_offer_tracker is not None:
                    acq_offer_rejection_counts = (
                        self._acq_offer_tracker.rejection_counts(
                            game_id,
                            _game_turn(game_data),
                        )
                    )
                process_kwargs = {
                    "bot_user_id": bot_user_id,
                    "bot_user_ids": bot_user_ids,
                }
                if acq_offer_rejection_counts is not None:
                    process_kwargs["acq_offer_rejection_counts"] = (
                        acq_offer_rejection_counts
                    )
                if game_changed is not None:
                    process_kwargs["should_stop"] = game_changed
                api_actions = engine.process_turn(
                    game_data,
                    bot_player_idx,
                    **process_kwargs,
                )
            except StaleGameState:
                logger.info(
                    f"[{bot_name}] Game {game_id} changed during search; "
                    "re-planning"
                )
                stale = True
                api_actions = []
            except NeedsPerson as e:
                fail(e)
                return
            except Exception as e:
                logger.exception(
                    f"[{bot_name}] Error processing turn in game {game_id}"
                )
                fail(f"{type(e).__name__}: {e}")
                return

            if not api_actions and not stale:
                self._attention.resolve(bot_name, game_id)
                return

            # Post each action (IPO+PAR is a single compound action)
            post_game_data = game_data
            posted = 0
            for post_idx, action in enumerate(api_actions):
                tracking_action = action
                post_action = _strip_internal_action_metadata(action)
                try:
                    action = attach_expected_auto_actions(
                        post_game_data,
                        post_action,
                    )
                except Exception as e:
                    logger.exception(
                        f"[{bot_name}] Failed to compute auto_actions "
                        f"for game {game_id}: {post_action}"
                    )
                    fail(f"its auto actions can't be computed: {e}")
                    return

                logger.info(
                    f"[{bot_name}] Posting to game {game_id}: {action}"
                )
                try:
                    self._api.post_action(game_id, action, token, **post_kwargs)
                except RequestAborted:
                    logger.info(
                        f"[{bot_name}] Game {game_id} changed before post "
                        f"{post_idx + 1}/{len(api_actions)}; re-planning"
                    )
                    break
                except PermanentError as e:
                    logger.error(
                        f"[{bot_name}] Action rejected by server: {e}\n"
                        f"  Action: {json.dumps(action)}"
                    )
                    fail(f"the server refused {json.dumps(action)}: {e}")
                    return
                except TransientError as e:
                    if not strict:
                        logger.error(
                            f"[{bot_name}] Failed to post action after retries"
                        )
                        return
                    lost_posts += 1
                    if lost_posts > live_game.max_lost_posts:
                        fail(f"{lost_posts} posts in a row failed, last {json.dumps(action)}: {e}")
                        return
                    logger.warning(
                        f"[{bot_name}] No reply to a post to game {game_id}; "
                        "the feed will tell whether it arrived"
                    )
                else:
                    lost_posts = 0
                posted += 1

                self._record_acq_offer_rejection_if_needed(
                    game_id,
                    game_data,
                    tracking_action,
                )

                if post_idx < len(api_actions) - 1:
                    post_game_data = _game_data_with_synthetic_post_action(
                        post_game_data,
                        action,
                    )

            # Refresh game data to see whether we are still acting: the feed
            # does not queue a bot whose own action leaves it acting (e.g. we
            # finish one phase and open the next).
            if from_feed:
                assert self._game_feeds is not None
                if posted:
                    game_data = self._game_feeds.wait_for_posted_actions(
                        game_id,
                        bot_user_id,
                        last_seen_action_id,
                        posted,
                    )
                else:
                    game_data = self._game_feeds.snapshot(game_id)
                if game_data is None:
                    logger.error(
                        f"[{bot_name}] Game feed for {game_id} did not "
                        "provide current game data"
                    )
                    fail("the game feed has no current data")
                    return
            else:
                # Wait for the server to process the action before re-fetching
                time.sleep(5)
                game_data = self._fetch_game_data(bot_name, game_id, token)
                if game_data is None:
                    return

            acting = game_data.get("acting", [])
            if not acting:
                logger.info(
                    f"[{bot_name}] Turn complete in game {game_id}"
                )
                return
        fail(f"the bot posted {live_game.max_posts} times without a pause")

    def _record_acq_offer_rejection_if_needed(
        self,
        game_id: str,
        game_data: dict,
        action: dict,
    ) -> None:
        if self._acq_offer_tracker is None:
            return
        if not _should_track_acq_offer_rejection(action):
            return
        proposer_id = action.get("_acq_offer_proposer_id")
        new_count = self._acq_offer_tracker.record_rejection(
            game_id,
            action.get("_acq_offer_turn", _game_turn(game_data)),
            proposer_id,
        )
        logger.info(
            "Recorded ACQ offer rejection: "
            f"game={game_id}, "
            f"turn={action.get('_acq_offer_turn', _game_turn(game_data))}, "
            f"proposer_id={proposer_id}, count={new_count}"
        )


# ---------------------------------------------------------------------------
# Main service
# ---------------------------------------------------------------------------


class LiveService:
    """Local control server + game feeds + move worker."""

    def __init__(
        self,
        api: ApiClient,
        auth: dict[str, dict],
        registry: ModelRegistry,
        feed_dir: Path,
        host: str = "127.0.0.1",
        port: int = 8080,
        game_blacklist: GameBlacklist | None = None,
        acq_offer_tracker: AcqOfferTracker | None = None,
        games: dict[str, LiveGame] | None = None,
    ):
        self._api = api
        self._auth = auth
        self._registry = registry
        self._host = host
        self._port = port
        self._game_blacklist = game_blacklist
        self._acq_offer_tracker = acq_offer_tracker
        self._games = games
        self._attention = AttentionLog()
        self._work_queue: queue.Queue = queue.Queue()
        self._game_feeds = GameFeedManager(
            api,
            auth,
            feed_dir,
            self._work_queue,
            base_url=api.base_url,
            game_blacklist=game_blacklist,
            attention=self._attention,
        )

    def start(self):
        """Start the game feeds, worker thread, and control server."""
        # Configure handler class attributes
        ControlHandler.work_queue = self._work_queue
        ControlHandler.auth = self._auth
        ControlHandler.game_blacklist = self._game_blacklist
        ControlHandler.game_feeds = self._game_feeds
        ControlHandler.attention = self._attention

        # Start worker
        worker = MoveWorker(
            self._work_queue,
            self._api,
            self._auth,
            self._registry,
            acq_offer_tracker=self._acq_offer_tracker,
            game_feeds=self._game_feeds,
            games=self._games,
            attention=self._attention,
        )
        worker.start()
        self._game_feeds.start()

        # Start HTTP server (blocks)
        server = HTTPServer((self._host, self._port), ControlHandler)
        logger.info(
            f"Control server listening on {self._host}:{self._port}"
        )
        logger.info(
            f"Bot accounts: {', '.join(self._auth.keys())}"
        )
        logger.info(
            "Game listen URLs: "
            f"http://<host>:{self._port}/listen[/<game_id>], "
            f"http://<host>:{self._port}/unlisten/<game_id>"
        )
        logger.info(
            "Manual poke URL: "
            f"http://<host>:{self._port}/poke/<game_id>"
        )
        logger.info(
            "Manual eval URL: "
            f"http://<host>:{self._port}/eval/<game_id>"
        )
        logger.info(
            "Manual eval file URL: "
            f"http://<host>:{self._port}/eval/file/<filename> (reads /tmp)"
        )
        logger.info(
            "Turns left to a person, and notices: "
            f"http://<host>:{self._port}/attention"
        )

        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logger.info("Shutting down")
            server.shutdown()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Live play server for 18xx.games",
    )
    parser.add_argument(
        "--runtime-dir",
        type=str,
        default="runtime",
        help="Directory with auth.json, models.json (default: runtime)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:9292",
        help="18xx.games base URL (default: http://localhost:9292)",
    )
    parser.add_argument(
        "--api-min-interval",
        type=float,
        default=None,
        help=(
            "Minimum seconds between outbound 18xx API request starts. "
            "Defaults to 10 for https://18xx.games and 0 otherwise."
        ),
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--simulations",
        type=int,
        default=400,
        help="RSS: MCTS simulations per move (default: 400)",
    )
    parser.add_argument(
        "--determinization-count",
        type=_nonnegative_int,
        default=0,
        help=(
            "Number of randomized hidden-deck determinizations per searched "
            "decision. 0 preserves current non-determinized MCTS (default: 0)"
        ),
    )
    parser.add_argument(
        "--search-batch-size",
        type=int,
        default=None,
        help="MCTS search batch size override (default: checkpoint config)",
    )
    parser.add_argument(
        "--eval-dtype",
        type=str,
        choices=["float32", "bfloat16", "float16"],
        default=None,
        help="Eval inference dtype override (default: checkpoint config)",
    )
    parser.add_argument(
        "--max-acq-price-actions",
        type=int,
        default=None,
        help=(
            "ACQ_SELECT_PRICE cap override: search only equal low/high price "
            "edges, 0 searches every price (default: checkpoint config)"
        ),
    )
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=0.5,
        help=(
            "1889: sample each move from the network's policy at this "
            "temperature, 0 for its likeliest move (default: 0.5)"
        ),
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory for 'latest' checkpoint resolution",
    )
    parser.add_argument(
        "--model-output",
        action="store_true",
        help=(
            "Print each live decision: analyzer-style model values, priors, "
            "MCTS visits, and A0GB values in RSS, the policy and values in 1889"
        ),
    )
    parser.add_argument(
        "--allow-cross-president-offers",
        action="store_true",
        help=(
            "Let checkpoints trained with same-president acquisitions answer "
            "represented pending cross-president ACQ offers, searching from "
            "neutral accept/reject priors, instead of auto-rejecting them. "
            "Checkpoints trained with cross-president offers always answer them, "
            "from neutral priors when v3 rules forbid the offer"
        ),
    )
    compile_group = parser.add_mutually_exclusive_group()
    compile_group.add_argument(
        "--compile",
        dest="compile_model",
        action="store_true",
        default=False,
        help="Opt into torch.compile for live inference",
    )
    compile_group.add_argument(
        "--no-compile",
        dest="compile_model",
        action="store_false",
        help="Disable torch.compile for live inference (default)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    runtime_dir = Path(args.runtime_dir)
    auth = load_auth(runtime_dir)
    models_config = load_models_config(runtime_dir)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            logger.debug("Torch interop thread pool was already initialized")
        logger.info("Limited PyTorch CPU worker threads for live CUDA inference")

    registry = ModelRegistry(
        game_models(models_config, RSS),
        device,
        num_simulations=args.simulations,
        search_batch_size=args.search_batch_size,
        checkpoint_dir=Path(args.checkpoint_dir),
        compile_model=args.compile_model,
        model_output=args.model_output,
        eval_dtype=args.eval_dtype,
        allow_cross_president_offers=args.allow_cross_president_offers,
        determinization_count=args.determinization_count,
        max_acq_price_actions=args.max_acq_price_actions,
    )
    games = {
        g1889_live.GAME: g1889_live.live_game(
            game_models(models_config, g1889_live.GAME),
            Path(args.checkpoint_dir),
            device,
            temperature=args.policy_temperature,
            eval_dtype=args.eval_dtype,
            model_output=args.model_output,
        ),
    }

    api_min_interval = (
        args.api_min_interval
        if args.api_min_interval is not None
        else default_api_min_interval(args.base_url)
    )
    if api_min_interval > 0:
        logger.info(
            "Throttling outbound 18xx API requests to one start every %.1fs",
            api_min_interval,
        )
    api = ApiClient(args.base_url, min_request_interval=api_min_interval)

    service = LiveService(
        api=api,
        auth=auth,
        registry=registry,
        host=args.host,
        port=args.port,
        game_blacklist=GameBlacklist(runtime_dir / GAME_BLACKLIST_FILE),
        acq_offer_tracker=AcqOfferTracker(
            runtime_dir / ACQ_OFFER_TRACKING_FILE
        ),
        feed_dir=runtime_dir / FEED_DIR_NAME,
        games=games,
    )
    service.start()


if __name__ == "__main__":
    main()
