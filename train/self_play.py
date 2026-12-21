"""Self-play game generation via MCTS.

Post-refactor contract: dense unified-slot policy targets + legal masks,
raw canonical int16 game state stored on examples, and canonical value
targets. The trainer consumes
``(state, phase_id, legal_mask, policy_target, value_target)`` and
materializes token and relation inputs from the raw state at training time.
Policy cross-entropy is computed over the full unified-logit slot space
(illegal slots are already zero in ``policy_target`` and masked to -1e9
inside the model).
"""

from __future__ import annotations

import queue
import signal
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from games import STATUS_GAME_OVER, get_game
from mcts.evaluator import compute_terminal_values
from mcts.search import (
    StatePool,
    get_greedy_leaf_depth,
    get_greedy_leaf_value,
    policy_target_visits,
    prepare_reuse_root,
    run_search,
    scale_visit_counts_by_temperature,
)
from train.config import EpochConfig, TrainingConfig
from train.eval_server import RemoteEvaluator
from train.profile_stats import EvalClientStats, GameProfileData, SearchStats
from train.policy_metrics import PolicyMetrics, kl_to_prior
from train.replay_buffer import FLAG_FROM_POSITION


@dataclass
class SelfPlayExample:
    """Single training example from self-play.

    Raw compact int16 game state — the trainer derives model-family-specific
    input buffers from this row at training time.
    ``legal_mask`` and ``policy_target`` are dense over the unified-logit
    slot space; slots outside the current phase's legal set are zero in
    both. ``phase_id`` is carried purely for per-phase TB bucketing.
    ``value_target`` is always canonical player order.
    """

    state: np.ndarray  # (total_int16_size,), int16 — raw compact state
    phase_id: int  # decision phase id (TB reporting only)
    legal_mask: np.ndarray  # (unified_dim,), uint8 — 1 = legal slot
    policy_target: np.ndarray  # (unified_dim,), float32 — MCTS visit probs
    value_target: np.ndarray  # (num_players,), float32 — canonical A0GB
    policy_priority: float  # KL(policy target || unnoised prior), replay priority


@dataclass
class GameRecord:
    """Results from a single self-play game.

    Training data is pre-stacked into one contiguous array per field
    (instead of per-example arrays) so that pickling through mp.Queue is a
    fast memcpy rather than per-object serialization. ``legal_masks`` and
    ``policy_targets`` are dense over the game's ``policy.unified_dim``
    unified slots; illegal slots carry 0 in both.
    """

    states: np.ndarray  # (num_examples, total_int16_size), int16
    phase_ids: np.ndarray  # (num_examples,), int8 — TB reporting only
    legal_masks: np.ndarray  # (num_examples, unified_dim), uint8
    policy_targets: np.ndarray  # (num_examples, unified_dim), float32
    value_targets: np.ndarray  # (num_examples, num_players), float32
    policy_priorities: np.ndarray  # (num_examples,), float32 — replay priority
    num_players: int  # Actual player count for this game
    num_examples: int  # Number of training examples
    total_moves: int  # Decision points (MCTS searches) this game played
    net_worths: list[int]  # game.final_scores: final net worth per player (canonical order)
    duration_secs: float  # Wall-clock time
    policy_entropy_mean: float = 0.0  # Legacy alias: policy target entropy
    top1_visit_fraction: float = 0.0  # Legacy alias: sample top-1 fraction
    policy_target_entropy_mean: float = 0.0  # Mean target entropy (nats)
    policy_target_top1_fraction: float = 0.0  # Mean target top-1 mass
    sample_policy_entropy_mean: float = 0.0  # Mean action-sampling entropy (nats)
    sample_top1_action_fraction: float = 0.0  # Mean action-sampling top-1 mass
    profile: GameProfileData | None = None
    game_id: int = -1
    flags: int = 0  # replay's per-game flags (train.replay_buffer.FLAG_*)
    start_move: int = 0  # the move number a game started from a position began at
    game_seed: int = -1
    rng_seed: int = -1
    final_state: np.ndarray | None = None
    strategy_trace: Any = None  # the game's trace (RSS only), with collect_strategy_trace
    # The game's self-play diagnostics, {name: (numerator, denominator)}
    # (games.SelfPlayStats.finish)
    game_stats: dict[str, tuple[float, float]] = field(default_factory=dict)
    policy_metrics: PolicyMetrics = field(default_factory=PolicyMetrics)


def _compute_linear_temperature(
    move_count: int,
    initial: float,
    anneal_start: int,
    anneal_end: int,
    final: float,
) -> float:
    """Compute a move-indexed linear temperature schedule."""
    if move_count <= anneal_start:
        return initial
    if move_count >= anneal_end:
        return final
    # Linear interpolation
    span = anneal_end - anneal_start
    t = (move_count - anneal_start) / span
    return initial + t * (final - initial)


def _active_temp_anneal_window(
    config: TrainingConfig,
    num_players: int,
    epoch_config: EpochConfig | None = None,
) -> tuple[int, int] | None:
    """Return the active action-sampling anneal window, or None if unset.

    When ``epoch_config.temp_anneal_windows`` has an entry for ``num_players``
    (derived from ``temp_anneal_*_pcts`` and the prior epoch's mean game
    length), that dynamic window applies. Otherwise (including Epoch 0 before
    any game lengths exist), falls back to ``config.temp_anneal_window(num_players)``
    unless it is ``(0, 0)``, in which case returns ``None`` (playing at
    ``temp_initial``).
    """
    windows = epoch_config.temp_anneal_windows if epoch_config is not None else None
    if windows is not None and num_players in windows:
        return windows[num_players]
    fallback = config.temp_anneal_window(num_players)
    return None if fallback == (0, 0) else fallback


def _compute_temperature(
    move_count: int,
    config: TrainingConfig,
    num_players: int,
    epoch_config: EpochConfig | None = None,
) -> float:
    """Compute action-sampling temperature for the current move.

    The epoch's windows (``temp_anneal_*_pcts`` of the last epoch's game
    length) replace the config's move numbers; a player count they leave out
    falls back to the config's static move-number window, or plays at the
    initial temperature if that static window is ``(0, 0)``.
    """
    window = _active_temp_anneal_window(config, num_players, epoch_config)
    if window is None:
        return config.temp_initial
    anneal_start, anneal_end = window
    return _compute_linear_temperature(
        move_count,
        config.temp_initial,
        anneal_start,
        anneal_end,
        config.temp_final,
    )


def _stage_anneal_window(
    config: TrainingConfig,
    num_players: int,
    epoch_config: EpochConfig | None = None,
) -> tuple[int, int] | None:
    """Return the anneal window used for PolicyMetrics stage bucketing.

    Uses the policy-target temperature window when target temperature anneals;
    otherwise follows the active action-sampling temperature window (including
    ``temp_anneal_*_pcts`` epoch windows and their static fallback, returning
    None only when no static fallback window is configured).
    """
    if config.policy_target_temp_initial != config.policy_target_temp_final:
        return config.policy_target_temp_anneal_window(num_players)
    return _active_temp_anneal_window(config, num_players, epoch_config)


def _compute_td_returns(
    step_root_values: list[np.ndarray],
    terminal_values: np.ndarray,
    td_lambda: float,
) -> np.ndarray:
    """Compute backward TD(lambda) trajectory returns with gamma = 1.0.

    For a trajectory of length T with canonical MCTS root values
    ``V_root(s_t) = step_root_values[t]`` and canonical ``terminal_values``:
      - ``td_returns[T - 1] = terminal_values``
      - ``td_returns[t] = (1 - lam) * V_root(s_{t+1}) + lam * td_returns[t + 1]``
    Weights sum to 1.0 at every step (zero time discounting), preserving the
    zero-sum property whenever root and terminal values are zero-sum.
    """
    num_steps = len(step_root_values)
    num_players = len(terminal_values)
    G = np.asarray(terminal_values, dtype=np.float64).copy()
    td_returns = np.empty((num_steps, num_players), dtype=np.float32)
    one_minus_lam = 1.0 - td_lambda
    for t in range(num_steps - 1, -1, -1):
        td_returns[t] = G
        G = one_minus_lam * step_root_values[t] + td_lambda * G
    return td_returns


def _compute_policy_target_temperature(
    move_count: int,
    config: TrainingConfig,
    num_players: int,
) -> float:
    """Compute policy-target temperature for the current move."""
    anneal_start, anneal_end = config.policy_target_temp_anneal_window(
        num_players
    )
    return _compute_linear_temperature(
        move_count,
        config.policy_target_temp_initial,
        anneal_start,
        anneal_end,
        config.policy_target_temp_final,
    )


def build_epoch_player_count_schedule(
    config: TrainingConfig,
    games_per_epoch: int | None = None,
) -> list[int]:
    """Build the deterministic per-epoch player-count assignment schedule.

    Mixed-count epochs allocate an even quota to each player count, put the
    remainder on the lowest count, then emit assignments round-robin from
    non-depleted quotas.
    """
    total_games = (
        config.games_per_epoch
        if games_per_epoch is None
        else int(games_per_epoch)
    )
    if total_games < 0:
        raise ValueError(f"games_per_epoch must be >= 0, got {total_games}")

    player_counts = list(config.iter_player_counts())
    if len(player_counts) == 1:
        return [player_counts[0]] * total_games

    base_quota, remainder = divmod(total_games, len(player_counts))
    quotas = {num_players: base_quota for num_players in player_counts}
    quotas[player_counts[0]] += remainder

    schedule: list[int] = []
    while len(schedule) < total_games:
        for num_players in player_counts:
            remaining = quotas[num_players]
            if remaining <= 0:
                continue
            schedule.append(num_players)
            quotas[num_players] = remaining - 1
            if len(schedule) == total_games:
                break
    return schedule


_START_DRAW_STREAM = 0x57A27  # keeps the start draws apart from other uses of the seed


def build_epoch_start_schedule(
    player_count_schedule: list[int],
    start_num_players: np.ndarray | None,
    fraction: float | Mapping[int, float],
    seed: int,
    epoch: int,
    start_source_games: np.ndarray | None = None,
) -> list[int]:
    """Per game of the epoch's schedule, the index of the start position it
    plays from, or -1 for the opening.

    ``start_num_players`` is each available position's player count. ``fraction``
    is either a scalar share applied to every player count or a mapping
    ``{num_players: share}``. Of a player count's G games, ``share * G`` rounded
    to the nearest (halves up) start from a position: evenly spaced through its
    games, the last of every ``1 / share``. A count with no position plays from
    the opening.

    When ``start_source_games`` is provided (mapping each row to its source game
    id) and a player count has more than one source game, each draw selects a
    source game uniformly first and then a position uniformly within that game,
    eliminating length bias toward longer games. Otherwise positions are drawn
    uniformly over that player count's rows.

    The draws are a function of ``(seed, epoch, player count)`` alone, so the
    run's other random streams are as they are without starts, and an epoch
    replayed after a resume draws what it drew before.
    """
    starts = [-1] * len(player_count_schedule)
    if start_num_players is None:
        return starts
    if not isinstance(fraction, Mapping) and fraction <= 0:
        return starts
    if start_source_games is not None and len(start_source_games) != len(start_num_players):
        raise ValueError(
            f"start_source_games length ({len(start_source_games)}) must match "
            f"start_num_players length ({len(start_num_players)})"
        )
    for num_players in sorted(set(player_count_schedule)):
        frac = (
            float(fraction.get(num_players, 0.0))
            if isinstance(fraction, Mapping)
            else float(fraction)
        )
        if frac <= 0:
            continue
        pool = np.flatnonzero(start_num_players == num_players)
        games = [i for i, n in enumerate(player_count_schedule) if n == num_players]
        started = int(frac * len(games) + 0.5)
        if len(pool) == 0 or started == 0:
            continue
        rng = np.random.default_rng((seed, epoch, num_players, _START_DRAW_STREAM))
        if start_source_games is not None:
            pool_games = start_source_games[pool]
            order = np.argsort(pool_games, kind="stable")
            sorted_pool = pool[order]
            sorted_games = pool_games[order]
            _, splits = np.unique(sorted_games, return_index=True)
            if len(splits) > 1:
                game_pools = np.split(sorted_pool, splits[1:])
                chosen_games = rng.integers(len(game_pools), size=started)
                picks = np.array(
                    [
                        int(game_pools[int(g)][rng.integers(len(game_pools[int(g)]))])
                        for g in chosen_games
                    ],
                    dtype=np.intp,
                )
            else:
                picks = pool[rng.integers(len(pool), size=started)]
        else:
            picks = pool[rng.integers(len(pool), size=started)]
        for j, game_idx in enumerate(games):
            k = j * started // len(games)
            if (j + 1) * started // len(games) > k:
                starts[game_idx] = int(picks[k])
    return starts


def _validate_assigned_num_players(
    config: TrainingConfig,
    num_players: int,
) -> int:
    """Validate a main-process player-count assignment."""
    num_players = int(num_players)
    if not (
        config.effective_min_players
        <= num_players
        <= config.effective_max_players
    ):
        raise ValueError(
            f"assigned num_players must be in "
            f"[{config.effective_min_players}, {config.effective_max_players}], "
            f"got {num_players}"
        )
    return num_players


def _resolve_game_num_players(
    config: TrainingConfig,
    num_players: int | None,
) -> int:
    """Resolve the actual player count for a game task."""
    if num_players is None:
        if config.is_mixed_player_training:
            raise ValueError(
                "mixed player-count self-play requires an explicit "
                "num_players assignment"
            )
        return config.num_players
    return _validate_assigned_num_players(config, num_players)


def play_game(
    evaluator: Any,
    config: TrainingConfig,
    game_seed: int,
    rng: np.random.Generator,
    state_pool: StatePool | None = None,
    epoch_config: EpochConfig | None = None,
    num_players: int | None = None,
    collect_strategy_trace: bool = False,
    game_id: int = -1,
    rng_seed: int = -1,
    start_row: np.ndarray | None = None,
    start_move: int = 0,
) -> GameRecord:
    """Play one self-play game, returning training examples.

    Args:
        evaluator: NNEvaluator or RemoteEvaluator for leaf evaluation.
        state_pool: Optional pre-allocated StatePool for MCTS node states.
            Reused across searches within the game and across games.
        epoch_config: Per-epoch dynamic parameters (c_puct, value blend,
            action-temperature windows). If None, uses config defaults (pure
            A0GB, c_puct_final, the config's move-number windows).
        num_players: Main-process assigned actual player count. Required for
            mixed player-count training.
        collect_strategy_trace: Also record the game's strategy trace and
            final state. RSS only; other games raise ``ValueError``.
        start_row: A raw state row at the config's player capacity to start
            from instead of the opening, a decision with ``num_players``
            players; it is copied. The game runs under the config's engine
            options, and its record carries ``FLAG_FROM_POSITION``.
        start_move: The decisions before ``start_row`` in the game it came
            from. Both temperature schedules read ``start_move`` plus the
            decisions played here, except that the first
            ``config.start_explore_moves`` decisions sample actions at
            ``temp_initial``. The record's ``total_moves`` and per-move means
            count only the decisions played here.
    """
    t0 = time.perf_counter()

    num_players = _resolve_game_num_players(config, num_players)
    max_players = config.effective_max_players
    game = get_game(config)
    trace_builder: Any = None
    if collect_strategy_trace:
        if game.new_strategy_trace is None:
            raise ValueError(
                f"collect_strategy_trace: game {game.name!r} has no strategy trace (RSS only)"
            )
        trace_builder = game.new_strategy_trace(num_players)
    policy = game.policy
    state = game.new_game(num_players, max_players, game_seed)

    total_int16_size = game.state_size(max_players)
    explore_moves = 0
    if start_row is None:
        if start_move != 0:
            raise ValueError(f"start_move {start_move} needs a start_row")
    else:
        if start_move < 0:
            raise ValueError(f"start_move must be >= 0, got {start_move}")
        if start_row.shape != (total_int16_size,):
            raise ValueError(
                f"start_row of shape {start_row.shape} is not a state row of "
                f"{total_int16_size} slots at player capacity {max_players}"
            )
        row_players = game.num_players_from_row(start_row)
        if row_players != num_players:
            raise ValueError(
                f"start_row is a {row_players}-player position, but the game "
                f"is assigned {num_players} players"
            )
        # scratch_state wraps the row it is given and carries new_game's flags.
        state = game.scratch_state(state, np.array(start_row, dtype=np.int16))
        if game.is_terminal(state) or game.enumerate_policy_actions(
            state, np.empty(policy.max_action_size, dtype=np.uint16),
        ) == 0:
            raise ValueError(
                "start_row is not a decision to play from: the game is over "
                "or the position has no policy action"
            )
        explore_moves = config.start_explore_moves

    # Ensure state pool exists for subtree reuse across searches
    if state_pool is None:
        state_pool = StatePool(game, 2 * (config.max_simulations + 1), total_int16_size)
    elif state_pool.states.shape[1] != total_int16_size:
        raise ValueError(
            f"state_pool row width {state_pool.states.shape[1]} does not match "
            f"configured max-player state width {total_int16_size}"
        )

    # Use epoch-specific overrides if provided
    c_puct_override = epoch_config.c_puct if epoch_config is not None else None
    sims_override = (epoch_config.num_simulations if epoch_config is not None
                     and epoch_config.num_simulations > 0 else None)
    mcts_config = config.to_mcts_config(
        c_puct_override=c_puct_override,
        num_simulations_override=sims_override,
        num_players=num_players,
    )
    # Forced playouts only make sense with pruned self-play targets, so
    # to_mcts_config (shared with tournament/live/analysis) leaves them off.
    mcts_config = replace(mcts_config, forced_playouts_k=config.forced_playouts_k)

    # KataGo-style playout cap randomization: fast searches skip root noise,
    # forced playouts, and the reused-root real-sim floor, and are not
    # recorded as training targets. Disabled at playout_cap_full_prob == 1.0
    # with zero extra RNG draws.
    use_playout_cap = config.playout_cap_full_prob < 1.0
    fast_mcts_config = mcts_config
    if use_playout_cap:
        if collect_strategy_trace:
            raise ValueError(
                "collect_strategy_trace requires playout_cap_full_prob == 1.0"
            )
        full_sims = mcts_config.num_simulations
        if config.playout_cap_fast_sims > 0:
            fast_sims = min(config.playout_cap_fast_sims, full_sims)
        else:
            fast_sims = max(
                1, min(full_sims, round(full_sims * config.playout_cap_fast_ratio))
            )
        fast_mcts_config = replace(
            mcts_config,
            num_simulations=fast_sims,
            dirichlet_epsilon=0.0,
            forced_playouts_k=0.0,
            min_real_sims_fraction=0.0,
        )

    # Profile stats (None when --profile not set → zero overhead)
    search_stats: SearchStats | None = None
    if config.profile:
        search_stats = SearchStats()
        if hasattr(evaluator, "reset_profile_stats"):
            evaluator.reset_profile_stats()

    blend_alpha = epoch_config.value_blend_alpha if epoch_config is not None else 1.0
    td_lambda = epoch_config.td_lambda if epoch_config is not None else 1.0
    use_td_lambda = blend_alpha < 1.0 and td_lambda < 1.0

    examples: list[SelfPlayExample] = []
    step_root_values: list[np.ndarray] = []
    example_step_indices: list[int] = []
    target_entropy_sum = 0.0
    target_top1_sum = 0.0
    sample_entropy_sum = 0.0
    sample_top1_sum = 0.0
    move_count = 0  # decisions played here; the schedules read move_number
    stats = game.new_selfplay_stats(num_players)
    policy_metrics = PolicyMetrics()
    root_priors: list[np.ndarray] = []
    stage_anneal_window = _stage_anneal_window(config, num_players, epoch_config)
    reuse_root: Any = None

    # Scratch buffer for enumerating legal actions at each decision point.
    # Copied-out per move so the buffer is free to be reused.
    legal_scratch = np.empty(policy.max_action_size, dtype=np.uint16)
    # Static LUT mapping (phase_id, phase-local action id) → unified slot.
    # Used once per decision to scatter the sparse visit distribution and
    # legal set into dense (unified_dim,) rows for the trainer.
    action_lut_np = policy.build_action_lut().numpy()
    u_dim = policy.unified_dim
    apply_action = game.apply_action
    decision_phase = game.decision_phase
    enumerate_policy_actions = game.enumerate_policy_actions
    observe_stats = stats.observe

    while True:
        move_number = start_move + move_count
        phase_id = decision_phase(state)
        n_legal = enumerate_policy_actions(state, legal_scratch)
        legal_actions = legal_scratch[:n_legal].copy()

        is_full = (
            True
            if not use_playout_cap
            else bool(rng.random() < config.playout_cap_full_prob)
        )
        slots = action_lut_np[phase_id, legal_actions] if is_full else None

        if trace_builder is not None:
            assert slots is not None
            nn_priors, nn_values, nn_actions, nn_n_legal, nn_phase_id = (
                evaluator.evaluate(state)
            )
            if (
                nn_phase_id != phase_id
                or nn_n_legal != n_legal
                or not np.array_equal(nn_actions, legal_actions)
            ):
                raise AssertionError(
                    "trace root eval legal actions diverged from self-play "
                    f"enumeration: phase {phase_id}/{nn_phase_id}, "
                    f"n {n_legal}/{nn_n_legal}"
                )
            trace_builder.append_pre_search(state, slots, nn_priors, nn_values)

        # MCTS search (reuses subtree from previous move when available).
        # The root's own enumerate inside run_search is deterministic against
        # the same state, so root.visit_counts aligns with legal_actions.
        root = run_search(
            game, state, evaluator,
            mcts_config if is_full else fast_mcts_config,
            rng,
            state_pool=state_pool, reuse_root=reuse_root,
            profile=search_stats,
            root_priors_out=root_priors,
        )

        # Temperature-scaled action sampling reads the move schedule for both
        # full and fast searches. A started game's first decisions explore, so
        # that games from one position part ways early.
        assert root.visit_counts is not None
        counts = root.visit_counts.astype(np.float32)
        counts_sum = float(counts.sum())
        assert counts_sum > 0.0, "run_search produced zero total visits"
        if use_td_lambda:
            assert root.visit_count > 0, "run_search produced zero root visit_count"
            step_root_values.append(
                (root.value_sum / float(root.visit_count)).astype(np.float32)
            )
        temperature = (
            config.temp_initial if move_count < explore_moves
            else _compute_temperature(move_number, config, num_players, epoch_config)
        )

        value_target: np.ndarray | None = None
        target_temperature = 0.0
        if is_full:
            assert slots is not None
            # Sparse policy target: temperature-shaped visit-count proportions
            # over legal actions, after any policy-target pruning. Setting
            # policy_target_temp_* to a constant 1.0 recovers raw visit-count
            # targets (when pruning is "none").
            target_counts = policy_target_visits(
                root, mcts_config.c_puct, config.policy_target_pruning,
                root_priors[0], mcts_config.forced_playouts_k,
            )
            assert float(target_counts.sum()) > 0.0, (
                "policy_target_visits produced zero total visits"
            )
            target_temperature = _compute_policy_target_temperature(
                move_number, config, num_players,
            )
            policy_target_sparse = scale_visit_counts_by_temperature(
                target_counts, target_temperature,
            )
            policy_metrics.observe(
                root_priors[0], counts, policy_target_sparse,
                policy.phase_names[phase_id], move_number, stage_anneal_window,
                target_counts=target_counts,
            )

            # A0GB value target — already canonical (no np.roll).
            value_target = get_greedy_leaf_value(root, num_players)
            # Moves are sampled without forced playouts' visits, but with those
            # that "raw_prior" also strips from the targets: root noise and the
            # search earned them. Without forced playouts these are the raw visits.
            sample_counts = policy_target_visits(
                root, mcts_config.c_puct, "forced",
                root_priors[0], mcts_config.forced_playouts_k,
            )
            sample_probs = scale_visit_counts_by_temperature(sample_counts, temperature)

            target_nonzero = policy_target_sparse[policy_target_sparse > 0]
            target_entropy_sum += float(
                -np.sum(target_nonzero * np.log(target_nonzero))
            )
            target_top1_sum += float(np.max(policy_target_sparse))

            # Scatter sparse visit probs + legal set into dense unified-slot
            # rows. The same LUT the model uses to collapse its dense forward
            # back to phase-local ids gives us the inverse mapping here.
            dense_legal_mask = np.zeros(u_dim, dtype=np.uint8)
            dense_legal_mask[slots] = 1
            dense_policy_target = np.zeros(u_dim, dtype=np.float32)
            dense_policy_target[slots] = policy_target_sparse

            # Save the pooled root row when available: its derived caches were
            # refreshed when the root was evaluated (fresh or expanded for reuse),
            # whereas ``state._array`` is left dirty across reused moves.
            saved_state = (
                state_pool.row(root.state_idx).copy()
                if root.state_idx >= 0
                else state._array.copy()
            )
            examples.append(
                SelfPlayExample(
                    state=saved_state,
                    phase_id=phase_id,
                    legal_mask=dense_legal_mask,
                    policy_target=dense_policy_target,
                    value_target=value_target,
                    policy_priority=kl_to_prior(policy_target_sparse, root_priors[0]),
                )
            )
            if use_td_lambda:
                example_step_indices.append(move_count)
        else:
            sample_probs = scale_visit_counts_by_temperature(counts, temperature)

        # Stats: keep target (recorded rows) and action-sampling (all moves)
        # distributions separate.
        sample_nonzero = sample_probs[sample_probs > 0]
        sample_entropy_sum += float(
            -np.sum(sample_nonzero * np.log(sample_nonzero))
        )
        sample_top1_sum += float(np.max(sample_probs))

        # Sample and apply action.
        chosen_idx = int(rng.choice(n_legal, p=sample_probs))
        action_idx = int(legal_actions[chosen_idx])
        observe_stats(state, legal_actions, chosen_idx, root_priors[0], counts)
        if trace_builder is not None:
            assert slots is not None and value_target is not None
            trace_builder.append_search_result(
                root=root,
                slots=slots,
                a0gb_value=value_target,
                greedy_leaf_depth=get_greedy_leaf_depth(root),
                phase_id=phase_id,
                action_id=action_idx,
                selected_slot=int(action_lut_np[phase_id, action_idx]),
                target_temperature=target_temperature,
                sample_temperature=temperature,
            )
        status = apply_action(state, action_idx)
        if trace_builder is not None:
            # The trace's move numbers index the record's rows.
            trace_builder.append_action_events(state, move_number=move_count)
        move_count += 1

        if status == STATUS_GAME_OVER:
            break

        # Extract chosen child's subtree for reuse in next search
        reuse_root = prepare_reuse_root(root, action_idx, state_pool)

    net_worths = game.final_scores(state)

    # Pre-stack training data into contiguous arrays (5 large arrays instead
    # of N×5 small ones) so pickle through mp.Queue is a fast memcpy. Rows
    # are dense over unified_dim; illegal slots are zero in both the
    # mask and the policy target.
    n_examples = len(examples)
    stacked_states = np.empty((n_examples, total_int16_size), dtype=np.int16)
    stacked_phase_ids = np.empty(n_examples, dtype=np.int8)
    stacked_legal_masks = np.empty((n_examples, u_dim), dtype=np.uint8)
    stacked_policy_targets = np.empty((n_examples, u_dim), dtype=np.float32)
    stacked_value_targets = np.empty((n_examples, num_players), dtype=np.float32)
    stacked_policy_priorities = np.empty(n_examples, dtype=np.float32)
    for i, ex in enumerate(examples):
        stacked_states[i] = ex.state
        stacked_phase_ids[i] = ex.phase_id
        stacked_legal_masks[i] = ex.legal_mask
        stacked_policy_targets[i] = ex.policy_target
        stacked_value_targets[i] = ex.value_target
        stacked_policy_priorities[i] = ex.policy_priority

    # Blend A0GB value targets with canonical game outcome (or backward
    # TD(lambda) trajectory returns when td_lambda < 1.0) if configured.
    # No rotation — compute_terminal_values and root.value_sum are canonical.
    if blend_alpha < 1.0 and n_examples > 0:
        rank_weight = getattr(evaluator, "terminal_rank_weight", 0.5)
        rank_tau = getattr(evaluator, "terminal_rank_tau", 0.0)
        margin_scale = getattr(evaluator, "terminal_margin_scale", 0.0)
        terminal_values = compute_terminal_values(
            net_worths, num_players, rank_weight, rank_tau, margin_scale,
        )
        if td_lambda < 1.0:
            td_returns = _compute_td_returns(
                step_root_values, terminal_values, td_lambda,
            )
            outcome_targets = td_returns[example_step_indices]
        else:
            outcome_targets = terminal_values[None, :]
        stacked_value_targets = (
            blend_alpha * stacked_value_targets
            + (1.0 - blend_alpha) * outcome_targets
        ).astype(np.float32)

    game_profile: GameProfileData | None = None
    if config.profile and search_stats is not None:
        eval_client: EvalClientStats | None = None
        if hasattr(evaluator, "get_profile_stats"):
            eval_client = evaluator.get_profile_stats()
        game_profile = GameProfileData(
            search=search_stats,
            eval_client=eval_client,
            game_duration=time.perf_counter() - t0,
        )

    return GameRecord(
        states=stacked_states,
        phase_ids=stacked_phase_ids,
        legal_masks=stacked_legal_masks,
        policy_targets=stacked_policy_targets,
        value_targets=stacked_value_targets,
        policy_priorities=stacked_policy_priorities,
        num_players=num_players,
        num_examples=n_examples,
        total_moves=move_count,
        game_stats=stats.finish(state),
        policy_metrics=policy_metrics,
        net_worths=net_worths,
        duration_secs=time.perf_counter() - t0,
        policy_entropy_mean=target_entropy_sum / max(n_examples, 1),
        top1_visit_fraction=sample_top1_sum / max(move_count, 1),
        policy_target_entropy_mean=target_entropy_sum / max(n_examples, 1),
        policy_target_top1_fraction=target_top1_sum / max(n_examples, 1),
        sample_policy_entropy_mean=sample_entropy_sum / max(move_count, 1),
        sample_top1_action_fraction=sample_top1_sum / max(move_count, 1),
        profile=game_profile,
        game_id=game_id,
        flags=FLAG_FROM_POSITION if start_row is not None else 0,
        start_move=start_move,
        game_seed=game_seed,
        rng_seed=rng_seed,
        final_state=(state._array.copy() if trace_builder is not None else None),
        strategy_trace=(
            trace_builder.finalize() if trace_builder is not None else None
        ),
    )


def self_play_worker(
    task_queue: Any,
    result_queue: Any,
    config: TrainingConfig,
    shared_bufs: Any,
    worker_idx: int,
) -> None:
    """Worker process: play games using remote NN evaluation.

    Loops until a None sentinel is received on the task queue
    or the connection breaks (shutdown).
    """
    # Main drives shutdown via None sentinel + eval-server stop_event; Ctrl-C
    # SIGINT delivered to the process group would otherwise interrupt the
    # RemoteEvaluator's Condition.wait() mid lock-reacquire and bubble up as
    # AssertionError from RLock.__exit__.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)  # Prevent OpenMP oversubscription with many workers

    game = get_game(config)
    evaluator = RemoteEvaluator(
        game, config.effective_max_players, shared_bufs, worker_idx,
        profile=config.profile,
        terminal_rank_weight=config.terminal_blend,
        terminal_rank_tau=config.terminal_rank_tau,
        terminal_margin_scale=config.terminal_margin_scale,
    )

    total_size = game.state_size(config.effective_max_players)
    state_pool = StatePool(game, 2 * (config.max_simulations + 1), total_size)

    try:
        while True:
            try:
                task = task_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if task is None:
                break
            task_len = len(task)
            start_row, start_move = None, 0
            if task_len == 3:
                game_seed, rng_seed, epoch_config = task
                num_players = None
            elif task_len == 4:
                game_seed, rng_seed, num_players, epoch_config = task
            elif task_len == 6:  # a game started from a position
                game_seed, rng_seed, num_players, epoch_config, start_row, start_move = task
            else:
                raise ValueError(
                    f"self-play task must have 3, 4, or 6 fields, got {task_len}"
                )
            rng = np.random.default_rng(rng_seed)
            record = play_game(
                evaluator, config, game_seed, rng,
                state_pool=state_pool, epoch_config=epoch_config,
                num_players=num_players, rng_seed=rng_seed,
                start_row=start_row, start_move=start_move,
            )
            result_queue.put(record)
    except (KeyboardInterrupt, EOFError, BrokenPipeError, OSError):
        pass
