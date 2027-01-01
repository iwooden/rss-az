"""Training configuration for AlphaZero self-play."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from games import GAME_NAMES
from nn.model_contract import ModelKind, normalize_model_type


POLICY_TARGET_PRUNING_MODES = ("none", "forced", "raw_prior")

# Each game's engine options: another game's config keeps them at their defaults.
_ENGINE_OPTIONS = {
    "rss": ("v3_behavior", "acq_same_president", "max_acq_price_actions"),
    "1889": (
        "private_sale_same_president",
        "train_sale_same_president",
        "auction_pass_payout_cap",
        "auction_no_self_raise",
        "auction_no_stalling",
        "auction_minimum_bids",
        "train_price_keep_one",
        "no_voluntary_bankruptcy",
        "auction_pass_limit",
    ),
}


def _validate_max_acq_price_actions(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            "max_acq_price_actions must be an integer, "
            f"got {value!r}"
        )
    if value < 0:
        raise ValueError(
            "max_acq_price_actions must be >= 0, "
            f"got {value}"
        )
    if value == 0:
        return  # The default; its bound check would import the RSS engine.
    if value % 2 != 0:
        raise ValueError(
            "max_acq_price_actions must be divisible by 2, "
            f"got {value}"
        )
    from games.rss import ACQ_SELECT_PRICE_ACTIONS

    if value > ACQ_SELECT_PRICE_ACTIONS:
        raise ValueError(
            "max_acq_price_actions must be <= "
            f"ACTION_SIZE_ACQ_SELECT_PRICE ({ACQ_SELECT_PRICE_ACTIONS}), got {value}"
        )


@dataclass
class MCTSConfig:
    """Hyperparameters for MCTS search."""

    num_simulations: int = 800
    c_puct: float = 2.5
    dirichlet_alpha: float = 0.8
    dirichlet_epsilon: float = 0.25
    dirichlet_dynamic: bool = True
    dirichlet_alpha_numerator: float = 10.0
    num_players: int = 3
    search_batch_size: int = 8
    check_nonfinite: bool = True
    # KataGo forced playouts: each root child gets at least sqrt(k * P * N)
    # visits. 0 disables. Only self-play sets this.
    forced_playouts_k: float = 0.0
    # KataGo-style FPU reduction: unvisited child Q becomes
    # parent_q - fpu_reduction * sqrt(visited_prior_sum). 0 disables
    # (keeps static default_value FPU). Separate interior / root controls.
    fpu_reduction: float = 0.0
    fpu_reduction_root: float = 0.0
    # Reused-root real-simulation floor: require at least
    # ceil(min_real_sims_fraction * num_simulations) genuine new leaf
    # evaluations (non-virtual-backup sims) per search. 0 disables.
    min_real_sims_fraction: float = 0.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all fields. Called from __post_init__ and after CLI overrides."""
        if self.num_simulations < 1:
            raise ValueError(f"num_simulations must be >= 1, got {self.num_simulations}")
        if self.search_batch_size < 1:
            raise ValueError(
                f"search_batch_size must be >= 1, got {self.search_batch_size}"
            )
        if not isinstance(self.check_nonfinite, bool):
            raise ValueError(
                f"check_nonfinite must be bool, got {self.check_nonfinite!r}"
            )
        if not 3 <= self.num_players <= 5:
            raise ValueError(f"num_players must be 3-5, got {self.num_players}")
        if self.c_puct < 0:
            raise ValueError(f"c_puct must be >= 0, got {self.c_puct}")
        if self.dirichlet_alpha <= 0:
            raise ValueError(
                f"dirichlet_alpha must be > 0, got {self.dirichlet_alpha}"
            )
        if not 0 <= self.dirichlet_epsilon <= 1:
            raise ValueError(
                f"dirichlet_epsilon must be in [0, 1], got {self.dirichlet_epsilon}"
            )
        if self.dirichlet_alpha_numerator <= 0:
            raise ValueError(
                f"dirichlet_alpha_numerator must be > 0, got {self.dirichlet_alpha_numerator}"
            )
        if self.forced_playouts_k < 0:
            raise ValueError(
                f"forced_playouts_k must be >= 0, got {self.forced_playouts_k}"
            )
        if (
            isinstance(self.fpu_reduction, bool)
            or not math.isfinite(self.fpu_reduction)
            or self.fpu_reduction < 0.0
        ):
            raise ValueError(
                f"fpu_reduction must be finite and >= 0, got {self.fpu_reduction}"
            )
        if (
            isinstance(self.fpu_reduction_root, bool)
            or not math.isfinite(self.fpu_reduction_root)
            or self.fpu_reduction_root < 0.0
        ):
            raise ValueError(
                f"fpu_reduction_root must be finite and >= 0, got {self.fpu_reduction_root}"
            )
        if (
            isinstance(self.min_real_sims_fraction, bool)
            or not 0.0 <= self.min_real_sims_fraction <= 1.0
        ):
            raise ValueError(
                "min_real_sims_fraction must be in [0, 1], "
                f"got {self.min_real_sims_fraction}"
            )


@dataclass
class EpochConfig:
    """Per-epoch dynamic parameters sent to workers via task queue.

    These values change each epoch based on annealing schedules.
    Computed by TrainingConfig.compute_epoch_config() in the main process,
    then sent to workers alongside each game task.
    """

    c_puct: float
    value_blend_alpha: float  # 0.0 = pure game outcome, 1.0 = pure A0GB
    num_simulations: int = 0  # 0 = use config default
    # Action-temperature anneal windows in moves, by player count, from
    # temp_anneal_*_pcts; a count without one falls back to the config's static
    # move-number window (or plays at temp_initial if that window is (0, 0)).
    # None = use the config's move-number windows.
    temp_anneal_windows: dict[int, tuple[int, int]] | None = None
    # TD(lambda) parameter for the outcome component of value targets (gamma=1.0).
    # 1.0 = pure terminal outcome (no trajectory bootstrapping).
    td_lambda: float = 1.0


@dataclass
class TrainingConfig:
    """All hyperparameters for the self-play training loop."""

    # --- Game ---
    # A games.GAME_NAMES entry. Configs and checkpoints without it are RSS.
    game: str = "rss"
    num_players: int = 3
    min_players: int = 0
    max_players: int = 0

    # --- RSS engine options (non-default values need game "rss") ---
    # General engine behavior mode; independent of model/input layout.
    v3_behavior: bool = False
    acq_same_president: bool = True
    # GameState.max_acq_price_actions for self-play states. 0 = full
    # ACQ_SELECT_PRICE legal set. Positive even values cap policy/search to the
    # low half and high half of legal acquisition prices.
    max_acq_price_actions: int = 0

    # --- 1889 engine options (non-default values need game "1889") ---
    # Policy-only flags on self-play states (1889/engine-design.md §7); the
    # driver still accepts every legal move. A corp buys only privates its own
    # president owns, and corps sell each other trains only under one
    # president.
    private_sale_same_president: bool = True
    train_sale_same_president: bool = True
    # After this many all-pass auction payouts, a player who can buy the
    # topmost private may neither pass nor bid themselves out of buying it.
    # 0 = off.
    auction_pass_payout_cap: int = 1
    # The same, counting only the payouts since a private was last sold, in
    # place of auction_pass_payout_cap. 0 = off, which leaves that one.
    auction_pass_limit: int = 0
    # Mask raising one's own sole bid in DPHASE_AUCTION (policy only).
    auction_no_self_raise: bool = False
    # Once the pass cap applies, a player who can buy the topmost private buys it
    # instead of raising another bid, and no bid exceeds twice a private's value
    # (policy only; 1889/v3-design.md §2.10).
    auction_no_stalling: bool = False
    # Take prices out of the private auction: every bid is the minimum, and a
    # normal turn bids only on privates the player has no bid on; they can raise
    # by the minimum in that private's closed auction (policy only).
    auction_minimum_bids: bool = False
    # No price offered for another corp's train takes the buyer's last ¥1: the
    # largest is its treasury less ¥1, not all of it (policy only).
    train_price_keep_one: bool = False
    # Block voluntary / engineered bankruptcy during emergency train buying
    # (policy only).
    no_voluntary_bankruptcy: bool = False

    # --- Inference ---
    eval_dtype: str | None = None  # None = no autocast; "bfloat16" or "float16"

    # --- Model ---
    model_type: str = ModelKind.TRANSFORMER.value
    # Python module/file path that provides the implementation for
    # ``model_type``, e.g. "nn/transformer-v2.py". There is no default: None
    # is unset, and building a model or its input spec then raises.
    model_path: str | None = None
    # V2 per-block adaLN-Zero conditioning; filtered out of the v3 model config.
    phase_conditioning: bool = False
    # V3 pre-trunk relation messages; relation attention biases remain active.
    relation_input_mixing: bool = True
    # V3 value head subtracts the mean over real players after tanh (zero-sum).
    zero_sum_values: bool = False
    # nn/transformer-1889-v2.py reads the counts of dividends withheld and paid
    # (token-data-1889.md, CORP 76-77 and PLAYER 20-21). Off, it never sees them.
    dividend_record: bool = False
    # nn/transformer-1889-v2.py reads the best track lay that each corp has on
    # offer, and what each lay does to every corp's run (token-data-1889.md,
    # "The lays on offer"). Off, the inputs' slots for it stay zero.
    track_offers: bool = False
    # nn/transformer-1889-v2.py reads what helps to plan ahead (token-data-1889.md,
    # "The planning inputs"): build distance and what a route costs to build, a D
    # trade-in, what a corp's next purchase takes, how far its share price can still
    # fall, and what a token costs the rivals and the president's other corps. Off,
    # the inputs' slots for it stay zero.
    planning_inputs: bool = False
    # nn/transformer-1889-v2.py reads how much closer each track lay brings the corp
    # to each revenue center (token-data-1889.md, "The lays' distances"). Needs
    # planning_inputs. Off, the inputs don't hold it.
    lay_distances: bool = False
    # nn/transformer-1889-v2.py skips the input slots that repeat another or are
    # always zero (token-data-1889.md, "Repeated slots"). Off, it reads them all.
    skip_repeats: bool = False
    # Transformer model hyperparameters. These are checkpointed so runs can
    # reload multiple model sizes from the same implementation module.
    d_model: int = 256
    # V2 policy projection width; filtered out of the v3 model config.
    d_proj: int = 64
    num_heads: int = 4
    num_layers: int = 15
    ff_mult: float = 3.0
    # V2 price-slot Fourier features; filtered out of the v3 model config.
    price_slot_fourier_bands: int = 4

    # --- Self-Play ---
    games_per_epoch: int = 500
    num_simulations: int = 800
    dirichlet_alpha: float = 0.8
    dirichlet_epsilon: float = 0.25
    dirichlet_dynamic: bool = True
    dirichlet_alpha_numerator: float = 10.0
    # KataGo forced playouts at self-play roots: each child gets at least
    # sqrt(k * P * N) visits (KataGo uses k = 2). 0 disables. Requires
    # policy_target_pruning so forced visits don't leak into targets.
    forced_playouts_k: float = 0.0
    # Root visits that replay policy targets are built from; see
    # mcts.search.policy_target_visits. One of POLICY_TARGET_PRUNING_MODES.
    policy_target_pruning: str = "none"
    # KataGo-style FPU reduction: unvisited child Q becomes
    # parent_q - fpu_reduction * sqrt(visited_prior_sum). 0 disables.
    fpu_reduction: float = 0.0
    fpu_reduction_root: float = 0.0
    # Reused-root real-simulation floor: require at least
    # ceil(min_real_sims_fraction * num_simulations) genuine new leaf
    # evaluations (non-virtual-backup sims) per search. 0 disables.
    min_real_sims_fraction: float = 0.0
    # KataGo-style playout cap randomization (self-play only): at each
    # decision, run a full (recorded) search with probability
    # playout_cap_full_prob, and otherwise a fast (unrecorded, noise-free,
    # no forced playouts, no real-sim floor) search with either
    # playout_cap_fast_sims (when > 0, clamped to full sims) or
    # max(1, round(full_sims * playout_cap_fast_ratio)). 1.0 disables
    # completely (zero overhead, zero extra RNG draws).
    playout_cap_full_prob: float = 1.0
    playout_cap_fast_ratio: float = 0.2
    playout_cap_fast_sims: int = 0
    search_batch_size: int = 8
    check_nonfinite_mcts: bool = True
    # Games started from a supplied position: human_start_fraction of each
    # player count's games in an epoch begin at a row of the game's
    # start-position file (Game.load_start_positions), drawn uniformly from
    # that count's rows, and count their moves from the row's place in its
    # source game. Their first start_explore_moves decisions sample actions at
    # temp_initial, so games from one position part ways early.
    start_positions_path: str | None = None
    human_start_fraction: float = 0.0
    # Optional per-player-count start fractions, aligned with
    # effective_min_players..effective_max_players (e.g. [0.25, 0.25, 0.10]).
    # When set, overrides scalar human_start_fraction per player count.
    human_start_fractions: list[float] | None = None
    start_explore_moves: int = 20
    num_workers: int = 4
    num_eval_servers: int = 1
    # Optional one-device-per-eval-server mapping, e.g. ["cuda:0", "cuda:1"].
    # Empty preserves the historical behavior: all eval servers use the main
    # training device.
    eval_devices: list[str] = field(default_factory=list)
    # When > 0, eval servers accumulate drained requests until the total
    # number of pending states reaches this floor before launching a GPU
    # forward pass. 0 (default) = greedy: submit on every non-empty drain,
    # no matter how small. Flush timeout below is only consulted when
    # this is non-zero.
    eval_min_batch_size: int = 0
    # Short timeout (ms) the min-batch loop waits on the doorbell when
    # the accumulator is non-empty but below the floor. On timeout, the
    # partial accumulation is submitted — anti-starvation for epoch-end
    # and single-root-eval cases.
    eval_min_batch_timeout_ms: float = 10.0
    # Eval batch-shape policy. "dynamic" preserves the current fully variable
    # batch path. "bucketed" will round launches to a small fixed bucket set
    # for CUDA-graph-friendly eval inference.
    eval_batch_shape_mode: str = "dynamic"
    # In bucketed mode, optional ceiling on actual states per launch before
    # power-of-2 padding. 0 means use the partition's natural max batch.
    # This is distinct from eval_min_batch_size, which controls when to launch.
    eval_max_batch_size: int = 0

    # --- Temperature Schedule (linear ramp) ---
    # temp_initial from move 0 to temp_anneal_start, then linearly decreases
    # to temp_final at temp_anneal_end. Stays at temp_final after that.
    # Measured in total game decision points (MCTS searches), not per-player.
    # The scalar start/end fields act as global overrides when both are
    # non-zero. Set both to 0 to use the per-player-count arrays below, whose
    # index 0 corresponds to effective_min_players.
    temp_initial: float = 1.0
    temp_anneal_start: int = 60
    temp_anneal_end: int = 120
    temp_final: float = 0.5
    temp_anneal_starts: list[int] = field(default_factory=list)
    temp_anneal_ends: list[int] = field(default_factory=list)
    # The window as shares (0-1) of a game's length, one per player count as
    # above. When set they replace the move numbers: each epoch's windows are
    # these shares of the last finished epoch's mean game length at that
    # count. A count with no length yet (e.g. Epoch 0) falls back to the
    # config's static move-number window, or plays at temp_initial throughout
    # when that static window is explicitly (0, 0).
    temp_anneal_start_pcts: list[float] = field(default_factory=list)
    temp_anneal_end_pcts: list[float] = field(default_factory=list)

    # --- Policy target temperature schedule ---
    # Independent temperature applied to the MCTS visit-count distribution
    # before storing replay policy targets. Defaults match the historical
    # action-temperature schedule used by production 3p training.
    # The scalar start/end fields use the same global-override semantics as
    # the action temperature schedule.
    policy_target_temp_initial: float = 1.0
    policy_target_temp_anneal_start: int = 60
    policy_target_temp_anneal_end: int = 120
    policy_target_temp_final: float = 0.5
    policy_target_temp_anneal_starts: list[int] = field(default_factory=list)
    policy_target_temp_anneal_ends: list[int] = field(default_factory=list)

    # --- MCTS simulation ramp (linear) ---
    # When set, num_simulations ramps linearly from mcts_sims_start to
    # mcts_sims_end between mcts_ramp_start_epoch and mcts_ramp_end_epoch.
    # Before start epoch: use mcts_sims_start. After end epoch: use mcts_sims_end.
    # When None, num_simulations is used as a fixed value throughout training.
    mcts_sims_start: int | None = None
    mcts_sims_end: int | None = None
    mcts_ramp_start_epoch: int | None = None
    mcts_ramp_end_epoch: int | None = None

    # --- c_puct annealing ---
    # Linear interpolation from c_puct_initial to c_puct_final over the
    # first c_puct_anneal_epochs epochs.
    c_puct_initial: float = 3.5
    c_puct_final: float = 2.5
    c_puct_anneal_epochs: int = 20

    # --- Value target blending ---
    # Blend between game outcome (alpha=0) and A0GB (alpha=1).
    # Pure game outcome for epochs < value_blend_start_epoch, then a linear
    # ramp to an A0GB share of value_blend_final by value_blend_end_epoch.
    # Below 1, game outcomes keep anchoring every target.
    value_blend_start_epoch: int = 10
    value_blend_end_epoch: int = 200
    value_blend_final: float = 1.0

    # --- TD(lambda) trajectory value targets (gamma = 1.0, zero discounting) ---
    # Replaces the terminal-outcome term of value_target with backward
    # TD(lambda) returns over the game's MCTS root values (weights always sum
    # to 1.0). Ramps linearly from td_lambda_initial (for epochs < start) to
    # td_lambda_final (at and after end). Defaults (1.0 -> 1.0) disable TD
    # bootstrapping completely (exact terminal outcome).
    td_lambda_initial: float = 1.0
    td_lambda_final: float = 1.0
    td_lambda_start_epoch: int = 10
    td_lambda_end_epoch: int = 200

    # --- Terminal reward blending ---
    # Blend between rank-based rewards (1.0) and net-worth-margin rewards (0.0).
    # Default 0.75 favors rank. Set to 1.0 for pure rank rewards (evenly spaced
    # in [-1, +1]).
    terminal_blend: float = 0.75
    # Width of the soft rank, as a share of the mean net worth: the rank term
    # is each player's mean tanh((nw - opponent's nw) / (tau * mean nw)) over
    # opponents. 0 keeps the hard rank, where any gap decides a place.
    terminal_rank_tau: float = 0.0
    # Scale of the smooth tanh net-worth margin, as a share of mean net worth:
    # raw = tanh((nw - mean_nw) / (scale * mean_nw)), zero-centered and scaled
    # to [-1, 1] if max(|m|) > 1. 0 keeps the legacy linear margin.
    terminal_margin_scale: float = 0.0

    # --- Replay Buffer ---
    buffer_capacity: int = 500_000
    min_buffer_size: int = 10_000
    # Sample from the rows of the newest this many epochs only; 0 samples the
    # whole buffer. buffer_capacity stays the memory cap: a window that
    # outgrows it loses its oldest rows.
    buffer_epochs: int = 0
    # Prioritized replay: this share of each training batch is drawn in
    # proportion to KL(policy target || unnoised prior) ** exponent, the rest
    # uniformly. 0 disables. The policy loss trains on the mixed batch; the
    # value loss and logged training metrics are importance-weighted back to
    # uniform sampling.
    replay_priority_fraction: float = 0.0
    replay_priority_exponent: float = 0.5

    # --- Training ---
    batch_size: int = 256
    optimizer: str = "muon"         # "adamw" or "muon"
    learning_rate: float = 1e-3
    # LR multiplier applied to value_head parameters (1.0 keeps shared groups).
    value_head_lr_scale: float = 1.0
    weight_decay: float = 1e-2
    grad_clip: float = 1.0          # global-norm clip; 0 disables
    training_steps_per_epoch: int = 1000
    # Times a row is drawn over its buffer_epochs in the sampling window. When
    # > 0, an epoch's steps follow its own rows (replay_ratio * rows /
    # batch_size, times the share of buffer_epochs the window holds so far),
    # training_steps_per_epoch is unused, and the LR schedule reads its
    # progress in epochs. 0 = training_steps_per_epoch, scaled by fullness.
    replay_ratio: float = 0.0

    # --- LR Schedule ---
    # Cosine annealing with linear warmup. Measured in training epochs so
    # changing training_steps_per_epoch preserves the same schedule shape.
    warmup_epochs: float = 1.0
    lr_min: float = 1e-4
    lr_decay_end_epoch: int | None = 200  # epoch where LR reaches lr_min (default: num_epochs)

    # --- Loss ---
    value_loss_weight: float = 1.0
    policy_loss_weight: float = 1.0
    # Training-only auxiliary dense net-worth margin head weight; 0 disables.
    aux_nw_loss_weight: float = 0.0

    # --- Checkpointing ---
    checkpoint_dir: str = "checkpoints"
    checkpoint_interval: int = 5
    keep_last_n: int = 10

    # --- Logging ---
    tensorboard_dir: str = "runs"
    log_interval: int = 100
    # Each epoch, before it trains, score up to this many of its new rows for
    # the heldout/ tags (PIPELINE.md); 0 disables.
    heldout_rows: int = 0

    # --- Overall ---
    num_epochs: int = 500
    seed: int = 42

    # --- Profiling (operational, not checkpointed) ---
    profile: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all fields and recompute derived state.

        Called from __post_init__ and after CLI/JSON overrides.
        """
        self.model_type = normalize_model_type(self.model_type).value
        if self.game not in GAME_NAMES:
            raise ValueError(f"game must be one of {GAME_NAMES}, got {self.game!r}")
        if not isinstance(self.v3_behavior, bool):
            raise ValueError(f"v3_behavior must be bool, got {self.v3_behavior!r}")
        if not isinstance(self.acq_same_president, bool):
            raise ValueError(f"acq_same_president must be bool, got {self.acq_same_president!r}")
        _validate_max_acq_price_actions(self.max_acq_price_actions)
        for name in (
            "private_sale_same_president",
            "train_sale_same_president",
            "auction_no_self_raise",
            "auction_no_stalling",
            "auction_minimum_bids",
            "train_price_keep_one",
            "no_voluntary_bankruptcy",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be bool, got {getattr(self, name)!r}")
        for name in ("auction_pass_payout_cap", "auction_pass_limit"):
            cap = getattr(self, name)
            if not isinstance(cap, int) or isinstance(cap, bool) or cap < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {cap!r}")
        for game, names in _ENGINE_OPTIONS.items():
            changed = [name for name in names if getattr(self, name) != self.__dataclass_fields__[name].default]
            if changed and self.game != game:
                raise ValueError(
                    f"{', '.join(changed)}: engine options of game {game!r}, but game is {self.game!r}"
                )
        if self.model_path is not None:
            if not isinstance(self.model_path, str):
                raise ValueError(
                    f"model_path must be a string path/module name or None, got {self.model_path!r}"
                )
            stripped_model_path = self.model_path.strip()
            self.model_path = stripped_model_path or None

        # Eval dtype
        if self.eval_dtype is not None and self.eval_dtype not in ("bfloat16", "float16"):
            raise ValueError(
                f"eval_dtype must be None, 'bfloat16', or 'float16', "
                f"got {self.eval_dtype!r}"
            )
        if not isinstance(self.phase_conditioning, bool):
            raise ValueError(
                f"phase_conditioning must be bool, got {self.phase_conditioning!r}"
            )
        if not isinstance(self.relation_input_mixing, bool):
            raise ValueError(
                f"relation_input_mixing must be bool, got {self.relation_input_mixing!r}"
            )
        if not isinstance(self.zero_sum_values, bool):
            raise ValueError(
                f"zero_sum_values must be bool, got {self.zero_sum_values!r}"
            )
        for name in ("dividend_record", "track_offers", "planning_inputs", "lay_distances", "skip_repeats"):
            value = getattr(self, name)
            if not isinstance(value, bool) or value and self.game != "1889":
                raise ValueError(f"{name} must be bool, and off but for game '1889', got {value!r}")
        if self.lay_distances and not self.planning_inputs:
            raise ValueError("lay_distances needs planning_inputs")
        if self.d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {self.d_model}")
        if self.d_proj < 1:
            raise ValueError(f"d_proj must be >= 1, got {self.d_proj}")
        if self.num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {self.num_heads}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.ff_mult <= 0:
            raise ValueError(f"ff_mult must be > 0, got {self.ff_mult}")
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model {self.d_model} must be divisible by num_heads {self.num_heads}"
            )
        if self.price_slot_fourier_bands < 0:
            raise ValueError(
                "price_slot_fourier_bands must be >= 0, "
                f"got {self.price_slot_fourier_bands}"
            )
        # Game fields
        self._validate_player_count_mode()

        # MCTS fields
        if self.num_simulations < 1:
            raise ValueError(f"num_simulations must be >= 1, got {self.num_simulations}")
        # Sim ramp: all four fields must be set together, or all None
        ramp_fields = (self.mcts_sims_start, self.mcts_sims_end,
                       self.mcts_ramp_start_epoch, self.mcts_ramp_end_epoch)
        ramp_set = sum(f is not None for f in ramp_fields)
        if ramp_set not in (0, 4):
            raise ValueError(
                "mcts_sims_start, mcts_sims_end, mcts_ramp_start_epoch, and "
                "mcts_ramp_end_epoch must all be set or all be None"
            )
        if ramp_set == 4:
            assert self.mcts_sims_start is not None and self.mcts_sims_end is not None
            assert self.mcts_ramp_start_epoch is not None and self.mcts_ramp_end_epoch is not None
            if self.mcts_sims_start < 1:
                raise ValueError(f"mcts_sims_start must be >= 1, got {self.mcts_sims_start}")
            if self.mcts_sims_end < 1:
                raise ValueError(f"mcts_sims_end must be >= 1, got {self.mcts_sims_end}")
            if self.mcts_ramp_start_epoch > self.mcts_ramp_end_epoch:
                raise ValueError(
                    f"mcts_ramp_start_epoch ({self.mcts_ramp_start_epoch}) must be <= "
                    f"mcts_ramp_end_epoch ({self.mcts_ramp_end_epoch})"
                )
        if self.search_batch_size < 1:
            raise ValueError(
                f"search_batch_size must be >= 1, got {self.search_batch_size}"
            )
        if not isinstance(self.check_nonfinite_mcts, bool):
            raise ValueError(
                "check_nonfinite_mcts must be bool, "
                f"got {self.check_nonfinite_mcts!r}"
            )
        if self.dirichlet_alpha <= 0:
            raise ValueError(
                f"dirichlet_alpha must be > 0, got {self.dirichlet_alpha}"
            )
        if not 0 <= self.dirichlet_epsilon <= 1:
            raise ValueError(
                f"dirichlet_epsilon must be in [0, 1], got {self.dirichlet_epsilon}"
            )
        if self.dirichlet_alpha_numerator <= 0:
            raise ValueError(
                f"dirichlet_alpha_numerator must be > 0, got {self.dirichlet_alpha_numerator}"
            )

        # Prioritized replay
        if not 0.0 <= self.replay_priority_fraction < 1.0:
            raise ValueError(
                "replay_priority_fraction must be in [0, 1), "
                f"got {self.replay_priority_fraction}"
            )
        if self.replay_priority_exponent < 0:
            raise ValueError(
                "replay_priority_exponent must be >= 0, "
                f"got {self.replay_priority_exponent}"
            )

        # Forced playouts and policy-target pruning
        if self.forced_playouts_k < 0:
            raise ValueError(
                f"forced_playouts_k must be >= 0, got {self.forced_playouts_k}"
            )
        if (
            isinstance(self.fpu_reduction, bool)
            or not math.isfinite(self.fpu_reduction)
            or self.fpu_reduction < 0.0
        ):
            raise ValueError(
                f"fpu_reduction must be finite and >= 0, got {self.fpu_reduction}"
            )
        if (
            isinstance(self.fpu_reduction_root, bool)
            or not math.isfinite(self.fpu_reduction_root)
            or self.fpu_reduction_root < 0.0
        ):
            raise ValueError(
                f"fpu_reduction_root must be finite and >= 0, got {self.fpu_reduction_root}"
            )
        if (
            isinstance(self.min_real_sims_fraction, bool)
            or not 0.0 <= self.min_real_sims_fraction <= 1.0
        ):
            raise ValueError(
                "min_real_sims_fraction must be in [0, 1], "
                f"got {self.min_real_sims_fraction}"
            )
        if self.policy_target_pruning not in POLICY_TARGET_PRUNING_MODES:
            raise ValueError(
                f"policy_target_pruning must be one of {POLICY_TARGET_PRUNING_MODES}, "
                f"got {self.policy_target_pruning!r}"
            )
        if self.forced_playouts_k > 0 and self.policy_target_pruning == "none":
            raise ValueError(
                "forced_playouts_k > 0 requires policy_target_pruning "
                "('forced' or 'raw_prior'); forced visits would otherwise "
                "enter policy targets"
            )
        if self.policy_target_pruning == "forced" and self.forced_playouts_k == 0:
            raise ValueError(
                "policy_target_pruning 'forced' only undoes forced playouts; "
                "set forced_playouts_k > 0"
            )
        if (
            isinstance(self.playout_cap_full_prob, bool)
            or not isinstance(self.playout_cap_full_prob, (int, float))
            or not math.isfinite(self.playout_cap_full_prob)
            or not 0.0 < self.playout_cap_full_prob <= 1.0
        ):
            raise ValueError(
                "playout_cap_full_prob must be in (0, 1], "
                f"got {self.playout_cap_full_prob!r}"
            )
        if (
            isinstance(self.playout_cap_fast_ratio, bool)
            or not isinstance(self.playout_cap_fast_ratio, (int, float))
            or not math.isfinite(self.playout_cap_fast_ratio)
            or not 0.0 < self.playout_cap_fast_ratio <= 1.0
        ):
            raise ValueError(
                "playout_cap_fast_ratio must be in (0, 1], "
                f"got {self.playout_cap_fast_ratio!r}"
            )
        if (
            isinstance(self.playout_cap_fast_sims, bool)
            or not isinstance(self.playout_cap_fast_sims, int)
            or self.playout_cap_fast_sims < 0
        ):
            raise ValueError(
                "playout_cap_fast_sims must be an integer >= 0, "
                f"got {self.playout_cap_fast_sims!r}"
            )

        # Temperature schedules. Validate pcts first so action-temperature move
        # windows may explicitly use (0, 0) entries to disable the Epoch-0
        # static fallback when temp_anneal_*_pcts are active.
        self._validate_temp_anneal_pcts()
        self.temp_anneal_starts, self.temp_anneal_ends = (
            self._resolve_move_schedule(
                self.temp_anneal_start,
                self.temp_anneal_end,
                self.temp_anneal_starts,
                self.temp_anneal_ends,
                "temp_anneal_start",
                "temp_anneal_end",
                "temp_anneal_starts",
                "temp_anneal_ends",
                allow_zero=bool(self.temp_anneal_start_pcts),
            )
        )
        (
            self.policy_target_temp_anneal_starts,
            self.policy_target_temp_anneal_ends,
        ) = self._resolve_move_schedule(
            self.policy_target_temp_anneal_start,
            self.policy_target_temp_anneal_end,
            self.policy_target_temp_anneal_starts,
            self.policy_target_temp_anneal_ends,
            "policy_target_temp_anneal_start",
            "policy_target_temp_anneal_end",
            "policy_target_temp_anneal_starts",
            "policy_target_temp_anneal_ends",
        )

        # c_puct annealing
        if self.c_puct_initial < 0:
            raise ValueError(f"c_puct_initial must be >= 0, got {self.c_puct_initial}")
        if self.c_puct_final < 0:
            raise ValueError(f"c_puct_final must be >= 0, got {self.c_puct_final}")
        if self.c_puct_anneal_epochs < 0:
            raise ValueError(
                f"c_puct_anneal_epochs must be >= 0, got {self.c_puct_anneal_epochs}"
            )

        # Value blend
        if self.value_blend_start_epoch > self.value_blend_end_epoch:
            raise ValueError(
                f"value_blend_start_epoch ({self.value_blend_start_epoch}) must be <= "
                f"value_blend_end_epoch ({self.value_blend_end_epoch})"
            )
        if not 0.0 <= self.value_blend_final <= 1.0:
            raise ValueError(
                f"value_blend_final must be in [0, 1], got {self.value_blend_final}"
            )

        # TD(lambda) schedule
        for name in ("td_lambda_initial", "td_lambda_final"):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not 0.0 <= val <= 1.0
            ):
                raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}")
        for name in ("td_lambda_start_epoch", "td_lambda_end_epoch"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {val!r}")
        if (
            self.td_lambda_initial != self.td_lambda_final
            and self.td_lambda_end_epoch < self.td_lambda_start_epoch
        ):
            raise ValueError(
                f"td_lambda_end_epoch ({self.td_lambda_end_epoch}) must be >= "
                f"td_lambda_start_epoch ({self.td_lambda_start_epoch})"
            )

        # Terminal blend
        if self.terminal_rank_tau < 0.0:
            raise ValueError(
                f"terminal_rank_tau must be >= 0, got {self.terminal_rank_tau}"
            )
        if (
            isinstance(self.terminal_margin_scale, bool)
            or not isinstance(self.terminal_margin_scale, (int, float))
            or not math.isfinite(self.terminal_margin_scale)
            or self.terminal_margin_scale < 0.0
        ):
            raise ValueError(
                "terminal_margin_scale must be finite and >= 0, "
                f"got {self.terminal_margin_scale!r}"
            )
        if not 0.0 <= self.terminal_blend <= 1.0:
            raise ValueError(
                f"terminal_blend must be in [0, 1], got {self.terminal_blend}"
            )

        # Optimizer
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError(
                f"optimizer must be 'adamw' or 'muon', got {self.optimizer!r}"
            )
        if (
            isinstance(self.value_head_lr_scale, bool)
            or not isinstance(self.value_head_lr_scale, (int, float))
            or not math.isfinite(self.value_head_lr_scale)
            or self.value_head_lr_scale <= 0.0
        ):
            raise ValueError(
                "value_head_lr_scale must be finite and > 0, "
                f"got {self.value_head_lr_scale!r}"
            )
        if (
            isinstance(self.aux_nw_loss_weight, bool)
            or not isinstance(self.aux_nw_loss_weight, (int, float))
            or not math.isfinite(self.aux_nw_loss_weight)
            or self.aux_nw_loss_weight < 0.0
        ):
            raise ValueError(
                "aux_nw_loss_weight must be finite and >= 0, "
                f"got {self.aux_nw_loss_weight!r}"
            )
        if self.grad_clip < 0:
            raise ValueError(
                f"grad_clip must be >= 0 (0 disables), got {self.grad_clip}"
            )
        if self.warmup_epochs < 0:
            raise ValueError(
                f"warmup_epochs must be >= 0, got {self.warmup_epochs}"
            )

        # Training fields
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.training_steps_per_epoch < 1:
            raise ValueError(
                f"training_steps_per_epoch must be >= 1, "
                f"got {self.training_steps_per_epoch}"
            )
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")
        if self.num_eval_servers < 1:
            raise ValueError(
                f"num_eval_servers must be >= 1, got {self.num_eval_servers}"
            )
        if self.num_workers > 0 and self.num_eval_servers > self.num_workers:
            raise ValueError(
                f"num_eval_servers ({self.num_eval_servers}) must be <= "
                f"num_workers ({self.num_workers})"
            )
        if self.eval_devices:
            if len(self.eval_devices) != self.num_eval_servers:
                raise ValueError(
                    f"eval_devices length ({len(self.eval_devices)}) must match "
                    f"num_eval_servers ({self.num_eval_servers})"
                )
            for i, eval_device in enumerate(self.eval_devices):
                if not isinstance(eval_device, str) or not eval_device.strip():
                    raise ValueError(
                        f"eval_devices[{i}] must be a non-empty device string"
                    )
        if self.eval_min_batch_size < 0:
            raise ValueError(
                f"eval_min_batch_size must be >= 0 (0 disables), "
                f"got {self.eval_min_batch_size}"
            )
        if self.num_workers > 0 and self.eval_min_batch_size > 0:
            max_partition = -(-self.num_workers // self.num_eval_servers)
            max_batch = max_partition * self.search_batch_size
            if self.eval_min_batch_size > max_batch:
                raise ValueError(
                    f"eval_min_batch_size ({self.eval_min_batch_size}) "
                    f"must be <= partition_size * search_batch_size "
                    f"({max_batch})"
                )
        if self.eval_min_batch_timeout_ms < 0:
            raise ValueError(
                f"eval_min_batch_timeout_ms must be >= 0, "
                f"got {self.eval_min_batch_timeout_ms}"
            )
        if self.eval_batch_shape_mode not in {"dynamic", "bucketed"}:
            raise ValueError(
                "eval_batch_shape_mode must be 'dynamic' or 'bucketed', "
                f"got {self.eval_batch_shape_mode!r}"
            )
        if self.eval_max_batch_size < 0:
            raise ValueError(
                f"eval_max_batch_size must be >= 0, got {self.eval_max_batch_size}"
            )
        if self.eval_batch_shape_mode == "dynamic":
            if self.eval_max_batch_size != 0:
                raise ValueError(
                    "eval_max_batch_size must be 0 when eval_batch_shape_mode is "
                    f"'dynamic', got {self.eval_max_batch_size}"
                )
        elif self.eval_max_batch_size > 0:
            if self.eval_max_batch_size & (self.eval_max_batch_size - 1):
                raise ValueError(
                    "eval_max_batch_size must be a power of 2 in bucketed mode, "
                    f"got {self.eval_max_batch_size}"
                )
            if self.num_workers > 0:
                max_partition = -(-self.num_workers // self.num_eval_servers)
                max_batch = max_partition * self.search_batch_size
                if self.eval_max_batch_size > max_batch:
                    raise ValueError(
                        f"eval_max_batch_size ({self.eval_max_batch_size}) must be <= "
                        f"partition_size * search_batch_size ({max_batch})"
                    )
            if self.eval_min_batch_size > 0 and self.eval_max_batch_size < self.eval_min_batch_size:
                raise ValueError(
                    f"eval_max_batch_size ({self.eval_max_batch_size}) must be >= "
                    f"eval_min_batch_size ({self.eval_min_batch_size}) in bucketed mode"
                )
        if self.buffer_capacity <= self.min_buffer_size:
            raise ValueError(
                f"buffer_capacity ({self.buffer_capacity}) must exceed "
                f"min_buffer_size ({self.min_buffer_size})"
            )
        if self.start_positions_path is not None and not isinstance(self.start_positions_path, str):
            raise ValueError(
                f"start_positions_path must be a path string or None, got {self.start_positions_path!r}"
            )
        if (
            isinstance(self.human_start_fraction, bool)
            or not isinstance(self.human_start_fraction, (int, float))
            or not math.isfinite(self.human_start_fraction)
            or not 0.0 <= self.human_start_fraction <= 1.0
        ):
            raise ValueError(
                f"human_start_fraction must be in [0, 1], got {self.human_start_fraction}"
            )
        if self.human_start_fractions is not None:
            counts = self.iter_player_counts()
            if (
                not isinstance(self.human_start_fractions, (list, tuple))
                or len(self.human_start_fractions) != len(counts)
            ):
                raise ValueError(
                    f"human_start_fractions must be a list of {len(counts)} floats for "
                    f"player counts {counts[0]}-{counts[-1]}, got {self.human_start_fractions!r}"
                )
            resolved_fracs: list[float] = []
            for num_players, val in zip(counts, self.human_start_fractions):
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                    or not 0.0 <= val <= 1.0
                ):
                    raise ValueError(
                        f"human_start_fractions entries must be in [0, 1]; "
                        f"{num_players}p has {val!r}"
                    )
                resolved_fracs.append(float(val))
            self.human_start_fractions = resolved_fracs
        active_start_fractions = (
            self.human_start_fractions
            if self.human_start_fractions is not None
            else [self.human_start_fraction]
        )
        if any(f > 0 for f in active_start_fractions) and not self.start_positions_path:
            raise ValueError(
                "human_start_fraction > 0 requires start_positions_path: the "
                "file the games' start positions are drawn from"
            )
        moves = self.start_explore_moves
        if not isinstance(moves, int) or isinstance(moves, bool) or moves < 0:
            raise ValueError(f"start_explore_moves must be an integer >= 0, got {moves!r}")
        if self.buffer_epochs < 0:
            raise ValueError(f"buffer_epochs must be >= 0, got {self.buffer_epochs}")
        if self.heldout_rows < 0:
            raise ValueError(f"heldout_rows must be >= 0, got {self.heldout_rows}")
        if self.replay_ratio < 0:
            raise ValueError(f"replay_ratio must be >= 0, got {self.replay_ratio}")
        if self.replay_ratio > 0 and self.buffer_epochs == 0:
            raise ValueError(
                "replay_ratio > 0 requires buffer_epochs > 0: the ratio is a "
                "row's draws over its buffer_epochs in the sampling window"
            )
        if self.min_buffer_size < self.batch_size:
            raise ValueError(
                f"min_buffer_size ({self.min_buffer_size}) must be >= "
                f"batch_size ({self.batch_size})"
            )

    @property
    def max_simulations(self) -> int:
        """Maximum possible num_simulations (for StatePool sizing)."""
        if self.mcts_sims_end is not None:
            return max(self.num_simulations, self.mcts_sims_end)
        return self.num_simulations

    @property
    def is_mixed_player_training(self) -> bool:
        """Whether this config trains over a real range of player counts."""
        return (
            self.num_players == 0
            and self.min_players != 0
            and self.max_players != 0
        )

    @property
    def effective_min_players(self) -> int:
        """Lowest actual player count covered by this training run."""
        if self.is_mixed_player_training:
            return self.min_players
        return self.num_players

    @property
    def effective_max_players(self) -> int:
        """Padded model/storage player capacity for this training run."""
        if self.is_mixed_player_training:
            return self.max_players
        return self.num_players

    def iter_player_counts(self) -> range:
        """Iterate all actual player counts this config may generate."""
        return range(self.effective_min_players, self.effective_max_players + 1)

    @staticmethod
    def _coerce_move_schedule(values: Any, name: str) -> list[int]:
        """Return a concrete integer move schedule list."""
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{name} must be a list of move counts")
        result: list[int] = []
        for idx, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"{name}[{idx}] must be an integer move count, got {value!r}"
                )
            result.append(value)
        return result

    def _resolve_move_schedule(
        self,
        scalar_start: int,
        scalar_end: int,
        starts: Any,
        ends: Any,
        scalar_start_name: str,
        scalar_end_name: str,
        starts_name: str,
        ends_name: str,
        *,
        allow_zero: bool = False,
    ) -> tuple[list[int], list[int]]:
        """Resolve scalar-or-array move schedule fields to per-count arrays."""
        if isinstance(scalar_start, bool) or not isinstance(scalar_start, int):
            raise ValueError(f"{scalar_start_name} must be an integer")
        if isinstance(scalar_end, bool) or not isinstance(scalar_end, int):
            raise ValueError(f"{scalar_end_name} must be an integer")
        if scalar_start < 0 or scalar_end < 0:
            raise ValueError(
                f"{scalar_start_name}/{scalar_end_name} must be >= 0"
            )

        width = self.effective_max_players - self.effective_min_players + 1
        if scalar_start == 0 and scalar_end == 0:
            resolved_starts = self._coerce_move_schedule(starts, starts_name)
            resolved_ends = self._coerce_move_schedule(ends, ends_name)
            if len(resolved_starts) != width:
                raise ValueError(
                    f"{starts_name} must have {width} entries for player counts "
                    f"{self.effective_min_players}-{self.effective_max_players}, "
                    f"got {len(resolved_starts)}"
                )
            if len(resolved_ends) != width:
                raise ValueError(
                    f"{ends_name} must have {width} entries for player counts "
                    f"{self.effective_min_players}-{self.effective_max_players}, "
                    f"got {len(resolved_ends)}"
                )
        else:
            if scalar_start == 0 or scalar_end == 0:
                raise ValueError(
                    f"{scalar_start_name} and {scalar_end_name} must either "
                    "both be 0 to use per-player-count arrays, or both be > 0"
                )
            resolved_starts = [scalar_start] * width
            resolved_ends = [scalar_end] * width

        for idx, (start, end) in enumerate(zip(resolved_starts, resolved_ends)):
            num_players = self.effective_min_players + idx
            if allow_zero and start == 0 and end == 0:
                continue
            if start <= 0 or end <= 0:
                raise ValueError(
                    f"{starts_name}/{ends_name} entries must be > 0; "
                    f"{num_players}p has {start}-{end}"
                )
            if start > end:
                raise ValueError(
                    f"{starts_name}/{ends_name} entries must have start <= end; "
                    f"{num_players}p has {start}-{end}"
                )
        return resolved_starts, resolved_ends

    def _validate_temp_anneal_pcts(self) -> None:
        """Validate the action-temperature window given as shares of a game."""
        starts, ends = self.temp_anneal_start_pcts, self.temp_anneal_end_pcts
        if not starts and not ends:
            return
        counts = self.iter_player_counts()
        for name, values in (("temp_anneal_start_pcts", starts), ("temp_anneal_end_pcts", ends)):
            if not isinstance(values, (list, tuple)) or len(values) != len(counts):
                raise ValueError(
                    "temp_anneal_start_pcts and temp_anneal_end_pcts must both be set, "
                    f"with {len(counts)} entries for player counts "
                    f"{counts[0]}-{counts[-1]}; got {name} = {values!r}"
                )
        for num_players, start, end in zip(counts, starts, ends):
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (start, end)):
                raise ValueError(
                    f"temp_anneal_start_pcts/_end_pcts entries must be numbers; "
                    f"{num_players}p has {start!r}-{end!r}"
                )
            if not 0 <= start <= end <= 1:
                raise ValueError(
                    "temp_anneal_start_pcts/_end_pcts entries must have "
                    f"0 <= start <= end <= 1; {num_players}p has {start}-{end}"
                )

    def temp_anneal_windows(
        self, game_lengths: Mapping[int, float],
    ) -> dict[int, tuple[int, int]] | None:
        """``EpochConfig.temp_anneal_windows`` from each player count's mean
        game length in moves: None unless ``temp_anneal_*_pcts`` are set, and
        no window for a count without a length."""
        if not self.temp_anneal_start_pcts:
            return None
        return {
            num_players: (round(start * game_lengths[num_players]), round(end * game_lengths[num_players]))
            for num_players, start, end in zip(
                self.iter_player_counts(), self.temp_anneal_start_pcts, self.temp_anneal_end_pcts,
            )
            if num_players in game_lengths
        }

    def _temperature_schedule_index(self, num_players: int) -> int:
        """Map an actual player count to its schedule array index."""
        if not (
            self.effective_min_players
            <= num_players
            <= self.effective_max_players
        ):
            raise ValueError(
                "num_players must be within the configured player range "
                f"{self.effective_min_players}-{self.effective_max_players}, "
                f"got {num_players}"
            )
        return num_players - self.effective_min_players

    def temp_anneal_window(self, num_players: int) -> tuple[int, int]:
        """Action-sampling temperature anneal window for a player count, in
        move numbers: what applies without ``temp_anneal_*_pcts``."""
        idx = self._temperature_schedule_index(num_players)
        return self.temp_anneal_starts[idx], self.temp_anneal_ends[idx]

    def policy_target_temp_anneal_window(
        self, num_players: int,
    ) -> tuple[int, int]:
        """Policy-target temperature anneal window for a player count."""
        idx = self._temperature_schedule_index(num_players)
        return (
            self.policy_target_temp_anneal_starts[idx],
            self.policy_target_temp_anneal_ends[idx],
        )

    def human_start_fraction_for(self, num_players: int) -> float:
        """Start-position game fraction for ``num_players``."""
        idx = self._temperature_schedule_index(num_players)
        if self.human_start_fractions is not None:
            return float(self.human_start_fractions[idx])
        return float(self.human_start_fraction)

    def human_start_fraction_map(self) -> dict[int, float]:
        """Per-player-count start-position fractions for all configured counts."""
        return {
            num_players: self.human_start_fraction_for(num_players)
            for num_players in self.iter_player_counts()
        }

    def _validate_player_count_mode(self) -> None:
        """Validate single-count and mixed-count game configuration modes."""
        for name in ("num_players", "min_players", "max_players"):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise ValueError(f"{name} must be an integer, got {value!r}")
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")

        has_single = self.num_players != 0
        has_min = self.min_players != 0
        has_max = self.max_players != 0
        has_range = has_min or has_max

        if has_single and has_range:
            raise ValueError(
                "num_players is mutually exclusive with min_players/max_players; "
                "use either single-count mode or mixed-count mode"
            )
        if not has_single and not has_range:
            raise ValueError(
                "player count config must set num_players or both min_players and max_players"
            )

        if has_single:
            if not 3 <= self.num_players <= 5:
                raise ValueError(
                    f"num_players must be 3-5, got {self.num_players}"
                )
            return

        if has_min != has_max:
            raise ValueError(
                "min_players and max_players must both be set for mixed player training"
            )
        if not 3 <= self.min_players <= 5:
            raise ValueError(
                f"min_players must be 3-5, got {self.min_players}"
            )
        if not 3 <= self.max_players <= 5:
            raise ValueError(
                f"max_players must be 3-5, got {self.max_players}"
            )
        if self.min_players >= self.max_players:
            raise ValueError(
                f"min_players must be < max_players for mixed player training, "
                f"got {self.min_players}-{self.max_players}"
            )

    def compute_epoch_config(
        self, epoch: int, game_lengths: Mapping[int, float] | None = None,
    ) -> EpochConfig:
        """Compute per-epoch dynamic values for annealing schedules.

        Args:
            epoch: Zero-indexed epoch number.
            game_lengths: Mean game length in moves by player count, over the
                last finished epoch's games from the opening; read only with
                ``temp_anneal_*_pcts``. Without a count's length, as in a
                run's first epoch, that count plays at ``temp_initial``.
        """
        # c_puct: linear anneal over first N epochs
        if self.c_puct_anneal_epochs <= 0 or epoch >= self.c_puct_anneal_epochs:
            c_puct = self.c_puct_final
        else:
            t = epoch / self.c_puct_anneal_epochs
            c_puct = self.c_puct_initial + t * (self.c_puct_final - self.c_puct_initial)

        # Value blend alpha: 0.0 = pure game outcome, 1.0 = pure A0GB
        if epoch < self.value_blend_start_epoch:
            value_blend_alpha = 0.0
        elif epoch >= self.value_blend_end_epoch:
            value_blend_alpha = self.value_blend_final
        else:
            span = self.value_blend_end_epoch - self.value_blend_start_epoch
            value_blend_alpha = self.value_blend_final * (
                (epoch - self.value_blend_start_epoch) / max(span, 1)
            )

        # TD(lambda) schedule for trajectory value targets (gamma = 1.0)
        if self.td_lambda_initial == self.td_lambda_final:
            td_lambda = float(self.td_lambda_initial)
        elif epoch < self.td_lambda_start_epoch:
            td_lambda = float(self.td_lambda_initial)
        elif epoch >= self.td_lambda_end_epoch:
            td_lambda = float(self.td_lambda_final)
        else:
            span = self.td_lambda_end_epoch - self.td_lambda_start_epoch
            t = (epoch - self.td_lambda_start_epoch) / max(span, 1)
            td_lambda = float(
                self.td_lambda_initial
                + t * (self.td_lambda_final - self.td_lambda_initial)
            )

        # MCTS simulation count ramp
        if (self.mcts_sims_start is not None and self.mcts_sims_end is not None
                and self.mcts_ramp_start_epoch is not None
                and self.mcts_ramp_end_epoch is not None):
            if epoch <= self.mcts_ramp_start_epoch:
                num_sims = self.mcts_sims_start
            elif epoch >= self.mcts_ramp_end_epoch:
                num_sims = self.mcts_sims_end
            else:
                span = self.mcts_ramp_end_epoch - self.mcts_ramp_start_epoch
                t = (epoch - self.mcts_ramp_start_epoch) / max(span, 1)
                num_sims = round(
                    self.mcts_sims_start + t * (self.mcts_sims_end - self.mcts_sims_start)
                )
        else:
            num_sims = self.num_simulations

        return EpochConfig(
            c_puct=c_puct,
            value_blend_alpha=value_blend_alpha,
            num_simulations=num_sims,
            temp_anneal_windows=self.temp_anneal_windows(game_lengths or {}),
            td_lambda=td_lambda,
        )

    def to_mcts_config(
        self,
        c_puct_override: float | None = None,
        num_simulations_override: int | None = None,
        num_players: int | None = None,
    ) -> MCTSConfig:
        """Create an MCTSConfig from the relevant training fields.

        Args:
            c_puct_override: If provided, use this c_puct instead of c_puct_final.
            num_simulations_override: If provided, use this instead of self.num_simulations.
            num_players: Actual player count for the game/search. Required in
                mixed-count mode; optional in single-count mode.
        """
        if num_players is None:
            if self.is_mixed_player_training:
                raise ValueError(
                    "num_players must be passed to to_mcts_config() when "
                    "mixed player training is enabled"
                )
            actual_num_players = self.num_players
        else:
            actual_num_players = num_players

        if not (
            self.effective_min_players
            <= actual_num_players
            <= self.effective_max_players
        ):
            raise ValueError(
                "num_players must be within the configured player range "
                f"{self.effective_min_players}-{self.effective_max_players}, "
                f"got {actual_num_players}"
            )

        return MCTSConfig(
            num_simulations=(num_simulations_override if num_simulations_override is not None
                             else self.num_simulations),
            c_puct=c_puct_override if c_puct_override is not None else self.c_puct_final,
            dirichlet_alpha=self.dirichlet_alpha,
            dirichlet_epsilon=self.dirichlet_epsilon,
            dirichlet_dynamic=self.dirichlet_dynamic,
            dirichlet_alpha_numerator=self.dirichlet_alpha_numerator,
            num_players=actual_num_players,
            search_batch_size=self.search_batch_size,
            check_nonfinite=self.check_nonfinite_mcts,
            fpu_reduction=self.fpu_reduction,
            fpu_reduction_root=self.fpu_reduction_root,
            min_real_sims_fraction=self.min_real_sims_fraction,
        )

    def to_json(self) -> str:
        """Serialize to JSON for checkpoint storage."""
        return json.dumps(asdict(self), indent=2)

    @staticmethod
    def _normalize_json(d: dict[str, Any]) -> dict[str, Any]:
        """Drop computed/unknown fields so from_json + overrides stay strict."""
        valid = set(TrainingConfig.__dataclass_fields__)
        return {k: v for k, v in d.items() if k in valid}

    @classmethod
    def from_json(cls, json_str: str) -> TrainingConfig:
        """Deserialize from JSON."""
        d = cls._normalize_json(json.loads(json_str))
        return cls(**d)

    def apply_json_overrides(self, json_str: str) -> list[str]:
        """Apply fields from a JSON config on top of this config.

        Returns a list of "field = new_value (was old_value)" strings for logging.
        """
        d = self._normalize_json(json.loads(json_str))
        changes: list[str] = []
        for k, v in d.items():
            old = getattr(self, k)
            if old != v:
                setattr(self, k, v)
                changes.append(f"{k} = {v} (was {old})")
        return changes
