"""Tensorboard integration and Rich live terminal UI for training."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from torch.utils.tensorboard.writer import SummaryWriter

if TYPE_CHECKING:
    from train.config import TrainingConfig


def _format_duration(secs: float) -> str:
    """Format seconds as 'Xh Ym Zs', omitting zero-valued leading components."""
    h = int(secs // 3600)
    m = int((secs % 3600) // 60)
    s = int(secs % 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    if secs < 1.0:
        return f"{secs:.1f}s"
    return f"{s}s"


def _progress_bar(done: int, total: int, width: int = 30) -> str:
    """Build a text progress bar: ████████░░░░░░░░ 45.0%"""
    frac = done / max(total, 1)
    filled = int(width * frac)
    bar = "\u2588" * filled + "\u2591" * (width - filled)
    return f"{bar} {frac * 100:5.1f}%"


def _format_player_range(config: TrainingConfig) -> str:
    lo = config.effective_min_players
    hi = config.effective_max_players
    if lo == hi:
        return str(lo)
    return f"{lo}-{hi}"


_RANK_LABELS = ("1st", "2nd", "3rd", "4th", "5th", "6th")


def _format_rank_net_worths(
    rank_net_worths: list[float],
    rank_mins: list[float] | None = None,
    rank_maxs: list[float] | None = None,
) -> str:
    parts = []
    for i, value in enumerate(rank_net_worths):
        part = f"{_RANK_LABELS[i]}=${value:,.0f}"
        if (
            rank_mins is not None
            and rank_maxs is not None
            and i < len(rank_mins)
            and i < len(rank_maxs)
        ):
            part += f" [{rank_mins[i]:,.0f}\u2013{rank_maxs[i]:,.0f}]"
        parts.append(part)
    return ", ".join(parts)


def _format_count_net_worths(
    num_players: int,
    rank_net_worths: list[float],
    rank_mins: list[float] | None = None,
    rank_maxs: list[float] | None = None,
    *,
    games: int | float | None = None,
    total_net_worth: float | None = None,
) -> str:
    total = sum(rank_net_worths) if total_net_worth is None else total_net_worth
    parts = []
    if games is not None:
        parts.append(f"num games={int(games):,}")
    parts.append(f"total net worth=${total:,.0f}")
    rank_text = _format_rank_net_worths(rank_net_worths, rank_mins, rank_maxs)
    return f"{num_players}p: {', '.join(parts)}; {rank_text}"


def _format_training_loss_by_count(stats: dict[str, Any]) -> str:
    parts = []
    for num_players in range(3, 7):
        policy = stats.get(f"policy_loss_{num_players}p")
        value = stats.get(f"value_loss_{num_players}p")
        metrics = []
        if isinstance(policy, (int, float)):
            metrics.append(f"policy={policy:.3f}")
        if isinstance(value, (int, float)):
            metrics.append(f"value={value:.3f}")
        if metrics:
            parts.append(f"{num_players}p: {' '.join(metrics)}")
    return "  ".join(parts)


def _format_avg_moves_by_count(count_avg_moves: dict[int, float]) -> str:
    parts = []
    for num_players in sorted(count_avg_moves):
        parts.append(f"{num_players}p={count_avg_moves[num_players]:.1f}")
    return "  ".join(parts)


def _format_anneal_windows(
    config: TrainingConfig,
    starts: Sequence[int | str],
    ends: Sequence[int | str],
    unit: str = "",
) -> str:
    """The windows by player count: ``anneal moves S-E``, or ``anneal S-E
    <unit>`` for windows not in moves."""
    label = "anneal" if unit else "anneal moves"
    suffix = f" {unit}" if unit else ""
    windows = list(zip(config.iter_player_counts(), starts, ends))
    if not windows:
        return "anneal moves unavailable"
    first_start, first_end = windows[0][1], windows[0][2]
    if all(
        start == first_start and end == first_end
        for _, start, end in windows
    ):
        return f"{label} {first_start}\u2013{first_end}{suffix}"
    parts = [
        f"{num_players}p={start}\u2013{end}"
        for num_players, start, end in windows
    ]
    return f"{label} " + "  ".join(parts) + suffix


def _format_policy_stats(
    target_entropy: float,
    target_top1: float,
    sample_entropy: float,
    sample_top1: float,
) -> str:
    return (
        f"Policy: target H={target_entropy:.3f} nats, top-1={target_top1:.1%} | "
        f"sample H={sample_entropy:.3f} nats, top-1={sample_top1:.1%}"
    )


class TrainingLogger:
    """Tensorboard + Rich live terminal output for training."""

    def __init__(self, tensorboard_dir: str) -> None:
        self.writer = SummaryWriter(tensorboard_dir)
        self.console = Console()
        self._live: Live | None = None
        self._phase_start: float = 0.0

        # Self-play state for panel building
        self._sp_epoch = 0
        self._sp_num_epochs = 0
        self._sp_total_games = 0
        self._sp_games_done = 0
        self._sp_total_examples = 0
        self._sp_avg_moves = 0.0
        self._sp_rank_net_worths: list[float] = []
        self._sp_rank_mins: list[float] = []
        self._sp_rank_maxs: list[float] = []
        self._sp_count_rank_net_worths: dict[int, list[float]] = {}
        self._sp_count_rank_mins: dict[int, list[float]] = {}
        self._sp_count_rank_maxs: dict[int, list[float]] = {}
        self._sp_count_games: dict[int, int] = {}
        self._sp_count_avg_moves: dict[int, float] = {}
        self._sp_count_total_net_worths: dict[int, float] = {}
        self._sp_target_entropy: float = 0.0
        self._sp_target_top1_frac: float = 0.0
        self._sp_sample_entropy: float = 0.0
        self._sp_sample_top1_frac: float = 0.0

        # Training state for panel building
        self._tr_epoch = 0
        self._tr_num_epochs = 0
        self._tr_total_steps = 0
        self._tr_step = 0
        self._tr_losses: dict[str, float] = {}
        self._tr_lr = 0.0

    # --- Live display: Self-Play ---

    def begin_self_play(
        self, epoch: int, num_epochs: int, total_games: int
    ) -> None:
        self._sp_epoch = epoch
        self._sp_num_epochs = num_epochs
        self._sp_total_games = total_games
        self._sp_games_done = 0
        self._sp_total_examples = 0
        self._sp_avg_moves = 0.0
        self._sp_rank_net_worths = []
        self._sp_rank_mins = []
        self._sp_rank_maxs = []
        self._sp_count_rank_net_worths = {}
        self._sp_count_rank_mins = {}
        self._sp_count_rank_maxs = {}
        self._sp_count_games = {}
        self._sp_count_avg_moves = {}
        self._sp_count_total_net_worths = {}
        self._sp_target_entropy = 0.0
        self._sp_target_top1_frac = 0.0
        self._sp_sample_entropy = 0.0
        self._sp_sample_top1_frac = 0.0
        self._phase_start = time.perf_counter()

        self._live = Live(
            self._build_self_play_panel(),
            console=self.console,
            refresh_per_second=4,
        )
        self._live.start()

    def update_self_play(
        self,
        games_done: int,
        total_examples: int,
        avg_moves: float,
        rank_net_worths: list[float] | None = None,
        rank_mins: list[float] | None = None,
        rank_maxs: list[float] | None = None,
        target_entropy: float | None = None,
        target_top1_frac: float | None = None,
        sample_entropy: float | None = None,
        sample_top1_frac: float | None = None,
        count_rank_net_worths: dict[int, list[float]] | None = None,
        count_rank_mins: dict[int, list[float]] | None = None,
        count_rank_maxs: dict[int, list[float]] | None = None,
        count_games: dict[int, int] | None = None,
        count_avg_moves: dict[int, float] | None = None,
        count_total_net_worths: dict[int, float] | None = None,
    ) -> None:
        self._sp_games_done = games_done
        self._sp_total_examples = total_examples
        self._sp_avg_moves = avg_moves
        if rank_net_worths is not None:
            self._sp_rank_net_worths = rank_net_worths
        if rank_mins is not None:
            self._sp_rank_mins = rank_mins
        if rank_maxs is not None:
            self._sp_rank_maxs = rank_maxs
        if target_entropy is not None:
            self._sp_target_entropy = target_entropy
        if target_top1_frac is not None:
            self._sp_target_top1_frac = target_top1_frac
        if sample_entropy is not None:
            self._sp_sample_entropy = sample_entropy
        if sample_top1_frac is not None:
            self._sp_sample_top1_frac = sample_top1_frac
        if count_rank_net_worths is not None:
            self._sp_count_rank_net_worths = count_rank_net_worths
        if count_rank_mins is not None:
            self._sp_count_rank_mins = count_rank_mins
        if count_rank_maxs is not None:
            self._sp_count_rank_maxs = count_rank_maxs
        if count_games is not None:
            self._sp_count_games = count_games
        if count_avg_moves is not None:
            self._sp_count_avg_moves = count_avg_moves
        if count_total_net_worths is not None:
            self._sp_count_total_net_worths = count_total_net_worths
        if self._live is not None:
            self._live.update(self._build_self_play_panel())

    def end_self_play(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    def _build_self_play_panel(self) -> Panel:
        elapsed = time.perf_counter() - self._phase_start
        bar = _progress_bar(self._sp_games_done, self._sp_total_games)
        rate = self._sp_games_done / max(elapsed, 0.01) * 60
        lines = Text()
        lines.append(f"Games  {self._sp_games_done}/{self._sp_total_games}  {bar}\n")
        lines.append(
            f"Examples: {self._sp_total_examples:,}    "
            f"Rate: {rate:.1f} games/min\n"
        )
        count_avg_moves = _format_avg_moves_by_count(self._sp_count_avg_moves)
        if count_avg_moves:
            lines.append(
                f"Avg moves/game: {self._sp_avg_moves:.1f}    "
                f"{count_avg_moves}\n"
            )
        else:
            lines.append(f"Avg moves/game: {self._sp_avg_moves:.1f}\n")
        if self._sp_count_rank_net_worths:
            lines.append("Net worth:\n")
            for num_players in sorted(self._sp_count_rank_net_worths):
                formatted = _format_count_net_worths(
                    num_players,
                    self._sp_count_rank_net_worths[num_players],
                    self._sp_count_rank_mins.get(num_players),
                    self._sp_count_rank_maxs.get(num_players),
                    games=self._sp_count_games.get(num_players),
                    total_net_worth=self._sp_count_total_net_worths.get(
                        num_players,
                    ),
                )
                lines.append(f"  {formatted}\n")
        elif self._sp_rank_net_worths:
            formatted = _format_rank_net_worths(
                self._sp_rank_net_worths,
                self._sp_rank_mins,
                self._sp_rank_maxs,
            )
            lines.append(f"Net worth: {formatted}\n")
        if self._sp_games_done > 0:
            lines.append(
                _format_policy_stats(
                    self._sp_target_entropy,
                    self._sp_target_top1_frac,
                    self._sp_sample_entropy,
                    self._sp_sample_top1_frac,
                )
                + "\n"
            )
        lines.append(f"Elapsed: {_format_duration(elapsed)}")
        return Panel(
            lines,
            title=f"Epoch {self._sp_epoch}/{self._sp_num_epochs} \u2014 Self-Play",
            border_style="blue",
        )

    # --- Live display: Training ---

    def begin_training(
        self, epoch: int, num_epochs: int, total_steps: int
    ) -> None:
        self._tr_epoch = epoch
        self._tr_num_epochs = num_epochs
        self._tr_total_steps = total_steps
        self._tr_step = 0
        self._tr_losses = {}
        self._tr_lr = 0.0
        self._phase_start = time.perf_counter()

        self._live = Live(
            self._build_training_panel(),
            console=self.console,
            refresh_per_second=4,
        )
        self._live.start()

    def update_training(
        self, step: int, losses: dict[str, float], lr: float
    ) -> None:
        self._tr_step = step
        self._tr_losses = losses
        self._tr_lr = lr
        if self._live is not None:
            self._live.update(self._build_training_panel())

    def end_training(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    def _build_training_panel(self) -> Panel:
        elapsed = time.perf_counter() - self._phase_start
        bar = _progress_bar(self._tr_step, self._tr_total_steps)
        lines = Text()
        lines.append(f"Step  {self._tr_step}/{self._tr_total_steps}  {bar}\n")
        pl = self._tr_losses.get("policy_loss", 0.0)
        vl = self._tr_losses.get("value_loss", 0.0)
        tl = self._tr_losses.get("total_loss", 0.0)
        th = self._tr_losses.get("policy_target_entropy", 0.0)
        kl = self._tr_losses.get("policy_kl", 0.0)
        lines.append(f"Loss: policy={pl:.3f}  value={vl:.3f}  total={tl:.3f}\n")
        count_losses = _format_training_loss_by_count(self._tr_losses)
        if count_losses:
            lines.append(f"By players: {count_losses}\n")
        lines.append(f"Policy fit: target_H={th:.3f}  policy_KL={kl:.3f}\n")
        lines.append(f"LR: {self._tr_lr:.2e}    Elapsed: {_format_duration(elapsed)}")
        return Panel(
            lines,
            title=f"Epoch {self._tr_epoch}/{self._tr_num_epochs} \u2014 Training",
            border_style="green",
        )

    # --- Tensorboard ---

    def log_scalars(self, step: int, scalars: dict[str, float]) -> None:
        for key, value in scalars.items():
            self.writer.add_scalar(key, value, step)

    # --- Static summaries ---

    def log_training_start(self, config: TrainingConfig, device: str) -> None:
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column(style="bold")
        table.add_column()
        table.add_row("Players", _format_player_range(config))
        table.add_row("Model", config.model_type)
        if config.model_path:
            table.add_row("Model path", config.model_path)
        table.add_row("MCTS simulations", str(config.num_simulations))
        table.add_row("Search batch size", str(config.search_batch_size))
        table.add_row(
            "Workers",
            str(config.num_workers) if config.num_workers > 0 else "single-process",
        )
        table.add_row("Games/epoch", f"{config.games_per_epoch:,}")
        if config.replay_ratio > 0:
            table.add_row(
                "Training steps/epoch",
                f"replay ratio {config.replay_ratio:g} (draws per row over its "
                f"{config.buffer_epochs} epochs in the window)",
            )
        else:
            table.add_row("Training steps/epoch", f"{config.training_steps_per_epoch:,}")
        table.add_row("Batch size", str(config.batch_size))
        raw_d_ff = math.ceil(config.ff_mult * config.d_model)
        d_ff = ((raw_d_ff + 63) // 64) * 64
        # The v2- and v3-only fields mean nothing to another game's model.
        rss = config.game == "rss"
        d_proj = f"d_proj={config.d_proj}, " if rss else ""
        table.add_row(
            "Transformer",
            f"d_model={config.d_model}, {d_proj}"
            f"heads={config.num_heads}, layers={config.num_layers}, d_ff={d_ff}",
        )
        if rss:
            table.add_row(
                "Phase conditioning (v2 only)",
                "adaLN enabled" if config.phase_conditioning else "disabled",
            )
            table.add_row(
                "Relation input mixing (v3 only)",
                "enabled" if config.relation_input_mixing else "disabled",
            )
        table.add_row(
            "Zero-sum values (v3 only)" if rss else "Zero-sum values",
            "enabled" if config.zero_sum_values else "disabled",
        )
        if rss:
            table.add_row(
                "Price slot keys",
                f"Fourier bands={config.price_slot_fourier_bands}",
            )
        decay_end = config.lr_decay_end_epoch or config.num_epochs
        lr_desc = (
            f"{config.learning_rate:.1e} \u2192 {config.lr_min:.1e} "
            f"(warmup {config.warmup_epochs:g} epochs, decay to epoch {decay_end})"
        )
        table.add_row("Optimizer", config.optimizer.upper())
        table.add_row("LR", lr_desc)
        table.add_row("Weight decay", f"{config.weight_decay:.1e}")
        table.add_row("Buffer capacity", f"{config.buffer_capacity:,}")
        if config.temp_anneal_start_pcts:
            action_window_desc = _format_anneal_windows(
                config,
                [f"{100 * pct:g}%" for pct in config.temp_anneal_start_pcts],
                [f"{100 * pct:g}%" for pct in config.temp_anneal_end_pcts],
                unit="of the last epoch's game length",
            )
        else:
            action_window_desc = _format_anneal_windows(
                config, config.temp_anneal_starts, config.temp_anneal_ends,
            )
        table.add_row(
            "Action temp",
            f"{config.temp_initial} \u2192 {config.temp_final} "
            f"({action_window_desc})",
        )
        target_window_desc = _format_anneal_windows(
            config,
            config.policy_target_temp_anneal_starts,
            config.policy_target_temp_anneal_ends,
        )
        table.add_row(
            "Target temp",
            f"{config.policy_target_temp_initial} \u2192 "
            f"{config.policy_target_temp_final} ({target_window_desc})",
        )
        dirichlet_alpha = (
            f"{config.dirichlet_alpha_numerator:g}/K"
            if config.dirichlet_dynamic
            else f"{config.dirichlet_alpha:g}"
        )
        table.add_row(
            "Dirichlet",
            f"epsilon={config.dirichlet_epsilon:g}, alpha={dirichlet_alpha}",
        )
        if config.max_acq_price_actions > 0:
            table.add_row("ACQ price cap", str(config.max_acq_price_actions))
        if config.replay_priority_fraction > 0:
            table.add_row(
                "Prioritized replay",
                f"{config.replay_priority_fraction:g} of batch by "
                f"policy KL^{config.replay_priority_exponent:g}",
            )
        start_fractions = config.human_start_fraction_map()
        if any(f > 0 for f in start_fractions.values()):
            if config.human_start_fractions is not None:
                frac_desc = ", ".join(
                    f"{n}p={f:g}" for n, f in start_fractions.items()
                )
            else:
                frac_desc = f"{config.human_start_fraction:g} of each player count's"
            table.add_row(
                "Started games",
                f"{frac_desc} from "
                f"{config.start_positions_path}, exploring "
                f"{config.start_explore_moves} moves",
            )
        if config.forced_playouts_k > 0 or config.policy_target_pruning != "none":
            table.add_row(
                "Forced playouts",
                f"k={config.forced_playouts_k:g}, "
                f"target pruning={config.policy_target_pruning}",
            )
        if config.playout_cap_full_prob < 1.0:
            fast_desc = (
                f"{config.playout_cap_fast_sims} sims"
                if config.playout_cap_fast_sims > 0
                else f"{config.playout_cap_fast_ratio:g}x sims"
            )
            table.add_row(
                "Playout cap",
                f"full prob={config.playout_cap_full_prob:g}, fast={fast_desc}",
            )
        table.add_row(
            "c_puct",
            f"{config.c_puct_initial} \u2192 {config.c_puct_final} "
            f"(anneal {config.c_puct_anneal_epochs} epochs)",
        )
        table.add_row(
            "Value target",
            f"game outcome \u2192 {config.value_blend_final:g} A0GB "
            f"(blend epochs {config.value_blend_start_epoch}\u2013{config.value_blend_end_epoch})",
        )
        if config.td_lambda_initial != 1.0 or config.td_lambda_final != 1.0:
            table.add_row(
                "TD(lambda)",
                f"{config.td_lambda_initial:g} \u2192 {config.td_lambda_final:g} "
                f"(epochs {config.td_lambda_start_epoch}\u2013{config.td_lambda_end_epoch}, gamma=1)",
            )
        table.add_row("Epochs", str(config.num_epochs))
        table.add_row("Checkpoint interval", f"every {config.checkpoint_interval} epochs")
        table.add_row("Device", device)
        table.add_row("Tensorboard", config.tensorboard_dir)
        self.console.print(
            Panel(table, title="AlphaZero Training", border_style="bold cyan")
        )

    def log_epoch_summary(
        self,
        epoch: int,
        num_epochs: int,
        self_play_stats: dict[str, Any],
        train_stats: dict[str, float],
        buffer_size: int,
        buffer_capacity: int,
        epoch_duration: float,
        checkpoint_path: str | None = None,
    ) -> None:
        games = int(self_play_stats.get("games", 0))
        examples = int(self_play_stats.get("examples", 0))
        avg_moves = self_play_stats.get("avg_moves", 0.0)
        avg_dur = self_play_stats.get("avg_duration", 0.0)
        steps = int(train_stats.get("steps", 0))
        tl = train_stats.get("total_loss", 0.0)
        pl = train_stats.get("policy_loss", 0.0)
        vl = train_stats.get("value_loss", 0.0)
        lr = train_stats.get("lr", 0.0)
        pct = buffer_size / max(buffer_capacity, 1) * 100

        prefix = f"Epoch {epoch}/{num_epochs}"
        pad = " " * len(prefix)

        self.console.print(
            f"{prefix}  Self-play: {games:,} games, {examples:,} examples "
            f"({avg_moves:.1f} moves/game, {avg_dur:.1f}s/game)"
        )
        by_count = self_play_stats.get("by_player_count")
        if isinstance(by_count, dict) and by_count:
            self.console.print(f"{pad}  Net worth by count:")
            for raw_num_players, stats in sorted(by_count.items()):
                if not isinstance(stats, dict):
                    continue
                rank_nws = stats.get("rank_net_worths")
                if not isinstance(rank_nws, list) or not rank_nws:
                    continue
                rank_mins = stats.get("rank_net_worths_min")
                rank_maxs = stats.get("rank_net_worths_max")
                mins = rank_mins if isinstance(rank_mins, list) else None
                maxs = rank_maxs if isinstance(rank_maxs, list) else None
                games_value = stats.get("games")
                total_net_worth = stats.get("total_net_worth")
                games_for_count = (
                    games_value
                    if isinstance(games_value, (int, float))
                    else None
                )
                total_for_count = (
                    float(total_net_worth)
                    if isinstance(total_net_worth, (int, float))
                    else None
                )
                formatted = _format_count_net_worths(
                    int(raw_num_players),
                    rank_nws,
                    mins,
                    maxs,
                    games=games_for_count,
                    total_net_worth=total_for_count,
                )
                self.console.print(f"{pad}    {formatted}")
        else:
            rank_nws = self_play_stats.get("rank_net_worths")
            if isinstance(rank_nws, list) and rank_nws:
                rank_mins = self_play_stats.get("rank_net_worths_min")
                rank_maxs = self_play_stats.get("rank_net_worths_max")
                mins = rank_mins if isinstance(rank_mins, list) else None
                maxs = rank_maxs if isinstance(rank_maxs, list) else None
                self.console.print(
                    f"{pad}  Net worth: {_format_rank_net_worths(rank_nws, mins, maxs)}"
                )
        target_entropy = self_play_stats.get("policy_target_entropy", 0.0)
        target_top1 = self_play_stats.get("policy_target_top1_frac", 0.0)
        sample_entropy = self_play_stats.get("sample_policy_entropy", 0.0)
        sample_top1 = self_play_stats.get("sample_top1_frac", 0.0)
        if games > 0:
            policy_stats = _format_policy_stats(
                target_entropy,
                target_top1,
                sample_entropy,
                sample_top1,
            )
            self.console.print(f"{pad}  {policy_stats}")
        if steps > 0:
            th = train_stats.get("policy_target_entropy", 0.0)
            kl = train_stats.get("policy_kl", 0.0)
            self.console.print(
                f"{pad}  Training: {steps:,} steps, loss={tl:.3f} "
                f"(policy={pl:.3f} value={vl:.3f}) "
                f"target_H={th:.3f} policy_KL={kl:.3f} lr={lr:.2e}"
            )
            count_losses = _format_training_loss_by_count(train_stats)
            if count_losses:
                self.console.print(f"{pad}  Training by count: {count_losses}")
        self.console.print(
            f"{pad}  Buffer: {buffer_size:,}/{buffer_capacity:,} ({pct:.1f}%)  "
            f"Epoch time: {_format_duration(epoch_duration)}"
        )
        if checkpoint_path:
            self.console.print(f"{pad}  Checkpoint: {checkpoint_path}")

    def close(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None
        self.writer.flush()
        self.writer.close()
