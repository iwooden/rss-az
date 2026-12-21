"""AlphaZero training step with policy and value losses.

Dense unified-slot contract: batches carry compact int16 game states,
dense ``legal_mask`` + ``policy_target`` rows over the model's unified
logit space, canonical per-player ``value_target``, and a pure-reporting
``phase_id`` that the model never sees. The trainer materializes transformer
tokens and relation inputs (planes, or a flat game's records), or a packed
layout's one vector a state, from those compact states at training time. Replay
and model values both remain in canonical player order.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from games import RELATION_RECORD_WIDTH, get_game
from nn import get_model_input_spec
from nn.model_contract import FLAT_RELATION_RECORD_WIDTH, flatten_relation_records
from train.config import TrainingConfig
from train.replay_buffer import ReplayBuffer

_PHASE_SAMPLES = "policy_samples_"


def average_training_metrics(metrics: dict[str, list[float]]) -> dict[str, float]:
    """Average steps, weighting phase policy diagnostics by sampled rows.

    Empty phase buckets are absent from train_step, so the per-phase lists
    and their sample-count lists align even when a phase is rare. Phases come
    from the ``policy_samples_<phase>`` keys. ``grad_clipped`` averages to the
    share of steps clipped, and ``grad_norm_max`` is the steps' largest norm.
    """
    result = {key: sum(values) / len(values) for key, values in metrics.items()}
    if "grad_norm" in metrics:
        result["grad_norm_max"] = max(metrics["grad_norm"])
    for count_key, counts in metrics.items():
        if not count_key.startswith(_PHASE_SAMPLES):
            continue
        phase = count_key.removeprefix(_PHASE_SAMPLES)
        total = sum(counts)
        result[count_key] = total
        for metric in ("policy_loss", "policy_target_entropy", "policy_kl"):
            key = f"{metric}_{phase}"
            result[key] = sum(
                value * count for value, count in zip(metrics[key], counts, strict=True)
            ) / total
    return result


def policy_row_losses(
    policy_logits: torch.Tensor, policy_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's policy cross-entropy and target entropy over unified slots.

    Their difference is the row's KL(target || policy). ``policy_targets`` is
    zero on illegal slots, so only legal slots contribute; masked-to-``-1e9``
    illegal log-probs multiplied by zero targets vanish cleanly.
    """
    log_probs = F.log_softmax(policy_logits, dim=-1)
    cross_entropy = -(policy_targets * log_probs).sum(dim=-1)
    min_policy_target = torch.finfo(policy_targets.dtype).tiny
    target_log = torch.where(
        policy_targets > 0.0,
        torch.log(policy_targets.clamp_min(min_policy_target)),
        torch.zeros_like(policy_targets),
    )
    return cross_entropy, -(policy_targets * target_log).sum(dim=-1)


def value_row_sqerr(
    values: torch.Tensor, value_targets: torch.Tensor, player_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's squared value error summed over its real players, and the
    real-player mask.

    Mixed-count transformer batches carry padded value slots up to max_players;
    those slots are not game entities and should not contribute to gradients or
    the loss denominator. Single-count batches get an all-true mask because
    their sampled player_counts equal N.
    """
    player_ids = torch.arange(values.shape[1], device=values.device)
    value_mask = player_ids.unsqueeze(0) < player_counts.unsqueeze(1)
    value_sqerr = (values - value_targets).square()
    return value_sqerr.masked_fill(~value_mask, 0.0).sum(dim=1), value_mask


def aux_nw_row_sqerr(
    aux_nw: torch.Tensor, net_worths: torch.Tensor, player_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's squared auxiliary net-worth margin error summed over real
    players, and each row's valid real-player count (0 on legacy/invalid rows).

    A row is valid iff every real player has ``net_worth >= 0`` and the real
    players' mean net worth is positive. On valid rows the target is
    ``((nw - mean) / (0.25 * max(mean, 1))).clamp(-2, 2)``, zero-centered over
    real players and zeroed on padded slots.
    """
    player_ids = torch.arange(aux_nw.shape[1], device=aux_nw.device)
    real_mask = player_ids.unsqueeze(0) < player_counts.unsqueeze(1)
    nw_f = net_worths.to(aux_nw.dtype)
    real_f = real_mask.to(aux_nw.dtype)
    counts_f = player_counts.to(aux_nw.dtype).clamp_min(1.0)

    non_neg_real = (net_worths >= 0) | (~real_mask)
    nw_real = nw_f * real_f
    mean_nw = nw_real.sum(dim=1, keepdim=True) / counts_f.unsqueeze(1)
    valid_row = non_neg_real.all(dim=1) & (mean_nw.squeeze(1) > 0.0)

    denom = (0.25 * mean_nw).clamp_min(1.0)
    raw_target = ((nw_f - mean_nw) / denom).clamp(-2.0, 2.0) * real_f
    target_mean = raw_target.sum(dim=1, keepdim=True) / counts_f.unsqueeze(1)
    target = (raw_target - target_mean) * real_f

    valid_f = valid_row.to(aux_nw.dtype)
    sqerr = (aux_nw - target).square() * real_f
    return sqerr.sum(dim=1) * valid_f, counts_f * valid_f


def summarize_scores(
    cross_entropy: np.ndarray,
    target_entropy: np.ndarray,
    value_sqerr: np.ndarray,
    player_counts: np.ndarray,
    groups: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Value MSE over real player slots and mean policy KL, for each group of
    rows (boolean masks) that has any.

    A value's denominator is its group's real players, as ``train_step``'s; rows
    count uniformly, since a held-out row was never prioritized.
    """
    result: dict[str, dict[str, float]] = {}
    for name, rows in groups.items():
        count = int(rows.sum())
        if count == 0:
            continue
        result[name] = {
            "rows": count,
            "value_mse": float(value_sqerr[rows].sum() / player_counts[rows].astype(np.float64).sum()),
            "policy_kl": float((cross_entropy[rows].astype(np.float64) - target_entropy[rows]).mean()),
        }
    return result


class Trainer:
    """Handles optimizer, LR schedule, and training steps."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: TrainingConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        # Underlying models survive torch.compile wrapping via ``_orig_mod``;
        # diagnostics live on the wrapped module, not OptimizedModule.
        self._base_model = getattr(model, "_orig_mod", model)
        self.config = config
        self.device = device
        self._global_step = 0
        self._game = game = get_game(config)
        self._policy = game.policy

        spec = get_model_input_spec(config)
        self._layout_version = spec.layout_version
        self._input_shape = spec.input_shape  # tokens, or a packed layout's vector
        self._num_players = config.effective_max_players
        self._num_tokens = game.num_tokens(self._num_players)
        self._state_size = game.state_size(self._num_players)
        relation_format = game.relation_format_of(spec.layout_version)
        self._packed = relation_format == "none"
        self._flat_relations = relation_format == "flat"

        # Lazy pinned host + device scratch (see _ensure_scratch).
        self._scratch_cap: int = 0

        # Raw value-head outputs, before any zero-sum centering, captured by a
        # forward hook for drift/saturation diagnostics.
        self._raw_values: torch.Tensor | None = None
        value_head = getattr(self._base_model, "value_head", None)
        if isinstance(value_head, torch.nn.Module):
            value_head.register_forward_hook(self._capture_raw_values)

        # Training-only auxiliary dense net-worth margin head (opt-in).
        self._aux_nw_active = config.aux_nw_loss_weight > 0.0
        if self._aux_nw_active:
            if not isinstance(getattr(self._base_model, "aux_nw_head", None), torch.nn.Module):
                raise ValueError(
                    f"aux_nw_loss_weight is {config.aux_nw_loss_weight}, but "
                    f"{config.model_path or 'the model'} has no aux_nw_head to train"
                )
            setattr(self._base_model, "compute_aux_nw", True)
        self.last_aux_nw_mse: float | None = None
        self.last_aux_nw_scores: tuple[np.ndarray, np.ndarray] | None = None
        self._last_row_aux_nw: tuple[np.ndarray, np.ndarray] | None = None

        # --- Optimizer setup ---
        if config.optimizer == "muon":
            self._setup_muon(model, config)
        else:
            self._setup_adamw(model, config)

        # --- LR schedule (shared shape for all optimizers) ---
        decay_epochs = config.lr_decay_end_epoch or config.num_epochs
        lr_min_ratio = config.lr_min / config.learning_rate
        # With replay_ratio, steps vary by epoch and the schedule reads its
        # progress in epochs, which begin_epoch places: epochs finished, this
        # epoch's steps, and how many of them are done.
        self._epoch_schedule = config.replay_ratio > 0
        self._epoch = self._epoch_steps = self._epoch_step = 0

        def lr_lambda(step: int) -> float:
            steps_per_epoch = config.training_steps_per_epoch
            if self._epoch_schedule:
                # The step schedule's value at the same progress: the step
                # this would be had every epoch this one's steps.
                steps_per_epoch = max(self._epoch_steps, 1)
                step = self._epoch * steps_per_epoch + self._epoch_step
            total_steps = decay_epochs * steps_per_epoch
            warmup_steps = math.ceil(config.warmup_epochs * steps_per_epoch)
            if step < warmup_steps:
                return (step + 1) / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            progress = min(progress, 1.0)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return lr_min_ratio + (1.0 - lr_min_ratio) * cosine_decay

        self._lr_lambda = lr_lambda
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda
        )
        if self._aux_optimizer is not None:
            self._aux_scheduler: torch.optim.lr_scheduler.LRScheduler | None = (
                torch.optim.lr_scheduler.LambdaLR(self._aux_optimizer, lr_lambda)
            )
        else:
            self._aux_scheduler = None

    def begin_epoch(self, epoch: int, steps: int) -> None:
        """Place the epoch-based LR schedule (``replay_ratio``) at the start of
        an epoch that trains ``steps`` steps, ``epoch`` epochs having finished,
        trained or not. Progress is ``epoch`` plus the share of ``steps`` done,
        so the rate depends on nothing a resume lacks. The step schedule counts
        optimizer steps and ignores this.
        """
        if not self._epoch_schedule:
            return
        self._epoch, self._epoch_steps, self._epoch_step = epoch, steps, 0
        factor = self._lr_lambda(0)
        for scheduler in (self.scheduler, self._aux_scheduler):
            if scheduler is not None:
                for group, base_lr in zip(scheduler.optimizer.param_groups, scheduler.base_lrs):
                    group["lr"] = base_lr * factor

    @staticmethod
    def _is_value_head_module(module_name: str) -> bool:
        """Whether ``module_name`` belongs to the model's ``value_head``."""
        clean = module_name.removeprefix("_orig_mod.")
        return clean == "value_head" or clean.startswith("value_head.")

    def _setup_adamw(
        self, model: torch.nn.Module, config: TrainingConfig
    ) -> None:
        """Standard AdamW with decay/no-decay param groups (and optional
        separate ``value_head`` LR groups)."""
        scale = float(config.value_head_lr_scale)
        split_vh = scale != 1.0
        decay_params: list[torch.nn.Parameter] = []
        no_decay_params: list[torch.nn.Parameter] = []
        vh_decay_params: list[torch.nn.Parameter] = []
        vh_no_decay_params: list[torch.nn.Parameter] = []
        for module_name, module in model.named_modules():
            in_vh = split_vh and self._is_value_head_module(module_name)
            for pname, param in module.named_parameters(recurse=False):
                if not param.requires_grad:
                    continue
                no_weight_decay = (
                    isinstance(
                        module,
                        (
                            torch.nn.Embedding,
                            torch.nn.LayerNorm,
                            torch.nn.RMSNorm,
                        ),
                    )
                    or pname == "bias"
                    or pname.endswith("embeds")
                    or pname in ("relation_bias_mult", "relation_gains")
                    or (module_name.endswith("phase_mod") and pname == "weight")
                )
                if in_vh:
                    if no_weight_decay:
                        vh_no_decay_params.append(param)
                    else:
                        vh_decay_params.append(param)
                elif no_weight_decay:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
        groups: list[dict[str, Any]] = [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        if split_vh:
            value_lr = config.learning_rate * scale
            if vh_decay_params:
                groups.append({
                    "params": vh_decay_params,
                    "weight_decay": config.weight_decay,
                    "lr": value_lr,
                })
            if vh_no_decay_params:
                groups.append({
                    "params": vh_no_decay_params,
                    "weight_decay": 0.0,
                    "lr": value_lr,
                })
        self.optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            groups, lr=config.learning_rate,
        )
        self._aux_optimizer: torch.optim.Optimizer | None = None

    def _setup_muon(
        self, model: torch.nn.Module, config: TrainingConfig
    ) -> None:
        """Muon for 2D hidden-layer weights, auxiliary AdamW for other params.

        Uses adjust_lr_fn="match_rms_adamw" (Moonshot) so Muon reuses
        the same LR and weight decay as AdamW — no separate tuning needed.
        When ``config.value_head_lr_scale != 1.0``, ``value_head`` parameters
        get their own Muon / AdamW param groups with scaled LR.
        """
        # Input projections read raw features and output layers emit logits
        # or values; several are rank-1, where orthogonalization only rescales.
        # Muon's scope is hidden layers, so these go to AdamW with decay.
        input_output_layers: Any = getattr(self._base_model, "input_output_layers", None)
        if input_output_layers is None:
            raise TypeError("Muon requires the model to define input_output_layers()")
        io_layer_ids = {id(layer) for layer in input_output_layers()}
        scale = float(config.value_head_lr_scale)
        split_vh = scale != 1.0
        muon_params: list[torch.nn.Parameter] = []
        vh_muon_params: list[torch.nn.Parameter] = []
        adam_decay: list[torch.nn.Parameter] = []
        adam_no_decay: list[torch.nn.Parameter] = []
        vh_adam_decay: list[torch.nn.Parameter] = []
        vh_adam_no_decay: list[torch.nn.Parameter] = []
        for module_name, module in model.named_modules():
            in_vh = split_vh and self._is_value_head_module(module_name)
            for pname, param in module.named_parameters(recurse=False):
                if not param.requires_grad:
                    continue
                is_norm = isinstance(module, (torch.nn.LayerNorm, torch.nn.RMSNorm))
                is_embedding = (
                    isinstance(module, torch.nn.Embedding)
                    or pname.endswith("embeds")
                )
                no_weight_decay = (
                    is_norm
                    or is_embedding
                    or pname == "bias"
                    or pname in ("relation_bias_mult", "relation_gains")
                    or (module_name.endswith("phase_mod") and pname == "weight")
                )
                # Muon only supports 2D matrix params. Stacked (3D+) tensors —
                # e.g. the per-offset ACQ bilinear factors — go to AdamW decay:
                # Newton-Schulz orthogonalization across the stack axis isn't
                # what Muon means by "matrix." Embedding/anchor tables are
                # also kept on AdamW per Muon's intended hidden-layer scope.
                if (
                    param.ndim == 2
                    and not no_weight_decay
                    and id(module) not in io_layer_ids
                ):
                    if in_vh:
                        vh_muon_params.append(param)
                    else:
                        muon_params.append(param)
                elif no_weight_decay:
                    if in_vh:
                        vh_adam_no_decay.append(param)
                    else:
                        adam_no_decay.append(param)
                else:
                    if in_vh:
                        vh_adam_decay.append(param)
                    else:
                        adam_decay.append(param)

        value_lr = config.learning_rate * scale
        if not split_vh:
            self.optimizer = torch.optim.Muon(
                muon_params,
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                adjust_lr_fn="match_rms_adamw",
            )
        else:
            muon_groups: list[dict[str, Any]] = []
            if muon_params:
                muon_groups.append({
                    "params": muon_params,
                    "weight_decay": config.weight_decay,
                    "lr": config.learning_rate,
                })
            if vh_muon_params:
                muon_groups.append({
                    "params": vh_muon_params,
                    "weight_decay": config.weight_decay,
                    "lr": value_lr,
                })
            self.optimizer = torch.optim.Muon(
                muon_groups,
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                adjust_lr_fn="match_rms_adamw",
            )

        aux_groups: list[dict[str, Any]] = []
        if adam_decay:
            aux_groups.append({
                "params": adam_decay, "weight_decay": config.weight_decay,
            })
        if adam_no_decay:
            aux_groups.append({
                "params": adam_no_decay, "weight_decay": 0.0,
            })
        if vh_adam_decay:
            aux_groups.append({
                "params": vh_adam_decay,
                "weight_decay": config.weight_decay,
                "lr": value_lr,
            })
        if vh_adam_no_decay:
            aux_groups.append({
                "params": vh_adam_no_decay,
                "weight_decay": 0.0,
                "lr": value_lr,
            })
        self._aux_optimizer = (
            torch.optim.AdamW(aux_groups, lr=config.learning_rate)
            if aux_groups else None
        )

    def _ensure_scratch(self, n: int) -> None:
        """Grow preallocated pinned-host + device scratch to fit ``n`` rows.

        Grows in powers of two so steady-state shrinks don't realloc. On
        CUDA, host tensors are pinned so ``.copy_(non_blocking=True)``
        genuinely async-ships. On CPU, device tensors alias the host
        tensors and no H→D copy is needed.

        ``phase_ids`` widens to ``torch.long`` for ``index_add_`` on the
        TB bucketing path; it never enters the model graph.

        ``_tok_h`` and ``_tok_d`` hold the model inputs: token rows, or a
        packed layout's vectors. ``_rel_h`` and ``_rel_d`` hold planes, or for
        a flat game up to ``n * max_relation_edges`` flat rows, of which the
        forward gets the first N; a packed layout has none.
        """
        if n <= self._scratch_cap:
            return
        cap = max(n, max(self._scratch_cap * 2, 1))
        pm = self.device.type == "cuda"
        nt = self._num_tokens
        input_shape = (cap, *self._input_shape)
        u_dim = self._policy.unified_dim
        N = self._num_players
        if self._flat_relations:
            edges = self._game.max_relation_edges
            rel_shape: tuple[int, ...] = (cap * edges, FLAT_RELATION_RECORD_WIDTH)
            rel_dtype = torch.int16
            # Padded records: CPU-only (consumed by the flatten), never shipped.
            self._records_np = np.empty(
                (cap, edges, RELATION_RECORD_WIDTH), dtype=np.uint8,
            )
        elif self._packed:
            rel_shape = (0,)  # no relations
            rel_dtype = torch.uint8
        else:
            rel_shape = (cap, self._game.num_relations, nt, nt)
            rel_dtype = torch.uint8

        # Raw states: CPU-only (consumed by the input fill), never shipped.
        self._states_np = np.empty((cap, self._state_size), dtype=np.int16)

        # Pinned host (on CUDA). Exposed as numpy for buffer fills.
        self._tok_h = torch.empty(
            input_shape, dtype=torch.float32, pin_memory=pm,
        )
        self._tok_h_np = self._tok_h.numpy()
        self._rel_h = torch.empty(rel_shape, dtype=rel_dtype, pin_memory=pm)
        self._rel_h_np = self._rel_h.numpy()
        self._phase_h = torch.empty(cap, dtype=torch.long, pin_memory=pm)
        self._phase_h_np = self._phase_h.numpy()
        self._pc_h = torch.empty(cap, dtype=torch.uint8, pin_memory=pm)
        self._pc_h_np = self._pc_h.numpy()
        self._mask_h = torch.empty((cap, u_dim), dtype=torch.uint8, pin_memory=pm)
        self._mask_h_np = self._mask_h.numpy()
        self._pt_h = torch.empty((cap, u_dim), dtype=torch.float32, pin_memory=pm)
        self._pt_h_np = self._pt_h.numpy()
        self._vt_h = torch.empty((cap, N), dtype=torch.float32, pin_memory=pm)
        self._vt_h_np = self._vt_h.numpy()
        self._w_h = torch.empty(cap, dtype=torch.float32, pin_memory=pm)
        self._w_h_np = self._w_h.numpy()
        if self._aux_nw_active:
            self._nw_h = torch.empty((cap, N), dtype=torch.int32, pin_memory=pm)
            self._nw_h_np = self._nw_h.numpy()

        if pm:
            self._tok_d = torch.empty(
                input_shape, dtype=torch.float32, device=self.device,
            )
            self._rel_d = torch.empty(rel_shape, dtype=rel_dtype, device=self.device)
            self._phase_d = torch.empty(cap, dtype=torch.long, device=self.device)
            self._pc_d = torch.empty(cap, dtype=torch.uint8, device=self.device)
            self._mask_d = torch.empty(
                (cap, u_dim), dtype=torch.uint8, device=self.device,
            )
            self._pt_d = torch.empty(
                (cap, u_dim), dtype=torch.float32, device=self.device,
            )
            self._vt_d = torch.empty((cap, N), dtype=torch.float32, device=self.device)
            self._w_d = torch.empty(cap, dtype=torch.float32, device=self.device)
            if self._aux_nw_active:
                self._nw_d = torch.empty(
                    (cap, N), dtype=torch.int32, device=self.device,
                )
        else:
            self._tok_d = self._tok_h
            self._rel_d = self._rel_h
            self._phase_d = self._phase_h
            self._pc_d = self._pc_h
            self._mask_d = self._mask_h
            self._pt_d = self._pt_h
            self._vt_d = self._vt_h
            self._w_d = self._w_h
            if self._aux_nw_active:
                self._nw_d = self._nw_h

        self._scratch_cap = cap

    def _h2d(self, n: int, relation_rows: int) -> None:
        """Async copy pinned host scratch [:n] into device scratch [:n], and
        ``relation_rows`` rows of relations.

        No-op on CPU (host and device scratch alias the same tensors).
        """
        if self.device.type != "cuda":
            return
        self._tok_d[:n].copy_(self._tok_h[:n], non_blocking=True)
        self._rel_d[:relation_rows].copy_(self._rel_h[:relation_rows], non_blocking=True)
        self._phase_d[:n].copy_(self._phase_h[:n], non_blocking=True)
        self._pc_d[:n].copy_(self._pc_h[:n], non_blocking=True)
        self._mask_d[:n].copy_(self._mask_h[:n], non_blocking=True)
        self._pt_d[:n].copy_(self._pt_h[:n], non_blocking=True)
        self._vt_d[:n].copy_(self._vt_h[:n], non_blocking=True)
        self._w_d[:n].copy_(self._w_h[:n], non_blocking=True)
        if self._aux_nw_active:
            self._nw_d[:n].copy_(self._nw_h[:n], non_blocking=True)

    def _fill_token_batch(self, n: int) -> None:
        """Fill ``_tok_h_np[:n]`` from ``_states_np[:n]`` via the batched
        Cython entry: tokens, or a packed layout's vectors. One Python dispatch
        for the whole batch, with a shared rebindable scratch state, which
        fills rows without the GIL (but for a few decisions of 1889's layout 3).
        """
        fill = self._game.fill_inputs_batch if self._packed else self._game.fill_tokens_batch
        assert fill is not None
        fill(
            [self._states_np[i] for i in range(n)],
            self._tok_h_np[:n],
            max_players=self._num_players,
            layout_version=self._layout_version,
        )

    def _ship_inputs(self, n: int) -> int:
        """Build the model inputs of the raw scratch's first ``n`` rows and
        start their H→D copies (an aliased no-op on CPU). Returns the row count
        of the relations the forward takes, 0 for a packed layout."""
        self._fill_token_batch(n)
        relation_rows = 0 if self._packed else n
        if self._flat_relations:
            flat = flatten_relation_records(self._records_np[:n])
            relation_rows = len(flat)
            self._rel_h_np[:relation_rows] = flat
        self._h2d(n, relation_rows)
        return relation_rows

    def _forward(
        self, n: int, legal_masks: torch.Tensor, relation_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The model on device scratch [:n]: ``(inputs, legal_mask)`` for a
        packed layout, else with the first ``relation_rows`` relations."""
        if self._packed:
            return self.model(self._tok_d[:n], legal_masks)
        return self.model(self._tok_d[:n], legal_masks, self._rel_d[:relation_rows])

    def _pass_action_logit_abs(
        self,
        policy_logits: torch.Tensor,
        legal_masks: torch.Tensor,
        phase_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return optional pass/action logit-scale diagnostics."""
        diagnostic = getattr(self._base_model, "pass_action_logit_abs", None)
        if callable(diagnostic):
            result = diagnostic(policy_logits, legal_masks, phase_ids)
            if not isinstance(result, torch.Tensor):
                raise TypeError("pass_action_logit_abs must return a Tensor")
            return result
        return policy_logits.new_zeros(2 * len(self._policy.phases_with_pass_slot))

    def _capture_raw_values(
        self, module: torch.nn.Module, inputs: Any, output: torch.Tensor,
    ) -> None:
        self._raw_values = output.detach()

    def _raw_value_stats(
        self, raw: torch.Tensor, value_mask: torch.Tensor, player_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Return (mean, mean |.|) of each row's raw mean over real players,
        and the share of real-player raw outputs beyond ±0.99.

        Zero-sum centering leaves the raw common level unconstrained by the
        loss; if it drifts, players saturate where tanh passes no gradient.
        """
        raw = raw.reshape(value_mask.shape).float()
        real = value_mask.to(raw.dtype)
        row_mean = (raw * real).sum(dim=1) / player_counts.to(raw.dtype)
        saturated = ((raw.abs() > 0.99) & value_mask).to(raw.dtype).sum() / real.sum()
        return torch.stack([row_mean.mean(), row_mean.abs().mean(), saturated])

    def train_step(
        self,
        buffer: ReplayBuffer,
        batch_size: int,
        rng: np.random.Generator,
    ) -> dict[str, float]:
        """Sample a batch from ``buffer`` and execute one training step.

        Samples directly into the trainer's pinned host scratch so the
        subsequent H→D copies are genuinely async (non_blocking=True
        silently degrades to a blocking copy on pageable source memory).
        Grows scratch on first call / when ``batch_size`` increases.

        Returns:
            dict with ``policy_loss``, ``value_loss``, ``total_loss`` as
            floats, ``policy_target_entropy`` / ``policy_loss_residual`` for
            policy-fit diagnostics, ``policy_loss_<phase>`` per decision
            phase bucket, ``policy_loss_<Np>`` / ``value_loss_<Np>`` per
            player-count bucket present in the batch, and ``value_raw_mean``,
            ``value_raw_mean_abs``, ``value_raw_saturated`` for models with a
            ``value_head`` (see ``_raw_value_stats``). With ``grad_clip``,
            ``grad_norm`` is the gradients' total norm before clipping and
            ``grad_clipped`` 1.0 when it exceeded the limit, else 0.0.

            With prioritized replay, the policy gradient uses the batch as
            sampled, while the value loss and every reported loss average
            rows by their importance weights, estimating uniform-sampling
            values. ``policy_kl_sampled`` then reports the unweighted KL the
            policy actually trained on.
        """
        if self._epoch_schedule and self._epoch_step >= self._epoch_steps:
            raise RuntimeError(
                "replay_ratio: the LR schedule reads progress in epochs, so "
                "begin_epoch(epoch, steps) must come before each epoch's steps "
                f"(step {self._epoch_step} of {self._epoch_steps})"
            )
        self._ensure_scratch(batch_size)
        B = batch_size

        # Fill pinned host scratch directly from the replay buffer.
        buffer.sample_into(
            B, rng,
            self._states_np[:B],
            self._phase_h_np[:B],
            self._mask_h_np[:B],
            self._pt_h_np[:B],
            self._vt_h_np[:B],
            relations_out=(
                None if self._packed
                else (self._records_np if self._flat_relations else self._rel_h_np)[:B]
            ),
            player_counts_out=self._pc_h_np[:B],
            is_weights_out=self._w_h_np[:B],
            net_worths_out=(self._nw_h_np[:B] if self._aux_nw_active else None),
        )

        # NaN in any training target is a self-play inference bug —
        # fail loudly before it corrupts gradients.
        for name, arr in (
            ("policy_targets", self._pt_h_np[:B]),
            ("value_targets", self._vt_h_np[:B]),
        ):
            if np.isnan(arr).any():
                raise RuntimeError(
                    f"NaN in sampled '{name}' at step {self._global_step}"
                )

        relation_rows = self._ship_inputs(B)

        phase_ids = self._phase_d[:B]
        legal_masks = self._mask_d[:B].to(torch.bool)
        player_counts = self._pc_d[:B]
        policy_targets = self._pt_d[:B]
        value_targets = self._vt_d[:B]
        is_weights = self._w_d[:B]

        # Per-phase row counts: needed only to filter empty buckets out of
        # the host-side per-phase loss report. Numpy nonzero on the already-
        # filled host slice; no GPU sync.
        policy = self._policy
        num_phases = policy.num_phases
        phase_view = self._phase_h_np[:B]
        phase_counts: list[int] = [
            int((phase_view == _p).sum()) for _p in range(num_phases)
        ]
        player_count_view = self._pc_h_np[:B]
        player_count_values = range(3, self._num_players + 1)
        player_count_counts: list[int] = [
            int((player_count_view == n).sum()) for n in player_count_values
        ]

        # --- Forward: dense (B, unified_dim) logits + (B, N) values ---
        # The model returns logits with illegal slots already masked to
        # -1e9 via ``legal_masks``, so log_softmax normalizes over the
        # legal set only (illegal log-probs are ~-∞ × 0 = 0 in the loss).
        self._raw_values = None
        if self._aux_nw_active:
            setattr(self._base_model, "_last_aux_nw", None)
        policy_logits, values = self._forward(B, legal_masks, relation_rows)
        raw_values = self._raw_values

        # Policy loss: dense cross-entropy over the unified slot space.
        per_example_policy_loss, per_example_target_entropy = policy_row_losses(
            policy_logits, policy_targets,
        )
        policy_loss = per_example_policy_loss.mean()
        policy_kl_sampled = policy_loss - per_example_target_entropy.mean()
        # Reported policy losses are importance-weighted row averages, which
        # estimate uniform-sampling values (plain means without prioritization).
        weight_sum = is_weights.sum()
        reported_policy_loss = (
            is_weights * per_example_policy_loss
        ).sum() / weight_sum
        policy_target_entropy = (
            is_weights * per_example_target_entropy
        ).sum() / weight_sum
        policy_loss_residual = reported_policy_loss - policy_target_entropy

        # Value loss: mean squared error over real players only. Rows are
        # importance-weighted, so prioritized replay doesn't bias the value fit.
        per_example_value_sqerr_sums, value_mask = value_row_sqerr(
            values, value_targets, player_counts,
        )
        value_dtype = per_example_value_sqerr_sums.dtype
        weighted_players = is_weights * player_counts.to(value_dtype)
        value_loss = (
            (is_weights * per_example_value_sqerr_sums).sum()
            / weighted_players.sum()
        )
        raw_value_stats = (
            self._raw_value_stats(raw_values, value_mask, player_counts)
            if raw_values is not None
            else per_example_value_sqerr_sums.new_zeros(0)
        )

        # Combined loss
        total_loss = (
            self.config.policy_loss_weight * policy_loss
            + self.config.value_loss_weight * value_loss
        )
        reported_total_loss = (
            self.config.policy_loss_weight * reported_policy_loss
            + self.config.value_loss_weight * value_loss
        )

        aux_nw_loss: torch.Tensor | None = None
        if self._aux_nw_active:
            aux_nw_pred: torch.Tensor | None = getattr(
                self._base_model, "_last_aux_nw", None,
            )
            if aux_nw_pred is not None:
                aux_sqerr, aux_valid_players = aux_nw_row_sqerr(
                    aux_nw_pred, self._nw_d[:B], player_counts,
                )
                valid_denom = (is_weights * aux_valid_players).sum()
                aux_nw_loss = torch.where(
                    valid_denom > 0.0,
                    (is_weights * aux_sqerr).sum() / valid_denom.clamp_min(1e-12),
                    aux_sqerr.sum() * 0.0,
                )
                total_loss = total_loss + self.config.aux_nw_loss_weight * aux_nw_loss
                reported_total_loss = (
                    reported_total_loss + self.config.aux_nw_loss_weight * aux_nw_loss
                )

        # Per-phase policy loss: scatter-add weighted rows into a
        # (num_phases,) bucket tensor using phase_ids as the index. Single
        # fused op replaces the per-phase index_select + mean loop; empty
        # buckets stay zero and are filtered out on the host side using
        # phase_counts.
        row_weights = is_weights.detach()
        per_phase = per_example_policy_loss.detach() * row_weights
        device = per_phase.device
        per_phase_sums = torch.zeros(num_phases, device=device, dtype=per_phase.dtype)
        per_phase_sums.index_add_(0, phase_ids, per_phase)
        per_phase_counts = torch.zeros(num_phases, device=device, dtype=per_phase.dtype)
        per_phase_counts.index_add_(0, phase_ids, row_weights)
        # Empty buckets divide 0 / 1 = 0 — same placeholder behavior the
        # old per-phase mean loop produced, and the host filter drops them.
        per_phase_means = per_phase_sums / per_phase_counts.clamp(min=1e-12)
        per_phase_entropy_sums = torch.zeros_like(per_phase_sums)
        per_phase_entropy_sums.index_add_(
            0, phase_ids, per_example_target_entropy.detach() * row_weights,
        )
        per_phase_entropy_means = (
            per_phase_entropy_sums / per_phase_counts.clamp(min=1e-12)
        )

        # Per-player-count policy/value losses. Policy buckets average rows;
        # value buckets average over real player slots, matching value_loss.
        count_bucket_count = self._num_players - 2
        count_bucket_ids = player_counts.to(torch.long) - 3
        per_count_policy_sums = torch.zeros(
            count_bucket_count, device=device, dtype=per_phase.dtype,
        )
        per_count_policy_sums.index_add_(0, count_bucket_ids, per_phase)
        per_count_row_counts = torch.zeros(
            count_bucket_count, device=device, dtype=per_phase.dtype,
        )
        per_count_row_counts.index_add_(0, count_bucket_ids, row_weights)
        per_count_policy_means = (
            per_count_policy_sums / per_count_row_counts.clamp(min=1e-12)
        )

        per_count_value_sums = torch.zeros(
            count_bucket_count, device=device, dtype=value_dtype,
        )
        per_count_value_sums.index_add_(
            0, count_bucket_ids,
            per_example_value_sqerr_sums.detach() * row_weights,
        )
        per_count_value_denoms = torch.zeros(
            count_bucket_count, device=device, dtype=value_dtype,
        )
        per_count_value_denoms.index_add_(
            0, count_bucket_ids, weighted_players.detach(),
        )
        per_count_value_means = (
            per_count_value_sums / per_count_value_denoms.clamp(min=1e-12)
        )

        # Pack every scalar we want to read back into one tensor so the
        # host read is a single H←D sync instead of separate .item() calls.
        # Order: policy_loss, value_loss, total_loss, target_entropy,
        # policy_loss_residual, policy_kl_sampled, *per-phase, *pass-stats,
        # *count policy, *count value, *raw value stats, *per-phase target
        # entropy, raw_total_loss, raw_policy_loss[, grad_norm].
        # ``pass_stats`` carries (pass_abs, action_abs) interleaved over the
        # phases in policy.phases_with_pass_slot — used to detect logit-scale drift
        # between the Linear(d, 1) pass heads and the q·k/√dp scored logits.
        pass_stats = self._pass_action_logit_abs(
            policy_logits, legal_masks, phase_ids,
        )
        tail_scalars = [total_loss.detach(), policy_loss.detach()]
        if aux_nw_loss is not None:
            tail_scalars.append(aux_nw_loss.detach())
        all_scalars = torch.cat([
            torch.stack([
                reported_policy_loss.detach(), value_loss.detach(),
                reported_total_loss.detach(), policy_target_entropy.detach(),
                policy_loss_residual.detach(), policy_kl_sampled.detach(),
            ]),
            per_phase_means,
            pass_stats,
            per_count_policy_means,
            per_count_value_means,
            raw_value_stats.to(per_count_value_means.dtype),
            per_phase_entropy_means,
            torch.stack(tail_scalars),
        ])

        # Backward + optimize
        self.optimizer.zero_grad()
        if self._aux_optimizer is not None:
            self._aux_optimizer.zero_grad()

        total_loss.backward()

        if self.config.grad_clip > 0:
            # The total norm before clipping, read back with the losses.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip,
            )
            all_scalars = torch.cat([all_scalars, grad_norm.reshape(1).to(all_scalars.dtype)])

        self.optimizer.step()
        self._epoch_step += 1
        self.scheduler.step()
        if self._aux_optimizer is not None:
            self._aux_optimizer.step()
        if self._aux_scheduler is not None:
            self._aux_scheduler.step()

        # Single H←D sync for all scalars (including the NaN guard, avoiding a
        # mid-step GPU sync between forward and backward).
        scalars = all_scalars.tolist()
        grad_norm_value = scalars.pop() if self.config.grad_clip > 0 else None
        aux_nw_loss_value = scalars.pop() if aux_nw_loss is not None else None
        raw_policy_loss = scalars.pop()
        raw_total_loss = scalars.pop()
        if math.isnan(raw_total_loss):
            raise RuntimeError(
                f"NaN loss at step {self._global_step}: "
                f"policy={raw_policy_loss}, value={scalars[1]}"
            )
        self._global_step += 1
        result: dict[str, float] = {
            "policy_loss": scalars[0],
            "value_loss": scalars[1],
            "total_loss": scalars[2],
            "policy_target_entropy": scalars[3],
            "policy_loss_residual": scalars[4],
            "policy_kl": scalars[4],
        }
        if self.config.replay_priority_fraction > 0.0:
            result["policy_kl_sampled"] = scalars[5]
        for phase_idx, name in enumerate(policy.phase_names):
            if phase_counts[phase_idx] > 0:
                result[f"policy_loss_{name}"] = scalars[6 + phase_idx]
                entropy = scalars[-num_phases + phase_idx]
                result[f"policy_target_entropy_{name}"] = entropy
                result[f"policy_kl_{name}"] = scalars[6 + phase_idx] - entropy
                result[f"{_PHASE_SAMPLES}{name}"] = float(phase_counts[phase_idx])

        pass_stats_offset = 6 + num_phases
        for i, phase_idx in enumerate(policy.phases_with_pass_slot):
            if phase_counts[phase_idx] == 0:
                continue
            name = policy.phase_names[phase_idx]
            result[f"pass_logit_abs_{name}"] = scalars[pass_stats_offset + 2 * i]
            result[f"action_logit_abs_{name}"] = scalars[pass_stats_offset + 2 * i + 1]

        count_stats_offset = pass_stats_offset + len(pass_stats)
        for bucket_idx, num_players in enumerate(player_count_values):
            if player_count_counts[bucket_idx] == 0:
                continue
            result[f"policy_loss_{num_players}p"] = scalars[
                count_stats_offset + bucket_idx
            ]
            result[f"value_loss_{num_players}p"] = scalars[
                count_stats_offset + count_bucket_count + bucket_idx
            ]

        if raw_values is not None:
            raw_offset = count_stats_offset + 2 * count_bucket_count
            result["value_raw_mean"] = scalars[raw_offset]
            result["value_raw_mean_abs"] = scalars[raw_offset + 1]
            result["value_raw_saturated"] = scalars[raw_offset + 2]

        if aux_nw_loss_value is not None:
            result["aux_nw_loss"] = aux_nw_loss_value

        if grad_norm_value is not None:
            result["grad_norm"] = grad_norm_value
            result["grad_clipped"] = float(grad_norm_value > self.config.grad_clip)
        return result

    @torch.no_grad()
    def score_rows(
        self,
        states: np.ndarray,
        legal_masks: np.ndarray,
        policy_targets: np.ndarray,
        value_targets: np.ndarray,
        player_counts: np.ndarray,
        *,
        net_worths: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each row's policy cross-entropy, target entropy, and squared value
        error summed over real players, by ``train_step``'s input path and loss
        functions, with no update. The caller sets the model's mode.

        ``value_targets`` are padded to the buffer's max_players. When the
        auxiliary net-worth head is active and ``net_worths`` are supplied,
        per-row auxiliary squared error and valid player counts are saved in
        ``_last_row_aux_nw`` for ``score_batches``.
        """
        B = len(states)
        self._ensure_scratch(B)
        self._states_np[:B] = states
        rows = [self._states_np[i] for i in range(B)]
        if self._flat_relations:
            self._game.fill_relations_sparse_batch(
                rows, self._records_np[:B], max_players=self._num_players,
            )
        elif not self._packed:
            self._game.fill_relations_dense_batch(
                rows, self._rel_h_np[:B], max_players=self._num_players,
            )
        self._mask_h_np[:B] = legal_masks
        self._pt_h_np[:B] = policy_targets
        self._vt_h_np[:B] = value_targets
        self._pc_h_np[:B] = player_counts
        if self._aux_nw_active and net_worths is not None:
            self._nw_h_np[:B] = net_worths
            setattr(self._base_model, "_last_aux_nw", None)
        relation_rows = self._ship_inputs(B)
        policy_logits, values = self._forward(B, self._mask_d[:B].to(torch.bool), relation_rows)
        cross_entropy, target_entropy = policy_row_losses(policy_logits, self._pt_d[:B])
        value_sqerr, _ = value_row_sqerr(values, self._vt_d[:B], self._pc_d[:B])
        self._last_row_aux_nw = None
        if self._aux_nw_active and net_worths is not None:
            aux_nw_pred: torch.Tensor | None = getattr(
                self._base_model, "_last_aux_nw", None,
            )
            if aux_nw_pred is not None:
                aux_sqerr, aux_valid = aux_nw_row_sqerr(
                    aux_nw_pred, self._nw_d[:B], self._pc_d[:B],
                )
                self._last_row_aux_nw = (
                    aux_sqerr.cpu().numpy(),
                    aux_valid.cpu().numpy(),
                )
        return (
            cross_entropy.cpu().numpy(),
            target_entropy.cpu().numpy(),
            value_sqerr.cpu().numpy(),
        )

    def score_batches(
        self, batches: Iterable[dict[str, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``score_rows`` over ``batches`` of rows, keyed as the replay
        buffer's columns, in eval mode; the model's mode is restored after.
        Returns every row's policy cross-entropy, target entropy, and squared
        value error summed over real players, in order. When the auxiliary
        net-worth head is active and batches carry ``net_worths``, also
        populates ``last_aux_nw_mse`` and ``last_aux_nw_scores``."""
        was_training = self.model.training
        self.model.eval()
        self.last_aux_nw_mse = None
        self.last_aux_nw_scores = None
        aux_parts: list[tuple[np.ndarray, np.ndarray]] = []
        scores: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        try:
            for rows in batches:
                if self._aux_nw_active and "net_worths" in rows:
                    scores.append(self.score_rows(
                        rows["states"], rows["legal_masks"], rows["policy_targets"],
                        rows["value_targets"], rows["player_counts"],
                        net_worths=rows["net_worths"],
                    ))
                    if self._last_row_aux_nw is not None:
                        aux_parts.append(self._last_row_aux_nw)
                else:
                    scores.append(self.score_rows(
                        rows["states"], rows["legal_masks"], rows["policy_targets"],
                        rows["value_targets"], rows["player_counts"],
                    ))
        finally:
            self.model.train(was_training)
        if aux_parts:
            aux_sqerr, aux_valid = (np.concatenate(part) for part in zip(*aux_parts))
            self.last_aux_nw_scores = (aux_sqerr, aux_valid)
            denom = float(aux_valid.sum())
            self.last_aux_nw_mse = float(aux_sqerr.sum() / denom) if denom > 0.0 else 0.0
        cross_entropy, target_entropy, value_sqerr = (np.concatenate(part) for part in zip(*scores))
        return cross_entropy, target_entropy, value_sqerr

    @property
    def global_step(self) -> int:
        return self._global_step

    @property
    def lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    @property
    def aux_lr(self) -> float | None:
        if self._aux_optimizer is not None:
            return self._aux_optimizer.param_groups[0]["lr"]
        return None

    def state_dict(self) -> dict[str, Any]:
        """Return state for checkpointing."""
        state: dict[str, Any] = {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "global_step": self._global_step,
        }
        if self._aux_optimizer is not None:
            state["aux_optimizer"] = self._aux_optimizer.state_dict()
        if self._aux_scheduler is not None:
            state["aux_scheduler"] = self._aux_scheduler.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore from checkpoint.  Tolerates missing or mismatched
        optimizer/scheduler (e.g. after optimizer type change) — they
        just start fresh with a warning."""
        if "optimizer" in state:
            try:
                self.optimizer.load_state_dict(state["optimizer"])  # type: ignore[arg-type]
            except (ValueError, KeyError):
                warnings.warn(
                    "Could not restore optimizer state (optimizer type may have "
                    "changed). Starting optimizer from scratch."
                )
        if "scheduler" in state:
            try:
                self.scheduler.load_state_dict(state["scheduler"])  # type: ignore[arg-type]
            except (ValueError, KeyError):
                warnings.warn(
                    "Could not restore scheduler state. "
                    "Starting scheduler from scratch."
                )
        if self._aux_optimizer is not None and "aux_optimizer" in state:
            try:
                self._aux_optimizer.load_state_dict(state["aux_optimizer"])  # type: ignore[arg-type]
            except (ValueError, KeyError):
                warnings.warn(
                    "Could not restore aux optimizer state. "
                    "Starting aux optimizer from scratch."
                )
        if self._aux_scheduler is not None and "aux_scheduler" in state:
            try:
                self._aux_scheduler.load_state_dict(state["aux_scheduler"])  # type: ignore[arg-type]
            except (ValueError, KeyError):
                warnings.warn(
                    "Could not restore aux scheduler state. "
                    "Starting aux scheduler from scratch."
                )
        assert isinstance(state["global_step"], int)
        self._global_step = state["global_step"]
