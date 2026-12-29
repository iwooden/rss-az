"""Optimizers and their parameter groups, shared by ``train.trainer`` and ``train.ppo``."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch.optim._muon import _adjust_lr

from train.config import TrainingConfig


class BatchedMuon(torch.optim.Muon):
    """``torch.optim.Muon``, orthogonalizing all matrices of one shape at once: the
    same steps, up to the rounding of its bf16, in far fewer kernel launches."""

    @torch.no_grad()
    def step(self, closure: None = None) -> None:  # type: ignore[override]
        for group in self.param_groups:
            shapes: dict[torch.Size, list[torch.Tensor]] = defaultdict(list)
            for param in group["params"]:
                if param.grad is not None:
                    shapes[param.shape].append(param)
            for shape, params in shapes.items():
                self._step_shape(group, shape, params)

    def _step_shape(self, group: dict[str, Any], shape: torch.Size, params: list[torch.Tensor]) -> None:
        grads: list[Any] = [param.grad for param in params]
        for param in params:
            if "momentum_buffer" not in self.state[param]:
                self.state[param]["momentum_buffer"] = torch.zeros_like(param)
        buffers = [self.state[param]["momentum_buffer"] for param in params]
        lr, momentum = group["lr"], group["momentum"]
        torch._foreach_lerp_(buffers, grads, 1 - momentum)
        x = torch.stack(torch._foreach_lerp(grads, buffers, momentum) if group["nesterov"] else buffers).bfloat16()

        # torch.optim._muon._zeropower_via_newtonschulz, over the stack.
        a, b, c = group["ns_coefficients"]
        tall = shape[0] > shape[1]
        if tall:
            x = x.mT
        x = x / torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True).clamp_min(group["eps"])
        for _ in range(group["ns_steps"]):
            gram = x @ x.mT
            x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
        if tall:
            x = x.mT

        torch._foreach_mul_(params, 1 - lr * group["weight_decay"])
        torch._foreach_add_(params, list(x.to(params[0].dtype).unbind()), alpha=-_adjust_lr(lr, group["adjust_lr_fn"], shape))


def make_optimizers(
    model: torch.nn.Module, config: TrainingConfig, muon: type[torch.optim.Muon] = torch.optim.Muon,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer | None]:
    """``config.optimizer`` over ``model``'s parameters: AdamW and None, or ``muon``
    and the AdamW of what Muon does not take (None if it takes everything)."""
    if config.optimizer == "muon":
        return _make_muon(model, config, muon)
    return _make_adamw(model, config), None


def _is_value_head_module(module_name: str) -> bool:
    """Whether ``module_name`` belongs to the model's ``value_head``."""
    clean = module_name.removeprefix("_orig_mod.")
    return clean == "value_head" or clean.startswith("value_head.")


def _make_adamw(model: torch.nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    """Standard AdamW with decay/no-decay param groups (and optional
    separate ``value_head`` LR groups)."""
    scale = float(config.value_head_lr_scale)
    split_vh = scale != 1.0
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    vh_decay_params: list[torch.nn.Parameter] = []
    vh_no_decay_params: list[torch.nn.Parameter] = []
    for module_name, module in model.named_modules():
        in_vh = split_vh and _is_value_head_module(module_name)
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
    return torch.optim.AdamW(groups, lr=config.learning_rate)


def _make_muon(
    model: torch.nn.Module, config: TrainingConfig, muon: type[torch.optim.Muon],
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer | None]:
    """Muon for 2D hidden-layer weights, auxiliary AdamW for other params.

    Uses adjust_lr_fn="match_rms_adamw" (Moonshot) so Muon reuses
    the same LR and weight decay as AdamW — no separate tuning needed.
    When ``config.value_head_lr_scale != 1.0``, ``value_head`` parameters
    get their own Muon / AdamW param groups with scaled LR.
    """
    # Input projections read raw features and output layers emit logits
    # or values; several are rank-1, where orthogonalization only rescales.
    # Muon's scope is hidden layers, so these go to AdamW with decay.
    input_output_layers: Any = getattr(getattr(model, "_orig_mod", model), "input_output_layers", None)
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
        in_vh = split_vh and _is_value_head_module(module_name)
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
        optimizer = muon(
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
        optimizer = muon(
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
    return optimizer, torch.optim.AdamW(aux_groups, lr=config.learning_rate) if aux_groups else None
