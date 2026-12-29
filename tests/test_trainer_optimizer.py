"""Lock in Trainer optimizer param routing.

Regressions this catches:
- norm scale weights (LayerNorm/RMSNorm) silently routed to a decay group
- bias params routed to a decay group
- embedding/anchor tables routed to a decay group
- relation attention-bias multipliers routed to a decay group
- relation input-mixing gains routed to a decay group
- phase-conditioning modulation weights routed to a decay group
- Muon claiming embedding/anchor tables instead of leaving them to AdamW
- Muon claiming input projections or output layers instead of AdamW with decay
- any trainable param orphaned from, or double-claimed by, the optimizer(s)
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from nn import RSSTransformerNet, TransformerConfig, _load_model_module
from train.config import TrainingConfig
from train.optimizers import BatchedMuon
from train.trainer import Trainer

NUM_PLAYERS = 3

_NORM_TYPES: tuple[type[nn.Module], ...] = (nn.LayerNorm, nn.RMSNorm)


def _make_trainer(optimizer: str, *, v3: bool = False) -> Trainer:
    if v3:
        module = _load_model_module("nn/transformer-v3.py")
        # Default d_model exceeds every raw input width and head output width,
        # so hidden matrices are exactly those d_model-wide on both sides.
        model = module.RSSTransformerNet(module.TransformerConfig(
            num_players=NUM_PLAYERS, num_layers=1,
        ))
    else:
        model = RSSTransformerNet(
            TransformerConfig(num_players=NUM_PLAYERS, phase_conditioning=True)
        )
    cfg = TrainingConfig(
        num_players=NUM_PLAYERS,
        model_path=f"nn/transformer-v{3 if v3 else 2}.py",
        optimizer=optimizer,
        learning_rate=3e-4,
        weight_decay=0.01,
        batch_size=8,
        num_epochs=1,
        training_steps_per_epoch=10,
        warmup_epochs=0,
    )
    return Trainer(model, cfg, torch.device("cpu"))


def _all_groups(trainer: Trainer) -> list[dict[str, object]]:
    groups = list(trainer.optimizer.param_groups)
    if trainer._aux_optimizer is not None:
        groups.extend(trainer._aux_optimizer.param_groups)
    return groups


def _group_of(
    pid: int, groups: list[dict[str, object]]
) -> dict[str, object] | None:
    for g in groups:
        for p in g["params"]:  # type: ignore[attr-defined]
            if id(p) == pid:
                return g
    return None


def _norm_param_ids(model: nn.Module) -> set[int]:
    ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, _NORM_TYPES):
            for p in module.parameters(recurse=False):
                ids.add(id(p))
    return ids


def _bias_param_ids(model: nn.Module) -> set[int]:
    ids: set[int] = set()
    for module in model.modules():
        for pname, p in module.named_parameters(recurse=False):
            if pname == "bias":
                ids.add(id(p))
    return ids


def _embedding_param_ids(model: nn.Module) -> dict[str, int]:
    ids: dict[str, int] = {}
    for module_name, module in model.named_modules():
        for pname, p in module.named_parameters(recurse=False):
            full_name = f"{module_name}.{pname}" if module_name else pname
            if isinstance(module, nn.Embedding) or pname.endswith("embeds"):
                ids[full_name] = id(p)
    return ids


def _relation_bias_param_ids(model: nn.Module) -> dict[str, int]:
    ids: dict[str, int] = {}
    for module_name, module in model.named_modules():
        for pname, p in module.named_parameters(recurse=False):
            if pname == "relation_bias_mult":
                full_name = f"{module_name}.{pname}" if module_name else pname
                ids[full_name] = id(p)
    return ids


def _phase_mod_param_ids(model: nn.Module) -> dict[str, int]:
    ids: dict[str, int] = {}
    for module_name, module in model.named_modules():
        for pname, p in module.named_parameters(recurse=False):
            if module_name.endswith("phase_mod") and pname == "weight":
                full_name = f"{module_name}.{pname}" if module_name else pname
                ids[full_name] = id(p)
    return ids


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_every_trainable_param_claimed_exactly_once(optimizer: str) -> None:
    trainer = _make_trainer(optimizer)
    model_ids = {id(p) for p in trainer.model.parameters() if p.requires_grad}

    seen: list[int] = []
    for g in _all_groups(trainer):
        for p in g["params"]:  # type: ignore[attr-defined]
            seen.append(id(p))

    assert len(seen) == len(set(seen)), "param claimed by multiple groups"
    assert set(seen) == model_ids, "optimizer param set != model param set"


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_norm_weights_are_not_decayed(optimizer: str) -> None:
    trainer = _make_trainer(optimizer)
    groups = _all_groups(trainer)
    norm_ids = _norm_param_ids(trainer.model)
    # Sanity: the model has norm weights at all.
    assert norm_ids, "expected model to contain LayerNorm/RMSNorm params"

    for pid in norm_ids:
        g = _group_of(pid, groups)
        assert g is not None, "norm param not routed to any group"
        assert g["weight_decay"] == 0.0, (
            f"norm weight routed to weight_decay={g['weight_decay']} group"
        )


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_bias_params_are_not_decayed(optimizer: str) -> None:
    trainer = _make_trainer(optimizer)
    groups = _all_groups(trainer)
    bias_ids = _bias_param_ids(trainer.model)
    assert bias_ids, "expected model to contain bias params"

    for pid in bias_ids:
        g = _group_of(pid, groups)
        assert g is not None, "bias param not routed to any group"
        assert g["weight_decay"] == 0.0, (
            f"bias routed to weight_decay={g['weight_decay']} group"
        )


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_embedding_params_are_not_decayed(optimizer: str) -> None:
    trainer = _make_trainer(optimizer)
    groups = _all_groups(trainer)
    embedding_ids = _embedding_param_ids(trainer.model)
    assert embedding_ids, "expected model to contain embedding params"

    for name, pid in embedding_ids.items():
        g = _group_of(pid, groups)
        assert g is not None, f"{name} not routed to any optimizer group"
        assert g["weight_decay"] == 0.0, (
            f"{name} routed to weight_decay={g['weight_decay']} group"
        )


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_relation_bias_params_are_not_decayed(optimizer: str) -> None:
    trainer = _make_trainer(optimizer)
    groups = _all_groups(trainer)
    relation_bias_ids = _relation_bias_param_ids(trainer.model)
    assert relation_bias_ids, "expected model to contain relation bias params"

    for name, pid in relation_bias_ids.items():
        g = _group_of(pid, groups)
        assert g is not None, f"{name} not routed to any optimizer group"
        assert g["weight_decay"] == 0.0, (
            f"{name} routed to weight_decay={g['weight_decay']} group"
        )


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_v3_relation_gains_and_norm_exempt_but_message_weights_decay(optimizer: str) -> None:
    trainer = _make_trainer(optimizer, v3=True)
    groups = _all_groups(trainer)
    for name, parameter in trainer.model.named_parameters():
        if not (name.startswith("relation_input_mixing.") or name == "relation_bias_mult"):
            continue
        group = _group_of(id(parameter), groups)
        assert group is not None, f"{name} missing from optimizer"
        exempt = name.endswith(("relation_gains", "relation_bias_mult", "source_norm.weight"))
        assert group["weight_decay"] == (0.0 if exempt else 0.01), name
        if optimizer == "muon":
            assert trainer._aux_optimizer is not None
            expected_groups = (
                trainer._aux_optimizer.param_groups if exempt else trainer.optimizer.param_groups
            )
            assert _group_of(id(parameter), expected_groups) is not None, name


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_phase_mod_params_are_not_decayed(optimizer: str) -> None:
    trainer = _make_trainer(optimizer)
    groups = _all_groups(trainer)
    phase_mod_ids = _phase_mod_param_ids(trainer.model)
    assert phase_mod_ids, "expected model to contain phase_mod params"

    for name, pid in phase_mod_ids.items():
        g = _group_of(pid, groups)
        assert g is not None, f"{name} not routed to any optimizer group"
        assert g["weight_decay"] == 0.0, (
            f"{name} routed to weight_decay={g['weight_decay']} group"
        )


def test_muon_routes_phase_mod_params_to_aux_adamw_no_decay_group() -> None:
    trainer = _make_trainer("muon")
    assert trainer._aux_optimizer is not None, "expected Muon to have aux AdamW"

    muon_ids = {
        id(p)
        for g in trainer.optimizer.param_groups
        for p in g["params"]
    }
    aux_groups = list(trainer._aux_optimizer.param_groups)
    phase_mod_ids = _phase_mod_param_ids(trainer.model)
    assert phase_mod_ids, "expected model to contain phase_mod params"

    for name, pid in phase_mod_ids.items():
        assert pid not in muon_ids, f"{name} was routed to Muon"
        g = _group_of(pid, aux_groups)
        assert g is not None, f"{name} not routed to aux AdamW"
        assert g["weight_decay"] == 0.0, (
            f"{name} routed to aux AdamW with weight_decay={g['weight_decay']}"
        )


def test_muon_routes_embedding_params_to_aux_adamw_no_decay_group() -> None:
    trainer = _make_trainer("muon")
    assert trainer._aux_optimizer is not None, "expected Muon to have aux AdamW"

    muon_ids = {
        id(p)
        for g in trainer.optimizer.param_groups
        for p in g["params"]
    }
    aux_groups = list(trainer._aux_optimizer.param_groups)
    embedding_ids = _embedding_param_ids(trainer.model)
    assert embedding_ids, "expected model to contain embedding params"

    for name, pid in embedding_ids.items():
        assert pid not in muon_ids, f"{name} was routed to Muon"
        g = _group_of(pid, aux_groups)
        assert g is not None, f"{name} not routed to aux AdamW"
        assert g["weight_decay"] == 0.0, (
            f"{name} routed to aux AdamW with weight_decay={g['weight_decay']}"
        )


def _muon_param_ids(trainer: Trainer) -> set[int]:
    return {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}


def test_v3_muon_claims_exactly_the_hidden_matrices() -> None:
    trainer = _make_trainer("muon", v3=True)
    assert trainer._aux_optimizer is not None, "expected Muon to have aux AdamW"
    model = trainer.model
    d_model = _load_model_module("nn/transformer-v3.py").TransformerConfig().d_model
    muon_ids = _muon_param_ids(trainer)
    aux_groups = list(trainer._aux_optimizer.param_groups)

    io_names: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if min(module.weight.shape) >= d_model:
            assert id(module.weight) in muon_ids, f"hidden layer {name} not on Muon"
            continue
        io_names.append(name)
        assert id(module.weight) not in muon_ids, f"{name} was routed to Muon"
        g = _group_of(id(module.weight), aux_groups)
        assert g is not None, f"{name} not routed to aux AdamW"
        assert g["weight_decay"] == 0.01, f"{name} routed to an undecayed group"

    # Sanity: both kinds are present, including the rank-1 cases.
    assert "invest_proj" in io_names and "bid_head.2" in io_names
    assert "invest_pass_head.2" in io_names and "value_head.2" in io_names


@pytest.mark.parametrize("v3", [False, True])
def test_muon_routes_value_output_to_aux_adamw_decay_group(v3: bool) -> None:
    trainer = _make_trainer("muon", v3=v3)
    assert trainer._aux_optimizer is not None, "expected Muon to have aux AdamW"
    value_out = trainer.model.get_submodule("value_head.2").weight
    assert id(value_out) not in _muon_param_ids(trainer)
    g = _group_of(id(value_out), list(trainer._aux_optimizer.param_groups))
    assert g is not None and g["weight_decay"] == 0.01


def _make_trainer_with_vh_scale(
    optimizer: str, value_head_lr_scale: float, *, v3: bool = True,
) -> Trainer:
    if v3:
        module = _load_model_module("nn/transformer-v3.py")
        model = module.RSSTransformerNet(module.TransformerConfig(
            num_players=NUM_PLAYERS, num_layers=1,
        ))
    else:
        model = RSSTransformerNet(
            TransformerConfig(num_players=NUM_PLAYERS, phase_conditioning=True)
        )
    cfg = TrainingConfig(
        num_players=NUM_PLAYERS,
        model_path=f"nn/transformer-v{3 if v3 else 2}.py",
        optimizer=optimizer,
        learning_rate=1e-3,
        value_head_lr_scale=value_head_lr_scale,
        weight_decay=0.01,
        batch_size=8,
        num_epochs=2,
        training_steps_per_epoch=10,
        warmup_epochs=0.5,
        lr_min=1e-4,
        lr_decay_end_epoch=2,
    )
    return Trainer(model, cfg, torch.device("cpu"))


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_value_head_lr_scale_default_preserves_exact_groups(optimizer: str) -> None:
    trainer = _make_trainer_with_vh_scale(optimizer, 1.0)
    if optimizer == "adamw":
        assert len(trainer.optimizer.param_groups) == 2
        assert trainer._aux_optimizer is None
    else:
        assert len(trainer.optimizer.param_groups) == 1
        assert trainer._aux_optimizer is not None
        assert len(trainer._aux_optimizer.param_groups) == 2


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_value_head_lr_scale_splits_and_scales_across_scheduler_steps(
    optimizer: str,
) -> None:
    scale = 0.25
    trainer = _make_trainer_with_vh_scale(optimizer, scale)
    all_groups = _all_groups(trainer)

    # Every trainable param still claimed exactly once.
    model_ids = {id(p) for p in trainer.model.parameters() if p.requires_grad}
    seen = [id(p) for g in all_groups for p in g["params"]]  # type: ignore[attr-defined]
    assert len(seen) == len(set(seen))
    assert set(seen) == model_ids

    vh_param_ids = {
        id(p)
        for name, p in trainer.model.named_parameters()
        if name == "value_head" or name.startswith("value_head.")
    }
    assert vh_param_ids, "expected model to have value_head parameters"

    # Base LRs captured by LambdaLR must reflect scale on value_head groups only.
    def base_lr_of(pid: int) -> float:
        schedulers: list[torch.optim.lr_scheduler.LRScheduler] = [trainer.scheduler]
        if trainer._aux_scheduler is not None:
            schedulers.append(trainer._aux_scheduler)
        for sch in schedulers:
            for g, base_lr in zip(sch.optimizer.param_groups, sch.base_lrs, strict=True):
                if any(id(p) == pid for p in g["params"]):
                    return float(base_lr)
        raise AssertionError("param missing from schedulers")

    for name, param in trainer.model.named_parameters():
        if not param.requires_grad:
            continue
        expected_base = 1e-3 * scale if id(param) in vh_param_ids else 1e-3
        assert base_lr_of(id(param)) == pytest.approx(expected_base), name
        group = _group_of(id(param), all_groups)
        assert group is not None
        if name.endswith(".bias"):
            assert group["weight_decay"] == 0.0, name

    if optimizer == "muon":
        vh_hidden = trainer.model.get_submodule("value_head.0").weight
        vh_out = trainer.model.get_submodule("value_head.2").weight
        assert id(vh_hidden) in _muon_param_ids(trainer)
        assert id(vh_out) not in _muon_param_ids(trainer)
        assert trainer._aux_optimizer is not None
        assert _group_of(id(vh_out), list(trainer._aux_optimizer.param_groups)) is not None

    # Stepping LambdaLR must scale base and value_head groups proportionally.
    for _ in range(8):
        trainer.scheduler.step()
        if trainer._aux_scheduler is not None:
            trainer._aux_scheduler.step()
        base_lr = trainer.lr
        for name, param in trainer.model.named_parameters():
            if not param.requires_grad:
                continue
            group = _group_of(id(param), all_groups)
            assert group is not None
            expected = base_lr * scale if id(param) in vh_param_ids else base_lr
            assert group["lr"] == pytest.approx(expected), name


def test_batched_muon_takes_muon_s_steps():
    """Over tall, wide, and square matrices, several of a shape, one without a gradient."""
    torch.manual_seed(0)
    shapes = [(24, 8)] * 3 + [(8, 24)] * 2 + [(8, 8)]
    start = [torch.randn(shape) for shape in shapes]
    optimizers = []
    for kind in (torch.optim.Muon, BatchedMuon):
        params = [nn.Parameter(weights.clone()) for weights in start]
        optimizers.append(kind(params, lr=1e-2, weight_decay=0.1, adjust_lr_fn="match_rms_adamw"))
    one, batched = optimizers
    pairs = list(zip(one.param_groups[0]["params"], batched.param_groups[0]["params"]))
    for step in range(4):
        for i, (a, b) in enumerate(pairs):
            a.grad = None if step == i == 1 else torch.randn_like(a)
            b.grad = None if a.grad is None else a.grad.clone()
        one.step()
        batched.step()
        if step == 1:  # their states are interchangeable
            batched.load_state_dict(copy.deepcopy(one.state_dict()))
    for (a, b), weights in zip(pairs, start):
        assert (a - b).norm() < 1e-3 * (a - weights).norm()
