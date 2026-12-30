"""The input slots that repeat another or are always zero, and a network that
leaves them out (``skip_repeats``; token-data-1889.md, "Repeated slots")."""

import sys
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
import torch

import g1889.actions as A
import g1889.constants as K
from g1889.driver import DRIVER
from g1889.token_data import fill_inputs_batch, get_input_parts, get_input_size
from nn import create_model
from train.config import TrainingConfig
from train.optimizers import make_optimizers

from tests.g1889.phases.conftest import new_game
from tests.g1889.phases.test_random_playouts import _choose
from tests.g1889.test_dividend_record import CONFIG, GAME, _batch

SKIPS = replace(CONFIG, track_offers=True, skip_repeats=True)
SHARED = 3  # the choice table's column of S0
MODEL: Any = sys.modules[type(create_model(CONFIG)).__module__]
PARTS = {part.name: part for part in get_input_parts(5, layout_version=3)}


@pytest.fixture(scope="module")
def played():
    """Decisions of random games, up to 60 of each phase."""
    by_phase: dict[int, list] = {phase: [] for phase in range(K.NUM_DECISION_PHASES)}
    for seed in range(24):
        rng = np.random.default_rng(seed)
        state = new_game(3 + seed % 3, max_players=5, seed=seed, auction_pass_payout_cap=1, same_president=True)
        while not A.is_terminal_py(state):
            kept = by_phase[GAME.decision_phase(state)]
            if len(kept) < 60 and rng.random() < 0.2:
                kept.append(GAME.scratch_state(state, state._array.copy()))
            DRIVER.apply_action(state, _choose(state, rng, True))
    assert all(by_phase[phase] for phase in range(K.NUM_DECISION_PHASES) if phase != K.DPHASE_EMERGENCY_SELL_AMOUNT)
    return [state for states in by_phase.values() for state in states]


@pytest.fixture(scope="module")
def inputs(played):
    out = np.zeros((len(played), get_input_size(5, layout_version=3)), np.float32)
    fill_inputs_batch([state._array.copy() for state in played], out, 5, layout_version=3, track_offers=True)
    return out


def _part(inputs, name):
    part = PARTS[name]
    return inputs[:, part.offset:part.offset + int(np.prod(part.shape))].reshape(-1, *part.shape)


def test_what_it_skips_says_nothing_new(played, inputs):
    """Every slot it leaves out is zero, or follows from the slot it repeats."""
    for name, slots in MODEL._ALWAYS_ZERO.items():
        assert not _part(inputs, name)[..., list(slots)].any()
    for name, repeats in MODEL._REPEATS.items():
        rows = _part(inputs, name)
        for slot, (other, factor) in repeats.items():
            np.testing.assert_allclose(rows[..., slot], factor * rows[..., other], atol=1e-6, err_msg=f"{name} {slot}")
            assert np.ptp(rows[..., other]) > 0, f"{name} {other} never changes"
    phases = np.array([GAME.decision_phase(state) for state in played])
    choices = _part(inputs, "CHOICES")[..., SHARED:]
    offers = differ = 0
    for phase in range(K.NUM_DECISION_PHASES):
        rows = choices[phases == phase].reshape(-1, choices.shape[-1])
        repeats = MODEL.choice_repeats(True).get(phase, {})
        read = MODEL.choice_slots_read(phase, choices.shape[-1], True)
        assert not set(read) & set(repeats) and {other for other, _ in repeats.values()} <= set(read)
        rest = sorted(set(range(choices.shape[-1])) - set(read) - set(repeats))
        assert not rows[:, rest].any(), f"phase {phase} skips a slot that is not always zero"
        for slot, (other, factor) in repeats.items():
            wrong = np.abs(rows[:, slot] - factor * rows[:, other]) > 1e-6
            if phase == K.DPHASE_TRACK and slot in MODEL._OFFER_REPEATS:
                offers, differ = offers + wrong.size, differ + int(wrong.sum())
            else:
                assert not wrong.any(), f"phase {phase}: slot {slot} is not {factor} x slot {other}"
    assert differ < 0.01 * offers, f"a hex's best numbers are not its best lay's at {differ} of {offers}"


@pytest.mark.parametrize("track_offers", [False, True])
def test_a_network_that_stops_reading_them_plays_as_it_did(played, inputs, track_offers):
    """The weights of a repeated slot go to the one it repeats."""
    _, legal = _batch(played)
    x = torch.from_numpy(inputs.copy())
    if track_offers:  # a hex's best numbers are its best lay's
        track = torch.tensor([GAME.decision_phase(state) == K.DPHASE_TRACK for state in played])
        table = _part(x, "CHOICES")
        for slot, (other, _) in MODEL._OFFER_REPEATS.items():
            table[..., SHARED + slot] = torch.where(track[:, None], table[..., SHARED + other], table[..., SHARED + slot])
    torch.manual_seed(0)
    before = create_model(replace(CONFIG, track_offers=track_offers))
    after = cast(Any, create_model(replace(CONFIG, track_offers=track_offers, skip_repeats=True)))
    for parameter in before.parameters():  # at initialization the logits are tiny
        torch.nn.init.normal_(parameter, std=0.15)
    after.load_state_dict(after.drop_repeats(before.state_dict()))
    with torch.inference_mode():
        for got, want in zip(after(x, legal), before(x, legal), strict=True):
            torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)


def test_it_has_no_weights_for_them(inputs, played):
    """Each weight it keeps is of a slot it reads, trained by AdamW with decay as
    the full table is, and build distance's reserved slots start at zero."""
    model, full = cast(Any, create_model(SKIPS)), cast(Any, create_model(replace(SKIPS, skip_repeats=False)))
    own = {name: full.row_proj[name].in_features - model.row_proj[name].in_features for name in PARTS if name in model.row_proj}
    assert own == {"GLOBAL": 21, "CORP": 0, "PRIVATE": 0, "CENTER": 2, "PLAYER": 1}
    table = model.choice_phase_weight
    read = [(phase, slot) for phase, slots in enumerate(model._choice_slots_read) for slot in slots]
    assert table.shape == (1, len(read), CONFIG.d_model) and len(read) < 330 < full.choice_phase_weight[..., 0].numel()
    reserved = torch.tensor([slot - MODEL._BLOCK in MODEL._BUILD_DISTANCE_PHASE_SLOTS.get(phase, ()) for phase, slot in read])
    assert int(reserved.sum()) == 4 + 9 + 9 + 9 and not table[0, reserved].any() and table[0, ~reserved].any(1).all()
    decay = {id(p) for optimizer in make_optimizers(model, replace(SKIPS, optimizer="muon"))[1:] if optimizer
             for group in optimizer.param_groups if group["weight_decay"] for p in group["params"]}
    assert id(table) in decay
    logits, values = model(torch.from_numpy(inputs), (legal := _batch(played)[1]))
    (logits.log_softmax(-1)[legal].mean() + values.square().sum()).backward()
    assert not table.grad[0, reserved].any() and (table.grad[0].abs().sum(1) > 0).sum() > 150


def test_only_1889_can_skip_them():
    with pytest.raises(ValueError, match="skip_repeats"):
        TrainingConfig(skip_repeats=True)
