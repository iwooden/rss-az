"""The dividend record: how often each corp, and each player as a president, has
withheld and paid out, in the state and to a network that reads it
(``dividend_record``). ``test_extraction_layout3.py`` checks the inputs."""

import itertools
from collections import defaultdict
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
import torch

import g1889.actions as A
import g1889.constants as K
import g1889.data.tables as D
from g1889.driver import DRIVER
from g1889.entities.corp import CORPS
from g1889.entities.player import PLAYERS
from g1889.entities.turn import TURN
from g1889.state import GameState
from g1889.token_data import get_input_parts
from games import get_game
from nn import create_model
from train.config import TrainingConfig
from train.optimizers import make_optimizers

from tests.g1889.phases.conftest import apply_and_verify, new_game
from tests.g1889.phases.test_random_playouts import _choose
from tests.g1889.phases.test_trains import KO, with_revenue

CONFIG = TrainingConfig(game="1889", model_path="nn/transformer-1889-v2.py", num_players=5, d_model=32, num_heads=2,
                        num_layers=1, zero_sum_values=True, learning_rate=1e-3)
GAME = get_game(CONFIG)
SLOTS = {"CORP": [76, 77], "PLAYER": [20, 21]}


def _counts(entities, state):
    return [(entity.withheld(state), entity.paid(state)) for entity in entities]


def test_the_record_stays_with_the_president_who_chose():
    state = with_revenue()
    apply_and_verify(state, K.DIVIDEND_WITHHOLD)
    assert _counts([CORPS[KO], *PLAYERS[:3]], state) == [(1, 0), (1, 0), (0, 0), (0, 0)]
    CORPS[KO].set_president(state, 1)
    CORPS[KO].count_dividend(state, True)
    assert _counts([CORPS[KO], *PLAYERS[:3]], state) == [(1, 1), (1, 0), (0, 1), (0, 0)]


@pytest.fixture(scope="module")
def played() -> list[GameState]:
    """Random games whose counts are recounted from their dividends, move by
    move; some of the decisions they passed through."""
    states, forced, handed_on, most = [], 0, 0, 0
    for num_players, seed in itertools.product((3, 4, 5), range(8)):
        rng = np.random.default_rng(seed)
        state = new_game(num_players, max_players=5, seed=seed, auction_pass_payout_cap=1, same_president=True)
        recount = defaultdict(lambda: [0, 0])
        while not A.is_terminal_py(state):
            presidents = [corp.president(state) for corp in CORPS]
            history: list = []
            DRIVER.apply_action(state, _choose(state, rng, True), history)
            for row, phase, action in history:
                if phase != K.DPHASE_DIVIDEND:
                    continue
                before = GameState.from_array(row, num_players, 5)
                corp = TURN.operating_corp(before)
                if TURN.route_revenue(before) == 0:
                    forced += 1
                    continue
                for chose in (("corp", corp), ("player", CORPS[corp].president(before))):
                    recount[chose][action == K.DIVIDEND_PAYOUT] += 1
            for kind, entities in (("corp", CORPS), ("player", PLAYERS[:num_players])):
                assert _counts(entities, state) == [tuple(recount[kind, i]) for i in range(len(entities))]
            handed_on += sum(0 <= was != corp.president(state) and "corp" in {k for k, i in recount if i == c}
                             for c, (was, corp) in enumerate(zip(presidents, CORPS)))
            if not A.is_terminal_py(state) and rng.random() < 0.05:
                states.append(GAME.scratch_state(state, state._array.copy()))
        most = max(most, *(min(count) for count in recount.values()))
    # Forced dividends, corps handed on with a record, and long records of both kinds all occurred.
    assert forced > 100 and handed_on > 20 and most >= 5, (forced, handed_on, most)
    return states


def _batch(states: list[GameState]) -> tuple[torch.Tensor, torch.Tensor]:
    assert GAME.fill_inputs_batch is not None and GAME.input_size is not None
    inputs = np.zeros((len(states), GAME.input_size(5, layout_version=3)), np.float32)
    GAME.fill_inputs_batch([state._array.copy() for state in states], inputs, 5, layout_version=3)
    legal, ids = np.zeros((len(states), GAME.policy.unified_dim), bool), np.zeros(GAME.policy.max_action_size, np.uint16)
    for row, state in zip(legal, states):
        count = GAME.enumerate_policy_actions(state, ids)
        row[GAME.policy.offsets[GAME.decision_phase(state)] + ids[:count].astype(int)] = True
    return torch.from_numpy(inputs), torch.from_numpy(legal)


def _record(inputs: torch.Tensor, name: str) -> torch.Tensor:
    """``name``'s record slots, (states, rows, 2), a copy."""
    part = next(p for p in get_input_parts(5, layout_version=3) if p.name == name)
    return inputs[:, part.offset:part.offset + int(np.prod(part.shape))].reshape(-1, *part.shape)[..., SLOTS[name]]


def _record_weight(model: torch.nn.Module, name: str, grad: bool = False) -> torch.Tensor:
    """The columns of ``name``'s projection that read the record: its last own
    slots (slot 0 is not projected), before the pair slices."""
    weight = model.get_parameter(f"row_proj.{name}.weight")
    if grad:
        assert weight.grad is not None
        weight = weight.grad
    return weight[:, SLOTS[name][0] - 1:SLOTS[name][1]].detach()


def _networks() -> tuple[torch.nn.Module, torch.nn.Module]:
    """One that does not read the record, and one that starts from its weights and does."""
    torch.manual_seed(0)
    before, after = create_model(CONFIG), cast(Any, create_model(replace(CONFIG, dividend_record=True)))
    for parameter in before.parameters():  # at initialization the logits are tiny
        torch.nn.init.normal_(parameter, std=0.15)
    after.load_state_dict(after.weights_from(before.state_dict(), CONFIG))
    return before, after


def test_a_network_without_the_record_plays_as_it_did(played):
    """It does not see the counts, and one that starts from its weights and does
    see them gives the same outputs to the bit, until its new weights change."""
    inputs, legal = _batch(played)
    assert all(_record(inputs, name).any(1).sum(0).min() > 20 for name in SLOTS)
    blank = inputs.clone()
    for part in get_input_parts(5, layout_version=3):
        if part.name in SLOTS:
            rows = blank[:, part.offset:part.offset + int(np.prod(part.shape))].view(-1, *part.shape)
            rows[..., SLOTS[part.name]] = 0
    assert not any(_record(blank, name).any() for name in SLOTS)
    before, after = _networks()
    with torch.inference_mode():
        want = before(blank, legal)
        for model in (before, after):
            assert all(torch.equal(a, b) for a, b in zip(model(inputs, legal), want, strict=True))
        for name in SLOTS:
            _record_weight(after, name).add_(0.1)
        logits, values = after(inputs, legal)
    assert (logits - want[0])[legal].abs().max() > 1e-3 and (values - want[1]).abs().max() > 1e-3
    # Loading converts neither into the other.
    for one, other in ((before, after), (after, before)):
        with pytest.raises(RuntimeError, match="size mismatch for row_proj.CORP.weight"):
            one.load_state_dict(other.state_dict())


@pytest.mark.parametrize("optimizer", ["muon", "adamw"])
def test_such_a_network_learns_to_read_the_record(played, optimizer):
    """Every new weight column gets a gradient while still zero, and moves."""
    inputs, legal = _batch(played)
    _, model = _networks()
    assert not any(_record_weight(model, name).any() for name in SLOTS)
    logits, values = model(inputs, legal)
    (logits.log_softmax(-1)[legal].mean() + values.square().sum()).backward()
    assert all((_record_weight(model, name, grad=True).abs().sum(0) > 0).all() for name in SLOTS)
    for step in make_optimizers(model, replace(CONFIG, optimizer=optimizer)):
        if step is not None:
            step.step()
    assert all((_record_weight(model, name).abs() > 1e-4).any(0).all() for name in SLOTS)


def test_only_1889_has_the_record():
    with pytest.raises(ValueError, match="dividend_record"):
        TrainingConfig(dividend_record=True)
