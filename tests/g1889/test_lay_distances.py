"""Which centers each track lay brings closer (``lay_distances``;
token-data-1889.md, "The lays' distances").

Every row is checked against the lay made on a copy whose caches are dropped,
with the distances searched afresh, which ``test_build_distance.py`` checks. Then
the vector around it, and a network that reads it beside one that does not."""

from collections import Counter
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch

import g1889.actions as A
import g1889.constants as K
import g1889.data.tables as D
from g1889.entities.build import build_distances_after_py, build_distances_py
from g1889.entities.turn import TURN
from g1889.token_data import fill_inputs, fill_inputs_batch, get_input_parts, get_input_size
from nn import create_model, get_model_input_spec
from train.config import TrainingConfig

from tests.g1889.build_distance_reference import corp_distances
from tests.g1889.test_dividend_record import CONFIG, _batch
from tests.g1889.test_extraction_layout3 import _states, copy_of, split
from tests.g1889.test_extraction_layout3_choices import legal
from tests.g1889.test_planning_inputs import fresh, laid

LAYS = (K.DPHASE_TRACK, K.DPHASE_TILE, K.DPHASE_ER_BONUS)
READ = replace(CONFIG, planning_inputs=True, lay_distances=True)


def filled(state, **options):
    """The packed vector of a copy, and its rows of the lays' distances."""
    size = get_input_size(state.max_players, layout_version=3)
    out = np.full(get_input_size(state.max_players, layout_version=3, **options), np.nan, np.float32)
    fill_inputs(copy_of(state), out, state.max_players, layout_version=3, planning_inputs=True, **options)
    return out[:size], out[size:].reshape(-1, D.NUM_RCS)


def distances(state, corp):
    """The corp's distance to each center, 6 for none within 5 lays."""
    return np.minimum(corp_distances(state, build_distances_py(state, cached=False), corp), 6)


def outcomes(state):
    """{choice row: the decision corp's distances after each of its lays}."""
    phase, corp, found = A.get_decision_phase_py(state), TURN.operating_corp(state), {}
    table = split(filled(state)[0], state.max_players)["CHOICES"]
    for k in legal(state) if phase in LAYS else ():
        if A.decode_action_py(phase, k).type == A.ACTION_PASS:
            continue
        hex_, tile, rotation = table[k, :3].astype(int) - (1, 1, 0)
        ways = A.lay_candidates_py(copy_of(state, True), hex_, corp) if phase == K.DPHASE_TRACK else [(tile, rotation)]
        found[k] = np.array([distances(laid(state, hex_, *way), corp) for way in ways])
        known = build_distances_after_py(state, laid(state, hex_, *ways[0]), hex_)
        np.testing.assert_array_equal(np.minimum(corp_distances(state, known, corp), 6), found[k][0])
    return found


@pytest.fixture(scope="module")
def states():
    """Decisions of whole games at 3 to 5 players: about 300 of each that lays track, and 10 of each other."""
    by_phase: dict[int, list] = {}
    for _, state in _states():
        if A.get_decision_phase_py(state) >= 0:
            by_phase.setdefault(A.get_decision_phase_py(state), []).append(copy_of(state))
    return [state for phase, kept in by_phase.items()
            for state in kept[::max(len(kept) // (300 if phase in LAYS else 10), 1)]]


def test_every_row_is_the_lay_made(states):
    seen, players = Counter(), set()
    for state in states:
        phase, corp = A.get_decision_phase_py(state), TURN.operating_corp(state)
        rest, lays = filled(state, lay_distances=True)
        np.testing.assert_array_equal(rest, filled(state)[0])
        want = np.zeros((46, D.NUM_RCS))
        for k, after in outcomes(state).items():
            now, best = distances(state, corp), after.min(0)
            want[k] = (now - best) / 6
            # With the closeness the network has, in the workers' float16, it gives the new distance.
            closeness = ((6 - now) / 6).astype(np.float16) + lays[k].astype(np.float16)
            np.testing.assert_array_equal(np.round(6 * (1 - closeness)), best)
            closer, farther = best < now, best > now
            for what, happens in {"closer": closer.any(), "farther": farther.any(), "cut off": (farther & (best == 6)).any(),
                                  "from beyond 5": (closer & (now == 6)).any(),
                                  "of several lays": not (after == best).all(1).any()}.items():
                seen[phase, what] += bool(happens)
            players.add(TURN.num_players(state))
        np.testing.assert_allclose(lays, want, atol=1e-6, err_msg=K.DecisionPhase(phase).name)
    assert players == {3, 4, 5}
    assert min(seen[phase, "closer"] for phase in LAYS) > 30 and min(seen[phase, "farther"] for phase in LAYS) > 0, seen
    assert seen[K.DPHASE_TRACK, "of several lays"] > 50 and sum(seen[phase, "cut off"] for phase in LAYS) > 0, seen
    assert seen[K.DPHASE_TRACK, "from beyond 5"] > 30, seen


def test_a_batch_fills_what_single_states_do(states):
    """Of mixed player counts, at the capacity that the buffer's width gives."""
    for capacity in (3, 4, 5):
        batch = [s for s in states if s.max_players == capacity]
        assert batch
        out = np.full((len(batch), get_input_size(capacity, layout_version=3, lay_distances=True)), np.nan, np.float32)
        fill_inputs_batch([s._array.copy() for s in batch], out, layout_version=3, planning_inputs=True, lay_distances=True)
        for state, row in zip(batch, out, strict=True):
            np.testing.assert_array_equal(row, np.concatenate([part.ravel() for part in filled(state, lay_distances=True)]))


def test_it_is_a_part_after_all_the_others():
    for capacity in (3, 4, 5):
        size, parts = get_input_size(capacity, layout_version=3), get_input_parts(capacity, layout_version=3)
        *others, lays = get_input_parts(capacity, layout_version=3, lay_distances=True)
        assert others == list(parts) and (lays.name, lays.offset, lays.shape, lays.rows) == ("LAY_DISTANCES", size, (46, 25), ())
        assert get_input_size(capacity, layout_version=3, lay_distances=True) == size + 46 * 25
    spec = get_model_input_spec(READ)
    assert (spec.input_size, spec.fill_options) == (
        6955, {"layout_version": 3, "planning_inputs": True, "lay_distances": True})


def test_it_needs_the_planning_inputs_and_a_packed_layout(states):
    with pytest.raises(ValueError, match="lay_distances needs planning_inputs"):
        replace(CONFIG, lay_distances=True)
    with pytest.raises(ValueError, match="lay_distances must be bool, and off but for game '1889'"):
        TrainingConfig(lay_distances=True)
    with pytest.raises(ValueError, match="lay_distances need a packed layout, not layout 2"):
        get_model_input_spec(replace(READ, model_path="nn/transformer-1889-v1.py"))
    with pytest.raises(AssertionError, match="lay_distances needs planning_inputs"):
        fill_inputs(states[0], np.zeros(6955, np.float32), 5, layout_version=3, lay_distances=True)


# =============================================================================
# A NETWORK THAT READS IT
# =============================================================================

@pytest.fixture(scope="module")
def batch(states):
    """The longest inputs, with every option, of games at 3 to 5 players, and the legal mask."""
    states = [s for s in states if s.max_players == 5]
    _, legal_mask = _batch(states)
    inputs = np.zeros((len(states), 6955), np.float32)
    fill_inputs_batch([s._array.copy() for s in states], inputs, 5, layout_version=3, track_offers=True, planning_inputs=True,
                      lay_distances=True)
    return torch.from_numpy(inputs), legal_mask


@pytest.mark.parametrize("options", [(), ("track_offers", "planning_inputs", "skip_repeats", "dividend_record")])
def test_a_network_without_it_reads_the_vector_up_to_there(batch, options):
    inputs, legal_mask = batch
    model = fresh(**dict.fromkeys(options, True))
    with torch.inference_mode():
        for a, b in zip(model(inputs, legal_mask), model(inputs[:, :5805], legal_mask), strict=True):
            assert torch.equal(a, b)
    with pytest.raises(AssertionError, match="inputs shape must be"):
        model(inputs[:, :-1], legal_mask)


@pytest.mark.parametrize("had", [(), ("planning_inputs",), ("track_offers", "planning_inputs", "skip_repeats", "dividend_record")])
def test_a_network_that_starts_from_one_without_it_plays_as_it_did(batch, had):
    """Until it trains; and it cannot be dropped again."""
    inputs, legal_mask = batch
    before, after = fresh(**dict.fromkeys(had, True)), fresh(**dict.fromkeys((*had, "planning_inputs", "lay_distances"), True))
    after.load_state_dict(after.weights_from(before.state_dict(), before.cfg))
    with torch.inference_mode():
        for a, b in zip(after(inputs, legal_mask), before(inputs, legal_mask), strict=True):
            # To the bit, but for the rounding of the planning inputs' zero weights.
            torch.testing.assert_close(a, b, atol=0 if had else 2e-4, rtol=0 if had else 2e-4)
    with pytest.raises(AssertionError, match="this network needs .* too"):
        before.weights_from(after.state_dict(), after.cfg)
    again = fresh(**dict.fromkeys((*had, "planning_inputs", "lay_distances"), True))
    again.load_state_dict(again.weights_from(after.state_dict(), after.cfg))
    assert torch.equal(again.distance_worth.weight, after.distance_worth.weight)


def test_it_weights_the_centers_by_the_worth_of_both_distances(batch, states):
    """Each choice's sum over the centers, by hand; none for a choice that lays nothing."""
    inputs, _ = batch
    model = fresh(planning_inputs=True, lay_distances=True)
    with torch.no_grad():
        parts = model._parts(inputs)
        tokens = model._encode(inputs, parts=parts)
        terms = model._lay_term(tokens, parts)
        centers = model.lay_center_proj(tokens[:, 15:40])
    worth, laid_any = model.distance_worth.weight[:, 0], Counter()
    for state, term, rows in list(zip([s for s in states if s.max_players == 5], terms, centers, strict=True))[::3]:
        moved, corp = outcomes(state), TURN.operating_corp(state)
        for k in range(46):
            if k not in moved:
                assert not term[k].any()
                continue
            now, then = distances(state, corp), moved[k].min(0)
            want = ((worth[then] - worth[now])[:, None] * rows).sum(0)
            torch.testing.assert_close(term[k], want, atol=1e-4, rtol=1e-4)
            laid_any[A.get_decision_phase_py(state)] += 1
    assert set(laid_any) == set(LAYS) and laid_any.total() > 200, laid_any


def test_a_new_network_ignores_it_at_first_and_learns_to_read_it(batch):
    """The projection starts at zero, and has a gradient; from the next step, so have the distances' worths."""
    inputs, legal_mask = batch
    torch.manual_seed(0)
    model: Any = create_model(replace(READ, track_offers=True, skip_repeats=True))
    blank = inputs.clone()
    blank[:, 5805:] = 0
    weights = model.lay_center_proj.weight, model.distance_worth.weight
    with torch.no_grad():
        assert torch.equal(model(inputs, legal_mask)[0], model(blank, legal_mask)[0])
    for step in range(2):
        model.zero_grad()
        logits = model(inputs, legal_mask)[0].log_softmax(-1)
        (logits[:, 1:][legal_mask[:, 1:]] * torch.linspace(-1, 1, int(legal_mask[:, 1:].sum()))).mean().backward()
        reached = [bool((weight.grad != 0).all()) for weight in weights]
        assert reached == [True, step > 0]
        with torch.no_grad():
            for weight in weights:
                weight -= 0.1 * weight.grad
    with torch.no_grad():
        assert not torch.equal(model(inputs, legal_mask)[0], model(blank, legal_mask)[0])
    assert model.optional_inputs_filled(inputs)["lay_distances"] == (25, 25)
    assert model.optional_inputs_filled(blank)["lay_distances"] == (0, 25)
