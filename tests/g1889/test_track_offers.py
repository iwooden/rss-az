"""The lays on offer (``track_offers``; token-data-1889.md, "The lays on
offer"): CORP 78-81, TRACK 37-45, and TILE's and ER_BONUS's 37-40.

Each is checked against a slow computation that shares none of the fill's
code: every legal lay played on a copy, whose caches are dropped, and every
corp's routes solved afresh before and after it. Then the cache of the corps'
offers, and a network that reads them beside one that does not."""

import itertools
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

import g1889.actions as A
import g1889.constants as K
import g1889.data.tables as D
from g1889.driver import DRIVER
from g1889.entities.corp import CORPS
from g1889.entities.graph import GRAPH
from g1889.entities.hexmap import MAP
from g1889.entities.private import PRIVATES
from g1889.entities.trains import TRAINS
from g1889.entities.turn import TURN
from g1889.offers import corp_offers_py
from g1889.routes.solver import max_route_revenue, route_hypotheticals_py, set_lay_limits
from g1889.state import GameState
from g1889.token_data import fill_inputs, fill_inputs_batch, get_input_size
from nn import create_model, get_model_input_spec
from train.config import TrainingConfig

from tests.g1889.phases.conftest import (
    at_or, enter_operating_round, enter_phase, give_train, hold, lay, new_game, past_pre, set_cash,
)
from tests.g1889.phases.test_random_playouts import _choose
from tests.g1889.test_dividend_record import CONFIG, GAME, _batch
from tests.g1889.test_extraction_layout3 import _states, copy_of, split, state_of
from tests.g1889.test_extraction_layout3_choices import reach
from tests.g1889.test_routes import HEX, IR, KO, SR, TILE, TO_KOTOHIRA, TO_SAKAIDE, TR, UR, network

OFFERS = slice(78, 82)  # of a CORP row
PHASE_BLOCK = 10  # the choice table's column of the phase block
OTHERS, BEST = slice(PHASE_BLOCK + 37, PHASE_BLOCK + 41), slice(PHASE_BLOCK + 41, PHASE_BLOCK + 46)
READ = replace(CONFIG, track_offers=True)


# =============================================================================
# THE SLOW COMPUTATION
# =============================================================================

def runs(state, corp):
    """The corp's best runs now and with the next train, solved afresh."""
    return np.array([max_route_revenue(copy_of(state, stale=True), corp),
                     route_hypotheticals_py(copy_of(state, stale=True), corp)[1]])


def laid(state, lay):
    after = copy_of(state, stale=True)
    MAP.lay(after, *lay)
    return after


def lays(state, corp, hexes: Iterable[int] = range(D.NUM_HEXES)):
    return [(h, tile, rotation) for h in hexes for tile, rotation in A.lay_candidates_py(copy_of(state, True), h, corp)]


def best_lay(state, corp, hexes: Iterable[int] = range(D.NUM_HEXES)) -> Any:
    """The best of the corp's legal lays, its (gains now and with the next train), and its cost; or None."""
    before, centers, best = runs(state, corp), reach(state, corp)[1], None
    for lay in lays(state, corp, hexes):
        after = laid(state, lay)
        gain, cost = runs(after, corp) - before, MAP.lay_cost(state, lay[0], corp)
        key = (gain[1], gain[0], reach(after, corp)[1] - centers, -cost)
        if best is None or key > best[0]:  # a tie goes to the first
            best = key, lay, gain, cost
    return best and best[1:]


def offer(state, corp):
    """CORP 78-81, in ¥ and as a bool: ``corp_offers_py``'s order."""
    best = best_lay(state, corp) if CORPS[corp].floated(state) else None
    return (True, int(best[1][0]), int(best[1][1]), best[2]) if best else (False, 0, 0, 0)


def others(state, lay, corp, player):
    """Slots 37-40 of a lay by ``corp`` that ``player`` chooses."""
    after, sums = laid(state, lay), np.zeros((2, 2))
    for c in set(range(D.NUM_CORPS)) - {corp}:
        if CORPS[c].floated(state):
            sums[int(CORPS[c].president(state) == player)] += runs(after, c) - runs(state, c)
    return sums.ravel() / 100


def filled(state):
    out = np.full(get_input_size(state.max_players, layout_version=3), np.nan, np.float32)
    fill_inputs(copy_of(state), out, layout_version=3, max_players=state.max_players, track_offers=True)
    return split(out, state.max_players)


def check(state, seen=None):
    """The new slots of ``state`` against the slow computation."""
    seen = set() if seen is None else seen
    parts, phase = filled(state), A.get_decision_phase_py(state)
    corps, table = parts['CORP'][:, OFFERS], np.zeros((46, 9))
    want = [offer(state, c) for c in range(D.NUM_CORPS)]
    assert corp_offers_py(copy_of(state)) == corp_offers_py(copy_of(state), cached=False) == want
    np.testing.assert_allclose(corps, [(now / 100, next_ / 100, cost / 100, legal) for legal, now, next_, cost in want],
                               atol=1e-6)
    actor, corp = TURN.active_player(state), TURN.operating_corp(state)
    ids = np.empty(K.MAX_ACTION_SIZE, np.uint16)
    legal = ids[:A.enumerate_legal_actions_py(state, ids)].tolist()
    if phase == K.DPHASE_TRACK:
        before = reach(state, corp)
        for k in legal[1:]:
            lay, gain, _ = best_lay(state, corp, [D.TRACK_HEXES[k - 1]])
            grown = np.subtract(reach(laid(state, lay), corp), before) / (D.NUM_HEXES, D.NUM_RCS, 100)
            table[k] = [*others(state, lay, corp, actor), *gain / 100, *grown]
        # The corp's own offer is the best of its rows: a decision has some.
        assert want[corp][:3] == (True, *reversed(max((round(100 * row[5]), round(100 * row[4])) for row in table[legal[1:]])))
    elif phase in (K.DPHASE_TILE, K.DPHASE_ER_BONUS):
        for k in legal:
            info = A.decode_action_py(phase, k)
            if info.type != A.ACTION_PASS:
                hex_, tile, rotation = (round(v) for v in parts['CHOICES'][k, :3])
                table[k, :4] = others(state, (hex_ - 1, tile - 1, rotation), corp, actor)
    np.testing.assert_allclose(parts['CHOICES'][:, OTHERS.start:], table, atol=1e-6)
    seen |= {(K.DecisionPhase(phase).name, name) for name, columns in
             (('rivals', slice(0, 2)), ('own', slice(2, 4)), ('best', slice(4, 9))) if table[:, columns].any()}
    return corps, table


# =============================================================================
# THE SLOTS
# =============================================================================

@pytest.fixture(scope="module")
def states():
    """Decisions of whole games at 3 to 5 players, by a trained network, people,
    and at random: more of those that lay track, and of late ones."""
    out, i = [], 0
    for _, state in _states():
        phase = A.get_decision_phase_py(state)
        i += phase >= 0
        rare = phase in (K.DPHASE_TILE, K.DPHASE_ER_BONUS, K.DPHASE_TRACK)
        if phase >= 0 and i % (4 if rare else 20) == 0:
            out.append(copy_of(state))
    return out


def test_every_slot_is_the_slow_computation(states):
    seen: set = set()
    offers = np.concatenate([check(state, seen)[0] for state in states])
    assert len(states) > 200 and {TURN.num_players(s) for s in states} == {3, 4, 5}
    assert (offers > 0).sum(0).min() > 100 and ((offers[:, 3] == 0) & (offers[:, :3] != 0).any(1)).sum() == 0
    assert seen >= {(phase, kind) for phase in ('DPHASE_TRACK', 'DPHASE_TILE') for kind in ('rivals', 'own')}, seen


def test_the_fallbacks_of_the_lay_solver_give_the_same(states):
    """A map with too many segments, or a set of trains with too many routes to
    try, goes to the general solver. No game here gets that far."""
    def answers():
        return [(corp_offers_py(copy_of(s), cached=False), filled(s)['CHOICES'].tobytes()) for s in states[::3]]

    want = answers()
    try:
        for segments, routes in ((0, 1000), (12, 1000), (64, 0), (30, 8)):
            set_lay_limits(segments, routes)
            assert answers() == want
    finally:
        set_lay_limits()


# =============================================================================
# CASES BY HAND
# =============================================================================

def on_the_map(state, *presidents, cash=0):
    """``state`` with each (corp, president) floated and given ``cash``."""
    for corp, president in presidents:
        CORPS[corp].set_president(state, president)
        CORPS[corp].set_floated(state, True)
        set_cash(state, corp, cash)
    return state


@pytest.mark.parametrize('built, trains, cash, want', [
    ((), [], 0, (True, 0, 50, 0)),  # no train: the next one would run to Sakaide
    (TO_SAKAIDE, [D.TRAIN_2], 80, (True, 0, 50, 80)),  # a second one over K6's terrain, to L7
    (TO_SAKAIDE, [D.TRAIN_2], 79, (True, 0, 40, 0)),  # which it can't pay: to the town at J5
    (TO_SAKAIDE, [D.TRAIN_2] * 4, 80, (True, 50, 50, 80)),  # at the limit, "next" is now
    ((*TO_SAKAIDE, *TO_KOTOHIRA), [D.TRAIN_2], 0, (True, 0, 0, 0)),  # nothing to gain, but a legal lay
])
def test_ko_s_offer(built, trains, cash, want):
    state = on_the_map(network(*built, trains=trains), (KO, 0), (IR, 1), cash=cash)
    corps, _ = check(state)
    assert corp_offers_py(state)[KO] == want
    assert not corps[IR].any() and not lays(state, IR)  # floated, but its home token isn't placed


def test_smr_pays_for_its_owner_s_lay():
    state = on_the_map(network(('G10', '3', 2), tokens=((TR, 'F9'),)), (TR, 0), cash=80)
    TRAINS.set_corp_trains(state, TR, D.TRAIN_2, 1)
    for owner, cost in ((K.OWNER_PLAYER, 80), (K.OWNER_CORP + KO, 80), (K.OWNER_CORP + TR, 0)):
        PRIVATES[D.PRIVATE_SMR].set_owner(state, owner)
        check(state)
        assert corp_offers_py(state)[TR] == (True, 0, 40, cost)


def test_a_lay_past_a_blocked_city_offers_less():
    state = on_the_map(network(('J3', '9', 2), trains=[D.TRAIN_3]), (KO, 0), (SR, 1))
    check(state)
    assert corp_offers_py(state)[KO] == (True, 70, 70, 0)  # Takamatsu, Marugame, Sakaide
    MAP.place_token(state, HEX['I2'], SR)  # in its one slot
    check(state)
    assert corp_offers_py(state)[KO] == (True, 50, 50, 0)


def test_a_lay_that_helps_a_rival_and_the_president_s_other_corp():
    """SR's president lays J3 between KO's home and the city it shares with IR."""
    state = at_or(4)
    enter_phase(state, D.GAME_PHASE_3)
    for corp, president, par in ((KO, 0, 0), (SR, 1, 1), (IR, 1, 1)):
        hold(state, corp, {president: 6}, par=par)
        give_train(state, corp, D.TRAIN_2)
    lay(state, 'I2', '5', 4)
    lay(state, 'I2', '14', 1)
    for corp in (SR, IR):
        MAP.place_token(state, HEX['I2'], corp)
    enter_operating_round(state)
    past_pre(state)
    assert TURN.operating_corp(state) == SR and A.get_decision_phase_py(state) == K.DPHASE_TRACK
    _, table = check(state)
    np.testing.assert_allclose(table[1 + list(D.TRACK_HEXES).index(HEX['J3'])][:6], [0.6, 0.6, 0.1, 0.6, 0.1, 0.6])


def test_the_review_s_examples():
    """scratchpad/reviews/2026-12-28-track/review.md, two decisions of human games."""
    rows = np.load(Path(__file__).parent / 'data' / 'track_review.npz')
    # KO on Kotohira (I4): 60 for itself, 180 for its rivals.
    state = state_of(rows['row_48607'])
    _, table = check(state)
    i4 = table[1 + list(D.TRACK_HEXES).index(HEX['I4'])]
    np.testing.assert_allclose(i4[[0, 1, 4, 5]], [1.8, 1.8, 0.6, 0.6])
    # UR on H5: the best number of each kind, 40 now and 110 with 8 more centers, is no tile's.
    state = state_of(rows['row_6859'])
    _, table = check(state)
    k = 1 + list(D.TRACK_HEXES).index(HEX['H5'])
    assert best_lay(state, UR, [HEX['H5']])[0] == (HEX['H5'], TILE['7'], 2)
    np.testing.assert_allclose(table[k, 4:], [0.2, 1.1, 14 / 52, 8 / 25, 3.5])
    np.testing.assert_allclose(filled(state)['CHOICES'][k, PHASE_BLOCK + 18:PHASE_BLOCK + 20], [0.4, 1.1])


# =============================================================================
# THE CACHE
# =============================================================================

def test_the_cache_answers_as_without_it():
    """Random games of 3, 4, and 5 players taking turns, each at times going on
    from an earlier position or a copy: the offers never differ from those
    computed without the cache, in the states and in batches of their rows."""
    rng = np.random.default_rng(0)
    games = [new_game(n, max_players=5, seed=n + i, auction_pass_payout_cap=1, same_president=True)
             for i in range(2) for n in (3, 4, 5)]
    saved: list[list[GameState]] = [[] for _ in games]
    size, moves, offered = get_input_size(5, layout_version=3), 0, set()
    while games:
        i = int(rng.integers(len(games)))
        if saved[i] and rng.random() < 0.01:  # go back
            games[i] = GAME.scratch_state(games[i], saved[i].pop()._array.copy())
        if rng.random() < 0.05:
            saved[i].append(GAME.scratch_state(games[i], games[i]._array.copy()))
        DRIVER.apply_action(games[i], _choose(games[i], rng, True))
        moves += 1
        if A.is_terminal_py(games[i]):
            del games[i], saved[i]
            continue
        batch = [games[i], *(states[-1] for states in saved if states)]
        want = [corp_offers_py(state, cached=False) for state in batch]
        assert [corp_offers_py(state) for state in batch] == want
        out = np.empty((len(batch), size), np.float32)
        fill_inputs_batch([state._array for state in batch], out, 5, layout_version=3, track_offers=True)
        for vector, offers in zip(out, want):
            legal, now, next_, cost = np.array(offers).T
            np.testing.assert_allclose(split(vector, 5)['CORP'][:, OFFERS].T, [now / 100, next_ / 100, cost / 100, legal],
                                       atol=1e-6)
        offered |= set(itertools.chain(*want))
    assert moves > 3000 and len(offered) > 80, (moves, len(offered))


# =============================================================================
# A NETWORK THAT READS THEM
# =============================================================================

@pytest.mark.parametrize('had, reads', [({}, {}), ({}, {'dividend_record': True}),
                                        ({'dividend_record': True}, {'dividend_record': True})])
def test_a_network_that_starts_to_read_them_plays_as_it_did(states, had, reads):
    """Its new weights are zero, and get a gradient. The one it starts from
    gives the same whether or not they are filled in."""
    blank, legal = _batch(states)
    inputs = blank.clone()
    fill_inputs_batch([state._array.copy() for state in states], inputs.numpy(), 5, layout_version=3,
                      track_offers=True)
    assert not torch.equal(inputs, blank)
    torch.manual_seed(0)
    before = create_model(replace(CONFIG, **had))
    after = cast(Any, create_model(replace(CONFIG, **reads, track_offers=True)))
    for parameter in before.parameters():  # at initialization the logits are tiny
        torch.nn.init.normal_(parameter, std=0.15)
    weights = before.state_dict()
    if had != reads:
        weights = after.add_dividend_record(weights)
    after.load_state_dict(after.add_track_offers(weights))
    with torch.inference_mode():
        want = before(blank, legal)
        for model in (before, after):
            for a, b in zip(model(inputs, legal), want, strict=True):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    logits, values = after(inputs, legal)
    (logits.log_softmax(-1)[legal].mean() + values.square().sum()).backward()
    first = 75 + 2 * ('dividend_record' in reads)  # of CORP's own slots, from slot 1
    corp = after.get_parameter('row_proj.CORP.weight')
    track = after.get_parameter('choice_phase_weight')
    assert not corp[:, first:first + 4].any() and (corp.grad[:, first:first + 4].abs().sum(0) > 0).all()
    grown = track.grad[:, 44:].abs().sum(2) > 0
    assert not track[:, 44:].any() and grown[K.DPHASE_TRACK].tolist() == [True] * 9
    assert grown[K.DPHASE_TILE].tolist() == [True] * 4 + [False] * 5 and not grown[K.DPHASE_STOCK].any()


def test_only_1889_s_layout_3_has_them():
    with pytest.raises(ValueError, match='track_offers'):
        TrainingConfig(track_offers=True)
    with pytest.raises(ValueError, match='track_offers needs a packed layout, not layout 2'):
        get_model_input_spec(replace(READ, model_path='nn/transformer-1889-v1.py'))
