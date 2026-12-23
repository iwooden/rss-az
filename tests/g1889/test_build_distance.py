"""``g1889/entities/build.pyx`` against the Python reference
(``tests/g1889/build_distance_reference.py``) and the engine's own graph, over
whole games, so as tiles, phases, tokens, and blockers change."""

import numpy as np
import pytest

import g1889.actions as A
import g1889.constants as K
import g1889.data.tables as D
from g1889.entities.build import BuildLimits, build_distances_after_py, build_distances_py
from g1889.entities.corp import CORPS
from g1889.entities.graph import GRAPH
from g1889.entities.hexmap import MAP
from g1889.entities.phase import PHASE
from g1889.entities.private import PRIVATES
from g1889.entities.turn import TURN

from tests.g1889 import build_distance_reference as reference
from tests.g1889.test_cache_purity import apply_op, new_state
from tests.g1889.test_extraction_layout3 import _capacity_games, copy_of


def _map_facts(state):
    """What the distances depend on: tiles, supply, phase, tokens, blockers."""
    hexes = range(D.NUM_HEXES)
    return {
        'tiles': [(MAP.tile(state, h), MAP.rotation(state, h)) for h in hexes],
        'supply': [MAP.supply(state, t) > 0 for t in range(D.NUM_SUPPLY_TILES)],
        'colors': D.PHASE_TILE_COLORS[PHASE.current(state)],
        'tokens': [MAP.tokens(state, h) for h in hexes],
        'blockers': [PRIVATES[p].blocks_hex(state, h) for p in range(D.NUM_PRIVATES) for h in hexes
                     if D.HEX_BLOCKER[h] == p],
    }


@pytest.fixture(scope='module')
def maps():
    """Every map the capacity playouts pass through, with what changed since
    the one before."""
    out = []
    for spec, calls in _capacity_games():
        state, last = new_state(spec), None
        for done in range(len(calls) + 1):
            facts = _map_facts(state)
            if facts != last:
                out.append((copy_of(state), {k for k in facts if last is not None and facts[k] != last[k]}))
                last = facts
            if done < len(calls):
                apply_op(state, *calls[done])
    return out


def test_the_limits_are_the_references():
    assert (BuildLimits.BUILD_CAP, BuildLimits.BUILD_NONE) == (reference.CAP, reference.NONE)


def test_distances_equal_the_reference_as_the_map_changes(maps):
    """After every change of a game, and each kind of change moves some
    distance by itself."""
    moved, last = set(), None
    for state, changes in maps:
        got = build_distances_py(state)
        np.testing.assert_array_equal(got, reference.build_distances(state))
        if last is not None and len(changes) == 1 and (got != last).any():
            moved |= changes
        last = got
    assert moved >= {'tiles', 'colors', 'tokens', 'blockers'}, moved
    assert any('supply' in changes for _, changes in maps) and len(maps) > 200


def test_what_one_lay_or_token_changes_equals_a_fresh_map(maps):
    rng = np.random.default_rng(0)
    lays = tokens = ran_out = 0
    for state, _ in maps[::3]:
        candidates = [(h, t, r) for h in range(D.NUM_HEXES)
                      for t, r in reference.lays_on(state, h, MAP.tile(state, h), MAP.rotation(state, h))]
        for i in rng.choice(len(candidates), min(4, len(candidates)), replace=False):
            h, tile, rotation = candidates[i]
            after = copy_of(state)
            MAP.lay(after, h, tile, rotation)
            np.testing.assert_array_equal(build_distances_after_py(state, after, h), build_distances_py(after))
            lays += 1
            ran_out += MAP.supply(after, tile) == 0
        for c in range(D.NUM_CORPS):
            h = next((h for h in D.TOKEN_HEXES if MAP.has_slot_for(state, h, c)), None)
            if h is not None and CORPS[c].tokens_left(state) > 0:
                after = copy_of(state)
                MAP.place_token(after, h, c)
                np.testing.assert_array_equal(build_distances_after_py(state, after, h), build_distances_py(after))
                tokens += 1
    assert lays > 200 and tokens > 200 and ran_out > 10


def test_distance_zero_is_the_graphs_reach(maps):
    """A corp has 0 lays to go to exactly the centers its track reaches."""
    reached = 0
    for state, _ in maps:
        centers = build_distances_py(state)
        for c in range(D.NUM_CORPS):
            distances = reference.corp_distances(state, centers, c)
            graph = [bool(GRAPH.node_reached(state, c, h)) for h in D.RC_HEX]
            assert [d == 0 for d in distances] == graph
            reached += sum(graph)
    assert reached > 1_000


def test_a_center_a_lay_reaches_was_one_lay_away():
    """Playing every lay of a game's TRACK decisions: the centers it newly
    joins to the corp are among those at distance 1."""
    ids, joined = np.empty(K.MAX_ACTION_SIZE, np.uint16), 0
    for spec, calls in _capacity_games():
        state = new_state(spec)
        for call in calls:
            if A.get_decision_phase_py(state) == K.DPHASE_TRACK:
                corp = TURN.operating_corp(state)
                before = reference.corp_distances(state, build_distances_py(state), corp)
                for k in ids[:A.enumerate_legal_actions_py(state, ids)].tolist():
                    info = A.decode_action_py(K.DPHASE_TRACK, k)
                    if info.type != A.ACTION_SELECT_HEX:
                        continue
                    for tile, rotation in A.lay_candidates_py(state, info.hex):
                        after = copy_of(state)
                        MAP.lay(after, info.hex, tile, rotation)
                        for r, h in enumerate(D.RC_HEX):
                            if before[r] and GRAPH.node_reached(after, corp, h):
                                assert before[r] == 1
                                joined += 1
            apply_op(state, *call)
    assert joined > 100
