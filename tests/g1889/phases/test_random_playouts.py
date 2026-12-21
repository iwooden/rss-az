"""Random play from new games through the auction, SRs, and ORs
(1889/engine-design.md §10.4): at 2-6 players, with the policy flags on
(policy ids only) and off (every legal id, and exact amounts in BID,
TRAIN_PRICE, and PRIVATE_PRICE), each game runs to its end or a decision cap.

``apply_and_verify`` checks every state the driver passes through, forced
decisions and automated steps included: money totals ¥7,000, each corp's ten
shares are accounted for, each private has one owner, TR and ER block their
hexes exactly while a player owns them, no corp's private goes back to a
player, the privates close at phase 5 but a player's UTF, the supply is never
negative, every charter token is left or placed, every train is in the
depot, the pool, or a floated corp until its rank rusts, no corp is over the
limit outside DISCARD, the OR fields agree with the step, the turn's
emergency sales stand only from BUY_TRAIN to the turn's end, the game is
over exactly with an end reason that matches it (one bankrupt player at ¥0,
or a broken bank), the scores equal Ruby's ``Player#value`` and add up to
the players' holdings, and every returned decision is a choice. Here every
state is also checked for caches that are clean but stale (GRAPH and the
route solver recomputed from scratch), and every returned decision for its
legal and policy sets on a rebound copy of the row.

The players pass in an SR half the time they may, so rounds end, and a corp
that can buy from the depot does, its newest offer (a D by trade-in
included), which moves the phases on. A decision that offers a private's slot (a
private's purchase, DR's exchange, or MF's port
tile) besides other choices takes one a tenth of the time, as uniform
purchases at up to twice face value drain the treasuries (only 13 of the
flags-on games reach phase D that way); every other choice is uniform.
Uniform BUY_TRAIN choices let corps spend their treasuries on each other's
trains, and the rusting then strands them in emergencies: only 4 of these
200 games reached phase D that way (6.7), against about a fifth with the
bias. Every other choice in an emergency is uniform too: the president's
sales, bankruptcy, and other corps' trains. Uniform is per decision, so a
factored choice (a sale's corp and block, a train's source and type) is
uniform at each step. The games run until a president goes bankrupt or the
bank breaks and its OR set ends.
"""

from collections import Counter

import numpy as np
import pytest

import g1889.actions as A
import g1889.constants as K
import g1889.data.tables as D
from g1889.entities.bank import BANK
from g1889.entities.corp import CORPS
from g1889.entities.graph import GRAPH
from g1889.entities.phase import PHASE
from g1889.entities.player import PLAYERS
from g1889.entities.private import PRIVATES
from g1889.entities.turn import TURN
from g1889.routes.solver import max_route_revenue, route_hypotheticals_py
from g1889.state import GameState, get_corp_fields, get_global_fields, get_layout

from tests.g1889.phases.conftest import apply_and_verify, exact_id, legal_ids, new_game, policy_ids

SEEDS = range(20)
MAX_DECISIONS = 3000
EXACT_SHARE = 0.25                 # of BID, TRAIN_PRICE, and PRIVATE_PRICE decisions, with the flags off
UNCAPPED_PAYOUTS = 3               # payout rounds before the flags-off player turns the cap on
STOCK_PASS_SHARE = 0.5
PRIVATE_SHARE = 0.1                # of decisions offering a private's slot and more: take a slot
PRIVATE_SLOTS = (A.ACTION_BUY_PRIVATE, A.ACTION_DR_EXCHANGE, A.ACTION_MF_PORT)

GLOBALS, CORP_FIELDS = get_global_fields(), get_corp_fields()
ALL_CORPS = (1 << D.NUM_CORPS) - 1


def _choose(state, rng, flags):
    phase = A.get_decision_phase_py(state)
    if not flags and A.has_exact_amounts(phase) and rng.random() < EXACT_SHARE:
        if phase == K.DPHASE_TRAIN_PRICE:
            low, high = 1, CORPS[TURN.operating_corp(state)].cash(state)
        elif phase == K.DPHASE_PRIVATE_PRICE:
            face = D.PRIVATE_VALUE[TURN.pending_private(state)]
            low, high = -(-face // 2), min(2 * face, CORPS[TURN.operating_corp(state)].cash(state))
        else:
            p = TURN.auction_private(state) if TURN.auction_private(state) >= 0 else TURN.pending_private(state)
            low, high = PRIVATES[p].min_bid(state), PLAYERS[TURN.active_player(state)].available(state, p)
        return exact_id(state, int(rng.integers(low, high + 1)))
    ids = policy_ids(state) if flags else legal_ids(state)
    if phase == K.DPHASE_BUY_TRAIN and K.BUY_TRAIN_DEPOT in ids:
        return K.BUY_TRAIN_DEPOT
    if phase == K.DPHASE_SELECT_TRAIN and TURN.pending_train_source(state) == K.TRAIN_SOURCE_DEPOT:
        return ids[-1]
    if ids[0] == 0 and phase == K.DPHASE_STOCK and rng.random() < STOCK_PASS_SHARE:
        return 0
    slots = [i for i in ids if A.decode_action_py(phase, i).type in PRIVATE_SLOTS]
    if slots and len(slots) < len(ids):
        if rng.random() < PRIVATE_SHARE:
            return slots[int(rng.integers(len(slots)))]
        ids = [i for i in ids if i not in slots]
    return ids[int(rng.integers(len(ids)))]


def _assert_fresh_caches(state, msg):
    """Every connectivity, route, and hypothetical-route cache marked clean
    equals a recomputation."""
    layout = get_layout(state.max_players)
    row = state._array
    fresh = GameState.from_array(row, TURN.num_players(state), max_players=state.max_players)
    for field in (GLOBALS.conn_dirty, GLOBALS.route_dirty, GLOBALS.hyp_dirty):  # test setup: drop every cache
        fresh._array[layout.global_offset + field] = ALL_CORPS
    dirty, route_dirty, hyp_dirty = (int(row[layout.global_offset + field])
                                     for field in (GLOBALS.conn_dirty, GLOBALS.route_dirty, GLOBALS.hyp_dirty))
    assert not route_dirty & ~hyp_dirty, f'{msg}: a stale route with its hypotheticals marked fresh'
    for c in range(D.NUM_CORPS):
        corp = layout.corps_offset + c * CORP_FIELDS.size
        if not route_dirty >> c & 1:
            routes = slice(corp + CORP_FIELDS.route_hexes, corp + CORP_FIELDS.route_after_rust)
            assert row[corp + CORP_FIELDS.route_cache] == max_route_revenue(fresh, c) \
                and np.array_equal(row[routes], fresh._array[routes]), f'{msg}: corp {c} route cache is stale'
        if not hyp_dirty >> c & 1:
            cached = (row[corp + CORP_FIELDS.route_after_rust], row[corp + CORP_FIELDS.route_with_next])
            assert cached == route_hypotheticals_py(fresh, c), f'{msg}: corp {c} hypothetical routes are stale'
        if dirty >> c & 1:
            continue
        GRAPH.refresh(fresh, c)
        graph = slice(layout.graph_offset + c * D.NUM_HEXES, layout.graph_offset + (c + 1) * D.NUM_HEXES)
        route = corp + CORP_FIELDS.route_available
        assert np.array_equal(row[graph], fresh._array[graph]) and row[route] == fresh._array[route], \
            f'{msg}: corp {c} graph cache is stale'


def _assert_rebound_sets(state, msg):
    """A wrapper rebound to a copy of the row, flags alike, offers the same ids."""
    n = TURN.num_players(state)
    other = GameState(n, max_players=state.max_players, auction_pass_payout_cap=state.auction_pass_payout_cap,
                      private_sale_same_president=state.private_sale_same_president,
                      train_sale_same_president=state.train_sale_same_president)
    other.rebind(state._array.copy(), n, state.max_players)
    assert (legal_ids(other), policy_ids(other)) == (legal_ids(state), policy_ids(state)), msg


def _play(state, rng, flags, msg, seen):
    """Random decisions until the game ends. ``seen`` counts the automated
    steps by name and the decisions by phase and action type, and
    ``'emergency'`` the decisions taken in one."""
    for _ in range(MAX_DECISIONS):
        if TURN.round(state) == K.ROUND_AUCTION and TURN.auction_pass_payouts(state) >= UNCAPPED_PAYOUTS:
            state.auction_pass_payout_cap = 1
        seen['emergency'] += TURN.step(state) == K.STEP_BUY_TRAIN and A.in_emergency_py(state)
        result = apply_and_verify(state, _choose(state, rng, flags), msg, expected_status=None)
        for i in range(len(result.history)):
            _assert_fresh_caches(result.state_at(i), f'{msg}: before entry {i}')
        _assert_fresh_caches(state, f'{msg}: after')
        for _, phase, action_id in result.history:
            seen[K.Step(action_id).name if phase < 0 else (phase, A.decode_action_py(phase, action_id).type)] += 1
        if A.is_terminal_py(state):
            return
        _assert_rebound_sets(state, msg)
    pytest.fail(f'{msg}: no game end within {MAX_DECISIONS} decisions')


def _ending(state):
    """How a game ended: a bankruptcy at once, or the end of the OR set in
    which the bank broke."""
    if TURN.end_reason(state) == K.END_REASON_BANKRUPT:  # in the operating corp's emergency
        corp = TURN.operating_corp(state)
        assert PLAYERS[CORPS[corp].president(state)].bankrupt(state) and A.must_buy_train_py(state, corp)
        return 'bankrupt'
    assert TURN.end_reason(state) == K.END_REASON_BANK and BANK.broken(state)
    assert TURN.or_num(state) == TURN.or_count(state) and TURN.operating_corp(state) == -1
    return 'bank'


# Of each setting's 100 games, at least this many reach phases 4 and D. As
# measured (2026-11-02, with DR and MF offered on every SR turn of their
# owner, engine-design §12 item 4): phases 4, 5, 6, and D in 98, 87, 51, and
# 35 games with the flags off, and 99, 88, 33, and 21 with them on; 55 and 39
# games end in a bankruptcy, the rest at a broken bank's OR set, within 1,204
# decisions. The new stops draw from the generator, so every game after one
# plays differently. (2026-11-04, with BUY_PRIVATE_PRE and BUY_PRIVATE_POST the
# only OR slots: 97, 88, 48, and 35; 97, 90, 36, and 29; 53 and 37 bankruptcies.
# With private 0's bid slot gone, the flags-off games play differently: 97, 83,
# 51, and 41; 54 bankruptcies; the flags-on games are unchanged, §12 item 8.
# 6.10, uniform at each step of a factored choice: 98, 90,
# 51, and 39; 99, 92, 36, and 25; 53 and 38 bankruptcies; 998 decisions.
# 6.8b, before the factoring: 99, 92, 61, and 51; 99, 92, 43, and 27; 63 and
# 43 bankruptcies; 1,126 decisions.)
MIN_REACH = {D.GAME_PHASE_4: 90, D.GAME_PHASE_D: 15}


@pytest.mark.slow
@pytest.mark.parametrize('flags', [False, True], ids=['flags_off', 'flags_on'])
def test_random_games_run_to_the_end(flags):
    """Every game gets into the ORs, buys trains through the phases, and
    ends, at a bankruptcy or a broken bank's OR set; a fifth to a third
    reach phase D. Between them, the games bid, raise, and drop out of closed
    auctions, sell in SRs, lay track, place tokens, pay out and withhold, buy
    from the depot, the pool, and each other at grid and exact prices, trade
    in for Ds, and discard; in emergencies the presidents pay toward trains,
    sell shares, and go bankrupt; corps buy privates at BUY_PRIVATE_PRE and
    BUY_PRIVATE_POST, at grid and exact prices; ER's sellers lay on C4 and
    pass; DR's owners exchange in SRs and ORs, and MF's lay the port tile from
    STOCK and BUY_PRIVATE_PRE. Every decision phase occurs."""
    seen, phases, endings = Counter(), Counter(), Counter()
    for num_players in range(D.MIN_PLAYERS, D.MAX_PLAYERS + 1):
        for seed in SEEDS:
            msg = f'{num_players} players, seed {seed}'
            rng = np.random.default_rng(seed)
            state = new_game(num_players, max_players=D.MAX_PLAYERS if seed % 2 else 0, seed=seed,
                             priority_player=-1, auction_pass_payout_cap=1 if flags else 0, same_president=flags)
            _play(state, rng, flags, msg, seen)
            endings[_ending(state)] += 1
            phases.update(range(PHASE.current(state) + 1))
    print(f'flags {flags}: endings {dict(endings)}, phases {dict(sorted(phases.items()))}, '
          f'emergency decisions {seen["emergency"]}, sales {seen[(K.DPHASE_EMERGENCY_SELL_AMOUNT, A.ACTION_SELL)]}, '
          f'turns {seen["STEP_TURN_START"]}')
    assert all(phases[phase] >= n for phase, n in MIN_REACH.items()), phases
    assert {key[0] for key in seen if isinstance(key, tuple)} == set(range(K.NUM_DECISION_PHASES))
    assert endings['bank'] and endings['bankrupt'] and seen['STEP_OR_END'] and seen['STEP_TURN_END']
    for kind in (A.ACTION_PASS, A.ACTION_PRICE_POINT):  # a closed auction's drop, and grid bids
        assert seen[(K.DPHASE_BID, kind)], kind
    assert bool(seen[(K.DPHASE_BID, A.ACTION_EXACT_PRICE)]) != flags
    assert seen[(K.DPHASE_STOCK, A.ACTION_SELECT_SALE)] and seen[(K.DPHASE_SELL_AMOUNT, A.ACTION_SELL)]
    assert seen['emergency'] and seen[(K.DPHASE_BUY_TRAIN, A.ACTION_SELECT_SALE)]
    assert seen[(K.DPHASE_EMERGENCY_SELL_AMOUNT, A.ACTION_SELL)] and seen[(K.DPHASE_BUY_TRAIN, A.ACTION_BANKRUPT)]
    assert seen[(K.DPHASE_TILE, A.ACTION_LAY_CANDIDATE)] and seen[(K.DPHASE_TOKEN, A.ACTION_PLACE_TOKEN)]
    for kind in (A.ACTION_WITHHOLD, A.ACTION_PAYOUT):
        assert seen[(K.DPHASE_DIVIDEND, kind)]
    for kind in (A.ACTION_BUY_DEPOT_TRAIN, A.ACTION_BUY_POOL_TRAIN, A.ACTION_BUY_CORP_TRAIN):
        assert seen[(K.DPHASE_BUY_TRAIN, kind)], kind
    assert seen[(K.DPHASE_SELECT_TRAIN, A.ACTION_TRAIN_TYPE)] and seen[(K.DPHASE_SELECT_TRAIN, A.ACTION_TRADE_IN)]
    assert seen[(K.DPHASE_TRAIN_PRICE, A.ACTION_PRICE_POINT)] and seen[(K.DPHASE_DISCARD, A.ACTION_DISCARD)]
    assert seen[(K.DPHASE_BUY_PRIVATE_PRE, A.ACTION_PASS)] and seen[(K.DPHASE_BUY_PRIVATE_POST, A.ACTION_PASS)]
    assert bool(seen[(K.DPHASE_TRAIN_PRICE, A.ACTION_EXACT_PRICE)]) != flags
    for phase in (K.DPHASE_BUY_PRIVATE_PRE, K.DPHASE_BUY_PRIVATE_POST):
        assert seen[(phase, A.ACTION_BUY_PRIVATE)], phase
    assert seen[(K.DPHASE_PRIVATE_PRICE, A.ACTION_PRICE_POINT)]
    assert bool(seen[(K.DPHASE_PRIVATE_PRICE, A.ACTION_EXACT_PRICE)]) != flags
    assert seen[(K.DPHASE_ER_BONUS, A.ACTION_PASS)] and seen[(K.DPHASE_ER_BONUS, A.ACTION_LAY_CANDIDATE)]
    assert seen[(K.DPHASE_STOCK, A.ACTION_DR_EXCHANGE)] and seen[(K.DPHASE_BUY_PRIVATE_PRE, A.ACTION_DR_EXCHANGE)]
    assert seen[(K.DPHASE_STOCK, A.ACTION_MF_PORT)] and seen[(K.DPHASE_BUY_PRIVATE_PRE, A.ACTION_MF_PORT)]
    assert seen[(K.DPHASE_PORT, A.ACTION_PORT_LAY)]
