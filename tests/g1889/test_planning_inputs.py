"""What helps to plan ahead (``planning_inputs``; token-data-1889.md, "The
planning inputs"): build distance and what a route costs to build, each corp's D
trade-in, next purchase, and room to fall on the market, and what a token costs
the rivals and the actor's other corps.

Each is checked against values computed apart from the fill: the lay, token, or
purchase played on a copy whose caches are dropped, and every route solved
afresh. The distances and prices are ``build_distances_py``'s and
``build_prices_py``'s, which ``test_build_distance.py`` checks. Then the slots
the fill leaves alone, and a network that reads them beside one that does not."""

import itertools
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
import torch

import g1889.actions as A
import g1889.constants as K
import g1889.data.tables as D
from g1889.entities.bank import BANK, BANK_ACCOUNT
from g1889.entities.build import build_distances_py, build_prices_py
from g1889.entities.corp import CORPS
from g1889.entities.hexmap import MAP
from g1889.entities.market import MARKET
from g1889.entities.phase import PHASE
from g1889.entities.private import PRIVATES
from g1889.entities.trains import TRAINS
from g1889.entities.turn import TURN
from g1889.token_data import fill_inputs, fill_inputs_batch, get_input_parts, get_input_size
from nn import create_model, get_model_input_spec
from train.config import TrainingConfig

from tests.g1889.build_distance_reference import corp_distances
from tests.g1889.phases.conftest import (
    at_or, enter_operating_round, enter_phase, give_train, hold, lay, past_pre, set_cash, token_slot,
)
from tests.g1889.test_dividend_record import CONFIG, GAME, _batch
from tests.g1889.test_extraction_layout3 import _states, copy_of, split
from tests.g1889.test_extraction_layout3_choices import alone, legal, route, with_next
from tests.g1889.test_routes import CHAIN, HEX, IR, KO, SR
from tests.g1889.test_track_offers import best_lay

PHASE_BLOCK = 10  # the choice table's column of the phase block
READ = replace(CONFIG, planning_inputs=True)
OPTIONS = ("dividend_record", "track_offers", "planning_inputs", "skip_repeats")
# The slots only planning_inputs fills: whole rows', and by phase the phase block's.
ROWS = {"CORP": [*range(70, 76), *range(82, 90)], "CORP_CENTER": [3], "CENTER_CENTER": [0], "BUILD_PRICE": [0]}
CHOICES = {K.DPHASE_TRACK: range(26, 30), K.DPHASE_TILE: range(28, 37), K.DPHASE_ER_BONUS: range(28, 37),
           K.DPHASE_TOKEN: range(5, 18), K.DPHASE_DIVIDEND: range(7, 8)}


def filled(state, **options):
    out = np.full(get_input_size(state.max_players, layout_version=3), np.nan, np.float32)
    fill_inputs(copy_of(state), out, layout_version=3, max_players=state.max_players, **options)
    return split(out, state.max_players)


# =============================================================================
# THE SLOW COMPUTATION
# =============================================================================

def purchase(state, corp, buy, price):
    """The corp's route max after ``buy``, played on a copy with the bank's
    money, and after the best discards if that starts a phase of a lower limit."""
    after = copy_of(state, stale=True)
    BANK.transfer(after, BANK_ACCOUNT, K.OWNER_CORP + corp, price)
    buy(after)
    trains = [t for t in range(D.NUM_TRAIN_TYPES) for _ in range(TRAINS.corp_trains(after, corp, t))]
    best = 0
    for dropped in itertools.combinations(trains, max(len(trains) - TRAINS.limit(after), 0)):
        kept = copy_of(after)
        for t in dropped:
            TRAINS.set_corp_trains(kept, corp, t, TRAINS.corp_trains(kept, corp, t) - 1)
        best = max(best, route(kept, corp))
    return best


def trade_in(state, corp):
    """(the gain in route max, the price) of the corp's best D trade-in, or None."""
    def buy(after):
        TRAINS.trade_in_for_d(after, corp, train)
        PHASE.on_train_bought(after, D.D_TRAIN)

    if not TRAINS.depot_types(state) >> D.D_TRAIN & 1:
        return None
    best = []
    for train in D.TRADE_IN_TYPE:
        if TRAINS.corp_trains(state, corp, train):
            price = D.TRAIN_PRICE[D.D_TRAIN] - D.TRAIN_TRADE_IN[D.D_TRAIN][train]
            best.append((purchase(state, corp, buy, price) - route(state, corp), price))
    assert not best or best[0] == max(best)  # that of the lowest type
    return best[0] if best else None


def next_train(state, corp):
    """The same of the next train, or None without room for it."""
    def buy(after):
        if TRAINS.pool(after, train):
            TRAINS.buy_from_pool(after, corp, train)
        else:
            TRAINS.buy_from_depot(after, corp, train)
            PHASE.on_train_bought(after, train)

    train = TRAINS.cheapest_type(state)
    if train < 0 or TRAINS.corp_total(state, corp) >= TRAINS.limit(state):
        return None
    price = D.TRAIN_PRICE[train]
    return purchase(state, corp, buy, price) - route(state, corp), price


def ors_until(state, corp, price):
    """The operating rounds in which the corp keeps its route's revenue before it has ``price``, /5."""
    revenue, cash = route(state, corp), CORPS[corp].cash(state)
    return next((n for n in range(5) if cash + n * revenue >= price), 5) / 5


def purchases(state, corp, bank_ors):
    """CORP 82-88."""
    if not CORPS[corp].floated(state):
        return [0] * 7
    traded, cash = trade_in(state, corp), CORPS[corp].cash(state)
    bought = next_train(state, corp) or traded
    lasting = [D.TRAIN_PRICE[t] for t in range(D.NUM_TRAIN_TYPES)
               if TRAINS.depot(state, t) and D.TRAIN_RUSTS_ON[t] < 0] + ([traded[1]] if traded else [])
    trade = [traded[0] / 100, traded[1] / 1000, max(traded[1] - cash, 0) / 1000] if traded else [0, 0, 0]
    if not bought:
        return [*trade, 1, ors_until(state, corp, min(lasting)), 1, 0]
    gain, price = bought
    return [*trade, ors_until(state, corp, price), ors_until(state, corp, min(lasting)),
            min(price / gain / 10, 1) if gain > 0 else 1, (gain * bank_ors - price) / 1000]


def distances_of(state, corps=range(D.NUM_CORPS)):
    """The state's distances, and those of ``corps`` from their tokens."""
    centers = build_distances_py(state)
    return centers, {c: corp_distances(state, centers, c) for c in corps}


def build_block(state, now, after, corp):
    """What a lay or token does to the distances ``now``: BD's nine slots."""
    (old, before), (new, then) = now, distances_of(after)
    pairs = np.triu_indices(D.NUM_RCS, 1)
    moves = {c: list(zip(before[c], then[c])) for c in before}
    revenue = [MAP.revenue(state, h, PHASE.current(state)) for h in D.RC_HEX]
    others = [move for c in moves if c != corp for move in moves[c]]
    return [
        sum(d < was and d == 1 for was, d in moves[corp]) / 5,
        sum(d < was and d == 2 for was, d in moves[corp]) / 5,
        sum(d < was and d >= 3 for was, d in moves[corp]) / 10,
        sum(v for v, (was, d) in zip(revenue, moves[corp]) if d < was and d == 1) / 200,
        sum(d > was for was, d in moves[corp]) / 10,
        sum(d < was and d <= 3 for was, d in others) / 20,
        sum(d > was and was <= 3 for was, d in others) / 20,
        (new[pairs] < old[pairs]).sum() / 50,
        (new[pairs] > old[pairs]).sum() / 50,
    ]


def laid(state, hex_, tile, rotation):
    after = copy_of(state, stale=True)
    MAP.lay(after, hex_, tile, rotation)
    return after


def token_losses(state, after, corp, player):
    """TOKEN 14-17: what the other corps lose by a token, now and with their next
    train, those that ``player`` is not president of, then those they are."""
    lost = np.zeros((2, 2))
    for c in set(range(D.NUM_CORPS)) - {corp}:
        if CORPS[c].floated(state):
            lost[int(CORPS[c].president(state) == player)] += (
                route(state, c) - route(after, c), with_next(state, c) - with_next(after, c))
    return lost.ravel() / 100


def planned(state, off):
    """The parts with their planning slots, by name; ``off`` is the fill without them."""
    want = {name: part.copy() for name, part in off.items()}
    now = centers, distances = distances_of(state)
    closeness = np.maximum(6 - centers.astype(int), 0) / 6
    want["CENTER_CENTER"][..., 0] = np.where(np.eye(D.NUM_RCS), 0, closeness)
    revenue = np.array([MAP.revenue(state, h, PHASE.current(state)) for h in D.RC_HEX])
    for c, mine in distances.items():
        mine = np.array(mine)
        want["CORP_CENTER"][c, :, 3] = np.maximum(6 - mine, 0) / 6
        want["BUILD_PRICE"][c, :, 0] = np.array(build_prices_py(state, c)) / 100
        row = want["CORP"][c]
        if 0 in mine:  # it has a token on the map
            row[70:73] = [(mine == d).sum() / 10 for d in (1, 2, 3)]
            row[73:75] = [revenue[mine == d].sum() / 300 for d in (1, 2)]
            row[75] = min(mine[(mine > 0) & (mine <= 5)], default=6) / 6
        row[82:89] = purchases(state, c, 10 * off["GLOBAL"][0, 47])
        if MARKET.row(state, c) >= 0:  # parred
            column = [prices[MARKET.col(state, c)] for prices in D.MARKET_PRICE]
            row[89] = sum(price > 0 for price in column[MARKET.row(state, c) + 1:]) / 10

    phase, corp, actor = A.get_decision_phase_py(state), TURN.operating_corp(state), TURN.active_player(state)
    table = want["CHOICES"][:, PHASE_BLOCK:]
    for k in legal(state) if phase in CHOICES else ():
        info = A.decode_action_py(phase, k)
        if phase == K.DPHASE_DIVIDEND:
            traded = trade_in(state, corp)
            if traded:
                table[k, 7] = max(traded[1] - CORPS[corp].cash(alone(state, k)), 0) / 1000
        elif info.type == A.ACTION_PASS:
            pass
        elif phase == K.DPHASE_TOKEN:
            after = alone(state, k)
            table[k, 5:14] = build_block(state, now, after, corp)
            table[k, 14:18] = token_losses(state, after, corp, actor)
        elif phase == K.DPHASE_TRACK:
            lays = A.lay_candidates_py(copy_of(state, True), D.TRACK_HEXES[k - 1], corp)
            outcomes = np.array([build_block(state, now, laid(state, D.TRACK_HEXES[k - 1], *way), corp) for way in lays])
            table[k, 26:30] = [*outcomes[:, :2].max(0), outcomes[:, 4].min(), outcomes[:, 6].max()]
        else:
            hex_, tile, rotation = (round(v) for v in off["CHOICES"][k, :3])
            table[k, 28:37] = build_block(state, now, laid(state, hex_ - 1, tile - 1, rotation), corp)
    return want


def check(state):
    """The fill of ``state`` with the option against the slow computation, and
    without it: zero in every planning slot, and the same in every other."""
    off, on = filled(state), filled(state, planning_inputs=True)
    phase = A.get_decision_phase_py(state)
    for name, part in off.items():
        slots = ROWS.get(name, [PHASE_BLOCK + s for s in CHOICES.get(phase, ())] if name == "CHOICES" else [])
        others = [s for s in range(part.shape[-1]) if s not in slots]
        assert not part[..., slots].any() and (part[..., others].tobytes() == on[name][..., others].tobytes()), name
    for name, part in planned(state, off).items():
        np.testing.assert_allclose(on[name], part, atol=1e-6, err_msg=f"{K.DecisionPhase(phase).name}: {name}")
    return on


# =============================================================================
# THE SLOTS
# =============================================================================

@pytest.fixture(scope="module")
def states():
    """Decisions of whole games at 3 to 5 players, by a trained network, people,
    and at random, up to about 60 of each phase, spread over the games."""
    by_phase: dict[int, list] = {}
    for _, state in _states():
        if A.get_decision_phase_py(state) >= 0:
            by_phase.setdefault(A.get_decision_phase_py(state), []).append(copy_of(state))
    return [state for kept in by_phase.values() for state in kept[::max(len(kept) // 60, 1)]]


def test_every_slot_is_the_slow_computation(states):
    """In every decision phase, and nothing else changes. Each slot is nonzero
    somewhere, but the three that a token never moves: it brings no center
    closer but to its own corp, and puts none farther from that."""
    rows, choices = np.zeros((0, 14)), {phase: np.zeros(46, bool) for phase in CHOICES}
    for state in states:
        on, phase = check(state), A.get_decision_phase_py(state)
        rows = np.concatenate([rows, on["CORP"][:, ROWS["CORP"]]])
        if phase in CHOICES:
            choices[phase] |= on["CHOICES"][:, PHASE_BLOCK:].any(0)
    assert {TURN.num_players(s) for s in states} == {3, 4, 5} and len(states) > 700
    assert ((rows != 0).sum(0) > 200).all()
    never = {phase: {s for s in slots if not choices[phase][s]} for phase, slots in CHOICES.items()}
    assert never == {K.DPHASE_TRACK: set(), K.DPHASE_TILE: set(), K.DPHASE_ER_BONUS: set(), K.DPHASE_DIVIDEND: set(),
                     K.DPHASE_TOKEN: {9, 10, 12}}


def test_a_lay_costs_smr_s_owner_nothing_on_a_mountain(states):
    """Every cost of a lay the inputs show, CORP 80's (track_offers), TRACK 17,
    and TILE's S6, is what the corp pays, whoever owns SMR."""
    shown = {smr: set() for smr in (False, True)}
    for state in states[::2]:
        phase, corp = A.get_decision_phase_py(state), TURN.operating_corp(state)
        if phase not in (K.DPHASE_TRACK, K.DPHASE_TILE):
            continue
        for owner in (K.OWNER_CORP + corp, K.OWNER_PLAYER, K.OWNER_CLOSED):
            state = copy_of(state)
            PRIVATES[D.PRIVATE_SMR].set_owner(state, owner)
            smr, parts = owner == K.OWNER_CORP + corp, filled(state, track_offers=True)
            offer = best_lay(state, corp)
            np.testing.assert_allclose(parts["CORP"][corp, 80], offer[2] / 100 if offer else 0, atol=1e-6)
            for k in legal(state):
                info = A.decode_action_py(phase, k)
                if info.type == A.ACTION_PASS:
                    continue
                hex_ = D.TRACK_HEXES[k - 1] if phase == K.DPHASE_TRACK else TURN.pending_hex(state)
                cost = MAP.lay_cost(state, hex_, corp)
                row = parts["CHOICES"][k]  # 9 is S6
                np.testing.assert_allclose(row[PHASE_BLOCK + 17] * 100 if phase == K.DPHASE_TRACK else row[9] * 1000, cost)
                mountain = D.TILE_TERRAIN[MAP.tile(state, hex_)] == D.TERRAIN_MOUNTAIN
                assert cost == (0 if smr else 80) or not mountain
                shown[smr].add((mountain, cost))
    assert shown == {False: {(True, 80), (False, 80), (False, 0)}, True: {(True, 0), (False, 80), (False, 0)}}


# =============================================================================
# CASES BY HAND
# =============================================================================

@pytest.mark.parametrize("own, losses", [(SR, [0.2, 0.4, 0, 0.1]), (IR, [0, 0.1, 0.2, 0.4])])
def test_a_token_that_hurts_a_rival_and_the_president_s_own_corp(own, losses):
    """KO's token fills Kotohira (I4), between Takamatsu and Marugame, where SR
    and IR start. IR's 4-train runs through it; SR's 3-train stops there, but
    with the next train SR would run on too. KO's president has one of the two."""
    state = at_or(4)
    enter_phase(state, D.GAME_PHASE_4)
    for corp, par in ((KO, 1), (SR, 0), (IR, 0)):
        hold(state, corp, {1 if corp in (KO, own) else 0: 6}, par=par)
        set_cash(state, corp, 200)
    for hex_id, tile, rotation in (("J5", "58", 2), ("I4", "438", 3), ("I2", "6", 4), ("I2", "15", 4)):
        lay(state, hex_id, tile, rotation)
    for corp, hex_id, train in ((KO, "K4", D.TRAIN_4), (SR, "I2", D.TRAIN_3), (IR, "I2", D.TRAIN_4)):
        MAP.place_token(state, HEX[hex_id], corp)
        give_train(state, corp, train)
    enter_operating_round(state)
    past_pre(state)
    state = alone(state, K.TRACK_PASS)
    assert TURN.operating_corp(state) == KO and A.get_decision_phase_py(state) == K.DPHASE_TOKEN
    block = check(state)["CHOICES"][token_slot("I4"), PHASE_BLOCK:]
    np.testing.assert_allclose(block[14:18], losses, atol=1e-6)
    np.testing.assert_allclose(block[[0, 2]], [0.2, 0.5], atol=1e-6)  # their sums


T4, T5, T6, TD = D.TRAIN_4, D.TRAIN_5, D.TRAIN_6, D.TRAIN_D


@pytest.mark.parametrize("phase, trains, cash, want", [
    # The trade-in's gain, price, and missing cash. Then the ORs of saving up, /5, for the next purchase and
    # for the cheapest train that lasts; the purchase's payback; and its net gain over the 10 ORs left.
    (D.GAME_PHASE_D, [T5, T6], 500, [0.4, 0.8, 0.3, 0.6, 0.6, 1, -0.4]),  # at the limit: 140 a run now
    (D.GAME_PHASE_6, [T4, T4], 800, [0.8, 0.8, 0, 0, 0, 1, 0]),  # the D rusts the other 4: 100, then 180
    (D.GAME_PHASE_6, [T4, T5], 0, [0.4, 0.8, 0.8, 1, 1, 1, -0.4]),  # the 4 goes, the 5 stays
    (D.GAME_PHASE_6, [T5], 300, [0.4, 0.8, 0.5, 0, 0.6, 1, -0.3]),  # with room it buys the pool's 4, for no gain
    (D.GAME_PHASE_5, [T5, T5], 300, [0, 0, 0, 1, 0.4, 1, 0]),  # no D is sold yet, so nothing to buy; the last 5s
    (D.GAME_PHASE_D, [TD, TD], 300, [0, 0, 0, 1, 1, 1, 0]),  # nor for Ds
    (D.GAME_PHASE_D, [], 300, [0, 0, 0, 1, 1, 450 / 1400, 0.95]),  # no income to save up from; the pool has a 5
])
def test_what_a_corp_can_buy_next(phase, trains, cash, want):
    """KO on the way from Takamatsu to Sakaide (K4 - J5 - I4 - I2 - J1); the
    corps that have not floated show nothing."""
    state = at_or(4)
    for hex_id, tile, rotation in CHAIN:
        lay(state, hex_id, tile, rotation)
    MAP.place_token(state, HEX["K4"], KO)
    enter_phase(state, phase)
    hold(state, KO, {0: 6})
    for train in trains:
        give_train(state, KO, train)
    set_cash(state, KO, cash)
    enter_operating_round(state)
    parts = check(state)
    assert parts["GLOBAL"][0, 47] == 1
    np.testing.assert_allclose(parts["CORP"][KO, 82:89], want, atol=1e-6)
    assert not np.delete(parts["CORP"], KO, 0)[:, 82:].any()


# =============================================================================
# A NETWORK THAT READS THEM
# =============================================================================

def fresh(**options) -> Any:
    """A network whose weights are all large: at initialization the logits are tiny."""
    torch.manual_seed(0)
    model = create_model(replace(CONFIG, **options))
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.15)
    return model


def planning_columns(model, values):
    """``values``, by weight, at the columns that only planning_inputs fills."""
    for name, columns in model._columns.items():
        value = values(model.get_parameter(name))
        value = value.flatten(0, 1) if name == "choice_phase_weight" else value.movedim(-1, 0)
        yield name, value[[i for i, column in enumerate(columns) if column.planning]]


@pytest.fixture(scope="module")
def batch(states):
    """Inputs with track_offers, the same with planning_inputs too, and the legal mask."""
    states = states[::3]
    blank, legal_mask = _batch(states)
    # A hex's best numbers are nearly always its best lay's; here always, as skip_repeats takes them to be.
    track = [i for i, state in enumerate(states) if GAME.decision_phase(state) == K.DPHASE_TRACK]
    choices = next(part for part in get_input_parts(5, layout_version=3) if part.name == "CHOICES")
    filled = []
    for planning in (False, True):
        inputs = blank.numpy().copy()
        fill_inputs_batch([state._array.copy() for state in states], inputs, 5, layout_version=3, track_offers=True,
                          planning_inputs=planning)
        table = inputs[:, choices.offset:choices.offset + 46 * 56].reshape(-1, 46, 56)
        for best, own in ((18, 41), (19, 42), (21, 44), (22, 45)):
            table[track, :, PHASE_BLOCK + best] = table[track, :, PHASE_BLOCK + own]
        filled.append(torch.from_numpy(inputs))
    return *filled, legal_mask


@pytest.mark.parametrize("options", [(), ("track_offers",), ("skip_repeats",),
                                     ("track_offers", "skip_repeats", "dividend_record")])
def test_a_network_without_them_ignores_them(batch, options):
    """The same outputs to the bit whether or not they are filled. Without
    skip_repeats it holds weights for build distance's old places, as the
    networks before planning_inputs do, which get no gradient; with it, none."""
    without, full, legal_mask = batch
    model = fresh(**dict.fromkeys(options, True))
    with torch.inference_mode():
        for a, b in zip(model(without, legal_mask), model(full, legal_mask), strict=True):
            assert torch.equal(a, b)
    logits, values = model(full, legal_mask)
    (logits.log_softmax(-1)[legal_mask].mean() + values.square().sum()).backward()
    held = {name: len(grad) for name, grad in planning_columns(model, lambda weight: weight.grad)}
    assert not any(grad.any() for _, grad in planning_columns(model, lambda weight: weight.grad))
    # CORP 70-75 and a channel for each center; a channel for each corp and center; 5 buckets, 3 ways; W's rows.
    assert held == ({name: 0 for name in held} if "skip_repeats" in options else {
        "row_proj.GLOBAL.weight": 0, "row_proj.CORP.weight": 6 + 25, "row_proj.PRIVATE.weight": 0,
        "row_proj.CENTER.weight": 7 + 25, "row_proj.PLAYER.weight": 0, "relation_bias_mult": 3 * 5,
        "choice_phase_weight": 4 + 9 + 9 + 13 + 1})


@pytest.mark.parametrize("had, reads", [
    pytest.param(had, reads, id=f"{'+'.join(had) or 'none'} to {'+'.join(reads)}")
    for n in range(1, 5) for reads in itertools.combinations(OPTIONS, n)
    for m in range(n) for had in itertools.combinations(reads, m)
])
def test_a_network_that_starts_from_one_with_fewer_options_plays_as_it_did(batch, had, reads):
    """In every combination of the options that change what a network reads:
    what it did not read gets zero weights, and a repeat's weights go to what it
    repeats. No option can be dropped again."""
    _, full, legal_mask = batch
    before, after = (fresh(**dict.fromkeys(options, True)) for options in (had, reads))
    after.load_state_dict(after.weights_from(before.state_dict(), before.cfg))
    with torch.inference_mode():
        for a, b in zip(after(full, legal_mask), before(full, legal_mask), strict=True):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
    if "planning_inputs" in reads and "planning_inputs" not in had:
        for _, weights in planning_columns(after, lambda weight: weight):
            # But for what the pooled losses by a token had, now split.
            assert int(weights.any(1).sum()) in ((0, 4) if "skip_repeats" in reads else (0,))
    dropped = next(option for option in OPTIONS if option in reads and option not in had)
    with pytest.raises(AssertionError, match=f"this network needs {dropped} too"):
        before.weights_from(after.state_dict(), after.cfg)


def test_a_new_network_starts_with_zero_weights_for_them_and_learns_to_read_them(batch):
    _, full, legal_mask = batch
    model = cast(Any, create_model(replace(CONFIG, planning_inputs=True, track_offers=True, skip_repeats=True)))
    assert not any(weights.any() for _, weights in planning_columns(model, lambda weight: weight))
    model = fresh(planning_inputs=True, track_offers=True, skip_repeats=True)
    logits, values = model(full, legal_mask)
    (logits.log_softmax(-1)[legal_mask].mean() + values.square().sum()).backward()
    for name, grad in planning_columns(model, lambda weight: weight.grad):
        assert int((grad.flatten(1) != 0).any(1).sum()) >= 0.9 * len(grad), name


def test_only_1889_s_layout_3_has_them():
    with pytest.raises(ValueError, match="planning_inputs"):
        TrainingConfig(planning_inputs=True)
    with pytest.raises(ValueError, match="planning_inputs, .* need a packed layout, not layout 2"):
        get_model_input_spec(replace(READ, model_path="nn/transformer-1889-v1.py"))
