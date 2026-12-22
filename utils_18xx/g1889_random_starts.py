"""Random positions for PPO self-play (``train.ppo``) to start 1889 games from.

    python -m utils_18xx.g1889_random_starts --out-dir DIR [--workers 4]

writes two files in ``games.g1889_starts``' format:

- ``random_starts_sr1.npz``: the first decision of the first stock round, after an auction among bidders with random
  valuations and budgets.
- ``random_starts_econ.npz``: the first decision of OR1 or SR2, after such an auction and a random first stock round,
  steered to float a drawn number of corporations.

Self-play from the opening settles into a few auctions and first stock rounds, and PPO networks trained only on it are
weaker from other positions (1889/v3-design.md §2.8). Every move here is a policy action, so the engine reached each
position from the opening under ``CONFIG``'s engine options.

The defaults made the files in ``g1889/data``. Rebuild those when the engine's state layout changes:
``load_start_positions`` refuses the old ones. The result does not depend on the worker count, but reordering any two
random draws below changes it.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

import g1889.actions as A
import g1889.constants as K
import g1889.data.tables as D
from g1889.driver import STATUS_OK
from g1889.entities.corp import CORPS
from g1889.entities.phase import PHASE
from g1889.entities.player import PLAYERS
from g1889.entities.private import PRIVATES
from g1889.entities.trains import TRAINS
from g1889.entities.turn import TURN
from g1889.state import GameState
from games import RELATION_RECORD_WIDTH, get_game
from games.g1889_starts import StartPositions, engine_options, save_start_positions, state_layout_hash
from train.config import TrainingConfig
from utils_18xx.g1889_start_positions import _normalize

# Without the restrictions that v3 trains under (no raising one's own bid, no stalling), so that the auctions vary more.
CONFIG = TrainingConfig(
    game="1889", num_players=0, min_players=3, max_players=5,
    private_sale_same_president=True, train_sale_same_president=True, auction_pass_payout_cap=1,
)
GAME = get_game(CONFIG)
MAX_PLAYERS = CONFIG.effective_max_players
PLAYER_COUNTS = tuple(CONFIG.iter_player_counts())
ROOT = GAME.new_game(MAX_PLAYERS, MAX_PLAYERS, 0)  # carries the engine options
SEED = 1889

# The auction.
FACE_VALUE = np.array(D.PRIVATE_VALUE)
LEAST_VALUE = 0.7 * FACE_VALUE
MOST_VALUE = np.maximum(2.2 * FACE_VALUE, FACE_VALUE + 50)  # the 50 lets cheap privates go for several times face
FACE_BUYER = 0.95  # who values the topmost private at this share of its face value pays its price

# The first stock round. FLOATS: by player count, how many corporations float and each number's probability.
FLOATS = {3: ((1, 2, 3), (0.42, 0.5, 0.08)), 4: ((1, 2, 3), (0.27, 0.43, 0.3)),
          5: ((1, 2, 3, 4), (0.13, 0.3, 0.35, 0.22))}
MAX_ATTEMPTS = 120  # at one position, each with new habits
ATTEMPTS_PER_TARGET = 40  # then settle for one corporation fewer: the auction may have left too little money
SHARES_TO_FLOAT = 5
LEAST_PAR = min(D.PAR_PRICE)
FLOAT_WEIGHT = 8.0  # of a share that brings the buyer's own corporation closer to floating
SOLO_JOIN_FACTOR = 0.1  # on Habits.join_weights when presidents go solo,
SOLO_LEAST_OWN_WEIGHT = 0.5  # and the least Habits.own_weight then

# The operating rounds. Weights are against 1 for another choice of hex, or for not using a private.
TRACK_PASS_WEIGHT = 0.05
HOME_HEX_WEIGHT = 6.0  # track from its home gives a corporation a route
TOKEN_PASS_CHANCE = 0.7
TRAINS_WANTED = (0.07, 0.33, 0.33, 0.17, 0.1)  # the probabilities that a corporation wants 0, 1, ... trains
CORP_TRAIN_CHANCE = 0.07  # that it buys another corporation's train if it can
PRIVATE_SALE_WEIGHT = 0.25  # of selling a private to the corporation
PRIVATE_USE_WEIGHT = 0.3  # of a private's power, times Habits.private_weight

# Which positions are kept.
EVENNESS = 0.6  # 0 keeps the pool's distribution over its cells, 1 makes it uniform
CASH_BINS = 8  # for the players' total cash, and for its spread among them
PAR_EDGES = (66, 72, 78, 85, 92)  # of the bins of the floated corporations' mean par


class Position(NamedTuple):
    row: np.ndarray
    decisions: int  # made before it in its game


Actions = list[tuple[int, Any]]  # policy action ids and what they decode to


def _state(row: np.ndarray) -> GameState:
    return GAME.scratch_state(ROOT, row.copy())


def _policy_actions(state: GameState, phase: int) -> Actions:
    ids = np.empty(GAME.policy.max_action_size, dtype=np.uint16)
    count = GAME.enumerate_policy_actions(state, ids)
    return [(action, A.decode_action_py(phase, action)) for action in ids[:count].tolist()]


def _choose(options: list[tuple[int, float]], rng: np.random.Generator) -> int:
    """One of the (action, weight) ``options``."""
    weights = np.array([weight for _, weight in options], dtype=float)
    return options[rng.choice(len(options), p=weights / weights.sum())][0]


def _choose_evenly(actions: list[int], rng: np.random.Generator) -> int:
    return actions[int(rng.integers(len(actions)))]


def _log_uniform(rng: np.random.Generator, low: float, high: float, size: int | None = None) -> Any:
    return np.exp(rng.uniform(low, high, size))


@dataclass
class Bidders:
    """The players of one auction. Weights are of single actions, against 1 for buying the topmost private."""

    values: np.ndarray  # (players, privates) yen each would pay
    budgets: np.ndarray  # (players,) yen each will spend on privates in all
    jump_chance: float  # that a price is any affordable one, not the least
    bid_weight: float
    pass_weight: float
    awaited_discount: int  # yen off the first private before anyone buys or bids; usually 0

    @classmethod
    def draw(cls, players: int, rng: np.random.Generator) -> Bidders:
        # A private's value is its face value times a factor for the game, the private, the player, and the pair.
        log_factor = (rng.uniform(-0.1, 0.85) + rng.normal(0, 0.25, D.NUM_PRIVATES)
                      + rng.normal(0, 0.12, (players, 1)) + rng.normal(0, 0.12, (players, D.NUM_PRIVATES)))
        takes_part = rng.choice([0.0, 1.0], players, p=[0.1, 0.9])
        return cls(
            values=np.clip(FACE_VALUE * np.exp(log_factor), LEAST_VALUE, MOST_VALUE),
            budgets=takes_part * rng.uniform(0.15, 0.97, players) * D.START_CASH[players],
            jump_chance=rng.uniform(0.1, 0.9),
            bid_weight=_log_uniform(rng, -1.0, 1.5),
            pass_weight=_log_uniform(rng, -2.5, 0.3),
            awaited_discount=5 * int(rng.integers(1, 5)) if rng.random() < 0.12 else 0,
        )

    def left_to_spend(self, state: GameState, player: int) -> float:
        """What remains of the player's budget, less the cash committed to bids."""
        spent = D.START_CASH[TURN.num_players(state)] - PLAYERS[player].cash(state)
        return self.budgets[player] - spent - PLAYERS[player].committed(state)


def _auction_turn(state: GameState, actions: Actions, bidders: Bidders, rng: np.random.Generator) -> int:
    """Buy the topmost private, bid on another, or pass."""
    player = TURN.active_player(state)
    left = bidders.left_to_spend(state, player)
    topmost = next(p for p in range(D.NUM_PRIVATES) if PRIVATES[p].owner(state) == K.OWNER_UNSOLD)
    waits = topmost == 0 and TURN.auction_discount(state) < bidders.awaited_discount
    options = []
    for action, info in actions:
        if info.type == A.ACTION_PASS:
            options.append((action, bidders.pass_weight))
        elif waits:
            continue
        elif info.type == A.ACTION_BUY_TOPMOST:
            price, value = PRIVATES[topmost].price(state), bidders.values[player, topmost]
            if price <= left and (price <= value or value > FACE_BUYER * FACE_VALUE[topmost]):
                options.append((action, 1.0))
        else:
            private, own_bid = PRIVATES[info.private], PLAYERS[player].bid(state, info.private)
            leads = own_bid and own_bid == private.high_bid(state)
            if not leads and private.min_bid(state) <= min(bidders.values[player, info.private], left + own_bid):
                options.append((action, bidders.bid_weight))
    if not options:  # past the pass cap, a player who can pay for the topmost may not pass
        options = [(action, 1.0) for action, info in actions if info.type == A.ACTION_BUY_TOPMOST]
    return _choose(options, rng)


def _bid_amount(state: GameState, actions: Actions, bidders: Bidders, rng: np.random.Generator) -> int:
    """The price of a bid just chosen, or a raise or drop where several players bid on one private."""
    player, private = TURN.active_player(state), TURN.auction_private(state)
    if private < 0:
        private = TURN.pending_private(state)
    limit = min(bidders.values[player, private],
                bidders.left_to_spend(state, player) + PLAYERS[player].bid(state, private))
    affordable = [action for action, info in actions
                  if info.type == A.ACTION_PRICE_POINT and A.price_amount_py(state, action) <= limit]
    if not affordable:
        return actions[0][0]  # drop out; or the least bid, for one just chosen
    return _choose_evenly(affordable, rng) if rng.random() < bidders.jump_chance else affordable[0]


def _play_auction(task: tuple[int, int]) -> Position:
    """SR1's first decision in the game of ``task``, a player count and an index."""
    players, index = task
    rng = np.random.default_rng((SEED, 1, players, index))
    state = GAME.new_game(players, MAX_PLAYERS, int(rng.integers(1 << 30)))
    bidders, decisions = Bidders.draw(players, rng), 0
    while True:  # the pass cap ends every auction
        phase = GAME.decision_phase(state)
        if TURN.round(state) != K.ROUND_AUCTION:
            return Position(state._array.copy(), decisions)
        choose = _auction_turn if phase == K.DPHASE_AUCTION else _bid_amount
        status = GAME.apply_action(state, choose(state, _policy_actions(state, phase), bidders, rng))
        assert status == STATUS_OK
        decisions += 1


@dataclass
class Habits:
    """How the players of one attempt trade. Weights are of single actions, against each other."""

    target: int  # corporations to float
    more_weight: float  # another share of someone else's floated corporation
    second_par_factor: float  # on par_weights while the player's last corporation has not floated
    reserves: np.ndarray  # (players,) yen each does not spend
    own_weight: float  # another share of one's own floated corporation
    save_factor: float  # on more_weight and own_weight until the target is reached: the money is for the floats
    spare_pars: int  # corporations that may be started beyond the target
    join_weights: np.ndarray  # (players,) a share of someone else's unfloated corporation, more with each one held
    par_weights: np.ndarray  # (players,) starting any corporation; 0 for a player who never does
    solo: bool  # presidents mostly float their corporations alone, as they often do in the human games
    most_par: float  # yen: about what the players' cash floats the target at
    any_par: bool  # instead, any the player can pay for
    private_weight: float  # using a private's power, against passing
    pass_weight: float

    @classmethod
    def draw(cls, state: GameState, target: int, rng: np.random.Generator) -> Habits:
        players = TURN.num_players(state)
        cash = sum(PLAYERS[i].cash(state) for i in range(players))
        habits = cls(  # drawn in this order
            target=target,
            more_weight=_log_uniform(rng, -3.0, 0.5),
            second_par_factor=_log_uniform(rng, -4.0, 0.0),
            reserves=np.where(rng.random(players) < 0.25, rng.uniform(0, 200, players), 0.0) * (rng.random() < 0.7),
            own_weight=_log_uniform(rng, -2.0, 1.0),
            save_factor=_log_uniform(rng, -4.0, 0.0),
            spare_pars=int(rng.choice(4, p=[0.35, 0.25, 0.25, 0.15])),
            join_weights=np.exp(rng.uniform(-4.5, 1.0) + rng.normal(0, 0.8, players)),
            par_weights=_log_uniform(rng, -2.0, 1.0, players) * (rng.random(players) < 0.45 + 0.12 * target),
            solo=rng.random() < 0.5,
            most_par=cash * rng.uniform(0.8, 1.1) / (SHARES_TO_FLOAT * target),
            any_par=rng.random() < 0.55,
            private_weight=_log_uniform(rng, -4.0, 0.3),
            pass_weight=_log_uniform(rng, -4.0, -1.5),
        )
        if habits.solo:
            habits.join_weights *= SOLO_JOIN_FACTOR
            habits.own_weight = max(habits.own_weight, SOLO_LEAST_OWN_WEIGHT)
        return habits


def _floated(state: GameState) -> int:
    return sum(corp.floated(state) for corp in CORPS)


def _stock_turn(state: GameState, actions: Actions, habits: Habits, rng: np.random.Generator) -> int:
    """Float one's own corporation first; else buy into others, start one, or pass."""
    player = TURN.active_player(state)
    spendable = PLAYERS[player].cash(state) - habits.reserves[player]
    floated, parred = _floated(state), sum(corp.par_index(state) >= 0 for corp in CORPS)
    save_factor = habits.save_factor if floated < habits.target else 1.0
    floating_own = any(corp.president(state) == player and not corp.floated(state) for corp in CORPS)
    par_weight = habits.par_weights[player] / D.NUM_CORPS * (habits.second_par_factor if floating_own else 1.0)
    # Going solo, who cannot float a corporation leaves starting it to who can, until the last one wanted.
    cannot_float = PLAYERS[player].cash(state) < SHARES_TO_FLOAT * LEAST_PAR
    may_par = (par_weight > 0 and spendable >= 2 * LEAST_PAR and parred < habits.target + habits.spare_pars
               and not (habits.solo and cannot_float and floated + 1 < habits.target))
    options = []
    for action, info in actions:
        if info.type == A.ACTION_PASS:
            options.append((action, habits.pass_weight))
        elif info.type == A.ACTION_BUY_IPO:
            corp = CORPS[info.corp]
            if corp.president(state) == player:
                weight = habits.own_weight * save_factor if corp.floated(state) else FLOAT_WEIGHT
            elif corp.floated(state):
                weight = habits.more_weight * save_factor
            else:
                weight = habits.join_weights[player] * (1 + PLAYERS[player].shares(state, info.corp))
            if corp.par_price(state) <= spendable:
                options.append((action, weight))
        elif info.type == A.ACTION_SELECT_PAR:
            if may_par:
                options.append((action, par_weight))
        else:  # DR's exchange or MF's port tile
            options.append((action, habits.pass_weight * habits.private_weight))
    return _choose(options, rng)


def _par_price(state: GameState, actions: Actions, habits: Habits, rng: np.random.Generator) -> int:
    limit = float("inf") if habits.any_par else habits.most_par
    if habits.solo and not habits.any_par:
        limit = min(limit, PLAYERS[TURN.active_player(state)].cash(state) / SHARES_TO_FLOAT)
    return _choose_evenly([action for action, info in actions if info.amount <= max(limit, LEAST_PAR)], rng)


def _train_purchase(state: GameState, actions: Actions, trains_wanted: dict[int, int],
                    rng: np.random.Generator) -> int:
    """Buy, mostly from the depot, until the corporation has the trains it wants, drawn at its first purchase."""
    corp = TURN.operating_corp(state)
    if corp not in trains_wanted:
        trains_wanted[corp] = int(rng.choice(len(TRAINS_WANTED), p=TRAINS_WANTED))
    by_type: dict[int, list[int]] = {}
    for action, info in actions:
        by_type.setdefault(info.type, []).append(action)
    passes = by_type.get(A.ACTION_PASS)
    if not passes or TRAINS.corp_total(state, corp) < trains_wanted[corp]:
        if A.ACTION_BUY_CORP_TRAIN in by_type and rng.random() < CORP_TRAIN_CHANCE:
            return _choose_evenly(by_type[A.ACTION_BUY_CORP_TRAIN], rng)
        if A.ACTION_BUY_DEPOT_TRAIN in by_type:
            return by_type[A.ACTION_BUY_DEPOT_TRAIN][0]
    return passes[0] if passes else _choose_evenly([action for action, _ in actions], rng)


def _other_choice(state: GameState, phase: int, actions: Actions, habits: Habits, rng: np.random.Generator) -> int:
    """The rest of an operating turn, and MF's port tile: track near home, seldom a token or a private's use."""
    infos, pass_weight = [info for _, info in actions], 1.0
    if phase == K.DPHASE_TRACK:
        home = D.CORP_HOME[TURN.operating_corp(state)]
        pass_weight, weights = TRACK_PASS_WEIGHT, [HOME_HEX_WEIGHT if info.hex == home else 1.0 for info in infos]
    elif phase == K.DPHASE_TOKEN:
        pass_weight, weights = TOKEN_PASS_CHANCE, [(1 - TOKEN_PASS_CHANCE) / max(len(actions) - 1, 1)] * len(actions)
    elif phase in (K.DPHASE_BUY_PRIVATE_PRE, K.DPHASE_BUY_PRIVATE_POST):
        use_weight = PRIVATE_USE_WEIGHT * habits.private_weight
        weights = [PRIVATE_SALE_WEIGHT if info.type == A.ACTION_BUY_PRIVATE else use_weight for info in infos]
    elif phase == K.DPHASE_SELECT_TRAIN:  # each rank half as likely as the one before it
        weights = [0.5**k for k in range(len(actions))]
    else:
        return _choose_evenly([action for action, _ in actions], rng)
    return _choose([(action, pass_weight if info.type == A.ACTION_PASS else weight)
                    for (action, info), weight in zip(actions, weights)], rng)


def _attempt(start: np.ndarray, target: int, stop: tuple[int, int], rng: np.random.Generator) -> Position | None:
    """Play from SR1's first decision to that of ``stop``, a round and its number; None if SR1 did not float
    ``target`` corporations."""
    state, trains_wanted, decisions = _state(start), {}, 0
    habits = Habits.draw(state, target, rng)
    while True:
        phase, now = GAME.decision_phase(state), (TURN.round(state), TURN.turn(state))
        if now != (K.ROUND_STOCK, 1) and _floated(state) != target:
            return None
        if now == stop:
            return Position(state._array.copy(), decisions)
        actions = _policy_actions(state, phase)
        if phase == K.DPHASE_STOCK:
            action = _stock_turn(state, actions, habits, rng)
        elif phase == K.DPHASE_PAR:
            action = _par_price(state, actions, habits, rng)
        elif phase == K.DPHASE_BUY_TRAIN:
            action = _train_purchase(state, actions, trains_wanted, rng)
        else:
            action = _other_choice(state, phase, actions, habits, rng)
        status = GAME.apply_action(state, action)
        assert status == STATUS_OK  # no game ends this early
        decisions += 1


def _all_own_something(state: GameState) -> bool:
    """Every player has a share or a private."""
    return all(any(PLAYERS[i].shares(state, c) for c in range(D.NUM_CORPS))
               or any(private.owner(state) == K.OWNER_PLAYER + i for private in PRIVATES)
               for i in range(TURN.num_players(state)))


def _play_stock_round(task: tuple[int, int, Position]) -> Position | None:
    """From SR1's position ``index``, the first decision of OR1 or SR2 with a drawn number of corporations floated."""
    index, repeat, start = task
    rng = np.random.default_rng((SEED, 2, index, repeat))
    floats, probabilities = FLOATS[GAME.num_players_from_row(start.row)]
    target = int(rng.choice(floats, p=probabilities))
    stop = ((K.ROUND_OPERATING, 1), (K.ROUND_STOCK, 2))[(index + repeat) % 2]
    for attempt in range(MAX_ATTEMPTS):
        if attempt and attempt % ATTEMPTS_PER_TARGET == 0:
            target = max(1, target - 1)
        end = _attempt(start.row, target, stop, rng)
        if end is not None and _all_own_something(_state(end.row)):
            return Position(end.row, start.decisions + end.decisions)
    return None


def _distinct(positions: Iterable[Position | None]) -> list[Position]:
    """The first position with each row, leaving out the games that gave none."""
    first: dict[bytes, Position] = {}
    for position in positions:
        if position is not None:
            first.setdefault(position.row.tobytes(), position)
    return list(first.values())


def _pick(cells: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` indices, or all if fewer, spread more evenly over ``cells`` than the pool is."""
    weights = np.bincount(cells)[cells] ** -EVENNESS
    return rng.choice(len(cells), min(count, len(cells)), replace=False, p=weights / weights.sum())


def _keep_auctions(pool: list[Position], count: int) -> list[Position]:
    """``count`` a player count, evened over the players' total cash and its spread."""
    kept, rng = [], np.random.default_rng(0)
    for players in PLAYER_COUNTS:
        group = [p for p in pool if GAME.num_players_from_row(p.row) == players]
        cash = np.array([[PLAYERS[i].cash(state) for i in range(players)] for state in (_state(p.row) for p in group)])
        features = np.stack([cash.sum(1), cash.std(1)], axis=1)
        low, high = np.percentile(features, (1, 99), axis=0)
        bins = np.clip((features - low) / (high - low) * CASH_BINS, 0, CASH_BINS - 1).astype(int)
        kept += [group[i] for i in _pick(bins[:, 0] * CASH_BINS + bins[:, 1], count, rng)]
    return kept


def _keep_stock_rounds(pool: list[Position], count: int) -> list[Position]:
    """``count`` a player count and round, evened over the corporations floated and their mean par."""
    kept, rng = [], np.random.default_rng(1)
    states = [(position, _state(position.row)) for position in pool]
    for players in PLAYER_COUNTS:
        for round_type in (K.ROUND_OPERATING, K.ROUND_STOCK):
            group = [(p, s) for p, s in states if (TURN.num_players(s), TURN.round(s)) == (players, round_type)]
            pars = [np.mean([corp.par_price(s) for corp in CORPS if corp.floated(s)]) for _, s in group]
            floated = np.array([_floated(s) for _, s in group])
            picked = _pick(floated * (len(PAR_EDGES) + 1) + np.digitize(pars, PAR_EDGES), count, rng)
            kept += [group[i][0] for i in np.sort(picked)]
    return kept


def _normalized(row: np.ndarray) -> np.ndarray:
    """``row`` with fresh caches, as self-play would hold it."""
    state = _state(row)
    reason = _normalize(GAME, state, np.empty((GAME.max_relation_edges, RELATION_RECORD_WIDTH), dtype=np.uint8))
    assert reason is None, reason
    return state._array


def _start_positions(name: str, positions: list[Position], run: Callable[..., Iterable[Any]]) -> StartPositions:
    """The file's contents, shuffled."""
    positions = [positions[i] for i in np.random.default_rng(7).permutation(len(positions))]
    rows = np.stack(list(run(_normalized, [p.row for p in positions])))
    states = [_state(row) for row in rows]
    return StartPositions(
        rows=rows,
        num_players=np.array([TURN.num_players(s) for s in states], dtype=np.int8),
        source_game=np.arange(len(rows), dtype=np.int32),  # each its own game; source_games only names the file
        decision_index=np.array([p.decisions for p in positions], dtype=np.int32),
        decisions_left=np.full(len(rows), -1, dtype=np.int32),  # unknown: the games were not played on
        game_phase=np.array([PHASE.current(s) for s in states], dtype=np.int8),
        decision_phase=np.array([GAME.decision_phase(s) for s in states], dtype=np.int8),
        round_type=np.array([TURN.round(s) for s in states], dtype=np.int8),
        source_games=np.array([f"{name}_random"]),
        phase_names=np.array(D.PHASE_NAMES),
        max_players=MAX_PLAYERS,
        layout_hash=state_layout_hash(),
        engine_options=json.dumps(engine_options(CONFIG), sort_keys=True),
    )


def build(auctions: int, sr1_rows: int, stock_rounds: int, econ_rows: int, workers: int) -> dict[str, StartPositions]:
    """The contents of both files, ``"sr1"`` and ``"econ"``; ``main`` describes the arguments."""
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        run = partial(pool.map, chunksize=40) if workers > 1 else map
        games = [(players, index) for players in PLAYER_COUNTS for index in range(auctions)]
        sr1 = _keep_auctions(_distinct(run(_play_auction, games)), sr1_rows)
        starts = [(index, repeat, start) for index, start in enumerate(sr1) for repeat in range(stock_rounds)]
        econ = _keep_stock_rounds(_distinct(run(_play_stock_round, starts)), econ_rows)
        return {name: _start_positions(name, kept, run) for name, kept in (("sr1", sr1), ("econ", econ))}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True, help="where to write the two files")
    parser.add_argument("--auctions", type=int, default=12_000, help="played for each player count")
    parser.add_argument("--sr1-rows", type=int, default=4_000, help="kept for each player count")
    parser.add_argument("--stock-rounds", type=int, default=3, help="played from each row kept, to OR1 and SR2 in turn")
    parser.add_argument("--econ-rows", type=int, default=2_000, help="kept for each player count and round")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    start = time.perf_counter()
    files = build(args.auctions, args.sr1_rows, args.stock_rounds, args.econ_rows, args.workers)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, positions in files.items():
        path = args.out_dir / f"random_starts_{name}.npz"
        save_start_positions(path, positions)
        counts = Counter(f"{n}p {K.Round(r).name}" for n, r in zip(positions.num_players, positions.round_type))
        print(f"{path}: " + ", ".join(f"{kind} {count}" for kind, count in sorted(counts.items())))
    print(f"{time.perf_counter() - start:.0f} s with {args.workers} workers")


if __name__ == "__main__":
    main()
