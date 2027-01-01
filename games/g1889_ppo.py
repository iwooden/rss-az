"""What ``train.ppo`` needs from 1889 beyond its ``games.Game``: a parallel
environment's game statistics, the bids it settles itself, the withholding probe,
and the human positions its matches start from."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import g1889.constants as K
import g1889.data.tables as D
from g1889.entities.bank import BANK
from g1889.entities.corp import CORPS
from g1889.entities.phase import PHASE
from g1889.entities.player import PLAYERS
from g1889.entities.private import PRIVATES, Private, topmost
from g1889.entities.trains import TRAINS
from g1889.entities.turn import TURN
from g1889.state import GameState
from games.g1889_starts import load_start_positions

if TYPE_CHECKING:
    import random

    from games import Game

BID_STEP, PRIVATE_VALUES, PRIVATE_NAMES = D.MIN_BID_INCREMENT, D.PRIVATE_VALUE, [private.sym for private in PRIVATES]
STOCK = K.DPHASE_STOCK

STAT_NAMES = (
    "decisions",      # made here in the game, from its start position on
    "from_opening",   # 1 if it started from the opening
    "num_players",
    "trains_5", "trains_6", "trains_D",  # held by corps at the end
    "game_phase",     # at the end, an index into D.PHASE_NAMES (0 = "2" ... 5 = "D")
    "mean_par",       # yen, over parred corps; 0 if none
    "corps_parred", "corps_floated",
    "bank_broke", "bankrupt",  # how it ended
    "max_net_worth", "mean_net_worth",
    "auction_decisions",
    "auction_max_spent",  # yen, by one player; 0 if it started after the auction
)


def offers(state: GameState, phase: int, ids: Sequence[int]) -> dict[int, tuple[Private, int]]:
    """Those of AUCTION's or BID's ``ids`` that buy a private or bid on one: which, and for how
    much yen, where AUCTION only names it the least."""
    if phase == K.DPHASE_AUCTION:
        named = {i: PRIVATES[topmost(state) if i == K.AUCTION_BUY else i - K.AUCTION_BID + 1] for i in ids if i != K.AUCTION_PASS}
        return {i: (private, private.min_bid(state)) for i, private in named.items()}
    closed = TURN.auction_private(state)
    private = PRIVATES[closed if closed >= 0 else TURN.pending_private(state)]
    least = private.min_bid(state)
    return {i: (private, least + D.MIN_BID_INCREMENT * (i - K.BID_POINT)) for i in ids if i != K.BID_DROP}


class GameStats:
    """One environment's statistics, a game at a time."""

    def __init__(self) -> None:
        self.in_auction = False
        self._from_opening = False
        self._opening_cash: list[int] = []
        self._auction_decisions = self._auction_max_spent = self._sold = 0
        self._bids: list[int] = []

    def start(self, state: GameState, from_opening: bool) -> None:
        self._from_opening = from_opening
        self.in_auction = from_opening and TURN.round(state) == K.ROUND_AUCTION
        self._opening_cash = [PLAYERS[p].cash(state) for p in range(TURN.num_players(state))]
        self._auction_decisions = self._auction_max_spent = self._sold = 0

    def before_auction_move(self, state: GameState, phase: int, action: int) -> None:
        """Call before each move made while ``in_auction``, and ``after_auction_move`` after it."""
        self._bids = [private.high_bid(state) for private in PRIVATES]
        for private, bid in offers(state, phase, [action]).values():
            self._bids[private.private_id] = bid

    def after_auction_move(self, state: GameState) -> list[tuple[int, int, int]]:
        """The privates that the move sold, and those it led the engine to sell: each one's
        number, its buyer, and the yen paid."""
        sales = []  # from the top down; one without bids goes at its price
        for private in PRIVATES[self._sold:]:
            if private.owner(state) < K.OWNER_PLAYER:
                break
            p = private.private_id
            sales.append((p, private.owner(state) - K.OWNER_PLAYER, self._bids[p] or private.price(state)))
        self._sold += len(sales)
        self._auction_decisions += 1
        if TURN.round(state) != K.ROUND_AUCTION:
            self.in_auction = False
            self._auction_max_spent = max(
                cash - PLAYERS[p].cash(state) for p, cash in enumerate(self._opening_cash))
        return sales

    def finish(self, state: GameState, decisions: int, scores: list[int]) -> tuple[float, ...]:
        """The finished game's ``STAT_NAMES``."""
        corps = range(D.NUM_CORPS)
        pars = [CORPS[c].par_price(state) for c in corps if CORPS[c].par_index(state) >= 0]
        return (
            decisions, self._from_opening, len(scores),
            *(sum(TRAINS.corp_trains(state, c, t) for c in corps) for t in (D.TRAIN_5, D.TRAIN_6, D.TRAIN_D)),
            PHASE.current(state), sum(pars) / max(len(pars), 1), len(pars),
            sum(CORPS[c].floated(state) for c in corps),
            BANK.broken(state), TURN.end_reason(state) == K.END_REASON_BANKRUPT,
            max(scores), sum(scores) / len(scores),
            self._auction_decisions, self._auction_max_spent,
        )


class ClosedCompany:
    """A company that nobody may start, in one environment: with a chance, drawn anew for
    each stock round from those not started yet."""

    def __init__(self, chance: float, rng: random.Random) -> None:
        self.chance, self.rng = chance, rng
        self.start()

    def start(self) -> None:
        """Call for each new game."""
        self._turn, self._corp = -1, -1

    def action(self, state: GameState) -> int:
        """What it rules out at a stock decision, or -1."""
        if TURN.turn(state) != self._turn:
            self._turn, acts = TURN.turn(state), self.rng.random() < self.chance
            left = [c for c, corp in enumerate(CORPS) if corp.president(state) < 0] if acts else []
            self._corp = self.rng.choice(left) if left else -1
        return K.STOCK_PAR + self._corp if self._corp >= 0 else -1


def settled_bid(state: GameState) -> int:
    """BID's id if ``state``'s ``auction_minimum_bids`` leaves one amount for the
    private just selected, else -1. The driver makes that bid by itself under the
    game's own options, but not under one seat's, nor at a start position."""
    due = state.auction_minimum_bids and TURN.step(state) == K.STEP_BID and TURN.auction_private(state) < 0
    return K.BID_POINT if due else -1


def follow_prices(states: list[GameState], seen: list[GameState]) -> None:
    """Make each game read its actor's TRAIN_PRICE choice as the actor sees it,
    under ``seen``'s ``train_price_keep_one``."""
    for state, view in zip(states, seen):
        state.train_price_keep_one = view.train_price_keep_one


def withhold_probe(game: Game) -> tuple[int, int]:
    """DIVIDEND's decision phase, and its unified slot for withholding."""
    phase = int(K.DPHASE_DIVIDEND)
    return phase, game.policy.offsets[phase] + int(K.DIVIDEND_WITHHOLD)


def human_positions(path: str | Path, position: str, num_players: int, max_players: int) -> np.ndarray:
    """State rows of a start file's ``num_players``-player games: ``sr1``, each
    game's first position if it is in the first stock round, or ``q1`` to
    ``q4``, a quarter of its decisions."""
    file = load_start_positions(Path(path), max_players)
    chosen = file.num_players == num_players
    if position == "sr1":
        order = np.lexsort((file.decision_index, file.source_game))
        order = order[chosen[order]]
        first = order[np.unique(file.source_game[order], return_index=True)[1]]
        return file.rows[first[(file.round_type[first] == int(K.ROUND_STOCK)) & (file.game_phase[first] == 0)]]
    quarter = int(position[1:])
    share = file.decision_index / (file.decision_index + file.decisions_left)
    return file.rows[chosen & (share > (quarter - 1) / 4) & (share <= quarter / 4)]
