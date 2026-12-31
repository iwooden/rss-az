"""Personalities (``PPOConfig.personalities``): seats that the network being trained
plays under a rule, so that it also learns against players unlike itself.

At certain decisions the rule limits the legal moves, and the network chooses
among those left by its own preference. So these players get stronger with the
network, and need none of their own. An environment's worker has one object for
each such seat, for one game (``train.ppo.vec_env``).
"""

from __future__ import annotations

from collections.abc import Sequence
from random import Random
from typing import Any

import g1889.constants as K
import g1889.data.tables as D
from g1889.actions import lay_candidates_py, lay_hexes_py
from g1889.entities.bank import BANK, BANK_ACCOUNT
from g1889.entities.build import BuildLimits, build_distances_after_py, build_distances_py
from g1889.entities.corp import CORPS
from g1889.entities.hexmap import MAP
from g1889.entities.player import PLAYERS
from g1889.entities.private import PRIVATES, Private, topmost
from g1889.entities.turn import TURN
from g1889.state import GameState
from games.g1889 import _scratch_state

FLOAT_SHARES = D.FLOAT_PERCENT * int(K.SHARES_PER_CORP) // 100  # that must leave the IPO
FLOAT_COST = FLOAT_SHARES * D.PAR_PRICE[0]  # of floating a company alone
AUCTION, BID, STOCK, PAR, SELL_AMOUNT, TRACK, TILE, DIVIDEND = (int(phase) for phase in (
    K.DPHASE_AUCTION, K.DPHASE_BID, K.DPHASE_STOCK, K.DPHASE_PAR, K.DPHASE_SELL_AMOUNT,
    K.DPHASE_TRACK, K.DPHASE_TILE, K.DPHASE_DIVIDEND))
KOUCHI, *ACROSS = (D.HEX_RC[D.HEX_IDS.index(hex_id)] for hex_id in (  # among the revenue centers
    "F9", "F3", "G4", "H7", "I4", "K8"))  # Kouchi; Saijou, Niihama, Ikeda, Kotohira, Tokushima


class Personality:
    """One seat's, for one game."""

    default_chance = 1.0
    phases: tuple[int, ...]  # the decisions its rule is about

    def __init__(self, player: int, chance: float, rng: Random) -> None:
        self.player, self.chance, self.rng = player, chance, rng
        self.draws: dict[tuple[int, ...], bool] = {}

    @property
    def acts(self) -> int:
        """How often its rule has acted: the companies and rounds it was drawn for."""
        return sum(self.draws.values())

    def drawn(self, state: GameState, corp: int) -> bool:
        """Whether the rule acts on ``corp`` in this round, to be asked only where it
        can. Its chance is drawn once for each company in each stock or operating
        round, so that it doesn't grow with the number of decisions."""
        key = TURN.turn(state), TURN.round(state), TURN.or_num(state), corp
        if key not in self.draws:
            self.draws[key] = self.rng.random() < self.chance
        return self.draws[key]

    def ready(self, state: GameState) -> bool:
        """Whether the rule can act in a game that starts at ``state``."""
        return True

    def over(self, state: GameState) -> bool:
        """Whether the seat is like any other from now on, and trains the policy."""
        return False

    def allowed(self, state: GameState, phase: int, ids: list[int]) -> list[int]:
        """Those of the legal phase-local ``ids`` the rule leaves; if none, all are."""
        raise NotImplementedError


class Floater(Personality):
    """Starts a company drawn at random as soon as it can float one alone, and buys
    its shares until it floats. In the auction it keeps the cash for that. Then, or
    after the first stock round, it is over: the network practices running companies
    it would not have started. Its chance is drawn once, for the game."""

    phases = AUCTION, BID, STOCK, PAR
    corp = -1  # the one it started

    @property
    def acts(self) -> int:
        return int(self.corp >= 0)

    def _can_start(self, state: GameState) -> bool:
        return (PLAYERS[self.player].cash(state) >= FLOAT_COST
                and all(corp.president(state) != self.player for corp in CORPS))

    def ready(self, state: GameState) -> bool:
        return (not self.over(state) and (TURN.round(state) == K.ROUND_AUCTION or self._can_start(state))
                and self.rng.random() < self.chance)

    def over(self, state: GameState) -> bool:
        return (TURN.turn(state) > 1 or TURN.round(state) == K.ROUND_OPERATING
                or self.corp >= 0 and CORPS[self.corp].floated(state))

    def _fits(self, state: GameState, private: Private, steps: int = 0) -> bool:
        """Whether it can pay the lowest bid on ``private``, or one ``steps`` above it, and
        still float a company alone, should it win every other private it is the highest
        bidder on. Where it is not, it can still drop out."""
        me = PLAYERS[self.player]
        bids = [(me.bid(state, p.private_id), p.high_bid(state)) for p in PRIVATES if p is not private]
        won = sum(bid for bid, highest in bids if bid == highest)
        return me.cash(state) - won - private.min_bid(state) - D.MIN_BID_INCREMENT * steps >= FLOAT_COST

    def allowed(self, state: GameState, phase: int, ids: list[int]) -> list[int]:
        if phase == AUCTION:
            return [i for i in ids if i == K.AUCTION_PASS or self._fits(
                state, PRIVATES[topmost(state) if i == K.AUCTION_BUY else i - K.AUCTION_BID + 1])]
        if phase == BID:
            closed = TURN.auction_private(state)
            private = PRIVATES[closed if closed >= 0 else TURN.pending_private(state)]
            return [i for i in ids if i == K.BID_DROP or self._fits(state, private, i - K.BID_POINT)]
        if self.corp >= 0:
            if phase == PAR:
                cash = PLAYERS[self.player].cash(state)
                return [k for k in ids if FLOAT_SHARES * D.PAR_PRICE[k] <= cash]
            return [i for i in ids if i == K.STOCK_IPO + self.corp]
        corps = [i - K.STOCK_PAR for i in ids if 0 <= i - K.STOCK_PAR < D.NUM_CORPS] if phase == STOCK else []
        if corps and self._can_start(state):
            self.corp = self.rng.choice(corps)
            return [K.STOCK_PAR + self.corp]
        return ids


class _President(Personality):
    """Does something about the sales in stock rounds that cost it a presidency."""

    phases = STOCK, SELL_AMOUNT

    def spare(self, state: GameState, corp: int) -> int | None:
        """The most shares that it can sell of a company it presides over and stay
        president: until another player holds more, as a tie changes nothing (rules
        §6.5). None if it is not president."""
        if CORPS[corp].president(state) != self.player:
            return None
        held = [PLAYERS[p].shares(state, corp) for p in range(TURN.num_players(state))]
        return held.pop(self.player) - max(held)

    def costly(self, state: GameState, ids: list[int]) -> dict[int, int]:
        """By company it may sell: ``spare``, where selling all it may would cost the presidency."""
        corps = [i - K.STOCK_SELL for i in ids if 0 <= i - K.STOCK_SELL < D.NUM_CORPS]
        spares = {corp: self.spare(state, corp) for corp in corps}
        return {corp: spare for corp, spare in spares.items()
                if spare is not None and spare < CORPS[corp].max_sale(state, self.player)}


class Loyal(_President):
    """Makes no such sale. It may still be outbought."""

    def allowed(self, state: GameState, phase: int, ids: list[int]) -> list[int]:
        if phase == STOCK:
            kept = {K.STOCK_SELL + corp for corp, spare in self.costly(state, ids).items()
                    if spare < 1 and self.drawn(state, corp)}
            return [i for i in ids if i not in kept]
        spare = self.spare(state, corp := TURN.pending_corp(state))
        if spare is None or spare >= len(ids) or not self.drawn(state, corp):
            return ids
        return [n for n in ids if n < spare]  # n is a sale of n + 1


class Dumper(_President):
    """Sells all it may of a company once another player can be left as its president."""

    default_chance = 0.5

    def allowed(self, state: GameState, phase: int, ids: list[int]) -> list[int]:
        if phase == STOCK:
            return [K.STOCK_SELL + corp for corp in self.costly(state, ids) if self.drawn(state, corp)]
        spare = self.spare(state, corp := TURN.pending_corp(state))
        return ids[-1:] if spare is not None and spare < len(ids) and self.drawn(state, corp) else ids


class Payer(Personality):
    """Pays every dividend it can."""

    phases = DIVIDEND,
    choice = int(K.DIVIDEND_PAYOUT)

    def allowed(self, state: GameState, phase: int, ids: list[int]) -> list[int]:
        return [self.choice] if len(ids) > 1 and self.drawn(state, TURN.operating_corp(state)) else ids


class Withholder(Payer):
    """Withholds some of the dividends that it could pay."""

    default_chance = 0.25
    choice = int(K.DIVIDEND_WITHHOLD)


class Connector(Personality):
    """Joins Kouchi to the cities north and east of it, where a company of its can, whatever
    that earns: it lays only track that leaves the nearest one not joined yet fewer lays
    away (g1889/entities/build.pyx), and withholds while the next such lay is too dear."""

    phases = TRACK, TILE, DIVIDEND

    def pieces(self, state: GameState, hex: int) -> list[int]:
        """The operating corp's lays at ``hex`` that do so, as TILE numbers them."""
        now = build_distances_py(state)[KOUCHI, ACROSS]
        apart = now[now > 0]
        if not len(apart):
            return []
        nearest, pieces, after = now == apart.min(), [], _scratch_state(state, state._array.copy())
        for k, (tile, rotation) in enumerate(lay_candidates_py(state, hex)):
            after._array[:] = state._array
            MAP.lay(after, hex, tile, rotation)
            if (build_distances_after_py(state, after, hex)[KOUCHI, ACROSS] < now)[nearest].any():
                pieces.append(k)
        return pieces

    def allowed(self, state: GameState, phase: int, ids: list[int]) -> list[int]:
        corp = TURN.operating_corp(state)
        if phase == DIVIDEND:
            return [int(K.DIVIDEND_WITHHOLD)] if self.saves(state, corp) and self.drawn(state, corp) else ids
        if phase == TILE:
            kept = self.pieces(state, TURN.pending_hex(state))
        else:
            kept = [i for i in ids if i >= K.TRACK_HEX and self.pieces(state, D.TRACK_HEXES[i - K.TRACK_HEX])]
        return kept if kept and self.drawn(state, corp) else ids

    def saves(self, state: GameState, corp: int) -> bool:
        """Whether it has such a lay, but none that its treasury can pay."""
        if CORPS[corp].cash(state) >= BuildLimits.LAY_COST:
            return False
        rich = _scratch_state(state, state._array.copy())
        BANK.transfer(rich, BANK_ACCOUNT, K.OWNER_CORP + corp, BuildLimits.LAY_COST)
        costs = [MAP.lay_cost(rich, hex, corp) for hex in lay_hexes_py(rich) if self.pieces(rich, hex)]
        return min(costs, default=0) > CORPS[corp].cash(state)


PERSONALITIES: dict[str, type[Personality]] = {
    "floater": Floater, "loyal": Loyal, "payer": Payer, "withholder": Withholder, "dumper": Dumper,
    "connector": Connector,
}


def with_chances(personalities: Sequence[Sequence[Any]]) -> list[tuple[str, float, float]]:
    """``PPOConfig.personalities`` as (name, weight, chance), with the default chances filled in."""
    if unknown := sorted({name for name, *_ in personalities} - set(PERSONALITIES)):
        raise ValueError(f"unknown personalities {unknown}; choose from {sorted(PERSONALITIES)}")
    full = []
    for name, weight, *rest in personalities:
        chance, = rest or [PERSONALITIES[name].default_chance]
        full.append((name, weight, chance))
    return full
