"""Personalities (``PPOConfig.personalities``): seats that the network being trained
plays under a rule, so that it also learns against players unlike itself.

At certain decisions the rule limits the legal moves, and the network chooses
among those left by its own preference; only ``Second`` picks the move itself. So
these players get stronger with the network, and need none of their own. An
environment's worker has one object for each such seat, for one game
(``train.ppo.vec_env``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from g1889.entities.private import PRIVATES, Private
from g1889.entities.turn import TURN
from g1889.state import GameState
from games.g1889 import _scratch_state
from games.g1889_ppo import offers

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
    count = 0  # how often its rule has acted without a draw

    def __init__(self, player: int, chance: float, rng: Random, options: Mapping[str, Any] | None = None) -> None:
        """``options`` are ``PPOConfig``'s for its rule, and with them ``private_prices``,
        what each private goes for (``VecEnv``)."""
        self.player, self.chance, self.rng, self.options = player, chance, rng, options or {}
        self.draws: dict[tuple[int, ...], bool] = {}

    @property
    def acts(self) -> int:
        """How often its rule has acted: with a draw, the companies and rounds it was drawn for."""
        return self.count + sum(self.draws.values())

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

    def _fits(self, state: GameState, private: Private, yen: int) -> bool:
        """Whether it can pay ``yen`` for ``private`` and still float a company alone,
        should it win every other private it is the highest bidder on. Where it is not,
        it can still drop out."""
        me = PLAYERS[self.player]
        bids = [(me.bid(state, p.private_id), p.high_bid(state)) for p in PRIVATES if p is not private]
        won = sum(bid for bid, highest in bids if bid == highest)
        return me.cash(state) - won - yen >= FLOAT_COST

    def allowed(self, state: GameState, phase: int, ids: list[int]) -> list[int]:
        if phase in (AUCTION, BID):
            offered = offers(state, phase, ids)
            return [i for i in ids if i not in offered or self._fits(state, *offered[i])]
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


class _Buyer(Personality):
    """Has a rule for the auction, in games that start in it, and is over when that is. Its
    chance is drawn once, for the game."""

    phases = AUCTION, BID

    def ready(self, state: GameState) -> bool:
        return not self.over(state) and self.rng.random() < self.chance

    def over(self, state: GameState) -> bool:
        return TURN.round(state) != K.ROUND_AUCTION

    def leads(self, state: GameState, private: Private) -> bool:
        return 0 < PLAYERS[self.player].bid(state, private.private_id) == private.high_bid(state)

    def bids(self, state: GameState, offered: dict[int, tuple[Private, int]], others: list[int]) -> list[int]:
        """Those the rule leaves of the moves ``offered``, by what they pay for which private,
        and of ``others``: to pass or to drop out, if it is legal."""
        raise NotImplementedError

    def allowed(self, state: GameState, phase: int, ids: list[int]) -> list[int]:
        offered = offers(state, phase, ids)
        # If none, it may not pass (auction_pass_limit), and the first buys the topmost at its price.
        kept = self.bids(state, offered, [i for i in ids if i not in offered]) or ids[:1]
        self.count += len(kept) < len(ids)
        return kept


class Tweaker(_Buyer):
    """Values each private at what it has gone for lately and an offset drawn for the game,
    in steps of a bid, within ``tweaker_spread`` of it. It pays no more, and doesn't pass or
    drop out while it can get one with an offset above 0 for that, unless it leads there."""

    def ready(self, state: GameState) -> bool:
        if not super().ready(state):
            return False
        step = D.MIN_BID_INCREMENT
        most = self.options["tweaker_spread"] // step
        self.offsets = [step * self.rng.randint(-most, most) for _ in PRIVATES]
        self.values = [step * round(price / step) + offset
                       for price, offset in zip(self.options["private_prices"], self.offsets)]
        return True

    def bids(self, state: GameState, offered: dict[int, tuple[Private, int]], others: list[int]) -> list[int]:
        kept = {i: private for i, (private, yen) in offered.items() if yen <= self.values[private.private_id]}
        wanted = any(self.offsets[private.private_id] > 0 and not self.leads(state, private) for private in kept.values())
        return [*kept] if wanted else [*others, *kept]


class Gobbler(_Buyer):
    """Collects privates: while it can get one for its face value and at most the share
    ``gobbler_premium`` of it more, and does not lead there, it takes one or bids the least it
    may. Those that another player leads come first, as that player gets them otherwise."""

    def bids(self, state: GameState, offered: dict[int, tuple[Private, int]], others: list[int]) -> list[int]:
        wanted = {i: private for i, (private, yen) in offered.items()
                  if yen == private.min_bid(state) and not self.leads(state, private)
                  and yen <= (1 + self.options["gobbler_premium"]) * D.PRIVATE_VALUE[private.private_id]}
        return [i for i, private in wanted.items() if private.high_bid(state)] or [*wanted] or others


class Second(Personality):
    """Plays the second likeliest move where the network is unsure. That takes the network's
    output, so the rule is where moves are drawn (``train.ppo.learner.second_choices``),
    which report when it acts."""

    phases = ()


PERSONALITIES: dict[str, type[Personality]] = {
    "floater": Floater, "loyal": Loyal, "payer": Payer, "withholder": Withholder, "dumper": Dumper,
    "connector": Connector, "tweaker": Tweaker, "gobbler": Gobbler, "second": Second,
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
