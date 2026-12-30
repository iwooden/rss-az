"""The private auction: AUCTION and BID, a closed auction's included
(1889/engine-design.md §5.2, §6.1; Ruby's ``step/waterfall_auction.rb``).

Covers purchases of the topmost private, bids and their cash limits,
resolution chains, closed auctions, rounds of passes (A's discount down to the
free A, and payouts), priority, the pass cap, and the policy against the
engine-legal sets. ``tests/g1889/replay/test_auction_scripts.py`` checks the
same paths against Ruby.
"""

import numpy as np
import pytest

import g1889.actions as A
import g1889.constants as K
import g1889.data.tables as D
from g1889.driver import DRIVER, STATUS_INVALID, STATUS_OK
from g1889.entities.bank import BANK, BANK_ACCOUNT
from g1889.entities.player import PLAYERS
from g1889.entities.private import PRIVATES, topmost
from g1889.entities.turn import TURN
from g1889.state import GameState

from tests.g1889.phases.conftest import (
    apply_and_verify, bid_slot, end_auction, enter_auction, enter_stock_round, exact_id, find_legal_action,
    get_legal_actions, legal_ids, new_game, policy_ids,
)

TR, MF, ER, SMR, DR, SIR, UTF = range(D.NUM_PRIVATES)


# =============================================================================
# HELPERS
# =============================================================================

def buy(state):
    return apply_and_verify(state, K.AUCTION_BUY, 'buy the topmost')


def pass_turn(state):
    """Pass in AUCTION, or drop out of a closed auction in BID."""
    assert TURN.step(state) == K.STEP_AUCTION or TURN.auction_private(state) >= 0
    return apply_and_verify(state, 0, 'pass')


def passes(state, count):
    for _ in range(count):
        pass_turn(state)


def _amount_id(state, amount):
    """BID's grid point for ``amount`` when it is one, else its exact id."""
    p = TURN.auction_private(state) if TURN.auction_private(state) >= 0 else TURN.pending_private(state)
    k, off = divmod(amount - PRIVATES[p].min_bid(state), D.MIN_BID_INCREMENT)
    return K.BID_POINT + k if off == 0 and 0 <= k < K.BID_POINTS else exact_id(state, amount)


def bid(state, private, amount):
    """Select ``private`` in AUCTION and bid ``amount`` in BID (or let the
    driver bid when the minimum is the only point)."""
    player = TURN.active_player(state)
    result = apply_and_verify(state, bid_slot(private), f'select {private}')
    if not result.forced:
        result = apply_and_verify(state, _amount_id(state, amount), f'bid {amount}')
    assert PLAYERS[player].bid(state, private) == amount
    return result


def raise_to(state, amount):
    """Raise in a closed auction."""
    assert TURN.step(state) == K.STEP_BID and TURN.auction_private(state) >= 0
    return apply_and_verify(state, _amount_id(state, amount), f'raise to {amount}')


def cash(state):
    return [PLAYERS[i].cash(state) for i in range(TURN.num_players(state))]


def owner(state, private):
    return PRIVATES[private].owner(state)


def bids_on(state, private):
    bids = (PLAYERS[i].bid(state, private) for i in range(TURN.num_players(state)))
    return {i: amount for i, amount in enumerate(bids) if amount}


@pytest.fixture
def state3():
    return new_game(3)


# =============================================================================
# THE OPENING
# =============================================================================

class TestOpening:
    def test_first_seat_opens_with_every_private_but_a_biddable(self, game_state):
        n = TURN.num_players(game_state)
        in_play = [p for p in range(D.NUM_PRIVATES) if owner(game_state, p) == K.OWNER_UNSOLD]
        assert in_play == list(range(5 if n == 2 else 6 if n == 3 else 7))
        assert TURN.active_player(game_state) == TURN.auction_turn(game_state) == 0
        assert TURN.priority_player(game_state) == 0
        # A has no bid slot: bidding on the topmost buys it at the bid, which buying at its price dominates (§5.1).
        assert legal_ids(game_state) == [K.AUCTION_PASS, K.AUCTION_BUY] + [bid_slot(p) for p in in_play[1:]]
        assert policy_ids(game_state) == legal_ids(game_state)


# =============================================================================
# BUYING THE TOPMOST
# =============================================================================

class TestBuyTopmost:
    def test_buy_pays_the_price_and_moves_priority_and_turn(self, game_state):
        n, bank = TURN.num_players(game_state), BANK.cash(game_state)
        before = cash(game_state)
        buy(game_state)
        assert owner(game_state, TR) == K.OWNER_PLAYER and topmost(game_state) == MF
        assert cash(game_state) == [before[0] - 20] + before[1:] and BANK.cash(game_state) == bank + 20
        assert TURN.step(game_state) == K.STEP_AUCTION
        assert TURN.active_player(game_state) == TURN.auction_turn(game_state) == 1 % n
        assert TURN.priority_player(game_state) == 1 % n

    def test_the_next_topmost_sells_at_face(self, state3):
        buy(state3)
        buy(state3)
        assert owner(state3, MF) == K.OWNER_PLAYER + 1 and cash(state3) == [400, 390, 420]

    def test_a_bid_on_a_later_topmost_buys_it_at_the_bid(self, state3):
        """Engine-legal but outside the policy: Ruby takes a bid on the topmost as a purchase."""
        buy(state3)
        apply_and_verify(state3, find_legal_action(state3, type=A.ACTION_SELECT_BID, private=MF))
        assert TURN.step(state3) == K.STEP_BID and PRIVATES[MF].min_bid(state3) == 30
        apply_and_verify(state3, K.BID_POINT + 2)
        assert owner(state3, MF) == K.OWNER_PLAYER + 1 and cash(state3)[1] == 380
        assert TURN.priority_player(state3) == 2 and bids_on(state3, MF) == {}

    def test_replay_buys_private_0_at_a_bid_above_its_price(self, state3):
        """Private 0 has no bid slot; ``override_topmost_bid`` opens BID on it, and the amount buys it."""
        bids = [info.private for _, info in get_legal_actions(state3) if info.type == A.ACTION_SELECT_BID]
        assert TR not in bids and MF in bids
        history = []
        assert DRIVER.override_topmost_bid(state3, history) == STATUS_OK and history == []
        assert TURN.step(state3) == K.STEP_BID and TURN.pending_private(state3) == TR
        assert PRIVATES[TR].min_bid(state3) == 20
        apply_and_verify(state3, K.BID_POINT + 2)
        assert owner(state3, TR) == K.OWNER_PLAYER and cash(state3)[0] == 390
        assert TURN.priority_player(state3) == 1 and bids_on(state3, TR) == {}

    def test_replay_takes_an_exact_amount_above_the_grid_on_private_0(self, state3):
        DRIVER.override_topmost_bid(state3)
        apply_and_verify(state3, exact_id(state3, 23))
        assert owner(state3, TR) == K.OWNER_PLAYER and cash(state3)[0] == 397

    def test_the_override_is_invalid_where_auction_would_not_offer_the_bid(self, state3):
        row = state3._array.copy()
        BANK.transfer(state3, K.OWNER_PLAYER, BANK_ACCOUNT, 405)
        assert DRIVER.override_topmost_bid(state3) == STATUS_INVALID  # ¥15, short of A's ¥20
        state3._array[:] = row
        buy(state3)  # A is sold
        assert DRIVER.override_topmost_bid(state3) == STATUS_INVALID
        apply_and_verify(state3, bid_slot(ER))  # at BID
        assert DRIVER.override_topmost_bid(state3) == STATUS_INVALID
        state = new_game(3)
        end_auction(state, [0])
        enter_stock_round(state, 0)  # past the auction
        assert DRIVER.override_topmost_bid(state) == STATUS_INVALID

    def test_buy_needs_cash_beyond_other_bids(self, state3):
        """¥405 on SIR leaves ¥15: neither A nor a new bid is affordable, but raising SIR is."""
        bid(state3, SIR, 405)
        passes(state3, 2)
        assert legal_ids(state3) == [K.AUCTION_PASS, bid_slot(SIR)]

    def test_a_player_with_only_the_pass_is_passed_by_the_driver(self, state3):
        """Here the forced pass completes a round of passes."""
        bid(state3, SIR, 420)
        pass_turn(state3)
        result = pass_turn(state3)
        assert result.forced == [(K.DPHASE_AUCTION, K.AUCTION_PASS)]
        assert TURN.auction_discount(state3) == 5 and TURN.active_player(state3) == 1


# =============================================================================
# BIDS
# =============================================================================

class TestBids:
    def test_bid_holds_cash_without_paying(self, state3):
        bid(state3, ER, 55)
        assert bids_on(state3, ER) == {0: 55} and cash(state3) == [420] * 3
        assert PLAYERS[0].available(state3) == 365 and TURN.active_player(state3) == 1
        assert PRIVATES[ER].min_bid(state3) == 60

    def test_bid_grid_starts_at_the_minimum(self, state3):
        bid(state3, ER, 45)
        apply_and_verify(state3, bid_slot(ER))
        infos = [info for _, info in get_legal_actions(state3)]
        assert [i.count for i in infos] == list(range(K.BID_POINTS))  # ¥50, ¥55, ... ¥125
        assert all(i.type == A.ACTION_PRICE_POINT for i in infos)
        apply_and_verify(state3, K.BID_POINT + 3)
        assert bids_on(state3, ER) == {0: 45, 1: 65}

    def test_bid_grid_and_range_stop_at_available_cash(self, state3):
        """Cash less the player's other bids caps a bid: ¥70 after ¥350 on SIR."""
        bid(state3, SIR, 350)
        passes(state3, 2)
        apply_and_verify(state3, bid_slot(ER))
        assert legal_ids(state3) == [K.BID_POINT + k for k in range(6)]  # ¥45-70
        assert A.is_legal_action_py(state3, exact_id(state3, 70))
        assert not A.is_legal_action_py(state3, exact_id(state3, 71))
        assert not A.is_legal_action_py(state3, exact_id(state3, 44))

    def test_a_private_without_an_affordable_bid_cannot_be_selected(self, state3):
        bid(state3, SIR, 385)
        passes(state3, 2)
        assert bid_slot(MF) in legal_ids(state3)  # ¥35 of ¥35
        assert bid_slot(ER) not in legal_ids(state3)

    def test_raising_an_own_bid_reuses_its_cash(self, state3):
        bid(state3, SIR, 400)
        passes(state3, 2)
        bid(state3, SIR, 420)
        assert bids_on(state3, SIR) == {0: 420} and PLAYERS[0].available(state3) == 0

    def test_off_grid_amounts_are_exact_ids(self, state3):
        apply_and_verify(state3, bid_slot(ER))
        apply_and_verify(state3, exact_id(state3, 47))
        assert bids_on(state3, ER) == {0: 47} and PRIVATES[ER].min_bid(state3) == 52

    def test_a_single_point_bid_is_forced(self, state3):
        """With cash for only the minimum, BID has one policy point, which the driver applies."""
        bid(state3, SIR, 375)
        passes(state3, 2)
        result = apply_and_verify(state3, bid_slot(ER))
        assert result.forced == [(K.DPHASE_BID, K.BID_POINT)]
        assert bids_on(state3, ER) == {0: 45} and TURN.step(state3) == K.STEP_AUCTION

    def test_a_bid_clears_only_the_bidders_pass(self, state3):
        pass_turn(state3)
        bid(state3, MF, 35)
        assert [PLAYERS[i].passed(state3) for i in range(3)] == [True, False, False]
        pass_turn(state3)
        bid(state3, MF, 40)
        assert [PLAYERS[i].passed(state3) for i in range(3)] == [False, False, True]


# =============================================================================
# RESOLUTION CHAINS
# =============================================================================

class TestResolutionChain:
    def test_single_bids_sell_in_a_chain(self, state3):
        bid(state3, MF, 35)
        bid(state3, ER, 45)
        buy(state3)
        assert [owner(state3, p) for p in (TR, MF, ER)] == [K.OWNER_PLAYER + 2, K.OWNER_PLAYER, K.OWNER_PLAYER + 1]
        assert cash(state3) == [385, 375, 400] and topmost(state3) == SMR
        assert all(PLAYERS[i].committed(state3) == 0 for i in range(3))
        # A sale by resolution leaves priority with the player after the buyer.
        assert TURN.step(state3) == K.STEP_AUCTION
        assert TURN.active_player(state3) == TURN.priority_player(state3) == 0

    def test_a_chain_stops_at_a_private_without_bids(self, state3):
        bid(state3, ER, 45)
        buy(state3)
        assert topmost(state3) == MF and bids_on(state3, ER) == {0: 45}

    def test_a_chain_that_sells_everything_opens_the_stock_round(self):
        state = new_game(2)
        enter_auction(state, 1, bids=[(0, MF, 35), (1, ER, 45), (0, SMR, 55), (1, DR, 65)])
        pass_turn(state)
        buy(state)
        assert [owner(state, p) for p in range(5)] == [0, 0, 1, 0, 1]
        assert (TURN.round(state), TURN.step(state)) == (K.ROUND_STOCK, K.STEP_STOCK)
        # The turn player after the purchase opens the SR and holds priority.
        assert TURN.active_player(state) == TURN.priority_player(state) == TURN.auction_turn(state) == 1
        assert not any(PLAYERS[i].passed(state) for i in range(2))


# =============================================================================
# CLOSED AUCTIONS
# =============================================================================

@pytest.fixture
def closed4():
    """Four players: MF has bids of ¥35 (0), ¥40 (1), and ¥45 (2); player 3 buys A."""
    state = new_game(4)
    bid(state, MF, 35)
    bid(state, MF, 40)
    bid(state, MF, 45)
    buy(state)
    return state


class TestClosedAuction:
    def test_several_bids_open_a_closed_auction_led_by_the_lowest_bidder(self, closed4):
        """Ruby: the lowest bidder acts (the rulebook goes clockwise from the high bidder)."""
        assert (TURN.step(closed4), TURN.auction_private(closed4)) == (K.STEP_BID, MF)
        assert TURN.active_player(closed4) == 0
        assert TURN.auction_turn(closed4) == TURN.priority_player(closed4) == 0
        assert PRIVATES[MF].min_bid(closed4) == 50
        assert legal_ids(closed4) == [K.BID_DROP] + [K.BID_POINT + k for k in range(K.BID_POINTS)]
        assert policy_ids(closed4) == legal_ids(closed4)

    def test_a_raise_hands_the_turn_to_the_new_lowest_bidder(self, closed4):
        raise_to(closed4, 55)
        assert bids_on(closed4, MF) == {0: 55, 1: 40, 2: 45} and TURN.active_player(closed4) == 1
        raise_to(closed4, 62)  # off the grid
        assert TURN.active_player(closed4) == 2 and PRIVATES[MF].min_bid(closed4) == 67

    def test_dropping_out_loses_the_bid_and_the_last_bidder_buys(self, closed4):
        pass_turn(closed4)
        assert bids_on(closed4, MF) == {1: 40, 2: 45} and TURN.active_player(closed4) == 1
        pass_turn(closed4)
        assert owner(closed4, MF) == K.OWNER_PLAYER + 2 and cash(closed4) == [420, 420, 375, 400]
        # Normal turns resume where they were: the closed auction leaves the turn alone.
        assert (TURN.step(closed4), TURN.auction_private(closed4)) == (K.STEP_AUCTION, -1)
        assert TURN.active_player(closed4) == 0

    @staticmethod
    def _closed_after_passes():
        """MF bids of ¥35 (0) and ¥40 (1); players 2 and 0 pass; player 1 buys A."""
        state = new_game(3)
        bid(state, MF, 35)
        bid(state, MF, 40)
        passes(state, 2)
        buy(state)
        assert TURN.active_player(state) == 0 and PLAYERS[0].passed(state) and PLAYERS[2].passed(state)
        return state

    def test_a_raise_clears_the_raisers_pass(self):
        state = self._closed_after_passes()
        raise_to(state, 45)
        assert not PLAYERS[0].passed(state) and PLAYERS[2].passed(state)

    def test_a_drop_keeps_the_droppers_pass(self):
        state = self._closed_after_passes()
        pass_turn(state)
        assert owner(state, MF) == K.OWNER_PLAYER + 1 and PLAYERS[0].passed(state)

    def test_a_bidder_who_cannot_raise_drops_out_by_force(self):
        """¥360 on SIR caps player 0's MF bid at ¥60; player 1 raises to ¥60."""
        state = new_game(3)
        bid(state, SIR, 360)
        bid(state, MF, 35)
        pass_turn(state)
        bid(state, MF, 40)
        buy(state)
        assert (TURN.step(state), TURN.active_player(state)) == (K.STEP_BID, 1)
        result = raise_to(state, 60)
        assert result.forced == [(K.DPHASE_BID, K.BID_DROP)]
        assert owner(state, MF) == K.OWNER_PLAYER + 1 and cash(state)[1] == 420 - 20 - 60

    def test_a_closed_auction_chains_into_the_next(self):
        state = new_game(3)
        enter_auction(state, 0, sold=[(TR, 2, 20)],
                      bids=[(0, MF, 35), (1, MF, 40), (2, ER, 45), (0, SMR, 55), (2, SMR, 60)])
        assert (TURN.auction_private(state), TURN.active_player(state)) == (MF, 0)
        pass_turn(state)  # MF to player 1; ER to player 2; SMR has two bids
        assert [owner(state, p) for p in (MF, ER)] == [K.OWNER_PLAYER + 1, K.OWNER_PLAYER + 2]
        assert (TURN.auction_private(state), TURN.active_player(state)) == (SMR, 0)


# =============================================================================
# ROUNDS OF PASSES
# =============================================================================

class TestAllPassed:
    def test_a_round_of_passes_takes_five_off_a(self, game_state):
        n = TURN.num_players(game_state)
        passes(game_state, n)
        assert TURN.auction_discount(game_state) == K.AUCTION_DISCOUNT_STEP == 5
        assert PRIVATES[TR].price(game_state) == 15 and PRIVATES[MF].price(game_state) == 30
        # Play continues with the player after the last passer; the passes clear.
        assert TURN.active_player(game_state) == 0 and not any(PLAYERS[i].passed(game_state) for i in range(n))
        assert TURN.auction_pass_payouts(game_state) == 0

    def test_a_reaching_zero_goes_free_to_the_player_after_the_last_passer(self, state3):
        """Not to the auction's first player, as the rulebook has it: rounds of
        passes from player 1 end with player 0. Ruby moves the turn to A's
        taker, then on again; priority stays with the first seat."""
        bid(state3, MF, 35)
        bank = BANK.cash(state3)
        passes(state3, 3 * 3)
        assert TURN.auction_discount(state3) == 15 and TURN.active_player(state3) == 1
        passes(state3, 3)
        assert owner(state3, TR) == K.OWNER_PLAYER + 1 and TURN.auction_discount(state3) == 20
        assert owner(state3, MF) == K.OWNER_PLAYER and BANK.cash(state3) == bank + 35  # A was free
        assert TURN.active_player(state3) == 2 and TURN.priority_player(state3) == 0 and topmost(state3) == ER

    def test_the_free_a_resolves_the_next_private(self):
        state = new_game(2)
        bid(state, MF, 35)
        bid(state, MF, 40)
        passes(state, 8)
        assert owner(state, TR) == K.OWNER_PLAYER  # the player after the last passer (1)
        assert (TURN.step(state), TURN.auction_private(state), TURN.active_player(state)) == (K.STEP_BID, MF, 0)
        assert TURN.auction_turn(state) == 1

    def test_a_free_a_whose_chain_sells_everything_ends_the_auction(self):
        """No purchase was made, yet priority leaves the first seat: it goes to the
        player after A's taker (``reorder_players``)."""
        state = new_game(2)
        enter_auction(state, 0, bids=[(0, MF, 35), (1, ER, 45), (0, SMR, 55), (1, DR, 65)])
        assert TURN.priority_player(state) == 0
        passes(state, 8)
        assert owner(state, TR) == K.OWNER_PLAYER and TURN.round(state) == K.ROUND_STOCK
        assert TURN.priority_player(state) == TURN.active_player(state) == 1

    def test_passes_with_a_sold_pay_revenue_to_owners(self, state3):
        buy(state3)
        buy(state3)
        bid(state3, SIR, 85)
        before, bank = cash(state3), BANK.cash(state3)
        passes(state3, 3)
        assert cash(state3) == [before[0] + 5, before[1] + 5, before[2]] and BANK.cash(state3) == bank - 10
        assert TURN.auction_pass_payouts(state3) == 1 and PRIVATES[ER].price(state3) == 40
        assert TURN.auction_discount(state3) == 0 and TURN.active_player(state3) == 0
        passes(state3, 3)
        assert TURN.auction_pass_payouts(state3) == 2 and cash(state3)[0] == before[0] + 10

    def test_passes_persist_across_other_players_turns(self, state3):
        """A round of passes is every flag set, not n passes in a row: a purchase
        clears only the buyer's flag (``process_bid``)."""
        pass_turn(state3)
        buy(state3)
        pass_turn(state3)
        assert [PLAYERS[i].passed(state3) for i in range(3)] == [True, False, True]
        bank = BANK.cash(state3)
        pass_turn(state3)  # player 0 again
        pass_turn(state3)  # player 1: everyone has passed
        assert BANK.cash(state3) == bank - 5 and TURN.auction_pass_payouts(state3) == 1


# =============================================================================
# PRIORITY
# =============================================================================

class TestPriority:
    def test_priority_follows_the_last_turn_purchase_only(self, state3):
        """Bids and sales by resolution leave it alone."""
        pass_turn(state3)
        bid(state3, MF, 35)
        assert TURN.priority_player(state3) == 0
        buy(state3)  # player 2 buys A; MF sells to player 1 by resolution
        assert owner(state3, MF) == K.OWNER_PLAYER + 1 and TURN.priority_player(state3) == 0
        buy(state3)  # player 0 buys ER
        assert TURN.priority_player(state3) == 1
        pass_turn(state3)
        assert TURN.priority_player(state3) == 1

    def test_priority_survives_padding(self):
        state = new_game(3, max_players=6)
        buy(state)
        assert TURN.priority_player(state) == 1 and state.max_players == 6


# =============================================================================
# THE PASS CAP (policy only)
# =============================================================================

def _after_payouts(cap, payouts):
    """Three players, A sold to player 0, then ``payouts`` rounds of passes."""
    state = new_game(3, auction_pass_payout_cap=cap)
    buy(state)
    passes(state, 3 * payouts)
    return state


class TestPassCap:
    def test_the_cap_removes_the_pass_of_a_player_who_can_buy(self):
        state = _after_payouts(1, 1)
        assert K.AUCTION_PASS in legal_ids(state) and K.AUCTION_PASS not in policy_ids(state)
        assert K.AUCTION_BUY in policy_ids(state)
        apply_and_verify(state, K.AUCTION_PASS)  # the engine still takes it

    def test_the_pass_stays_before_the_cap(self):
        assert K.AUCTION_PASS in policy_ids(_after_payouts(1, 0))
        assert K.AUCTION_PASS in policy_ids(_after_payouts(2, 1))
        assert K.AUCTION_PASS not in policy_ids(_after_payouts(2, 2))

    def test_the_cap_off_keeps_the_pass(self):
        state = _after_payouts(0, 2)
        assert policy_ids(state) == [i for i in legal_ids(state) if i != bid_slot(MF)]

    def test_a_player_who_cannot_buy_may_only_pass(self):
        """¥400 on SIR leaves player 0 ¥20, short of MF's ¥30. Once capped, raising
        SIR would keep them short, so the pass is all the policy has."""
        state = new_game(3, auction_pass_payout_cap=1)
        bid(state, SIR, 400)
        buy(state)
        passes(state, 3)  # players 2, 0, and 1: a payout
        result = bid(state, ER, 45)  # player 2, whose pass the cap removed
        assert TURN.auction_pass_payouts(state) == 1
        assert result.forced == [(K.DPHASE_AUCTION, K.AUCTION_PASS)] and TURN.active_player(state) == 1
        assert PLAYERS[0].passed(state)

    def test_the_cap_leaves_a_closed_auction_alone(self):
        """Its private is the topmost, on which any raise is a purchase, and
        dropping out pays nobody: the policy keeps the drop and every raise."""
        state = _after_payouts(1, 1)  # player 1's turn
        bid(state, ER, 45)
        bid(state, ER, 50)
        buy(state)  # player 0 buys MF: ER's two bids close its auction
        assert (TURN.step(state), TURN.auction_private(state), TURN.active_player(state)) == (K.STEP_BID, ER, 1)
        assert policy_ids(state) == legal_ids(state) == [K.BID_DROP] + [K.BID_POINT + k for k in range(K.BID_POINTS)]

    @staticmethod
    def _capped_with_cash_on_sir():
        """Player 1 holds ¥350 on SIR, leaving ¥70 against MF's ¥30, after a payout."""
        state = new_game(3, auction_pass_payout_cap=1)
        buy(state)
        bid(state, SIR, 350)
        passes(state, 3)
        bid(state, ER, 45)
        bid(state, DR, 65)
        assert TURN.active_player(state) == 1 and TURN.auction_pass_payouts(state) == 1
        return state

    def test_a_capped_bid_must_leave_the_topmost_affordable(self):
        """Without this, players who outbid themselves on later privates never
        afford the topmost and the payouts go on forever (rules §12.9). Both
        halves of the cap apply at once: player 1 can buy MF, so the pass
        goes, and the raise on SIR, within the limit, stays."""
        state = self._capped_with_cash_on_sir()
        bids = [bid_slot(p) for p in (MF, ER, SMR, DR, SIR)]
        assert legal_ids(state) == [K.AUCTION_PASS, K.AUCTION_BUY] + bids
        assert policy_ids(state) == [K.AUCTION_BUY, bid_slot(SIR)]  # ER ¥50, SMR ¥55, DR ¥70 > ¥40
        apply_and_verify(state, bid_slot(SIR))
        assert legal_ids(state) == [K.BID_POINT + k for k in range(14)]  # ¥355-420
        assert policy_ids(state) == [K.BID_POINT + k for k in range(8)]  # ¥355-390, which leave ¥30

    def test_a_bid_selected_outside_the_policy_keeps_its_points(self):
        state = self._capped_with_cash_on_sir()
        apply_and_verify(state, bid_slot(ER))
        assert policy_ids(state) == legal_ids(state) == [K.BID_POINT + k for k in range(5)]  # ¥50-70

    @pytest.mark.parametrize('cap', [0, 1])
    def test_a_player_left_only_the_buy_is_made_to_buy(self, cap):
        """Player 1 outbids player 0's ¥385 on SIR with all of its cash, leaving
        player 0 ¥35: MF's ¥30 and nothing else. Once capped, the driver buys MF."""
        state = new_game(3, auction_pass_payout_cap=cap)
        bid(state, SIR, 385)
        bid(state, SIR, 420)
        buy(state)
        result = pass_turn(state)  # player 0; player 1 has only the pass
        assert result.forced == [(K.DPHASE_AUCTION, K.AUCTION_PASS)]
        result = pass_turn(state)  # player 2 completes the round: a payout
        assert TURN.auction_pass_payouts(state) == 1
        if cap:
            assert result.forced == [(K.DPHASE_AUCTION, K.AUCTION_BUY), (K.DPHASE_AUCTION, K.AUCTION_PASS)]
            assert owner(state, MF) == K.OWNER_PLAYER and TURN.active_player(state) == 2
        else:
            assert result.forced == [] and TURN.active_player(state) == 0
            assert policy_ids(state) == [K.AUCTION_PASS, K.AUCTION_BUY]


class TestPassLimit:
    """``auction_pass_limit``: the cap, on the payouts since the last sale."""

    @staticmethod
    def _started(limit, payouts=0):
        state = new_game(3, auction_pass_payout_cap=1)
        state.auction_pass_limit = limit
        buy(state)
        passes(state, 3 * payouts)
        return state

    def test_it_takes_the_cap_s_place(self):
        for payouts in range(4):
            state = self._started(3, payouts)
            assert TURN.auction_pass_payouts(state) == payouts
            assert (K.AUCTION_PASS in policy_ids(state)) == (payouts < 3) and K.AUCTION_PASS in legal_ids(state)

    def test_a_sale_starts_the_count_anew(self):
        """Each way to sell a private: a purchase, a sole bid, and a closed auction."""
        state = self._started(2, 2)  # player 1's turn
        bid(state, ER, 45)
        bid(state, SMR, 55)
        bid(state, SMR, 60)
        assert TURN.auction_pass_payouts(state) == 2 and K.AUCTION_PASS not in policy_ids(state)
        buy(state)  # MF, and ER with it; SMR's two bids close its auction
        assert TURN.auction_private(state) == SMR and TURN.auction_pass_payouts(state) == 0
        TURN.set_auction_pass_payouts(state, 2)
        apply_and_verify(state, K.BID_DROP)
        assert owner(state, SMR) == K.OWNER_PLAYER + 0 and TURN.auction_pass_payouts(state) == 0
        assert K.AUCTION_PASS in policy_ids(state)

    def test_without_it_the_count_is_the_whole_auction_s(self):
        state = _after_payouts(1, 1)
        buy(state)
        assert TURN.auction_pass_payouts(state) == 1 and K.AUCTION_PASS not in policy_ids(state)


# =============================================================================
# POLICY AND ENGINE SETS
# =============================================================================

class TestPolicyAgainstEngine:
    def test_bid_policies_are_the_grid(self, closed4):
        assert policy_ids(closed4) == legal_ids(closed4)
        state = new_game(3)
        apply_and_verify(state, bid_slot(ER))
        assert policy_ids(state) == legal_ids(state) == [K.BID_POINT + k for k in range(K.BID_POINTS)]

    def test_exact_amounts_are_legal_but_never_enumerated(self, closed4):
        size = K.ACTION_SIZE_BID
        assert all(i < size for i in legal_ids(closed4))
        assert A.is_legal_action_py(closed4, size + 51) and not A.is_legal_action_py(closed4, size + 49)
        assert A.is_legal_action_py(closed4, size + 420) and not A.is_legal_action_py(closed4, size + 421)

    def test_policy_drops_only_the_topmost_bid_without_the_cap(self, game_state):
        buy(game_state)  # A has no bid slot, so MF is the first topmost with one
        legal, policy = legal_ids(game_state), policy_ids(game_state)
        assert [i for i in legal if i not in policy] == [bid_slot(topmost(game_state))]


class TestNoSoleBidSelfRaise:
    def test_masks_raising_own_sole_bid_in_policy_only(self):
        """With ``auction_no_self_raise=True``, raising your own sole bid is
        removed from policy actions while remaining engine-legal for replay."""
        state = new_game(3)
        state.auction_no_self_raise = True
        bid(state, ER, 45)
        passes(state, 2)
        assert TURN.active_player(state) == 0 and bids_on(state, ER) == {0: 45}
        assert bid_slot(ER) in legal_ids(state)
        assert bid_slot(ER) not in policy_ids(state)
        assert K.AUCTION_PASS in policy_ids(state) and K.AUCTION_BUY in policy_ids(state)
        # Engine legality is untouched: replay can still apply a self-raise.
        bid(state, ER, 50)
        assert bids_on(state, ER) == {0: 50}

    def test_keeps_raising_own_bid_when_another_player_also_bid(self):
        """When another player also holds a bid on the private, raising it stays
        policy-legal."""
        state = new_game(3)
        state.auction_no_self_raise = True
        bid(state, ER, 45)
        bid(state, ER, 50)
        pass_turn(state)
        assert TURN.active_player(state) == 0 and bids_on(state, ER) == {0: 45, 1: 50}
        assert bid_slot(ER) in policy_ids(state)

    def test_never_leaves_zero_policy_actions_under_pass_cap(self):
        """Under ``auction_pass_payout_cap=1`` + ``auction_no_self_raise=True``,
        the actor still has >= 1 policy action: ``AUCTION_BUY`` when topmost is
        affordable, ``AUCTION_PASS`` when it is not."""
        # Case 1: player 1 holds sole ¥350 on SIR (leaves ¥70 >= MF's ¥30).
        # Pass cap removes PASS and ER/SMR/DR; no_self_raise removes SIR -> BUY forced!
        state = new_game(3, auction_pass_payout_cap=1)
        state.auction_no_self_raise = True
        buy(state)          # p0 buys TR
        bid(state, SIR, 350)  # p1 sole bid on SIR
        passes(state, 3)    # payout round 1
        bid(state, ER, 45)  # p2
        result = bid(state, DR, 65)  # p0 -> p1's turn, only AUCTION_BUY left -> forced!
        assert result.forced == [(K.DPHASE_AUCTION, K.AUCTION_BUY)]
        assert owner(state, MF) == K.OWNER_PLAYER + 1

        # Case 2: player 0 holds sole ¥400 on SIR (leaves ¥20 < MF's ¥30).
        # Cannot afford topmost, so AUCTION_PASS remains and is forced both
        # before and after the pass cap triggers.
        state2 = new_game(3, auction_pass_payout_cap=1)
        state2.auction_no_self_raise = True
        bid(state2, SIR, 400)
        buy(state2)
        result_p2 = pass_turn(state2)  # p2 passes -> p0 auto-passes (only PASS left)
        assert result_p2.forced == [(K.DPHASE_AUCTION, K.AUCTION_PASS)]
        pass_turn(state2)  # p1 passes -> payout round 1, turn returns to p2
        assert TURN.auction_pass_payouts(state2) == 1
        result2 = bid(state2, ER, 45)  # p2 bids -> p0 auto-passes under cap too
        assert result2.forced == [(K.DPHASE_AUCTION, K.AUCTION_PASS)]
        assert TURN.active_player(state2) == 1 and PLAYERS[0].passed(state2)

    def test_forced_pass_when_sole_bid_was_only_other_option(self):
        """Without the pass cap, if sole-bid self-raise was the only alternative
        to passing, ``AUCTION_PASS`` becomes the sole policy action and is forced."""
        state = new_game(3)
        state.auction_no_self_raise = True
        bid(state, SIR, 405)  # ¥15 left: cannot buy TR (¥20) or bid elsewhere
        pass_turn(state)
        result = pass_turn(state)
        assert result.forced == [(K.DPHASE_AUCTION, K.AUCTION_PASS)]
        assert TURN.auction_discount(state) == 5 and TURN.active_player(state) == 1


class TestNoStalling:
    """``auction_no_stalling``: once capped, a player who can buy the topmost buys
    it, and no bid exceeds twice the private's value (1889/v3-design.md §2.10)."""

    @staticmethod
    def _new_game(cap=1):
        state = new_game(3, auction_pass_payout_cap=cap)
        state.auction_no_stalling = True
        return state

    def test_a_capped_player_who_can_buy_the_topmost_is_made_to(self):
        state = self._new_game()
        buy(state)
        passes(state, 2)
        assert {K.AUCTION_PASS, bid_slot(ER)} <= set(policy_ids(state))  # not yet capped
        result = pass_turn(state)  # a payout: each player in turn has only the purchase left
        assert result.forced[0] == (K.DPHASE_AUCTION, K.AUCTION_BUY)
        assert owner(state, MF) == K.OWNER_PLAYER + 1

    def test_without_it_a_capped_player_may_raise_instead(self):
        assert bid_slot(DR) in policy_ids(_after_payouts(1, 1))

    def test_a_capped_player_who_cannot_buy_still_passes(self):
        """¥400 on SIR leaves player 0 ¥20. After the payout the others buy the
        topmost in turn, player 0 passes, and the auction runs to its end."""
        state = self._new_game()
        bid(state, SIR, 400)
        buy(state)
        pass_turn(state)
        result = pass_turn(state)
        buys, forced_pass = (K.DPHASE_AUCTION, K.AUCTION_BUY), (K.DPHASE_AUCTION, K.AUCTION_PASS)
        assert result.forced == [buys, forced_pass, buys, buys, forced_pass, buys]
        assert owner(state, SIR) == K.OWNER_PLAYER and TURN.round(state) == K.ROUND_STOCK

    @pytest.mark.parametrize('cap', [0, 1])
    def test_bids_stop_at_twice_the_value(self, cap):
        """ER is worth ¥40: ¥80 is the last bid the policy has, ¥85 stays legal."""
        state = self._new_game(cap)
        bid(state, ER, 45)
        assert apply_and_verify(state, bid_slot(ER)) and legal_ids(state) == [K.BID_POINT + k for k in range(K.BID_POINTS)]
        assert policy_ids(state) == [K.BID_POINT + k for k in range(7)]  # ¥50-80
        apply_and_verify(state, K.BID_POINT + 6)
        assert bid_slot(ER) in legal_ids(state) and bid_slot(ER) not in policy_ids(state)

    def test_a_closed_auction_past_the_limit_leaves_the_drop(self):
        state = self._new_game()
        enter_auction(state, 0, sold=[(TR, 2, 20), (MF, 2, 30)], bids=[(0, ER, 75), (1, ER, 70)])
        assert TURN.auction_private(state) == ER and TURN.active_player(state) == 1
        assert legal_ids(state) == [K.BID_DROP] + [K.BID_POINT + k for k in range(K.BID_POINTS)]
        assert policy_ids(state) == [K.BID_DROP, K.BID_POINT]  # ¥80
        result = apply_and_verify(state, K.BID_POINT)  # ¥80: player 0 has only the drop
        assert result.forced[0] == (K.DPHASE_BID, K.BID_DROP) and owner(state, ER) == K.OWNER_PLAYER + 1

    def test_a_bid_selected_past_the_limit_keeps_its_points(self):
        state = self._new_game()
        bid(state, ER, 80)
        apply_and_verify(state, bid_slot(ER))  # outside the policy
        assert policy_ids(state) == legal_ids(state)

    @pytest.mark.parametrize('n', [3, 4, 5])
    def test_random_auctions_end_soon_and_within_the_limit(self, n):
        """Policy-random auctions: every state keeps a move, the option only takes
        moves away, and every price is within twice the value (TR has no bids)."""
        for seed in range(40):
            state = new_game(n, seed=seed, priority_player=-1, auction_pass_payout_cap=1, same_president=True)
            rng, moves = np.random.default_rng(seed), 0
            while TURN.round(state) == K.ROUND_AUCTION:
                state.auction_no_stalling = False
                free = policy_ids(state)
                state.auction_no_stalling = True
                ids = policy_ids(state)
                assert ids and set(ids) <= set(free)
                apply_and_verify(state, int(rng.choice(ids)))
                assert all(PLAYERS[i].bid(state, p) <= 2 * D.PRIVATE_VALUE[p]
                           for i in range(n) for p in range(D.NUM_PRIVATES))
                moves += 1
            assert moves < 150


class TestMinimumBids:
    """``auction_minimum_bids``: every bid is the minimum, and a normal turn bids
    only on privates the player has no bid on."""

    @staticmethod
    def _new_game(n=3, cap=0, **kwargs):
        state = new_game(n, auction_pass_payout_cap=cap, **kwargs)
        state.auction_minimum_bids = True
        return state

    @staticmethod
    def _seen(state):
        """``state``, played with the option off as replay and live play do, as a bot trained with it sees it."""
        view = GameState.from_array(state._array, TURN.num_players(state), max_players=state.max_players)
        view.auction_pass_payout_cap, view.auction_minimum_bids = 1, True
        return view

    def test_selecting_a_private_bids_its_minimum(self):
        state = self._new_game()
        for player, amount in enumerate((45, 50, 55)):
            result = apply_and_verify(state, bid_slot(ER))
            assert result.forced == [(K.DPHASE_BID, K.BID_POINT)]
            assert bids_on(state, ER)[player] == amount

    def test_a_player_bids_once_on_a_private_until_its_closed_auction(self):
        """Players 0 and 1 have ER bids, the low and the high one: neither may
        bid on it again, and player 2 may."""
        state = self._new_game()
        for _ in range(2):
            apply_and_verify(state, bid_slot(ER))
        assert bid_slot(ER) in policy_ids(state)
        pass_turn(state)
        for _ in range(2):
            assert bid_slot(ER) in legal_ids(state)
            assert policy_ids(state) == [K.AUCTION_PASS, K.AUCTION_BUY] + [bid_slot(p) for p in (MF, SMR, DR, SIR)]
            pass_turn(state)

    def test_a_closed_auction_offers_the_minimum_raise_or_the_drop(self):
        """¥5 a raise, with no limit but the cash: player 1 has ¥390 and player 0 ¥420."""
        state = self._new_game()
        enter_auction(state, 2, sold=[(TR, 2, 20), (MF, 1, 30)], bids=[(0, ER, 45), (1, ER, 50)])
        for amount in range(55, 391, 5):
            assert policy_ids(state) == [K.BID_DROP, K.BID_POINT]
            player = TURN.active_player(state)
            assert apply_and_verify(state, K.BID_POINT).forced == []
            assert bids_on(state, ER)[player] == amount
        result = apply_and_verify(state, K.BID_POINT)  # ¥395
        assert result.forced[0] == (K.DPHASE_BID, K.BID_DROP) and owner(state, ER) == K.OWNER_PLAYER

    def test_the_only_amount_is_bid_even_with_exact_amounts_above_it(self):
        """Player 0 has ¥48 left, and ER takes ¥45: one grid point, and ¥46-48 beside it."""
        for minimum_bids in (False, True):
            state = new_game(3)
            state.auction_minimum_bids = minimum_bids
            enter_auction(state, 0, bids=[(0, SIR, 372)])
            assert bool(apply_and_verify(state, bid_slot(ER)).forced) == minimum_bids
            assert (TURN.step(state) == K.STEP_BID) != minimum_bids

    def test_humans_still_bid_what_they_like(self):
        """The game runs with the option off, as replay and live play do, beside
        bots that have it on: a second bid on a private, amounts over the minimum,
        in both kinds of auction, and a bid on the topmost, private 0 included."""
        state = new_game(3)
        for private, amount in ((ER, 47), (ER, 60), (SMR, 100), (ER, 88), (ER, 101), (SMR, 122)):
            assert bid_slot(private) in legal_ids(self._seen(state))
            assert len(policy_ids(self._seen(state))) > 1
            apply_and_verify(state, bid_slot(private))
            seen = self._seen(state)
            assert policy_ids(seen) == [K.BID_POINT] and A.is_legal_action_py(seen, _amount_id(state, amount))
            assert DRIVER.apply_action(seen, _amount_id(state, amount)) == STATUS_OK
            player = TURN.active_player(state)
            apply_and_verify(state, _amount_id(state, amount))
            assert bids_on(seen, private)[player] == bids_on(state, private)[player] == amount
        assert bids_on(state, ER) == {0: 88, 1: 101} and bids_on(state, SMR) == {2: 122}
        DRIVER.override_topmost_bid(state)
        assert policy_ids(self._seen(state)) == [K.BID_POINT]
        apply_and_verify(state, _amount_id(state, 33))
        buy(state)  # MF, so ER's closed auction opens at player 0's ¥88
        assert TURN.auction_private(state) == ER and policy_ids(self._seen(state)) == [K.BID_DROP, K.BID_POINT]
        for amount in (119, 129):  # an exact amount, and the grid point above the minimum of ¥124
            assert apply_and_verify(state, _amount_id(state, amount)).forced == []
            assert max(bids_on(state, ER).values()) == amount

    @pytest.mark.parametrize('how', ['random', 'bid', 'pass', 'raise'])
    @pytest.mark.parametrize('n', [3, 4, 5])
    def test_auctions_end_however_long_the_players_stretch_them(self, n, how):
        """With the pass cap and without ``auction_no_stalling``: each player bids
        once at most on a private outside its closed auction, so a player who may
        not pass soon has only the purchase left. ``auction_no_self_raise`` changes
        nothing, and a normal turn's bid stays within twice the value. Players
        choose at random, or stretch the auction by any new bid, by any pass, or
        by raising to the end in closed auctions."""
        for seed in range(25):
            state = self._new_game(n, cap=1, seed=seed, priority_player=-1)
            rng, bids, turns = np.random.default_rng(seed), set(), 0
            while TURN.round(state) == K.ROUND_AUCTION:
                ids, closed = policy_ids(state), TURN.auction_private(state) >= 0
                state.auction_no_self_raise = True
                assert policy_ids(state) == ids
                state.auction_no_self_raise = state.auction_minimum_bids = False
                assert set(ids) <= set(policy_ids(state))
                state.auction_minimum_bids = True
                action, player = int(rng.choice(ids)), TURN.active_player(state)
                if closed:
                    assert ids == [K.BID_DROP, K.BID_POINT]
                    action = K.BID_POINT if how == 'raise' else action
                elif how == 'pass' and K.AUCTION_PASS in ids:
                    action = K.AUCTION_PASS
                elif how != 'random' and ids[-1] >= K.AUCTION_BID:
                    action = ids[-1]
                if not closed and action >= K.AUCTION_BID:
                    private = action - K.AUCTION_BID + 1
                    assert PRIVATES[private].min_bid(state) <= 2 * D.PRIVATE_VALUE[private]
                    assert (player, private) not in bids
                    bids.add((player, private))
                turns += not closed
                apply_and_verify(state, action)
            # The bids and purchases, a round of passes for each ¥5 off TR and a payout, and passes between the rest.
            in_play = 6 if n == 3 else 7
            assert len(bids) <= n * (in_play - 1) and turns <= n * (len(bids) + in_play + 5)

    @pytest.mark.parametrize('no_stalling', [False, True])
    @pytest.mark.parametrize('n', [3, 4, 5])
    def test_bots_and_humans_share_an_auction(self, n, no_stalling):
        """Seat 0 bids as humans may, at any legal amount and again on the same
        private; the others see the game under their own rule, and always have a
        move there, at low cash too."""
        lowest = 420
        for seed in range(40):
            state, rng = new_game(n, seed=seed, priority_player=-1), np.random.default_rng(seed)
            for _ in range(2000):
                if TURN.round(state) != K.ROUND_AUCTION:
                    break
                seen, legal = self._seen(state), legal_ids(state)
                seen.auction_no_stalling = no_stalling
                policy, player = policy_ids(seen), TURN.active_player(state)
                assert policy and set(policy) <= set(legal)
                action = int(rng.choice(policy))
                if player == 0:
                    action = int(rng.choice(legal))
                    if TURN.step(state) == K.STEP_BID and action != K.BID_DROP:
                        p = max(TURN.auction_private(state), TURN.pending_private(state))
                        low, high = PRIVATES[p].min_bid(state), PLAYERS[0].available(state, p)
                        action = exact_id(state, int(rng.integers(low, high + 1)))
                apply_and_verify(state, action)
                lowest = min(lowest, PLAYERS[player].available(state, -1))
            assert TURN.round(state) == K.ROUND_STOCK
        assert lowest < 10
