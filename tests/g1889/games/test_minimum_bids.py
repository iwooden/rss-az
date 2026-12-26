"""Human auctions with prices and second bids, beside bots trained with
``auction_minimum_bids`` (1889/engine-design.md §7). The game itself runs with
the policy flags off, so it takes every human move, and at each decision a bot's
own view of the position has the human's move too, and moves of its own to the
auction's end. The files are gitignored, as ``test_replay.py``'s are."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pytest

import g1889.actions as A
import g1889.constants as K
from g1889.driver import DRIVER, STATUS_INVALID
from g1889.entities.player import PLAYERS
from g1889.entities.private import PRIVATES
from g1889.entities.turn import TURN
from g1889.state import GameState

from tests.g1889.games.test_replay import DATA_DIR
from tests.g1889.phases.conftest import policy_ids
from tests.g1889.replay import harness
from tests.g1889.replay.extracts import load_scraped_extract

# The kinds of move each game has that the option takes from a bot.
GAMES = {
    '261856': {'over the minimum', 'raise over the minimum'},
    '268511': {'second bid'}, '268588': {'second bid'}, '269050': {'second bid'}, '270493': {'second bid'},
    '270907': {'second bid'},
}


class _Watcher:
    """The replay's driver, which checks a bot's view of each position first."""

    def __init__(self) -> None:
        self.outside: Counter[str] = Counter()  # the human moves the bots don't have
        self.rng = np.random.default_rng(0)

    def apply_action(self, state: GameState, action_id: int, history: list | None = None) -> int:
        if TURN.round(state) == K.ROUND_AUCTION:
            self._check(state, action_id)
        return DRIVER.apply_action(state, action_id, history)

    def _check(self, state: GameState, action_id: int) -> None:
        view = GameState(TURN.num_players(state), _alloc=False, auction_pass_payout_cap=1, auction_minimum_bids=True)
        view.rebind(state._array.copy(), TURN.num_players(state), state.max_players)
        assert A.is_legal_action_py(view, action_id)
        player, private, closed = TURN.active_player(view), TURN.pending_private(view), TURN.auction_private(view)
        if TURN.step(view) == K.STEP_BID and action_id != K.BID_DROP:
            if A.price_amount_py(view, action_id) > PRIVATES[max(private, closed)].min_bid(view):
                self.outside['over the minimum' if closed < 0 else 'raise over the minimum'] += 1
                assert action_id not in policy_ids(view)
        elif action_id >= K.AUCTION_BID and PLAYERS[player].bid(view, action_id - K.AUCTION_BID + 1):
            self.outside['second bid'] += 1
            assert action_id not in policy_ids(view)
        while TURN.round(view) == K.ROUND_AUCTION:
            assert DRIVER.apply_action(view, int(self.rng.choice(policy_ids(view)))) != STATUS_INVALID

    def __getattr__(self, name: str) -> Any:
        return getattr(DRIVER, name)


@pytest.mark.parametrize('game_id', GAMES)
def test_human_auctions_replay_beside_bots_that_bid_the_minimum(monkeypatch, game_id):
    path = DATA_DIR / f'{game_id}.json'
    if not path.exists():
        pytest.skip(f'no {path.name} in {DATA_DIR}')
    extract = load_scraped_extract(path)
    end = next(r['index'] for r in extract['records'] if r['state']['auction'] is None)
    monkeypatch.setattr(harness, 'DRIVER', watcher := _Watcher())
    progress = harness.replay_extract(game_id, extract, end=end)
    assert progress.stop is None and progress.matched == end, str(progress)
    assert progress.state is not None and TURN.round(progress.state) == K.ROUND_STOCK
    assert GAMES[game_id] <= set(watcher.outside)
