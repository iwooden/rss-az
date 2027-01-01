"""The personalities of the auction and ``second``: what each rule promises, and the prices that tweakers go by."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from random import Random
from typing import Any

import numpy as np
import pytest
import torch

import g1889.constants as K
import g1889.data.tables as D
from g1889.driver import DRIVER, apply_alone
from g1889.entities.player import PLAYERS
from g1889.entities.private import PRIVATES, topmost
from g1889.entities.turn import TURN
from games import get_game
from games.g1889_personalities import PERSONALITIES, Personality, Tweaker
from games.g1889_tournament import SEAT_OPTIONS
from train.ppo.learner import Learner, Rollout, second_choices
from train.ppo.vec_env import VecEnv

from tests.ppo.conftest import random_actions, tiny_config, tiny_ppo
from tests.ppo.test_opponents import _checkpoint
from tests.ppo.test_personalities import MAX_PLAYERS, SR1, _copy, _decisions, _engine_moves

CPU = torch.device("cpu")
AUCTION, BID = int(K.DPHASE_AUCTION), int(K.DPHASE_BID)
PASS, BUY = int(K.AUCTION_PASS), int(K.AUCTION_BUY)  # and BID's drop and least bid
PRICES = [20, 32, 41.5, 72, 75, 94, 150]


def _config(minimum_bids: bool, **changes: Any) -> Any:
    """With the auction's options of the runs, or without ``auction_minimum_bids``."""
    return tiny_config(auction_minimum_bids=minimum_bids, auction_no_stalling=False, auction_pass_limit=3, **changes)


def _pays(state: Any, move: int) -> tuple[int, int] | None:
    """The private that a move in the auction buys or bids on and the yen, by what it does."""
    player, after = TURN.active_player(state), _copy(state._array, state)
    if TURN.step(state) == K.STEP_AUCTION:
        if move == PASS:
            return None
        if move == BUY:
            return topmost(state), PRIVATES[topmost(state)].price(state)
        private = move - K.AUCTION_BID + 1
        apply_alone(after, move)
        move = int(K.BID_POINT)
    elif move == K.BID_DROP:
        return None
    else:
        private = max(TURN.auction_private(state), TURN.pending_private(state))
    apply_alone(after, move)
    return private, PLAYERS[player].bid(after, private)


def _leads(state: Any, player: int, private: int) -> bool:
    bids = [PLAYERS[p].bid(state, private) for p in range(TURN.num_players(state))]
    return bids[player] == max(bids) > 0


def _check_tweaker(state: Any, moves: list[int], kept: list[int], values: list[int], offsets: list[int]) -> str:
    player, paid = TURN.active_player(state), {move: _pays(state, move) for move in moves}
    within = [move for move, pays in paid.items() if pays and pays[1] <= values[pays[0]]]
    wanted = [move for move in within if offsets[paid[move][0]] > 0 and not _leads(state, player, paid[move][0])]  # type: ignore[index]
    if not within and PASS not in moves:  # the engine makes it buy
        assert kept == [BUY]
        return "forced"
    assert kept == ([] if wanted or PASS not in moves else [PASS]) + within
    return "stays" if wanted and PASS in moves else "refuses" if len(kept) < len(moves) else "free"


def _check_gobbler(state: Any, moves: list[int], kept: list[int], premium: float) -> str:
    player, paid = TURN.active_player(state), {move: _pays(state, move) for move in moves}
    within = {move: pays for move, pays in paid.items() if pays
              and pays[1] <= (1 + premium) * D.PRIVATE_VALUE[pays[0]] and not _leads(state, player, pays[0])}
    least = [move for move, (private, yen) in within.items() if yen == min(y for p, y in within.values() if p == private)]
    led = [move for move in least if PRIVATES[within[move][0]].high_bid(state)]
    assert kept == (led or least or [PASS])
    return "contests" if led else "takes" if least else "passes"


def _auctions(config: Any, games: int, seats: list[str], **options: Any) -> Iterator[tuple[Personality | None, Any, list[int], list[int]]]:
    """Random auctions at 3 to 5 players, the actor's moves those its personality leaves."""
    game, rng = get_game(config), Random(0)
    for k in range(games):
        state = game.new_game(3 + k % 3, MAX_PLAYERS, k)
        parts = [PERSONALITIES[name](p, 1.0, rng, options) if name else None for p, name in enumerate(seats[:3 + k % 3])]
        assert all(part is None or part.ready(state) for part in parts)
        while TURN.round(state) == K.ROUND_AUCTION:
            part, moves = parts[TURN.active_player(state)], _engine_moves(state)
            kept = part.allowed(state, game.decision_phase(state), moves) if part else moves
            yield part, state, moves, kept
            game.apply_action(state, rng.choice(kept))
        assert all(part is None or part.over(state) for part in parts)
        assert all(PLAYERS[p].cash(state) >= 0 for p in range(len(parts)))


@pytest.mark.parametrize("minimum_bids", [True, False])
def test_what_tweakers_and_gobblers_do(minimum_bids):
    """Whole auctions, by what the engine says each move pays."""
    seen: Counter[str] = Counter()
    acts: Counter[int] = Counter()
    parts: dict[int, Personality] = {}
    seats = ["tweaker", "gobbler", "", "tweaker", "gobbler"]
    for part, state, moves, kept in _auctions(
            _config(minimum_bids), 300, seats, private_prices=PRICES, tweaker_spread=10, gobbler_premium=0.5):
        if part is None:
            continue
        if isinstance(part, Tweaker):
            did = _check_tweaker(state, moves, kept, part.values, part.offsets)
        else:
            did = _check_gobbler(state, moves, kept, 0.5)
        for move in kept:
            if pays := _pays(state, move):
                held = sum(PLAYERS[part.player].bid(state, p) for p in range(D.NUM_PRIVATES) if p != pays[0])
                assert pays[1] + held <= PLAYERS[part.player].cash(state)
        seen[did] += 1
        parts[id(part)] = part
        acts[id(part)] += len(kept) < len(moves)
    assert min(seen[did] for did in ("stays", "refuses", "free", "contests", "takes", "passes")) > 10, seen
    assert all(part.acts == acts[key] for key, part in parts.items())
    offsets = [(part.offsets, part.values) for part in parts.values() if isinstance(part, Tweaker)]
    shares = np.bincount([offset // 5 + 2 for drawn, _ in offsets for offset in drawn], minlength=5) / (7 * len(offsets))
    assert len(shares) == 5 and shares == pytest.approx([0.2] * 5, abs=0.04)
    assert all(value - offset == price for drawn, values in offsets
               for value, offset, price in zip(values, drawn, [20, 30, 40, 70, 75, 95, 150]))


@pytest.mark.parametrize("minimum_bids", [True, False])
def test_they_play_the_auction_from_the_first_decision_and_then_learn(minimum_bids):
    """With the run's options and prices; a tweaker without a spread only refuses. Games that
    start after the auction have neither."""
    seats = np.tile([1, 2, 0, 1, 2], (128, 1))
    seen: Counter[str] = Counter()
    with VecEnv(_config(minimum_bids), num_envs=128, num_workers=4, seed=6, starts=SR1, opening_weight=3, seat_personalities=seats,
                personalities=[("tweaker", 1), ("gobbler", 1)], private_prices=PRICES, tweaker_spread=0, gobbler_premium=0.1) as env:
        for i, name, state, _, moves, offered, _ in _decisions(env, 60):
            n = env.num_players[i]
            assert env.personalities[i, :n].tolist() == (seats[i, :n].tolist() if env.start_kind[i] == 0 else [0] * n)
            auction = TURN.round(state) == K.ROUND_AUCTION
            assert env.trains[i] == (not auction or not name)
            if not auction or not name:
                assert offered == moves
                seen[f"{name} after"] += env.start_kind[i] == 0
                continue
            did = _check_tweaker(state, moves, offered, [20, 30, 40, 70, 75, 95, 150], [0] * 7) if name == "tweaker" else \
                _check_gobbler(state, moves, offered, 0.1)
            seen[did] += 1
            seen[f"{name} first"] += env.decisions[i] == 0
    assert min(seen[what] for what in ("refuses", "contests", "takes", "passes", "tweaker first", "gobbler first", "tweaker after", "gobbler after")) > 10, seen
    assert not seen["stays"]


def _sales(state: Any, move: int) -> list[tuple[int, int, int]]:
    """What ``move`` and those the engine then makes by itself sell, one at a time: private, buyer, yen."""
    state, sales = _copy(state._array, state), []
    while move >= 0 and TURN.round(state) == K.ROUND_AUCTION:
        owners, prices = ([private.owner(state) for private in PRIVATES], [private.high_bid(state) or private.price(state) for private in PRIVATES])
        cash = [PLAYERS[p].cash(state) for p in range(TURN.num_players(state))]
        apply_alone(state, move)
        sold = [(p, private.owner(state), prices[p] if private.price(state) else 0)
                for p, private in enumerate(PRIVATES) if owners[p] == K.OWNER_UNSOLD != private.owner(state)]
        if sold:
            for p, before in enumerate(cash):
                assert before - PLAYERS[p].cash(state) == sum(yen for _, buyer, yen in sold if buyer == p)
        sales += sold
        move = DRIVER.forced_action_py(state) if TURN.round(state) == K.ROUND_AUCTION else -1
    return sales


def test_the_sales_of_privates_are_counted():
    """At each one's price, where the network being trained has the seat and no personality, in
    auctions from the opening; also bids that the engine settles for one network alone."""
    config = _config(False)
    loose = {name: getattr(config, name) for name in SEAT_OPTIONS}
    options = [loose, loose | dict(auction_minimum_bids=True)]
    want, several = np.zeros((MAX_PLAYERS + 1, D.NUM_PRIVATES, 2), int), 0
    with VecEnv(config, num_envs=256, num_workers=3, seed=2, side_options=options, opponents=[("self", 1), ("a.pt", 1)], opponent_share=1.0,
                opponent_draw="seat", personalities=[("payer", 1), ("gobbler", 1)], personality_share=0.4) as env:
        assert not env.take_private_sales().any()
        for i, _, state, _, _, _, move in _decisions(env, 60):
            if TURN.round(state) == K.ROUND_AUCTION:
                sales = _sales(state, move)
                several += len(sales) > 1
                for private, buyer, yen in sales:
                    if not env.networks[i, buyer] and not env.personalities[i, buyer]:
                        want[env.num_players[i], private] += 1, yen
        for g in range(2):
            env.wait(g)
        np.testing.assert_array_equal(env.take_private_sales(), want)
        assert not env.take_private_sales().any()
    sold, yen = want.sum(0).T
    assert sold.min() > 20 and several > 50 and (yen / sold > D.PRIVATE_VALUE)[1:].all() and want[3:, :6, 0].all()


def test_tweakers_go_by_the_last_iterations_prices(tmp_path):
    """Those with as many players; until there are any, and without them, the config's. A resumed run goes on with its own."""
    ppo = tiny_ppo(num_envs=128, rollout_steps=4, opening_weight=1, private_prices=[1, 2, 3, 4, 5, 6, 777], private_price_iterations=2,
                   personalities=[["tweaker", 1]], personality_share=0.5, player_count_weights=[1, 0, 1], minibatch_size=32)
    config = _config(True, num_workers=2)
    learner = Learner(config, ppo, CPU)
    rollout = Rollout(config, ppo, CPU, seed=0, private_sales=learner.private_sales)
    sales: list[np.ndarray] = []
    take = rollout.env.take_private_sales

    def taking() -> np.ndarray:
        sales.append(take())
        return sales[-1]

    rollout.env.take_private_sales = taking  # type: ignore[method-assign]
    try:
        assert rollout.env.private_prices.tolist() == [ppo.private_prices] * (MAX_PLAYERS + 1)
        for k in range(1, 7):
            metrics = learner.iterate(rollout)
            recent = np.sum(sales[-2:], axis=0)
            assert len(sales) == k and recent[3, :6, 0].any() and recent[5, :, 0].any()
            assert not recent[3, 6].any() and not recent[4].any()  # three players have no seventh private
            want = [[yen / sold if sold else first for (sold, yen), first in zip(of, ppo.private_prices)] for of in recent.tolist()]
            np.testing.assert_allclose(rollout.env.private_prices, want)
            logged = {private.sym: metrics.get(f"games/price_{private.sym}") for private in PRIVATES}
            assert logged == {private.sym: yen / sold if sold else None for private, (sold, yen) in zip(PRIVATES, sales[-1].sum(0).tolist())}
    finally:
        rollout.close()
    assert len(learner.private_sales) == 2 and all(some.any() for some in sales)

    state = learner.state_dict()
    resumed = Learner(config, ppo, CPU)
    resumed.load_state_dict(learner.average.state_dict(), state)
    again = Rollout(config, ppo, CPU, seed=1, private_sales=resumed.private_sales)
    try:
        np.testing.assert_array_equal(again.env.private_prices, rollout.private_prices())
    finally:
        again.close()
    del state["private_sales"]  # an older checkpoint
    older = Learner(config, ppo, CPU)
    older.load_state_dict(learner.average.state_dict(), state)
    assert older.iteration == 6 and not older.private_sales


def test_second_choices():
    """Their share is the formula's, whatever the moves were drawn at, and no other row changes."""
    chances = torch.tensor([[0.6, 0.3, 0.1, 0], [0.9, 0.04, 0.06, 0], [0.93, 0.03, 0.04, 0], [1, 0, 0, 0], [0.1, 0.2, 0, 0.7]])
    marks, n = torch.tensor([0.8, 1.0, 1.0, 1.0, 0.5]), 40000
    want = [0.8 * 0.5, 0.06 / 0.9, 0, 0, 0.5 * 0.2 / 0.7]  # where the second is below 0.05, or the only move the likeliest
    second = [1, 2, 2, 0, 1]
    logits = torch.where(chances > 0, chances.log() + 3, 9.0)  # the model's illegal slots are low; here they mustn't matter
    actions = torch.zeros(5 * n, 1, dtype=torch.long)
    torch.manual_seed(0)
    chosen, acted = second_choices(logits.repeat(n, 1), (chances > 0).repeat(n, 1), marks.repeat(n), actions)
    for k in range(5):
        moves, when = chosen[k::5], acted[k::5]
        assert float(when.float().mean()) == pytest.approx(want[k], abs=0.01) and (want[k] > 0 or not when.any())
        assert (moves[when] == second[k]).all() and (moves[~when] == 0).all()
    plain, never = second_choices(logits.repeat(n, 1), (chances > 0).repeat(n, 1), torch.zeros(5 * n), actions)
    assert torch.equal(plain, actions) and not never.any()
    _, low = second_choices(logits.repeat(n, 1), (chances > 0).repeat(n, 1), torch.ones(5 * n), actions, floor=0.35)
    assert not low.any()


def test_second_choice_players_in_a_rollout(tmp_path):
    """Of the network being trained and a checkpoint: how often each plays its second choice, that
    it doesn't train the policy, and that each game reports how often the rule acted."""
    config = _config(True, num_workers=2)
    ppo = tiny_ppo(num_envs=64, rollout_steps=250, opening_weight=0, starts=[("g1889/data/human_starts_v3_train.npz", 1)],
                   opponents=[["self", 1], [_checkpoint(tmp_path, config), 1, "second", 0.5]], opponent_share=1.0, opponent_draw="seat",
                   personalities=[["payer", 1], ["second", 1]], personality_share=0.8, second_floor=0.3)
    learner, rollout = Learner(config, ppo, CPU), Rollout(config, ppo, CPU, seed=0)

    def prefers(first: bool) -> Any:
        """A network that plays the first legal move, or the last, at 0.6 and the next to it at 0.4."""
        def forward(model: Any, inputs: torch.Tensor, legal: torch.Tensor, amp: Any) -> tuple[torch.Tensor, torch.Tensor]:
            order = (legal if first else legal.flip(1)).long().cumsum(1)
            order = order if first else order.flip(1)
            chances = 0.6 * (order == 1) + 0.4 * (order == 2)
            return (chances.clamp_min(1e-30).log()).where(legal, -1e9), torch.zeros(len(legal), MAX_PLAYERS)
        return forward

    rollout.forward, rollout.opponents.forward = prefers(True), prefers(False)
    env, send, rows, running, ended = rollout.env, rollout.env.send, [], np.zeros((64, MAX_PLAYERS), int), []

    def recording(group: int) -> None:
        s = env.slice(group)
        at = np.arange(s.start, s.stop)
        for i in at[env.done[s] != 0]:
            ended.append((env.rule_acts[i].copy(), running[i].copy(), env.ended_personalities[i].copy()))
            running[i] = 0
        kinds = env.personalities[at, env.actor[s]]
        running[at, env.actor[s]] += env.acted[s]
        rows.extend(zip(kinds.tolist(), env.networks[at, env.actor[s]].tolist(), env.acted[s].tolist(), env.trains[s].tolist(),
                        [np.flatnonzero(legal).tolist() for legal in env.legal[s]], env.actions[s].tolist()))
        send(group)

    env.send = recording  # type: ignore[method-assign]
    try:
        _, metrics = rollout.collect(learner.model)
    finally:
        rollout.close()
    assert env.cast == [("payer", 1, 1.0), ("second", 1, 1.0), ("second", 1, 0.5)]
    for kind, network, chance in ((2, 0, 1.0), (3, 1, 0.5), (0, 0, 0)):
        mine = [(acted, trains, legal, action) for k, who, acted, trains, legal, action in rows if (k, who) == (kind, network)]
        open_ = [(acted, action == legal[1 if not network else -2]) for acted, _, legal, action in mine if len(legal) > 1]
        assert len(open_) > 300 and all(trains == (kind == 0) for _, trains, _, _ in mine)
        acts, seconds = np.mean(open_, axis=0)
        act = chance * 0.4 / 0.6
        assert acts == pytest.approx(act, abs=0.06) and seconds == pytest.approx(act + (1 - act) * 0.4, abs=0.06)
        assert not any(acted for acted, _, legal, _ in mine if len(legal) == 1)
    assert len(ended) > 20
    for acts, counted, kinds in ended:
        np.testing.assert_array_equal(acts[kinds >= 2], counted[kinds >= 2])
        assert not counted[kinds < 2].any()
    assert metrics["second_acts"] == pytest.approx(np.mean([a for acts, _, kinds in ended for a in acts[kinds == 2]]))


def test_bad_options_are_refused():
    good: dict[str, Any] = dict(personalities=[["tweaker", 1], ["gobbler", 1], ["second", 1]], personality_share=0.5)
    assert tiny_ppo(**good, private_prices=[20] * 7).private_prices == [20.0] * 7
    for changes, message in (
        (dict(private_prices=[20]), "private_prices"), (dict(private_prices=[-1] * 7), "private_prices"),
        (dict(private_price_iterations=0), "private_price_iterations"), (dict(tweaker_spread=7), "tweaker_spread"),
        (dict(tweaker_spread=-5), "tweaker_spread"), (dict(gobbler_premium=-0.1), "gobbler_premium"), (dict(second_floor=0.6), "second_floor"),
        (dict(personalities=[], personality_share=0, own_personality=["second"]), "own_personality can't be"),
    ):
        with pytest.raises(ValueError, match=message):
            tiny_ppo(**good | changes)
