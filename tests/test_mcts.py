"""Tests for the transformer-refactor MCTS implementation.

Covers the four MCTS modules on the sparse-policy contract:

- ``mcts/mcts_core.pyx`` — Cython hot paths: ``select_child``, ``backup``,
  ``increment_visits``, ``virtual_backup``, ``expand_node_sparse``.
- ``mcts/node.py`` — ``MCTSNode`` with sparse expand + per-leaf pending
  phase/action context slots.
- ``mcts/evaluator.py`` — ``NNEvaluator`` / ``compute_terminal_values``
  over token buffers; evaluate returns the 5-tuple
  ``(sparse_priors, values, action_ids, n_legal, phase_id)``.
- ``mcts/search.py`` — ``run_search`` with sparse expand + batched
  leaf eval, ``StatePool`` (int16 compact rows), A0GB greedy leaf
  value, propagation lock/unlock, and subtree reuse.

All tests here target 3-player games, within the NN/MCTS/training scope of 3-5p.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from core.actions import (
    enumerate_legal_actions_py,
    get_decision_phase_py,
)
from core.data import GamePhases, GameConstants, MAX_ACTION_SIZE
from core.driver import DRIVER
from core.state import GameState, get_layout, get_turn_fields
from entities.player import PLAYERS
from entities.turn import TURN
from games import get_game
from mcts.evaluator import NNEvaluator, compute_terminal_values
from mcts.mcts_core import (
    DESCEND_NEED_NEW_CHILD,
    backup,
    backup_in_flight,
    descend_path,
    expand_node_sparse,
    gather_masks,
    gather_states,
    increment_in_flight,
    increment_visits,
    scatter_results,
    select_child,
    virtual_backup,
)
from mcts.node import MCTSNode
from mcts.search import (
    MCTSNonFiniteError,
    StatePool,
    _add_dirichlet_noise,
    _collect_subtree_nodes,
    _propagate_lock,
    _propagate_unlock,
    _reset_root_for_reuse,
    get_action_probabilities,
    get_greedy_leaf_depth,
    get_greedy_leaf_value,
    policy_target_visits,
    prepare_reuse_root,
    prune_root_visits,
    run_search,
    scale_visit_counts_by_temperature,
)
from nn import RSSTransformerNet, TransformerConfig
from nn.policy_layout import UNIFIED_LOGIT_DIM, build_action_lut
from train.config import MCTSConfig, TrainingConfig

RSS_GAME = get_game(TrainingConfig())


NUM_PLAYERS = 3


@pytest.mark.parametrize("price_cap", [0, 8])
def test_search_acquisition_price_cap_at_root_and_leaves(evaluator, price_cap):
    from tests.test_actions_width import _state_acq_select_price

    state = _state_acq_select_price()
    full_priors, _, _, _, _ = evaluator.evaluate(state)
    state.max_acq_price_actions = price_cap
    config = MCTSConfig(num_simulations=16, search_batch_size=1, dirichlet_epsilon=0)
    expected = np.array(
        [0, 1, 2, 3, 47, 48, 49, 50] if price_cap else list(range(51)),
    )
    priors, _, action_ids, _, _ = evaluator.evaluate(state)
    np.testing.assert_array_equal(action_ids, expected)
    # Softmax over the capped mask is the renormalized capped slice of the
    # full softmax, up to float rounding.
    np.testing.assert_allclose(
        priors, full_priors[expected] / full_priors[expected].sum(), rtol=1e-5,
    )
    captured = []
    root = run_search(RSS_GAME, state, evaluator, config, root_priors_out=captured)
    np.testing.assert_array_equal(root.legal_actions, expected)
    np.testing.assert_array_equal(root.priors, priors)
    np.testing.assert_array_equal(captured[0], priors)

    # Start one decision earlier to exercise batched leaf masking and reuse.
    TURN.set_phase(state, int(GamePhases.PHASE_ACQ_SELECT_COMPANY))
    pool = StatePool(RSS_GAME, 100, get_layout(3).total_size)
    root = run_search(RSS_GAME, state, evaluator, config, state_pool=pool)
    price_child = root.children[35]
    np.testing.assert_array_equal(price_child.legal_actions, expected)
    reused = prepare_reuse_root(root, 35, pool)
    DRIVER.apply_action(state, 35)
    root = run_search(
        RSS_GAME,
        state, evaluator, config, state_pool=pool, reuse_root=reused,
    )
    np.testing.assert_array_equal(root.legal_actions, expected)


@pytest.mark.parametrize("price_cap", [0, 8])
@pytest.mark.parametrize("seller_kind", ["player", "corp"])
def test_search_cross_president_price_is_forced(evaluator, price_cap, seller_kind):
    from entities.company import COMPANIES
    from tests.phases.test_acq_rejections import negotiation_state, select_target, TARGET

    state = negotiation_state(seller_kind=seller_kind)
    select_target(state)
    state.max_acq_price_actions = price_cap
    config = MCTSConfig(num_simulations=16, search_batch_size=1, dirichlet_epsilon=0)
    root = run_search(RSS_GAME, state, evaluator, config)
    company = COMPANIES[TARGET]
    np.testing.assert_array_equal(root.legal_actions, [company.get_high_price() - company.get_low_price()])
    np.testing.assert_array_equal(root.priors, [1.0])

    # Within search, selecting the company skips the forced price decision.
    TURN.set_phase(state, int(GamePhases.PHASE_ACQ_SELECT_COMPANY))
    pool = StatePool(RSS_GAME, 100, get_layout(3).total_size)
    root = run_search(RSS_GAME, state, evaluator, config, state_pool=pool)
    offer_child = root.children[TARGET]
    offer_state = GameState.from_array(pool.states[offer_child.state_idx], 3, v3_behavior=True)
    assert TURN.get_phase(offer_state) == int(GamePhases.PHASE_ACQ_OFFER)
    assert TURN.get_acq_offer_price(offer_state) == company.get_high_price()
    assert offer_child.active_player_id == 0
    np.testing.assert_array_equal(offer_child.legal_actions, [0, 1])


def test_search_preserves_engine_mode_through_subtree_and_pool_reuse(evaluator):
    seen = []
    expected_mode = False

    def apply_action(state, action, **kwargs):
        seen.append(state.v3_behavior)
        assert state.v3_behavior is expected_mode
        assert state.acq_same_president is (not expected_mode)
        assert state.max_acq_price_actions == (8 if expected_mode else 0)
        return DRIVER.apply_action(state, action, **kwargs)

    game = dataclasses.replace(RSS_GAME, apply_action=apply_action)
    pool = StatePool(game, 100, get_layout(3).total_size)
    config = MCTSConfig(num_simulations=8, search_batch_size=1, dirichlet_epsilon=0)
    for expected_mode in (True, False):
        state = GameState(
            3, v3_behavior=expected_mode, acq_same_president=not expected_mode,
            max_acq_price_actions=8 if expected_mode else 0,
        )
        state.initialize_game(3, seed=42)
        root = run_search(game, state, evaluator, config, state_pool=pool)
        action = next(a for a, child in root.children.items() if not child.is_terminal)
        reused = prepare_reuse_root(root, action, pool)
        assert reused is not None
        seen.clear()
        run_search(game, None, evaluator, config, state_pool=pool, reuse_root=reused)
        assert seen and all(mode is expected_mode for mode in seen)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def game_state():
    """Fresh 3p game state at the INVEST opener (deterministic seed)."""
    state = GameState(NUM_PLAYERS)
    state.initialize_game(NUM_PLAYERS, seed=42)
    assert TURN.get_phase(state) == GamePhases.PHASE_INVEST
    return state


@pytest.fixture(scope="session")
def model():
    """Shared tiny transformer model (random weights, reproducible seed)."""
    torch.manual_seed(0)
    cfg = TransformerConfig(num_players=NUM_PLAYERS, d_model=32, num_heads=4, num_layers=1)
    return RSSTransformerNet(cfg).to(torch.device("cpu"))


@pytest.fixture(scope="session")
def evaluator(model):
    """In-process NNEvaluator wrapped around the shared model."""
    return NNEvaluator(RSS_GAME, model, torch.device("cpu"), num_players=NUM_PLAYERS)


@pytest.fixture
def search_root(game_state, evaluator):
    """Root node after 20 sims — shared fixture for post-search probing."""
    config = MCTSConfig(num_simulations=20, num_players=NUM_PLAYERS)
    root = run_search(RSS_GAME, game_state, evaluator, config)
    return root, config


@pytest.fixture
def search_root_deep(game_state, evaluator):
    """Deeper root (100 sims) for A0GB traversal sanity."""
    config = MCTSConfig(num_simulations=100, num_players=NUM_PLAYERS)
    root = run_search(RSS_GAME, game_state, evaluator, config)
    return root, config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_expanded_node(
    active_player: int, num_actions: int, *,
    num_players: int = NUM_PLAYERS,
    priors: np.ndarray | None = None,
    default_value: np.ndarray | None = None,
    visit_counts: np.ndarray | None = None,
    in_flight_counts: np.ndarray | None = None,
    value_sums: np.ndarray | None = None,
) -> MCTSNode:
    """Construct a synthetic MCTSNode mirroring the post-expand state.

    Post-expand contract (see ``expand_node_sparse``):
    - ``visit_counts`` is zeros ``(num_actions,)``
    - ``in_flight_counts`` is zeros ``(num_actions,)``
    - ``value_sums[i]`` broadcasts from ``default_value`` (FPU)
    - Node's own ``visit_count = 1`` after its NN eval is backed up

    PUCT treats ``visit_counts[i] == 0`` as FPU: Q = value_sums[i] (raw),
    denominator = 1. There is NO +1 virtual visit baked into the arrays.

    Callers that want to simulate "after N real visits on action i" should
    pass ``visit_counts[i] = N`` and a matching ``value_sums[i]`` (sum of
    the N backed-up values).
    """
    node = MCTSNode(active_player_id=active_player, num_players=num_players)
    node.legal_actions = np.arange(num_actions, dtype=np.int32)
    if priors is None:
        priors = np.full(num_actions, 1.0 / num_actions, dtype=np.float32)
    node.priors = priors.astype(np.float32)
    if default_value is None:
        default_value = np.zeros(num_players, dtype=np.float32)
    node.default_value = default_value.astype(np.float32)
    if visit_counts is None:
        visit_counts = np.zeros(num_actions, dtype=np.int32)
    node.visit_counts = visit_counts.astype(np.int32)
    if in_flight_counts is None:
        in_flight_counts = np.zeros(num_actions, dtype=np.int32)
    node.in_flight_counts = in_flight_counts.astype(np.int32)
    node.in_flight_count = int(node.in_flight_counts.sum())
    if value_sums is None:
        value_sums = np.broadcast_to(
            default_value, (num_actions, num_players),
        ).astype(np.float32).copy()
    node.value_sums = value_sums.astype(np.float32)
    # Tree invariant: visit_count == 1 + sum(per-action visits).
    node.visit_count = 1 + int(visit_counts.sum())
    return node


class _FiniteRootNanLeafEvaluator:
    """Evaluator that is finite at root eval and returns NaN for leaf values."""

    def evaluate(self, state):
        action_ids = np.empty(MAX_ACTION_SIZE, dtype=np.uint16)
        n = enumerate_legal_actions_py(state, action_ids)
        priors = np.full(n, 1.0 / n, dtype=np.float32)
        values = np.zeros(NUM_PLAYERS, dtype=np.float32)
        return priors, values, action_ids[:n].copy(), n, get_decision_phase_py(state)

    def evaluate_leaves(self, state_arrays, legal_mask):
        priors = legal_mask.astype(np.float32)
        row_sums = priors.sum(axis=1, keepdims=True)
        priors = priors / np.maximum(row_sums, 1.0)
        values = np.zeros((len(state_arrays), NUM_PLAYERS), dtype=np.float32)
        values[0, 1] = np.nan
        return priors, values

    def evaluate_terminal(self, state):
        return np.zeros(NUM_PLAYERS, dtype=np.float32)


# ---------------------------------------------------------------------------
# MCTSConfig
# ---------------------------------------------------------------------------

class TestMCTSConfig:
    def test_defaults(self):
        cfg = MCTSConfig(num_players=3)
        assert cfg.num_simulations == 800
        assert cfg.c_puct == 2.5
        assert cfg.dirichlet_alpha == 0.8
        assert cfg.dirichlet_epsilon == 0.25
        assert cfg.dirichlet_dynamic is True
        assert cfg.dirichlet_alpha_numerator == 10.0
        assert cfg.num_players == 3
        assert cfg.search_batch_size == 8
        assert cfg.check_nonfinite is True
        assert cfg.forced_playouts_k == 0.0
        assert cfg.fpu_reduction == 0.0
        assert cfg.fpu_reduction_root == 0.0
        assert cfg.min_real_sims_fraction == 0.0

    def test_validation_forced_playouts_k(self):
        with pytest.raises(ValueError, match="forced_playouts_k"):
            MCTSConfig(forced_playouts_k=-1.0)

    def test_validation_fpu_reduction(self):
        MCTSConfig(fpu_reduction=0.0, fpu_reduction_root=0.0)
        MCTSConfig(fpu_reduction=0.25, fpu_reduction_root=0.1)
        for bad in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="fpu_reduction"):
                MCTSConfig(fpu_reduction=bad)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="fpu_reduction_root"):
                MCTSConfig(fpu_reduction_root=bad)  # type: ignore[arg-type]

    def test_validation_min_real_sims_fraction(self):
        MCTSConfig(min_real_sims_fraction=0.0)
        MCTSConfig(min_real_sims_fraction=0.5)
        MCTSConfig(min_real_sims_fraction=1.0)
        for bad in (-0.01, 1.01, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="min_real_sims_fraction"):
                MCTSConfig(min_real_sims_fraction=bad)  # type: ignore[arg-type]

    def test_validation_num_simulations(self):
        with pytest.raises(ValueError, match="num_simulations"):
            MCTSConfig(num_simulations=0)
        with pytest.raises(ValueError, match="num_simulations"):
            MCTSConfig(num_simulations=-1)

    def test_validation_search_batch_size(self):
        with pytest.raises(ValueError, match="search_batch_size"):
            MCTSConfig(search_batch_size=0)

    def test_validation_check_nonfinite(self):
        with pytest.raises(ValueError, match="check_nonfinite"):
            MCTSConfig(check_nonfinite="yes")  # type: ignore[arg-type]

    def test_validation_num_players(self):
        # NN/MCTS scope is 3-5 players only.
        with pytest.raises(ValueError, match="num_players"):
            MCTSConfig(num_players=2)
        with pytest.raises(ValueError, match="num_players"):
            MCTSConfig(num_players=6)

    def test_validation_c_puct(self):
        with pytest.raises(ValueError, match="c_puct"):
            MCTSConfig(c_puct=-0.1)
        MCTSConfig(c_puct=0)  # boundary is valid

    def test_validation_dirichlet_alpha(self):
        with pytest.raises(ValueError, match="dirichlet_alpha"):
            MCTSConfig(dirichlet_alpha=0)
        with pytest.raises(ValueError, match="dirichlet_alpha"):
            MCTSConfig(dirichlet_alpha=-1)

    def test_validation_dirichlet_epsilon(self):
        with pytest.raises(ValueError, match="dirichlet_epsilon"):
            MCTSConfig(dirichlet_epsilon=-0.1)
        with pytest.raises(ValueError, match="dirichlet_epsilon"):
            MCTSConfig(dirichlet_epsilon=1.5)
        MCTSConfig(dirichlet_epsilon=0)
        MCTSConfig(dirichlet_epsilon=1)

    def test_validation_dirichlet_alpha_numerator(self):
        with pytest.raises(ValueError, match="dirichlet_alpha_numerator"):
            MCTSConfig(dirichlet_alpha_numerator=0)
        with pytest.raises(ValueError, match="dirichlet_alpha_numerator"):
            MCTSConfig(dirichlet_alpha_numerator=-1)


# ---------------------------------------------------------------------------
# Terminal value computation
# ---------------------------------------------------------------------------

class TestTerminalValues:
    def test_clear_ranking(self):
        # NW: P0=100, P1=300, P2=200. mean=200, max=300, scale=1.5.
        # Rank: P0=-1.0, P1=+1.0, P2=0.0.
        # Margin: P0=1.5*(100-200)/300=-0.5, P1=+0.5, P2=0.0.
        # Blend: [-0.75, +0.75, 0.0].
        vals = compute_terminal_values([100, 300, 200], 3)
        np.testing.assert_array_almost_equal(vals, [-0.75, 0.75, 0.0])

    def test_winner_has_highest_value(self):
        vals = compute_terminal_values([50, 200, 150], 3)
        assert vals[1] > vals[0]
        assert vals[1] > vals[2]

    def test_zero_net_worth_player(self):
        vals = compute_terminal_values([0, 100, 50], 3)
        np.testing.assert_array_almost_equal(vals, [-0.875, 0.875, 0.0])

    def test_tied_winners(self):
        # [200, 200, 100]: p0,p1 tie for 1st, avg(1,0)=0.5, p2 gets -1.
        # Margin: p0,p1=+0.25, p2=-0.5. Blend: [0.375, 0.375, -0.75].
        vals = compute_terminal_values([200, 200, 100], 3)
        np.testing.assert_array_almost_equal(vals, [0.375, 0.375, -0.75])

    def test_all_tied(self):
        vals = compute_terminal_values([100, 100, 100], 3)
        np.testing.assert_array_almost_equal(vals, [0.0, 0.0, 0.0])

    def test_all_zero(self):
        # No net worth → uniformly zero (nothing to rank on).
        vals = compute_terminal_values([0, 0, 0], 3)
        np.testing.assert_array_almost_equal(vals, [0.0, 0.0, 0.0])

    def test_continuous_gradient(self):
        """3rd place with higher NW gets a less negative reward."""
        vals_low = compute_terminal_values([100, 243, 261], 3)
        vals_high = compute_terminal_values([150, 243, 261], 3)
        assert vals_high[0] > vals_low[0]

    def test_values_bounded(self):
        for nw in ([500, 1, 0], [100, 100, 100], [1, 1000, 500],
                   [0, 0, 100], [80, 7, 3]):
            vals = compute_terminal_values(nw, 3)
            assert (vals >= -1.0 - 1e-6).all()
            assert (vals <= 1.0 + 1e-6).all()

    def test_rank_sharpness(self):
        """Overtaking a close competitor produces a meaningful reward gap.

        With pure margin the gap would be ~0.01. The rank component
        lifts it well above that.
        """
        vals = compute_terminal_values([200, 101, 100], 3)
        assert vals[1] - vals[2] > 0.4

    def test_zero_sum(self):
        for nw in ([100, 300, 200], [50, 200, 150], [200, 200, 100],
                   [100, 100, 100], [0, 100, 50], [200, 101, 100],
                   [500, 1, 0], [80, 7, 3]):
            vals = compute_terminal_values(nw, 3)
            assert abs(vals.sum()) < 0.01

    def test_rank_weight_extremes(self):
        """rank_weight=0.0 returns pure margin; 1.0 returns pure rank."""
        nw = [100, 300, 200]
        margin = compute_terminal_values(nw, 3, rank_weight=0.0)
        rank = compute_terminal_values(nw, 3, rank_weight=1.0)
        np.testing.assert_array_almost_equal(margin, [-0.5, 0.5, 0.0])
        np.testing.assert_array_almost_equal(rank, [-1.0, 1.0, 0.0])


class TestSoftRank:
    """``rank_tau`` > 0: the rank term follows the size of each gap."""

    TAU = 0.05
    TABLES = (
        [6794, 6282, 6302, 5254], [5617, 4630, 5049, 5578], [100, 300, 200], [200, 200, 100],
        [100, 100, 100], [0, 100, 50], [4764, 4100, 3900, 3500, 3158], [500, 1, 0],
    )

    def test_wide_gaps_give_the_hard_rank(self):
        """Every gap many widths across: the soft rank is the hard one."""
        for nw in ([1000, 3000, 2000], [4000, 1000, 3000, 2000], [1000, 5000, 3000, 2000, 4000]):
            for weight in (1.0, 0.75):
                np.testing.assert_allclose(
                    compute_terminal_values(nw, len(nw), weight, rank_tau=self.TAU),
                    compute_terminal_values(nw, len(nw), weight), atol=1e-6,
                )

    def test_ties_give_the_hard_rank(self):
        """An exact tie shares its places either way."""
        for nw in ([2000, 2000, 1000], [3000, 3000, 3000], [1000, 4000, 4000, 2500]):
            np.testing.assert_allclose(
                compute_terminal_values(nw, len(nw), 1.0, rank_tau=self.TAU),
                compute_terminal_values(nw, len(nw), 1.0), atol=1e-6,
            )

    def test_a_near_tie_is_nearly_a_tie(self):
        """Two seats ¥20 apart of ¥6,300 are 2/3 of the scale apart by hard rank."""
        nw = [6794, 6282, 6302, 5254]
        hard = compute_terminal_values(nw, 4, 1.0)
        soft = compute_terminal_values(nw, 4, 1.0, rank_tau=self.TAU)
        assert hard[2] - hard[1] == pytest.approx(2 / 3)
        assert 0 < soft[2] - soft[1] < 0.1
        # The seats well clear of them keep their places.
        assert soft[0] > 0.9 and soft[3] < -0.99

    def test_the_rank_term_matches_the_formula(self):
        nw = [5000, 5250, 4000]
        mean = sum(nw) / 3
        expected = [
            sum(np.tanh((a - b) / (self.TAU * mean)) for j, b in enumerate(nw) if j != i) / 2
            for i, a in enumerate(nw)
        ]
        np.testing.assert_allclose(compute_terminal_values(nw, 3, 1.0, rank_tau=self.TAU), expected, atol=1e-6)

    def test_zero_sum_and_bounded(self):
        for nw in self.TABLES:
            for weight in (1.0, 0.75, 0.0):
                vals = compute_terminal_values(nw, len(nw), weight, rank_tau=self.TAU)
                assert abs(vals.sum()) < 1e-5, nw
                assert (np.abs(vals) <= 1.0 + 1e-6).all(), nw

    def test_more_net_worth_never_lowers_a_value(self):
        for extra in (10, 100, 1000):
            low = compute_terminal_values([5000, 5100, 5200, 4900], 4, 0.75, rank_tau=self.TAU)
            high = compute_terminal_values([5000 + extra, 5100, 5200, 4900], 4, 0.75, rank_tau=self.TAU)
            assert high[0] > low[0]

    def test_all_zero(self):
        np.testing.assert_array_equal(compute_terminal_values([0, 0, 0], 3, rank_tau=self.TAU), [0.0, 0.0, 0.0])


class TestTerminalGoals:
    TAU = 0.05

    def values(self, nw, goal, tau=0.0, weight=1.0):
        return compute_terminal_values(nw, len(nw), weight, rank_tau=tau, goal=goal)

    def test_one_place_counts(self):
        nw, third = [1000, 4000, 3000, 2000], 1 / 3
        for tau in (0.0, self.TAU):  # gaps many widths across
            np.testing.assert_allclose(self.values(nw, "first", tau), [-third, 1, -third, -third], atol=1e-6)
            np.testing.assert_allclose(self.values(nw, "not last", tau), [-1, third, third, third], atol=1e-6)

    def test_a_tie_shares_the_place(self):
        for tau in (0.0, self.TAU):
            np.testing.assert_allclose(self.values([4000, 4000, 1000], "first", tau), [0.25, 0.25, -0.5], atol=1e-6)
            np.testing.assert_allclose(self.values([1000, 4000, 1000], "not last", tau), [-0.25, 0.5, -0.25], atol=1e-6)

    def test_with_two_players_every_goal_is_the_rank(self):
        for tau in (0.0, self.TAU):
            for goal in ("first", "not last"):
                np.testing.assert_allclose(self.values([5000, 5200], goal, tau), self.values([5000, 5200], "finish", tau), atol=1e-6)

    def test_zero_sum_bounded_and_never_lower_for_more(self):
        for nw in ([6794, 6282, 6302, 5254], [500, 1, 0], [4764, 4100, 3900, 3500, 3158], [100, 100, 100]):
            for goal in ("first", "not last"):
                for weight in (1.0, 0.75):
                    vals = self.values(nw, goal, self.TAU, weight)
                    assert abs(vals.sum()) < 1e-5 and (np.abs(vals) <= 1.0 + 1e-6).all(), (nw, goal)
                    more = self.values([nw[0] + 50, *nw[1:]], goal, self.TAU, weight)
                    assert more[0] >= vals[0], (nw, goal)


class TestCalibratedTerminalMargin:
    SCALE = 0.25
    TABLES = [
        [4000, 3600, 3200, 2800],
        [5200, 5100, 5000],
        [10000, 100, 100, 100, 100],
        [100, 100, 100, 100, 10000],
        [3000, 3000, 3000],
        [500, 200, 0],
    ]

    def test_zero_scale_matches_legacy_exactly(self):
        for nw in self.TABLES:
            for weight in (0.0, 0.5, 0.75, 1.0):
                np.testing.assert_array_equal(
                    compute_terminal_values(nw, len(nw), weight, margin_scale=0.0),
                    compute_terminal_values(nw, len(nw), weight),
                )

    def test_zero_sum_and_bounded_including_blowouts(self):
        for nw in self.TABLES:
            for weight in (0.0, 0.5, 0.75, 1.0):
                vals = compute_terminal_values(
                    nw, len(nw), weight, rank_tau=0.05, margin_scale=self.SCALE,
                )
                assert abs(float(vals.sum())) < 1e-5, (nw, weight, vals)
                assert (np.abs(vals) <= 1.0 + 1e-6).all(), (nw, weight, vals)

    def test_realistic_1889_margin_spread(self):
        nw = [4000, 3600, 3200, 2800]
        legacy = compute_terminal_values(nw, 4, rank_weight=0.0, margin_scale=0.0)
        calibrated = compute_terminal_values(nw, 4, rank_weight=0.0, margin_scale=self.SCALE)
        # Legacy margin is compressed around +-0.2; calibrated uses +-0.5..0.7.
        assert legacy[0] == pytest.approx(0.2, abs=1e-4)
        assert 0.5 <= calibrated[0] <= 0.7
        assert calibrated[3] == pytest.approx(-calibrated[0], abs=1e-6)

    def test_all_zero_and_ties(self):
        np.testing.assert_array_equal(
            compute_terminal_values([0, 0, 0], 3, rank_weight=0.0, margin_scale=self.SCALE),
            [0.0, 0.0, 0.0],
        )
        np.testing.assert_array_equal(
            compute_terminal_values([3000, 3000, 3000], 3, rank_weight=0.0, margin_scale=self.SCALE),
            [0.0, 0.0, 0.0],
        )


# ---------------------------------------------------------------------------
# Sparse expansion (mcts_core.expand_node_sparse)
# ---------------------------------------------------------------------------

class TestExpandNodeSparse:
    def test_basic_expand(self):
        node = MCTSNode(num_players=3)
        action_ids = np.array([7, 13, 42, 100], dtype=np.uint16)
        priors = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        default_value = np.array([0.5, -0.3, -0.2], dtype=np.float32)

        expand_node_sparse(node, action_ids, 4, priors, default_value, 3)

        assert node.legal_actions is not None
        assert node.priors is not None
        assert node.visit_counts is not None
        assert node.in_flight_counts is not None
        assert node.value_sums is not None
        assert node.default_value is not None
        assert node.legal_actions.dtype == np.int32
        assert node.legal_actions.tolist() == [7, 13, 42, 100]
        assert node.priors.dtype == np.float32
        np.testing.assert_array_almost_equal(node.priors, [0.1, 0.2, 0.3, 0.4])
        np.testing.assert_array_equal(node.visit_counts, np.zeros(4, dtype=np.int32))
        np.testing.assert_array_equal(node.in_flight_counts, np.zeros(4, dtype=np.int32))
        assert node.value_sums.shape == (4, 3)
        # FPU: each row initialized to default_value
        for i in range(4):
            np.testing.assert_array_almost_equal(
                node.value_sums[i], default_value,
            )
        np.testing.assert_array_almost_equal(node.default_value, default_value)

    def test_partial_n_ignores_tail(self):
        """Only the first n entries of action_ids/priors should be read."""
        node = MCTSNode(num_players=3)
        ids = np.array([1, 2, 3, 999, 999], dtype=np.uint16)
        priors = np.array([0.5, 0.3, 0.2, 9.9, 9.9], dtype=np.float32)
        default_value = np.zeros(3, dtype=np.float32)

        expand_node_sparse(node, ids, 3, priors, default_value, 3)

        assert node.legal_actions is not None
        assert node.priors is not None
        assert node.value_sums is not None
        assert node.legal_actions.tolist() == [1, 2, 3]
        np.testing.assert_array_almost_equal(node.priors, [0.5, 0.3, 0.2])
        assert node.value_sums.shape == (3, 3)

    def test_large_action_ids_preserve_full_width(self):
        """uint16 action ids up to ~14976 should round-trip into int32 legal_actions."""
        node = MCTSNode(num_players=3)
        ids = np.array([0, 14976], dtype=np.uint16)
        priors = np.array([0.5, 0.5], dtype=np.float32)
        dv = np.zeros(3, dtype=np.float32)
        expand_node_sparse(node, ids, 2, priors, dv, 3)
        assert node.legal_actions is not None
        assert node.legal_actions.tolist() == [0, 14976]


# ---------------------------------------------------------------------------
# Per-leaf gather / scatter IPC primitives (mcts_core)
# ---------------------------------------------------------------------------
#
# The eval server uses these to assemble a contiguous batch from per-worker
# shared-mem slots and scatter priors/values back. They're in mcts_core.pyx
# because they're on the MCTS hot path; they do not otherwise exercise the
# node or search machinery.

class TestGatherScatter:
    def test_gather_states_concatenates_per_request_rows(self):
        """Each (worker_idx, count) request contributes count rows starting at src[widx, 0].

        ``gather_states`` is byte-level (matches scatter_results), so the
        caller passes ``.view(np.int8)`` of the typed buffer plus an
        explicit ``row_bytes``. Assertions stay on the typed view since the
        memcpy is bit-exact.
        """
        num_workers, batch, row = 2, 4, 6
        src = np.arange(
            num_workers * batch * row, dtype=np.float16,
        ).reshape(num_workers, batch, row)
        dst = np.zeros((num_workers * batch, row), dtype=np.float16)
        worker_indices = np.array([0, 1], dtype=np.int32)
        counts = np.array([3, 2], dtype=np.int32)

        total = gather_states(
            dst.view(np.int8), src.view(np.int8),
            worker_indices, counts, 2, row * 2,  # fp16 == 2 B per element
        )

        assert total == 5
        np.testing.assert_array_equal(dst[:3], src[0, :3])
        np.testing.assert_array_equal(dst[3:5], src[1, :2])
        # Untouched tail stayed zero (memcpy writes only `total` rows).
        np.testing.assert_array_equal(dst[5:], 0)

    def test_gather_states_empty_requests(self):
        """num_requests=0 is a legal no-op that returns 0."""
        num_workers, batch, row = 2, 2, 3
        src = np.ones((num_workers, batch, row), dtype=np.float16)
        dst = np.zeros((num_workers * batch, row), dtype=np.float16)
        total = gather_states(
            dst.view(np.int8), src.view(np.int8),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            0, row * 2,
        )
        assert total == 0
        np.testing.assert_array_equal(dst, 0)

    def test_gather_masks_preserves_uint8_rows(self):
        """Per-leaf legal masks are copied row-at-a-time, not reinterpreted.

        ``gather_masks`` is the sole input-gather helper in the dense IPC
        protocol — workers write a ``(UNIFIED_LOGIT_DIM,)`` uint8 mask per
        leaf, the server memcpys selected rows into a flat batch buffer
        for the model forward.
        """
        num_workers, batch, u = 2, 3, 6
        src = np.arange(
            num_workers * batch * u, dtype=np.uint8,
        ).reshape(num_workers, batch, u)
        dst = np.zeros((num_workers * batch, u), dtype=np.uint8)
        worker_indices = np.array([1, 0], dtype=np.int32)
        counts = np.array([2, 1], dtype=np.int32)

        total = gather_masks(dst, src, worker_indices, counts, 2)

        assert total == 3
        np.testing.assert_array_equal(dst[:2], src[1, :2])
        np.testing.assert_array_equal(dst[2:3], src[0, :1])
        # Untouched tail stays zero.
        np.testing.assert_array_equal(dst[3:], 0)

    def test_scatter_results_round_trips_priors_and_values(self):
        """scatter_results is the inverse of the gather_* pass for eval outputs."""
        num_workers, batch, k_max, npl = 2, 3, 8, 3
        priors_row_bytes = k_max * 4  # float32

        src_priors_f = np.arange(
            num_workers * batch * k_max, dtype=np.float32,
        ).reshape(num_workers * batch, k_max)
        src_values = np.arange(
            num_workers * batch * npl, dtype=np.float32,
        ).reshape(num_workers * batch, npl)
        dst_priors_f = np.zeros((num_workers, batch, k_max), dtype=np.float32)
        dst_values = np.zeros((num_workers, batch, npl), dtype=np.float32)

        # Byte-level views — scatter_results takes char memoryviews so the
        # caller can plug any float dtype; the contents round-trip unchanged.
        src_priors_b = src_priors_f.view(np.int8).reshape(
            num_workers * batch, priors_row_bytes,
        )
        dst_priors_b = dst_priors_f.view(np.int8).reshape(
            num_workers, batch, priors_row_bytes,
        )

        worker_indices = np.array([1, 0], dtype=np.int32)
        counts = np.array([2, 1], dtype=np.int32)

        scatter_results(
            src_priors_b, src_values, dst_priors_b, dst_values,
            worker_indices, counts, 2, priors_row_bytes,
        )

        # Worker 1 got the first 2 source rows; worker 0 got the next 1.
        np.testing.assert_array_equal(dst_priors_f[1, :2], src_priors_f[:2])
        np.testing.assert_array_equal(dst_values[1, :2], src_values[:2])
        np.testing.assert_array_equal(dst_priors_f[0, :1], src_priors_f[2:3])
        np.testing.assert_array_equal(dst_values[0, :1], src_values[2:3])

    def test_scatter_results_leaves_unused_slots_zero(self):
        """scatter writes only `count` rows per worker; untouched slots stay zero."""
        num_workers, batch, k_max, npl = 2, 3, 4, 3
        priors_row_bytes = k_max * 4

        src_priors_f = np.full(
            (num_workers * batch, k_max), 0.25, dtype=np.float32,
        )
        src_values = np.full(
            (num_workers * batch, npl), 0.5, dtype=np.float32,
        )
        dst_priors_f = np.zeros((num_workers, batch, k_max), dtype=np.float32)
        dst_values = np.zeros((num_workers, batch, npl), dtype=np.float32)

        src_priors_b = src_priors_f.view(np.int8).reshape(
            num_workers * batch, priors_row_bytes,
        )
        dst_priors_b = dst_priors_f.view(np.int8).reshape(
            num_workers, batch, priors_row_bytes,
        )

        # Worker 0 gets only 1 row; slots [1:] must stay zero.
        scatter_results(
            src_priors_b, src_values, dst_priors_b, dst_values,
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            1, priors_row_bytes,
        )
        np.testing.assert_array_equal(dst_priors_f[0, 1:], 0)
        np.testing.assert_array_equal(dst_values[0, 1:], 0)
        # Worker 1 entirely untouched.
        np.testing.assert_array_equal(dst_priors_f[1], 0)
        np.testing.assert_array_equal(dst_values[1], 0)


# ---------------------------------------------------------------------------
# MCTSNode
# ---------------------------------------------------------------------------

class TestMCTSNode:
    def test_default_construction(self):
        node = MCTSNode()
        assert node.visit_count == 0
        assert node.in_flight_count == 0
        assert node.active_player_id == 0
        assert not node.is_terminal
        assert not node.expanded()
        assert node.state_idx == -1
        assert node.terminal_values is None
        assert node.legal_actions is None
        assert node.priors is None
        assert node.default_value is None
        assert node.visit_counts is None
        assert node.in_flight_counts is None
        assert node.value_sums is None
        assert node.saved_value_sums is None
        assert node.saved_mask is None
        assert node.saved_count == 0

    def test_pending_slots_default(self):
        """Per-leaf phase context slots start cleared."""
        node = MCTSNode()
        assert node.pending_n == 0
        assert node.pending_phase == -1

    def test_num_players_sets_value_sum_shape(self):
        for n in (3, 4, 5):
            node = MCTSNode(num_players=n)
            assert node.value_sum.shape == (n,)
            assert node.value_sum.dtype == np.float32
            assert np.all(node.value_sum == 0.0)

    def test_mean_value_zero_visits(self):
        node = MCTSNode(num_players=3)
        assert node.mean_value(0) == 0.0

    def test_mean_value_accumulation(self):
        node = MCTSNode(num_players=3)
        node.visit_count = 2
        node.value_sum = np.array([1.0, 0.5, -0.5], dtype=np.float32)
        assert node.mean_value(0) == pytest.approx(0.5)
        assert node.mean_value(1) == pytest.approx(0.25)
        assert node.mean_value(2) == pytest.approx(-0.25)

    def test_expand_through_public_api(self):
        """node.expand() delegates to expand_node_sparse (Cython)."""
        node = MCTSNode(num_players=3)
        ids = np.array([3, 7, 11], dtype=np.uint16)
        priors = np.array([0.5, 0.3, 0.2], dtype=np.float32)
        dv = np.array([0.1, -0.2, 0.1], dtype=np.float32)
        node.expand(ids, 3, priors, num_players=3, default_value=dv)

        assert node.expanded()
        assert node.legal_actions is not None
        assert node.priors is not None
        assert node.value_sums is not None
        assert node.legal_actions.tolist() == [3, 7, 11]
        np.testing.assert_array_almost_equal(node.priors, [0.5, 0.3, 0.2])
        assert len(node.children) == 0  # lazy — no child nodes yet
        for i in range(3):
            np.testing.assert_array_almost_equal(node.value_sums[i], dv)

    def test_pending_slots_writable(self):
        """search.py stashes pending_* on leaves between selection + expand."""
        node = MCTSNode()
        node.pending_n = 2
        node.pending_phase = 0  # DPHASE_INVEST
        assert node.pending_n == 2
        assert node.pending_phase == 0


# ---------------------------------------------------------------------------
# PUCT selection
# ---------------------------------------------------------------------------

class TestPUCTSelection:
    def test_selects_highest_prior_when_all_virtual(self):
        """With equal Q (FPU), PUCT picks the highest-prior action."""
        root = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=np.array([0.1, 0.9], dtype=np.float32),
        )
        action, array_idx = select_child(root, c_puct=2.5)
        assert action == 1
        assert array_idx == 1

    def test_exploits_high_value_with_visits(self):
        """With enough visits, PUCT prefers the better Q (exploitation)."""
        default = np.zeros(3, dtype=np.float32)
        vs = np.array([
            [-25.0, 10.0, 15.0],   # Q(p0) = -25/50 = -0.5
            [25.0, -10.0, -15.0],  # Q(p0) = +25/50 = +0.5
        ], dtype=np.float32)
        root = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=np.array([0.8, 0.2], dtype=np.float32),
            default_value=default,
            visit_counts=np.array([50, 50], dtype=np.int32),
            value_sums=vs,
        )
        action, _ = select_child(root, c_puct=1.0)
        assert action == 1  # player 0 prefers positive Q

    def test_single_legal_action(self):
        """One legal action → always selected."""
        root = _make_expanded_node(active_player=0, num_actions=1)
        root.legal_actions = np.array([7], dtype=np.int32)
        action, array_idx = select_child(root, c_puct=2.5)
        assert action == 7
        assert array_idx == 0

    def test_returns_correct_array_index(self):
        """array_idx indexes into legal_actions (non-contiguous ids)."""
        root = _make_expanded_node(
            active_player=0, num_actions=3,
            priors=np.array([0.1, 0.1, 0.8], dtype=np.float32),
        )
        root.legal_actions = np.array([10, 42, 99], dtype=np.int32)
        action, array_idx = select_child(root, c_puct=2.5)
        assert action == 99
        assert array_idx == 2
        assert root.legal_actions[array_idx] == action

    def test_fpu_prefers_visited_over_unvisited_in_losing_position(self):
        """FPU keeps search from wasting sims on unvisited actions in bad positions.

        Parent value = -0.8 (losing). A visited child at Q=-0.62 beats an
        unvisited child whose FPU = -0.8. Without FPU (default Q=0.0), the
        unvisited child would dominate exploitation.
        """
        default_val = np.array([-0.8, 0.3, 0.5], dtype=np.float32)
        # Action 0: 9 real visits, value_sums = sum of 9 backups = -5.58 → Q=-0.62
        # Action 1: 0 real visits, value_sums still = FPU default
        vs = np.array([
            [-5.58, 2.43, 2.43],  # Q(p0) = -5.58/9 = -0.62
            [-0.8, 0.3, 0.5],     # raw FPU, Q(p0) = -0.8
        ], dtype=np.float32)
        root = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=np.array([0.5, 0.5], dtype=np.float32),
            default_value=default_val,
            visit_counts=np.array([9, 0], dtype=np.int32),
            value_sums=vs,
        )
        # Tiny c_puct so exploitation dominates.
        action, _ = select_child(root, c_puct=0.001)
        assert action == 0

    def test_player_specific_q(self):
        """Active player chooses based on its own column of value_sums."""
        # Action 0 great for p0, bad for p1. Action 1 reversed.
        vs = np.array([
            [10.0, -10.0, 0.0],  # +1.0 for p0, -1.0 for p1
            [-10.0, 10.0, 0.0],  # reverse
        ], dtype=np.float32)
        priors = np.array([0.5, 0.5], dtype=np.float32)
        visit_counts = np.array([10, 10], dtype=np.int32)
        a0, _ = select_child(
            _make_expanded_node(
                active_player=0, num_actions=2,
                priors=priors, visit_counts=visit_counts, value_sums=vs,
            ),
            c_puct=0.001,
        )
        a1, _ = select_child(
            _make_expanded_node(
                active_player=1, num_actions=2,
                priors=priors, visit_counts=visit_counts, value_sums=vs,
            ),
            c_puct=0.001,
        )
        assert a0 == 0
        assert a1 == 1

    def test_in_flight_does_not_distort_negative_q(self):
        """In-flight leaves repel via U without shrinking negative Q toward 0.

        Move A has Q = -0.60, N = 1 (higher prior so leaf 1 selects A).
        Move B has Q = -0.40, N = 1.
        With 1 leaf in flight under A:
        - Old bug divided value_sums[A] by (1 + 1) = 2, boosting Q(A) to -0.30
          and pulling leaf 2 onto A (UCB(A) = +0.133 > UCB(B) = -0.050).
        - Pure visit-count repulsion keeps Q(A) = -0.60 and repels via U
          (UCB(A) = -0.60 + 0.65*2/3 = -0.167 < UCB(B) = -0.40 + 0.35*2/2 = -0.050),
          so leaf 2 selects Move B.
        """
        vs = np.array([
            [-0.60, 0.30, 0.30],  # Move A: Q(p0) = -0.60 at N=1
            [-0.40, 0.20, 0.20],  # Move B: Q(p0) = -0.40 at N=1
        ], dtype=np.float32)
        priors = np.array([0.65, 0.35], dtype=np.float32)
        root = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=priors,
            visit_counts=np.array([1, 1], dtype=np.int32),
            value_sums=vs,
        )
        # Leaf 1 picks Move A (UCB(A) = -0.037 > UCB(B) = -0.097).
        assert select_child(root, c_puct=1.0)[0] == 0

        # Queue leaf 1 under Move A via a 2-level path so root edge A stays unlocked.
        child_a = _make_expanded_node(active_player=1, num_actions=2)
        child_b = _make_expanded_node(active_player=1, num_actions=2)
        root.children[0] = child_a
        root.children[1] = child_b

        path1: list = []
        outcome, parent1, a1, arr1 = descend_path(root, 1.0, path1)
        assert outcome == DESCEND_NEED_NEW_CHILD
        assert parent1 is child_a
        leaf1 = MCTSNode(active_player_id=2, num_players=3)
        child_a.children[a1] = leaf1
        increment_in_flight(path1, leaf1)
        assert child_a.value_sums is not None
        saved_a = child_a.value_sums[arr1].copy()
        child_a.value_sums[arr1] = -np.inf

        # Completed visits on root stayed [1, 1], in-flight is [1, 0].
        assert root.visit_count == 3
        assert root.in_flight_count == 1
        assert root.visit_counts is not None and root.in_flight_counts is not None
        np.testing.assert_array_equal(root.visit_counts, [1, 1])
        np.testing.assert_array_equal(root.in_flight_counts, [1, 0])

        # Leaf 2 must NOT pile onto Move A; it must select Move B.
        assert select_child(root, c_puct=1.0)[0] == 1
        path2: list = []
        outcome2, parent2, a2, arr2 = descend_path(root, 1.0, path2)
        assert outcome2 == DESCEND_NEED_NEW_CHILD
        assert parent2 is child_b
        leaf2 = MCTSNode(active_player_id=2, num_players=3)
        child_b.children[a2] = leaf2
        increment_in_flight(path2, leaf2)

        # Complete both leaves and verify exact final visits and zero in-flight.
        child_a.value_sums[arr1] = saved_a
        v1 = np.array([-0.50, 0.25, 0.25], dtype=np.float32)
        v2 = np.array([-0.20, 0.10, 0.10], dtype=np.float32)
        backup_in_flight(path1, leaf1, v1)
        backup_in_flight(path2, leaf2, v2)

        assert root.in_flight_count == 0
        assert child_a.in_flight_count == 0
        assert child_b.in_flight_count == 0
        assert leaf1.in_flight_count == 0
        assert leaf2.in_flight_count == 0
        np.testing.assert_array_equal(root.in_flight_counts, [0, 0])
        assert root.visit_count == 5
        np.testing.assert_array_equal(root.visit_counts, [2, 2])
        assert root.value_sums is not None
        np.testing.assert_allclose(root.value_sums[0], [-1.10, 0.55, 0.55], atol=1e-6)
        np.testing.assert_allclose(root.value_sums[1], [-0.60, 0.30, 0.30], atol=1e-6)

    def test_select_child_handles_none_in_flight_counts(self):
        """Python wrapper select_child treats in_flight_counts=None as all zeros."""
        root = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=np.array([0.2, 0.8], dtype=np.float32),
        )
        root.in_flight_counts = None
        action, idx = select_child(root, c_puct=2.5)
        assert action == 1
        assert idx == 1


# ---------------------------------------------------------------------------
# KataGo-style FPU reduction
# ---------------------------------------------------------------------------

class TestFPUReduction:
    def test_zero_fpu_reduction_keeps_static_default_value(self):
        """At fpu_reduction=0.0, unvisited Q uses static value_sums, ignoring live parent_q."""
        default_val = np.array([0.5, -0.25, -0.25], dtype=np.float32)
        vs = np.array([
            [4.0, -2.0, -2.0],   # Action 0: N=10, Q = 0.40
            [0.5, -0.25, -0.25], # Action 1: N=0, static FPU = 0.50
        ], dtype=np.float32)
        node = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=np.array([0.64, 0.36], dtype=np.float32),
            default_value=default_val,
            visit_counts=np.array([10, 0], dtype=np.int32),
            value_sums=vs,
        )
        # Live parent_q = 0.0 (far below 0.40), yet fpu_reduction=0.0 keeps static 0.50.
        node.value_sum = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        assert select_child(node, c_puct=1e-6, fpu_reduction=0.0)[0] == 1

    def test_fpu_reduction_uses_live_parent_q_and_sqrt_visited_prior_sum(self):
        """Unvisited Q equals live parent_q - fpu_reduction * sqrt(visited_prior_sum)."""
        # Stale default_value = 0.80, live parent_q = 4.4 / 11 = 0.40.
        # visited_prior_sum = 0.64 -> sqrt = 0.80 -> fpu_val = 0.40 - 0.25 * 0.80 = 0.20.
        default_val = np.array([0.80, -0.40, -0.40], dtype=np.float32)
        priors = np.array([0.64, 0.36], dtype=np.float32)

        # Action 0 Q = 0.21 > 0.20: FPU reduction selects Action 0 (static 0.80 selects 1).
        node_above = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=priors,
            default_value=default_val,
            visit_counts=np.array([10, 0], dtype=np.int32),
            value_sums=np.array([[2.10, 0.0, 0.0], [0.80, 0.0, 0.0]], dtype=np.float32),
        )
        node_above.value_sum = np.array([4.40, 0.0, 0.0], dtype=np.float32)
        assert select_child(node_above, c_puct=1e-6, fpu_reduction=0.0)[0] == 1
        assert select_child(node_above, c_puct=1e-6, fpu_reduction=0.25)[0] == 0

        # Action 0 Q = 0.19 < 0.20: FPU reduction selects unvisited Action 1.
        node_below = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=priors,
            default_value=default_val,
            visit_counts=np.array([10, 0], dtype=np.int32),
            value_sums=np.array([[1.90, 0.0, 0.0], [0.80, 0.0, 0.0]], dtype=np.float32),
        )
        node_below.value_sum = np.array([4.40, 0.0, 0.0], dtype=np.float32)
        assert select_child(node_below, c_puct=1e-6, fpu_reduction=0.25)[0] == 1

    def test_fpu_reduction_deepens_visited_pv_instead_of_spraying_siblings(self):
        """When Q_best dips slightly below default_value, FPU reduction keeps deepening PV."""
        default_val = np.array([0.50, -0.25, -0.25], dtype=np.float32)
        # Action 0 visited 10 times at Q = 0.42 (slightly below default_value = 0.50).
        # Live parent_q = (0.50 + 4.20) / 11 ~= 0.4273; sqrt(0.64) = 0.80;
        # fpu_val = 0.4273 - 0.25 * 0.80 = 0.2273.
        vs = np.array([
            [4.20, -2.10, -2.10],
            [0.50, -0.25, -0.25],
            [0.50, -0.25, -0.25],
        ], dtype=np.float32)
        node = _make_expanded_node(
            active_player=0, num_actions=3,
            priors=np.array([0.64, 0.18, 0.18], dtype=np.float32),
            default_value=default_val,
            visit_counts=np.array([10, 0, 0], dtype=np.int32),
            value_sums=vs,
        )
        node.value_sum = np.array([4.70, -2.35, -2.35], dtype=np.float32)

        # Static FPU (0.0) sprays onto unvisited Action 1; FPU reduction (0.25) deepens PV (Action 0).
        assert select_child(node, c_puct=0.25, fpu_reduction=0.0)[0] == 1
        assert select_child(node, c_puct=0.25, fpu_reduction=0.25)[0] == 0

    def test_fpu_reduction_never_unlocks_neg_inf_unvisited_edges(self):
        """Leaf-locked unvisited edges (-inf) stay locked even with fpu_reduction > 0."""
        vs = np.array([
            [-4.50, 2.25, 2.25],          # Action 0: N=5, Q = -0.90 (poor)
            [-np.inf, -np.inf, -np.inf],  # Action 1: N=0, leaf-locked!
        ], dtype=np.float32)
        node = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=np.array([0.10, 0.90], dtype=np.float32),
            visit_counts=np.array([5, 0], dtype=np.int32),
            value_sums=vs,
        )
        # Positive parent_q would yield fpu_val >> -0.90 if lock check were missing.
        node.value_sum = np.array([3.0, -1.5, -1.5], dtype=np.float32)
        assert select_child(node, c_puct=1.0, fpu_reduction=0.25)[0] == 0

    def test_descend_path_splits_root_and_interior_fpu_reduction(self):
        """fpu_reduction_root applies at depth==0; fpu_reduction applies at depth>0."""
        def _make_split_node() -> MCTSNode:
            # At c_puct=0.15:
            # - Action 0 UCB = 0.42 + 0.15 * 0.64 * sqrt(11) / 11 ~= 0.449
            # - Action 1 UCB (fpu=0.0):  0.50 + 0.15 * 0.36 * sqrt(11) ~= 0.679 -> picks 1
            # - Action 1 UCB (fpu=0.25): 0.227 + 0.179 ~= 0.406 -> picks 0
            node = _make_expanded_node(
                active_player=0, num_actions=2,
                priors=np.array([0.64, 0.36], dtype=np.float32),
                default_value=np.array([0.50, -0.25, -0.25], dtype=np.float32),
                visit_counts=np.array([10, 0], dtype=np.int32),
                value_sums=np.array([
                    [4.20, -2.10, -2.10],
                    [0.50, -0.25, -0.25],
                ], dtype=np.float32),
            )
            node.value_sum = np.array([4.70, -2.35, -2.35], dtype=np.float32)
            return node

        root = _make_split_node()
        child = _make_split_node()
        # Match child.visit_count == root.visit_counts[0] so root descends rather than virtual-backing up.
        child.visit_count = 10
        child.value_sum = np.array([4.20, -2.10, -2.10], dtype=np.float32)
        root.children[0] = child

        # 1) fpu_reduction_root=0.0, fpu_reduction=0.25: root uses 0.0 -> picks Action 1 at root.
        path: list = []
        outcome, node, action, _ = descend_path(
            root, 0.15, path, 0.0, fpu_reduction=0.25, fpu_reduction_root=0.0,
        )
        assert outcome == DESCEND_NEED_NEW_CHILD
        assert node is root
        assert action == 1

        # 2) fpu_reduction_root=0.25, fpu_reduction=0.0: root picks 0 -> child uses 0.0 -> picks 1.
        path.clear()
        outcome, node, action, _ = descend_path(
            root, 0.15, path, 0.0, fpu_reduction=0.0, fpu_reduction_root=0.25,
        )
        assert outcome == DESCEND_NEED_NEW_CHILD
        assert node is child
        assert action == 1

        # 3) fpu_reduction_root=0.25, fpu_reduction=0.25: both use 0.25 -> root picks 0, child picks 0.
        path.clear()
        outcome, node, action, _ = descend_path(
            root, 0.15, path, 0.0, fpu_reduction=0.25, fpu_reduction_root=0.25,
        )
        assert outcome == DESCEND_NEED_NEW_CHILD
        assert node is child
        assert action == 0

        # 4) Verify interior-only FPU reduction when root unconditionally descends into child.
        root_descend = _make_expanded_node(
            active_player=0, num_actions=1,
            priors=np.array([1.0], dtype=np.float32),
            visit_counts=np.array([10], dtype=np.int32),
        )
        root_descend.children[0] = child
        path.clear()
        outcome, node, action, _ = descend_path(
            root_descend, 0.15, path, 0.0, fpu_reduction=0.25, fpu_reduction_root=0.0,
        )
        assert outcome == DESCEND_NEED_NEW_CHILD
        assert node is child
        assert action == 0

    def test_run_search_with_fpu_reduction_deepens_pv_and_keeps_invariants(self, game_state):
        """End-to-end run_search with fpu_reduction concentrates more visits on PV when Q dips."""

        class _SlightDipEvaluator:
            def evaluate(self, state):
                action_ids = np.empty(MAX_ACTION_SIZE, dtype=np.uint16)
                n = enumerate_legal_actions_py(state, action_ids)
                priors = np.full(n, 0.30 / max(n - 1, 1), dtype=np.float32)
                priors[0] = 0.70
                values = np.full(NUM_PLAYERS, 0.50, dtype=np.float32)
                return priors, values, action_ids[:n].copy(), n, get_decision_phase_py(state)

            def evaluate_leaves(self, state_arrays, legal_mask):
                priors = legal_mask.astype(np.float32)
                priors /= np.maximum(priors.sum(axis=1, keepdims=True), 1.0)
                values = np.full((len(state_arrays), NUM_PLAYERS), 0.42, dtype=np.float32)
                return priors, values

            def evaluate_terminal(self, state):
                return np.zeros(NUM_PLAYERS, dtype=np.float32)

        ev = _SlightDipEvaluator()
        cfg_plain = MCTSConfig(
            num_simulations=16, search_batch_size=1, dirichlet_epsilon=0.0,
            c_puct=0.5, num_players=NUM_PLAYERS,
            fpu_reduction=0.0, fpu_reduction_root=0.0,
        )
        cfg_fpu = MCTSConfig(
            num_simulations=16, search_batch_size=1, dirichlet_epsilon=0.0,
            c_puct=0.5, num_players=NUM_PLAYERS,
            fpu_reduction=0.25, fpu_reduction_root=0.25,
        )
        root_plain = run_search(RSS_GAME, game_state, ev, cfg_plain)
        root_fpu = run_search(RSS_GAME, game_state, ev, cfg_fpu)
        assert root_plain.visit_counts is not None and root_fpu.visit_counts is not None
        assert root_fpu.visit_counts[0] > root_plain.visit_counts[0]
        assert root_fpu.visit_count == 1 + cfg_fpu.num_simulations
        assert root_fpu.in_flight_count == 0


# ---------------------------------------------------------------------------
# Forced playouts
# ---------------------------------------------------------------------------

def _forced_candidate_root() -> MCTSNode:
    """Root whose low-prior action is under its forced allotment.

    N = 92, so the 0.02-prior action needs sqrt(2 * 0.02 * 92) ~= 1.92
    visits at k=2 but has 1. Plain PUCT prefers action 0 (Q +0.5 vs -0.5).
    """
    return _make_expanded_node(
        active_player=0, num_actions=2,
        priors=np.array([0.98, 0.02], dtype=np.float32),
        visit_counts=np.array([90, 1], dtype=np.int32),
        value_sums=np.array([[45.0, 0, 0], [-0.5, 0, 0]], dtype=np.float32),
    )


class _PeakedRootEvaluator:
    """Root prior concentrated on the first legal action; flat, zero-valued leaves."""

    def evaluate(self, state):
        action_ids = np.empty(MAX_ACTION_SIZE, dtype=np.uint16)
        n = enumerate_legal_actions_py(state, action_ids)
        priors = np.full(n, 0.002, dtype=np.float32)
        priors[0] = 1.0 - 0.002 * (n - 1)
        values = np.zeros(NUM_PLAYERS, dtype=np.float32)
        return priors, values, action_ids[:n].copy(), n, get_decision_phase_py(state)

    def evaluate_leaves(self, state_arrays, legal_mask):
        priors = legal_mask.astype(np.float32)
        priors /= np.maximum(priors.sum(axis=1, keepdims=True), 1.0)
        return priors, np.zeros((len(state_arrays), NUM_PLAYERS), dtype=np.float32)

    def evaluate_terminal(self, state):
        return np.zeros(NUM_PLAYERS, dtype=np.float32)


class _VisitedPoorSecondEvaluator:
    """Root has a strong top action, a visited-but-poor 2nd action, and tiny-prior tail."""

    def __init__(self) -> None:
        self._second_company: int = -1

    def evaluate(self, state):
        action_ids = np.empty(MAX_ACTION_SIZE, dtype=np.uint16)
        n = enumerate_legal_actions_py(state, action_ids)
        child1 = GameState.from_array(state._array.copy(), NUM_PLAYERS)
        DRIVER.apply_action(child1, int(action_ids[1]))
        self._second_company = TURN.get_active_company(child1)
        priors = np.full(n, 0.002, dtype=np.float32)
        priors[1] = 0.25
        priors[0] = 1.0 - 0.25 - 0.002 * (n - 2)
        values = np.zeros(NUM_PLAYERS, dtype=np.float32)
        return priors, values, action_ids[:n].copy(), n, get_decision_phase_py(state)

    def evaluate_leaves(self, state_arrays, legal_mask):
        from entities.company import COMPANIES

        priors = np.zeros_like(legal_mask, dtype=np.float32)
        first = np.argmax(legal_mask, axis=1)
        priors[np.arange(len(state_arrays)), first] = 1.0
        values = np.full((len(state_arrays), NUM_PLAYERS), 0.5, dtype=np.float32)
        for i, row in enumerate(state_arrays):
            st = GameState.from_array(row, NUM_PLAYERS)
            if (
                TURN.get_active_company(st) == self._second_company
                or COMPANIES[self._second_company].is_owned_by_player(st, 0)
            ):
                values[i] = -0.5
        return priors, values

    def evaluate_terminal(self, state):
        return np.zeros(NUM_PLAYERS, dtype=np.float32)


class TestForcedPlayouts:
    def test_under_allotment_action_is_forced(self):
        root = _forced_candidate_root()
        assert select_child(root, c_puct=1.0)[0] == 0
        assert select_child(root, c_puct=1.0, forced_k=2.0)[0] == 1

    def test_unvisited_action_is_not_forced(self):
        # Identical to _forced_candidate_root except action 1 has 0 visits:
        # sqrt(2 * 0.02 * 91) ~= 1.91 > 0, yet KataGo forced playouts
        # (Wu 2019 §3.1) only force already-visited children (vc > 0).
        root = _make_expanded_node(
            active_player=0, num_actions=2,
            priors=np.array([0.98, 0.02], dtype=np.float32),
            visit_counts=np.array([90, 0], dtype=np.int32),
            value_sums=np.array([[45.0, 0, 0], [-0.5, 0, 0]], dtype=np.float32),
        )
        assert select_child(root, c_puct=1.0, forced_k=2.0)[0] == 0
        # An in-flight visit does not make vc > 0; wait until a visit completes.
        assert root.in_flight_counts is not None
        root.in_flight_counts[1] = 1
        root.in_flight_count = 1
        assert select_child(root, c_puct=1.0, forced_k=2.0)[0] == 0

    def test_locked_edge_is_never_forced(self):
        root = _forced_candidate_root()
        assert root.value_sums is not None
        root.value_sums[1] = -np.inf
        assert select_child(root, c_puct=1.0, forced_k=2.0)[0] == 0

    def test_forcing_applies_at_root_only(self):
        # Root edge already caught up to the child's 92 visits (no virtual backup).
        root = _make_expanded_node(
            active_player=0, num_actions=1,
            priors=np.array([1.0], dtype=np.float32),
            visit_counts=np.array([92], dtype=np.int32),
        )
        child = _forced_candidate_root()
        root.children[0] = child
        path: list = []
        outcome, node, action, _ = descend_path(root, 1.0, path, 2.0)
        assert outcome == DESCEND_NEED_NEW_CHILD
        assert node is child
        assert action == 0

    def test_search_does_not_force_unvisited_actions(self, game_state):
        k = 2.0
        config = MCTSConfig(
            num_simulations=400, search_batch_size=1, dirichlet_epsilon=0,
            num_players=NUM_PLAYERS, forced_playouts_k=k,
        )
        root = run_search(RSS_GAME, game_state, _PeakedRootEvaluator(), config)
        assert root.priors is not None and root.visit_counts is not None
        allotment = np.sqrt(k * root.priors * root.visit_count)
        # Even though allotment > 1 for the 0.2% actions, PUCT never visits
        # them and forced playouts must not force vc == 0 edges.
        assert (allotment[1:] > 1.0).all()
        assert (root.visit_counts[1:] == 0).all()
        assert root.visit_count == 1 + int(root.visit_counts.sum())

    def test_search_gives_visited_root_children_their_allotment(self, game_state):
        k = 2.0
        for forced_k in (0.0, k):
            config = MCTSConfig(
                num_simulations=400, search_batch_size=1, dirichlet_epsilon=0,
                c_puct=1.0, num_players=NUM_PLAYERS, forced_playouts_k=forced_k,
            )
            root = run_search(
                RSS_GAME, game_state, _VisitedPoorSecondEvaluator(), config,
            )
            assert root.priors is not None and root.visit_counts is not None
            allotment = np.sqrt(k * root.priors * root.visit_count)
            # Tiny-prior actions stay unvisited under both settings.
            assert (root.visit_counts[2:] == 0).all()
            assert root.visit_counts[1] > 0
            if forced_k == 0.0:
                # Without forcing, plain PUCT abandons the poor 2nd action
                # well below its forced allotment.
                assert root.visit_counts[1] + 1 < allotment[1]
            else:
                # Every visited root child receives its full forced allotment
                # (the final selection can raise N past an allotment boundary).
                visited = root.visit_counts > 0
                assert (root.visit_counts[visited] + 1 > allotment[visited]).all()
            assert root.visit_count == 1 + int(root.visit_counts.sum())

    @pytest.mark.parametrize("bs", [1, 8])
    def test_forced_search_with_batching_and_reuse(self, game_state, evaluator, bs):
        config = MCTSConfig(
            num_simulations=64, search_batch_size=bs, num_players=NUM_PLAYERS,
            forced_playouts_k=2.0,
        )
        pool = StatePool(RSS_GAME, 2 * (config.num_simulations + 1), get_layout(NUM_PLAYERS).total_size)
        root = run_search(RSS_GAME, game_state, evaluator, config, state_pool=pool)
        assert root.legal_actions is not None and root.visit_counts is not None
        action = int(root.legal_actions[np.argmax(root.visit_counts)])
        reused = prepare_reuse_root(root, action, pool)
        assert reused is not None
        DRIVER.apply_action(game_state, action)
        root = run_search(RSS_GAME, None, evaluator, config, state_pool=pool, reuse_root=reused)
        assert root.visit_counts is not None
        assert root.visit_count == 1 + config.num_simulations
        assert root.visit_count == 1 + int(root.visit_counts.sum())


# ---------------------------------------------------------------------------
# Policy-target pruning
# ---------------------------------------------------------------------------

def _pruning_root(
    priors: list[float], visits: list[int], q: list[float],
) -> MCTSNode:
    """Root with N = 1 + sum(visits) and per-action Q for player 0."""
    visit_counts = np.array(visits, dtype=np.int32)
    value_sums = np.zeros((len(visits), NUM_PLAYERS), dtype=np.float32)
    value_sums[:, 0] = np.array(q) * np.maximum(visit_counts, 1)
    return _make_expanded_node(
        active_player=0, num_actions=len(visits),
        priors=np.array(priors, dtype=np.float32),
        visit_counts=visit_counts, value_sums=value_sums,
    )


class TestPolicyTargetPruning:
    # N = 100, so sqrt(N) = 10. With c_puct = 1, PUCT(c*) = 0.5 + 0.8*10/81,
    # and the 0.2-prior child stays below it with floor(2 / gap) = 10 visits.
    PRIORS = [0.8, 0.2]
    VISITS = [80, 19]
    Q = [0.5, 0.4]

    def test_uncapped_pruning_keeps_puct_below_best(self):
        root = _pruning_root(self.PRIORS, self.VISITS, self.Q)
        before = root.visit_counts.copy()  # type: ignore[union-attr]
        pruned = prune_root_visits(root, 1.0, root.priors)  # type: ignore[arg-type]
        np.testing.assert_array_equal(pruned, [80, 10])
        np.testing.assert_array_equal(root.visit_counts, before)

    def test_cap_limits_removal_to_whole_forced_visits(self):
        root = _pruning_root(self.PRIORS, self.VISITS, self.Q)
        # sqrt(2 * 0.2 * 100) ~= 6.3, so at most 6 visits come off.
        cap = np.sqrt(2.0 * np.array(self.PRIORS) * root.visit_count)
        pruned = prune_root_visits(root, 1.0, root.priors, max_removed=cap)  # type: ignore[arg-type]
        np.testing.assert_array_equal(pruned, [80, 13])

    def test_child_reduced_to_one_visit_is_dropped(self):
        # floor(0.15 * 10 / gap) = 1 for gap ~= 1.09, so 4 visits fall to 1, then 0.
        root = _pruning_root([0.85, 0.15], [95, 4], [0.5, -0.5])
        np.testing.assert_array_equal(prune_root_visits(root, 1.0, root.priors), [95, 0])  # type: ignore[arg-type]

    def test_child_whose_q_beats_best_puct_keeps_its_visits(self):
        root = _pruning_root([0.5, 0.5], [60, 39], [0.0, 0.3])
        np.testing.assert_array_equal(prune_root_visits(root, 1.0, root.priors), [60, 39])  # type: ignore[arg-type]

    def test_modes(self):
        root = _pruning_root(self.PRIORS, self.VISITS, self.Q)
        raw = np.array(self.PRIORS, dtype=np.float32)
        np.testing.assert_array_equal(
            policy_target_visits(root, 1.0, "none", raw), self.VISITS,
        )
        np.testing.assert_array_equal(
            policy_target_visits(root, 1.0, "forced", raw, forced_playouts_k=2.0), [80, 13],
        )
        np.testing.assert_array_equal(
            policy_target_visits(root, 1.0, "raw_prior", raw), [80, 10],
        )
        with pytest.raises(ValueError, match="policy_target_pruning"):
            policy_target_visits(root, 1.0, "bogus", raw)

    def test_raw_prior_mode_removes_noise_earned_visits(self):
        # Root noise lifted the second action from 0.02 to 0.2. Pruning
        # against the search (noised) priors keeps 10 of its visits; against
        # the raw prior it keeps floor(0.02 * 10 / gap) = 0.
        root = _pruning_root([0.8, 0.2], self.VISITS, self.Q)
        raw = np.array([0.98, 0.02], dtype=np.float32)
        assert policy_target_visits(root, 1.0, "raw_prior", raw)[1] == 0
        np.testing.assert_array_equal(prune_root_visits(root, 1.0, root.priors), [80, 10])  # type: ignore[arg-type]

    def test_forced_mode_preserves_low_prior_search_discovery(self):
        # P1-6 regression: a low-prior strong runner-up (raw_prior=0.01,
        # visits=200, Q=+0.08 vs best visits=400, Q=+0.10, raw_prior=0.80)
        # keeps its real search visits under KataGo "forced" pruning (losing at
        # most floor(sqrt(k * P_noised * N))), whereas uncapped "raw_prior"
        # deletes ~196 of its 200 visits.
        raw = np.array([0.80, 0.01, 0.19], dtype=np.float32)
        noised = [0.75, 0.02, 0.23]
        root = _pruning_root(noised, [400, 200, 0], [0.10, 0.08, 0.0])
        c_puct = 1.7
        forced_k = 2.0

        raw_pruned = policy_target_visits(root, c_puct, "raw_prior", raw, forced_playouts_k=forced_k)
        forced_pruned = policy_target_visits(root, c_puct, "forced", raw, forced_playouts_k=forced_k)

        assert raw_pruned[0] == 400.0
        assert raw_pruned[1] == 4.0  # 196 of 200 real search visits deleted
        max_forced_removed = int(np.floor(np.sqrt(forced_k * noised[1] * root.visit_count)))
        assert max_forced_removed == 4
        np.testing.assert_array_equal(forced_pruned, [400.0, 200.0 - max_forced_removed, 0.0])


# ---------------------------------------------------------------------------
# Dirichlet noise
# ---------------------------------------------------------------------------

class TestDirichletNoise:
    def test_zero_epsilon_leaves_priors_unchanged(self):
        node = MCTSNode(num_players=3)
        node.priors = np.array([0.7, 0.2, 0.1], dtype=np.float32)
        original = node.priors.copy()
        _add_dirichlet_noise(node, alpha=0.3, epsilon=0.0, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(node.priors, original)

    def test_noise_modifies_priors_and_keeps_simplex(self):
        node = MCTSNode(num_players=3)
        node.priors = np.array([0.7, 0.2, 0.1], dtype=np.float32)
        original = node.priors.copy()
        _add_dirichlet_noise(node, alpha=0.3, epsilon=0.25, rng=np.random.default_rng(42))
        assert not np.array_equal(node.priors, original)
        assert node.priors.sum() == pytest.approx(1.0, abs=1e-5)
        assert (node.priors >= 0).all()

    def test_seeded_rng_is_reproducible(self):
        results = []
        for _ in range(2):
            node = MCTSNode(num_players=3)
            node.priors = np.array([0.5, 0.3, 0.2], dtype=np.float32)
            _add_dirichlet_noise(node, alpha=0.3, epsilon=0.25,
                                 rng=np.random.default_rng(123))
            results.append(node.priors.copy())
        np.testing.assert_array_equal(results[0], results[1])

    def test_dynamic_alpha_matches_numerator_over_n(self):
        """Dynamic alpha = numerator / legal_count."""
        rng = np.random.default_rng(42)
        numerator = 10.0

        node = MCTSNode(num_players=3)
        node.priors = np.array([0.99, 0.01], dtype=np.float32)
        alpha = numerator / len(node.priors)
        assert alpha == pytest.approx(5.0)
        _add_dirichlet_noise(node, alpha=alpha, epsilon=0.25, rng=rng)
        assert node.priors.sum() == pytest.approx(1.0, abs=1e-5)
        # With alpha=5.0 on 2 actions the noise is nearly uniform, so the
        # previously tiny action gets a big boost.
        assert node.priors[1] > 0.05

    def test_noise_keeps_float32_dtype(self):
        """Priors stay float32 — the Cython select_child asserts this."""
        node = MCTSNode(num_players=3)
        node.priors = np.array([0.5, 0.3, 0.2], dtype=np.float32)
        _add_dirichlet_noise(node, alpha=0.3, epsilon=0.25,
                             rng=np.random.default_rng(0))
        assert node.priors.dtype == np.float32


# ---------------------------------------------------------------------------
# Backup & visit counting (Cython hot paths)
# ---------------------------------------------------------------------------

class TestBackup:
    def test_increment_visits_walks_path_and_leaf(self):
        root = _make_expanded_node(active_player=0, num_actions=2)
        child = MCTSNode(active_player_id=1, num_players=3)
        child.visit_count = 0
        root.children[1] = child  # legal_actions[1] == action id 1

        pre_root = root.visit_count
        path = [(root, 1, 1)]
        increment_visits(path, child)

        assert child.visit_count == 1
        assert root.visit_count == pre_root + 1
        # Only array index 1 touched; index 0 stays at 0 (no real visits).
        assert root.visit_counts is not None
        assert int(root.visit_counts[0]) == 0
        assert int(root.visit_counts[1]) == 1

    def test_backup_first_visit_replaces_fpu(self):
        """On the first real visit, value_sums[array_idx] replaces FPU default."""
        default = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        root = _make_expanded_node(
            active_player=0, num_actions=2, default_value=default,
        )
        child = MCTSNode(active_player_id=1, num_players=3)
        root.children[1] = child

        path = [(root, 1, 1)]
        leaf_values = np.array([0.8, -0.3, -0.5], dtype=np.float32)
        increment_visits(path, child)
        backup(path, child, leaf_values)

        # Child accumulates leaf value
        np.testing.assert_array_almost_equal(child.value_sum, leaf_values)
        # Root value_sum accumulates (root had 0s before)
        np.testing.assert_array_almost_equal(root.value_sum, leaf_values)
        # Edge value_sums[1] REPLACED (first real visit) — NOT added to FPU
        assert root.value_sums is not None
        np.testing.assert_array_almost_equal(root.value_sums[1], leaf_values)
        # Untouched edge still at FPU default
        np.testing.assert_array_almost_equal(root.value_sums[0], default)

    def test_backup_second_visit_accumulates(self):
        """Subsequent visits accumulate into value_sums[array_idx]."""
        default = np.zeros(3, dtype=np.float32)
        root = _make_expanded_node(
            active_player=0, num_actions=1, default_value=default,
        )
        child = MCTSNode(active_player_id=1, num_players=3)
        root.children[0] = child

        path = [(root, 0, 0)]
        increment_visits(path, child)
        backup(path, child, np.array([0.5, 0.2, -0.7], dtype=np.float32))
        increment_visits(path, child)
        backup(path, child, np.array([0.3, 0.4, -0.7], dtype=np.float32))

        # Two visits → value_sums[0] == sum of both leaf values
        assert root.value_sums is not None
        np.testing.assert_array_almost_equal(
            root.value_sums[0], [0.8, 0.6, -1.4],
        )
        # value_sum accumulates identically
        np.testing.assert_array_almost_equal(root.value_sum, [0.8, 0.6, -1.4])
        assert child.visit_count == 2

    def test_increment_and_backup_in_flight(self):
        """increment_in_flight + backup_in_flight tracks visits and replaces FPU."""
        default = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        root = _make_expanded_node(
            active_player=0, num_actions=2, default_value=default,
        )
        child = MCTSNode(active_player_id=1, num_players=3)
        root.children[1] = child
        path = [(root, 1, 1)]

        # First leaf queued: visits untouched, in-flight incremented.
        increment_in_flight(path, child)
        assert root.visit_count == 1
        assert root.in_flight_count == 1
        assert root.visit_counts is not None and root.in_flight_counts is not None
        assert int(root.visit_counts[1]) == 0
        assert int(root.in_flight_counts[1]) == 1
        assert child.visit_count == 0
        assert child.in_flight_count == 1

        # First backup transfers in-flight -> visit and replaces FPU.
        v1 = np.array([0.8, -0.3, -0.5], dtype=np.float32)
        backup_in_flight(path, child, v1)
        assert root.visit_count == 2
        assert root.in_flight_count == 0
        assert int(root.visit_counts[1]) == 1
        assert int(root.in_flight_counts[1]) == 0
        assert child.visit_count == 1
        assert child.in_flight_count == 0
        assert root.value_sums is not None
        np.testing.assert_array_almost_equal(root.value_sums[1], v1)
        np.testing.assert_array_almost_equal(root.value_sums[0], default)

        # Second leaf queued & backed up accumulates.
        increment_in_flight(path, child)
        v2 = np.array([-0.2, 0.1, 0.1], dtype=np.float32)
        backup_in_flight(path, child, v2)
        assert root.visit_count == 3
        assert root.in_flight_count == 0
        assert int(root.visit_counts[1]) == 2
        assert int(root.in_flight_counts[1]) == 0
        assert child.visit_count == 2
        np.testing.assert_array_almost_equal(root.value_sums[1], v1 + v2)


class TestVirtualBackup:
    def test_virtual_backup_increments_and_sets_q(self):
        """virtual_backup echoes the child's mean Q to the root edge."""
        default = np.zeros(3, dtype=np.float32)
        root = _make_expanded_node(
            active_player=0, num_actions=2,
            visit_counts=np.array([0, 0], dtype=np.int32),
            default_value=default,
        )
        # Child has 4 real visits, mean Q = (2.0, -1.0, -1.0)/4 = (0.5, -0.25, -0.25)
        child = MCTSNode(active_player_id=1, num_players=3)
        child.visit_count = 4
        child.value_sum = np.array([2.0, -1.0, -1.0], dtype=np.float32)
        root.children[1] = child

        pre_rvc = root.visit_count
        virtual_backup(root, child, 1)

        assert root.visit_count == pre_rvc + 1
        assert root.visit_counts is not None
        assert root.value_sums is not None
        assert root.visit_counts[1] == 1
        # First virtual visit replaces FPU (vc goes 0→1)
        np.testing.assert_array_almost_equal(
            root.value_sums[1], [0.5, -0.25, -0.25],
        )
        # value_sum accumulated with child Q
        np.testing.assert_array_almost_equal(
            root.value_sum, [0.5, -0.25, -0.25],
        )

    def test_virtual_backup_second_call_accumulates(self):
        """Second virtual_backup adds to value_sums (not replace)."""
        default = np.zeros(3, dtype=np.float32)
        root = _make_expanded_node(
            active_player=0, num_actions=1,
            visit_counts=np.array([0], dtype=np.int32),
            default_value=default,
        )
        child = MCTSNode(active_player_id=1, num_players=3)
        child.visit_count = 2
        child.value_sum = np.array([1.0, 0.0, -1.0], dtype=np.float32)
        root.children[0] = child

        virtual_backup(root, child, 0)
        virtual_backup(root, child, 0)

        # Each virtual_backup adds child Q = (0.5, 0.0, -0.5).
        # First replaces FPU; second accumulates.
        assert root.value_sums is not None
        assert root.visit_counts is not None
        np.testing.assert_array_almost_equal(
            root.value_sums[0], [1.0, 0.0, -1.0],
        )
        assert root.visit_counts[0] == 2


# ---------------------------------------------------------------------------
# StatePool
# ---------------------------------------------------------------------------

class TestStatePool:
    def test_alloc_stores_and_returns_index(self):
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 8, total_size)
        src = np.arange(total_size, dtype=np.int16)
        idx = pool.alloc(src)
        assert idx == 0
        assert pool._next == 1
        np.testing.assert_array_equal(pool.row(0), src)

    def test_alloc_from_row_copies_existing(self):
        """alloc_from_row copies an existing pool row to a new slot."""
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 8, total_size)
        src = np.arange(total_size, dtype=np.int16)
        pool.alloc(src)
        idx = pool.alloc_from_row(0)
        assert idx == 1
        np.testing.assert_array_equal(pool.row(1), src)

    def test_reset_zeros_cursor(self):
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 8, total_size)
        pool.alloc(np.zeros(total_size, dtype=np.int16))
        pool.reset()
        assert pool._next == 0

    def test_row_returns_view(self):
        """row() returns a view, not a copy — writes are visible."""
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 8, total_size)
        pool.alloc(np.zeros(total_size, dtype=np.int16))
        view = pool.row(0)
        view[3] = 123
        assert pool.states[0, 3] == 123

    def test_compact_preserves_data_and_updates_indices(self):
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 8, total_size)
        nodes = []
        for i in range(5):
            node = MCTSNode(num_players=3)
            node.state_idx = pool.alloc(
                np.full(total_size, i, dtype=np.int16),
            )
            nodes.append(node)

        # Keep nodes 1 and 3 (ascending order ensures safe in-place copy)
        retained = [nodes[1], nodes[3]]
        pool.compact(retained)

        assert pool._next == 2
        assert nodes[1].state_idx == 0
        assert nodes[3].state_idx == 1
        np.testing.assert_array_equal(pool.row(0), np.full(total_size, 1, dtype=np.int16))
        np.testing.assert_array_equal(pool.row(1), np.full(total_size, 3, dtype=np.int16))

    def test_compact_noop_when_already_contiguous(self):
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 8, total_size)
        nodes = []
        for i in range(3):
            node = MCTSNode(num_players=3)
            node.state_idx = pool.alloc(
                np.full(total_size, i, dtype=np.int16),
            )
            nodes.append(node)

        pool.compact(nodes)

        assert pool._next == 3
        for i, node in enumerate(nodes):
            assert node.state_idx == i

    def test_alloc_grows_dynamically_past_initial_capacity(self):
        """StatePool doubles capacity when alloc/alloc_from_row exceed initial size."""
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 4, total_size)
        for i in range(10):
            idx = pool.alloc(np.full(total_size, i, dtype=np.int16))
            assert idx == i
        for i in range(10):
            idx = pool.alloc_from_row(i)
            assert idx == 10 + i
        assert pool._next == 20
        assert pool.states.shape[0] >= 20
        for i in range(10):
            np.testing.assert_array_equal(pool.row(i), np.full(total_size, i, dtype=np.int16))
            np.testing.assert_array_equal(pool.row(10 + i), np.full(total_size, i, dtype=np.int16))

    def test_ensure_pending_bufs_grows_on_demand(self):
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 4, total_size)
        assert pool._pending_action_ids_buf is None
        assert pool._saved_values_buf is None
        assert pool._path_pool is None
        pool.ensure_pending_bufs(4, NUM_PLAYERS)
        assert pool._pending_action_ids_buf is not None
        assert pool._pending_action_ids_buf.shape == (4, MAX_ACTION_SIZE)
        assert pool._pending_legal_mask_buf is not None
        assert pool._pending_legal_mask_buf.shape == (4, UNIFIED_LOGIT_DIM)
        assert pool._pending_n_buf is not None
        assert pool._pending_n_buf.shape == (4,)
        assert pool._pending_phase_buf is not None
        assert pool._pending_phase_buf.shape == (4,)
        assert pool._saved_values_buf is not None
        assert pool._saved_values_buf.shape == (4, NUM_PLAYERS)
        assert pool._path_pool is not None
        assert len(pool._path_pool) == 4

        # Growing the batch reallocates / extends
        pool.ensure_pending_bufs(8, NUM_PLAYERS)
        assert pool._pending_action_ids_buf.shape == (8, MAX_ACTION_SIZE)
        assert pool._pending_legal_mask_buf.shape == (8, UNIFIED_LOGIT_DIM)
        assert pool._saved_values_buf.shape == (8, NUM_PLAYERS)
        assert len(pool._path_pool) == 8

        # Shrinking doesn't reallocate
        buf = pool._pending_action_ids_buf
        sv = pool._saved_values_buf
        pp = pool._path_pool
        pool.ensure_pending_bufs(2, NUM_PLAYERS)
        assert pool._pending_action_ids_buf is buf
        assert pool._saved_values_buf is sv
        assert pool._path_pool is pp

    def test_run_search_with_padded_storage_preserves_padding(self, evaluator):
        num_players = 3
        max_players = 5
        state = GameState(num_players, max_players=max_players)
        state.initialize_game(num_players, seed=42)
        pool = StatePool(
            RSS_GAME,
            2 * (4 + 1),
            get_layout(max_players).total_size,
        )
        cfg = MCTSConfig(
            num_players=num_players,
            num_simulations=4,
            search_batch_size=2,
            dirichlet_epsilon=0.0,
        )

        root = run_search(
            RSS_GAME,
            state, evaluator, cfg, rng=np.random.default_rng(123),
            state_pool=pool,
        )

        assert root.state_idx == 0
        assert pool._max_players == max_players
        assert pool.states.shape[1] == get_layout(max_players).total_size
        turn = get_turn_fields()
        layout = get_layout(max_players)
        canonical_slot = layout.turn_offset + turn.num_players
        padded_start = layout.players_offset + num_players * layout.player_size
        padded_stop = layout.players_offset + max_players * layout.player_size
        assert pool._next > 0
        for row in pool.states[:pool._next]:
            assert int(row[canonical_slot]) == num_players
            np.testing.assert_array_equal(row[padded_start:padded_stop], 0)

    def test_one_max_width_pool_runs_sequential_player_counts(self):
        max_players = 5
        torch.manual_seed(123)
        model = RSSTransformerNet(
            TransformerConfig(num_players=max_players, d_model=32, num_heads=4, num_layers=1),
        ).to(torch.device("cpu"))
        evaluator = NNEvaluator(
            RSS_GAME,
            model, torch.device("cpu"), num_players=max_players,
        )
        pool = StatePool(RSS_GAME, 2 * (4 + 1), get_layout(max_players).total_size)

        for num_players in (5, 3, 4):
            state = GameState(num_players, max_players=max_players)
            state.initialize_game(
                num_players, seed=100 + num_players,
                max_players=max_players,
            )
            cfg = MCTSConfig(
                num_players=num_players,
                num_simulations=4,
                search_batch_size=2,
                dirichlet_epsilon=0.0,
            )

            root = run_search(
                RSS_GAME,
                state,
                evaluator,
                cfg,
                rng=np.random.default_rng(num_players),
                state_pool=pool,
            )

            assert root.value_sum.shape == (num_players,)
            assert root.default_value is not None
            assert root.default_value.shape == (num_players,)
            assert pool.states.shape[1] == get_layout(max_players).total_size


# ---------------------------------------------------------------------------
# NNEvaluator
# ---------------------------------------------------------------------------

class TestNNEvaluator:
    def test_evaluate_returns_sparse_5_tuple(self, game_state, evaluator):
        priors, values, action_ids, n_legal, phase_id = evaluator.evaluate(game_state)
        assert priors.shape == (n_legal,)
        assert priors.dtype == np.float32
        assert values.shape == (NUM_PLAYERS,)
        assert values.dtype == np.float32
        assert action_ids.shape == (n_legal,)
        assert action_ids.dtype == np.uint16
        assert 0 <= phase_id < int(GameConstants.NUM_DECISION_PHASES)

    def test_evaluate_priors_sum_to_one(self, game_state, evaluator):
        priors, _, _, _, _ = evaluator.evaluate(game_state)
        assert priors.sum() == pytest.approx(1.0, abs=1e-5)
        assert (priors >= 0).all()

    def test_evaluate_values_in_tanh_range(self, game_state, evaluator):
        _, values, _, _, _ = evaluator.evaluate(game_state)
        assert (values >= -1.0 - 1e-5).all()
        assert (values <= 1.0 + 1e-5).all()

    def test_evaluate_phase_id_matches_state(self, game_state, evaluator):
        _, _, _, _, phase_id = evaluator.evaluate(game_state)
        assert phase_id == get_decision_phase_py(game_state)

    def test_evaluate_action_ids_match_enumerator(self, game_state, evaluator):
        _, _, action_ids, n_legal, _ = evaluator.evaluate(game_state)
        scratch = np.empty(MAX_ACTION_SIZE, dtype=np.uint16)
        expected_n = enumerate_legal_actions_py(game_state, scratch)
        assert n_legal == expected_n
        np.testing.assert_array_equal(action_ids[:n_legal], scratch[:expected_n])

    def test_evaluate_terminal_values(self, evaluator):
        state = GameState(3)
        state.initialize_game(3, seed=42)
        TURN.set_phase(state, GamePhases.PHASE_GAME_OVER)
        PLAYERS[0].set_net_worth(state, 500)
        PLAYERS[1].set_net_worth(state, 300)
        PLAYERS[2].set_net_worth(state, 100)
        vals = evaluator.evaluate_terminal(state)
        np.testing.assert_array_almost_equal(vals, [0.8, 0.0, -0.8])

    def test_evaluate_batch_empty(self, evaluator):
        assert evaluator.evaluate_batch([]) == []

    def test_evaluate_batch_single_matches_evaluate(self, game_state, evaluator):
        """Batch of 1 returns the same tuple shape as evaluate()."""
        single = evaluator.evaluate(game_state)
        batch = evaluator.evaluate_batch([game_state])
        assert len(batch) == 1
        p_s, v_s, ids_s, n_s, ph_s = single
        p_b, v_b, ids_b, n_b, ph_b = batch[0]
        np.testing.assert_array_almost_equal(p_b, p_s)
        np.testing.assert_array_almost_equal(v_b, v_s)
        np.testing.assert_array_equal(ids_b, ids_s)
        assert n_b == n_s
        assert ph_b == ph_s

    def test_evaluate_batch_multiple_states(self, game_state, evaluator):
        results = evaluator.evaluate_batch([game_state, game_state, game_state])
        assert len(results) == 3
        for priors, values, _action_ids, n_legal, _phase_id in results:
            assert priors.shape == (n_legal,)
            assert values.shape == (NUM_PLAYERS,)
            assert priors.sum() == pytest.approx(1.0, abs=1e-5)
            assert (values >= -1.0 - 1e-5).all() and (values <= 1.0 + 1e-5).all()

    def test_evaluate_leaves_matches_evaluate(self, game_state, evaluator):
        """evaluate_leaves dense output should agree with evaluate's sparse output."""
        priors_ref, values_ref, action_ids, n_legal, phase_id = (
            evaluator.evaluate(game_state)
        )
        # Build the dense legal mask the way run_search does via the LUT.
        lut = build_action_lut().numpy()
        legal_mask = np.zeros((1, UNIFIED_LOGIT_DIM), dtype=np.uint8)
        legal_mask[0, lut[phase_id, action_ids[:n_legal]]] = 1
        priors_dense, values = evaluator.evaluate_leaves(
            [game_state._array], legal_mask,
        )
        assert priors_dense.shape == (1, UNIFIED_LOGIT_DIM)
        assert values.shape == (1, NUM_PLAYERS)
        # Gather the sparse prior slice and compare against evaluate().
        slots = lut[phase_id, action_ids[:n_legal]]
        priors_sparse = priors_dense[0, slots]
        np.testing.assert_array_almost_equal(priors_sparse, priors_ref)
        np.testing.assert_array_almost_equal(values[0], values_ref)

    def test_evaluate_leaves_empty(self, evaluator):
        priors, values = evaluator.evaluate_leaves(
            [], np.empty((0, UNIFIED_LOGIT_DIM), dtype=np.uint8),
        )
        assert priors.shape == (0, UNIFIED_LOGIT_DIM)
        assert values.shape == (0, NUM_PLAYERS)

    def test_max_width_transformer_values_are_sliced_to_actual_players(self):
        max_players = 5
        torch.manual_seed(321)
        model = RSSTransformerNet(
            TransformerConfig(num_players=max_players, d_model=32, num_heads=4, num_layers=1),
        ).to(torch.device("cpu"))
        evaluator = NNEvaluator(
            RSS_GAME,
            model, torch.device("cpu"), num_players=max_players,
        )

        for num_players in (3, 4, 5):
            state = GameState(num_players, max_players=max_players)
            state.initialize_game(
                num_players, seed=200 + num_players,
                max_players=max_players,
            )
            priors, values, action_ids, n_legal, phase_id = evaluator.evaluate(
                state,
            )
            assert priors.shape == (n_legal,)
            assert values.shape == (num_players,)

            lut = build_action_lut().numpy()
            legal_mask = np.zeros((1, UNIFIED_LOGIT_DIM), dtype=np.uint8)
            legal_mask[0, lut[phase_id, action_ids[:n_legal]]] = 1
            priors_dense, values_batch = evaluator.evaluate_leaves(
                [state._array], legal_mask,
            )
            assert priors_dense.shape == (1, UNIFIED_LOGIT_DIM)
            assert values_batch.shape == (1, num_players)

    def test_model_num_players_mismatch_rejected(self, model):
        """Evaluator-model num_players mismatch raises at construction."""
        # model is 3p; request 4p — must fail early
        with pytest.raises(ValueError, match="num_players"):
            NNEvaluator(RSS_GAME, model, torch.device("cpu"), num_players=4)


# ---------------------------------------------------------------------------
# fill_tokens
# ---------------------------------------------------------------------------

class TestFillTokenBuffer:
    def test_buffer_matches_expected_shape(self, game_state, evaluator):
        """The game's fill_tokens writes (num_tokens, token_dim) into its arg."""
        buf = np.zeros(
            (evaluator.num_tokens, evaluator.token_dim), dtype=np.float32,
        )
        RSS_GAME.fill_tokens(game_state, buf, layout_version=evaluator.layout_version)
        # Not all-zero — the initialized state has populated tokens.
        assert np.any(buf != 0)


# ---------------------------------------------------------------------------
# Full search
# ---------------------------------------------------------------------------

class TestMCTSSearch:
    def test_search_visit_count_is_one_plus_sims(self, search_root):
        root, _ = search_root
        # 1 initial root eval + num_simulations leaf evals
        assert root.visit_count == 21
        assert root.expanded()
        assert len(root.children) > 0

    def test_probabilities_sum_to_one_and_nonneg(self, search_root):
        root, _ = search_root
        probs = get_action_probabilities(root, temperature=1.0, max_action_size=MAX_ACTION_SIZE)
        assert probs.shape == (int(MAX_ACTION_SIZE),)
        assert probs.sum() == pytest.approx(1.0, abs=1e-5)
        assert (probs >= 0).all()

    def test_probabilities_greedy_puts_all_mass_on_one_action(self, search_root):
        root, _ = search_root
        probs = get_action_probabilities(root, temperature=0.0, max_action_size=MAX_ACTION_SIZE)
        assert probs.shape == (int(MAX_ACTION_SIZE),)
        assert probs.sum() == pytest.approx(1.0)
        assert (probs == 1.0).sum() == 1

    def test_low_temperature_probabilities_stay_finite(self):
        counts = np.array([800, 799, 3, 0], dtype=np.float32)
        sparse_probs = scale_visit_counts_by_temperature(counts, temperature=0.01)

        assert sparse_probs.dtype == np.float32
        assert np.isfinite(sparse_probs).all()
        assert sparse_probs.sum() == pytest.approx(1.0, abs=1e-6)
        assert sparse_probs[0] > sparse_probs[1] > sparse_probs[2]
        assert sparse_probs[3] == 0.0

        root = _make_expanded_node(
            active_player=0,
            num_actions=4,
            visit_counts=counts.astype(np.int32),
        )
        dense_probs = get_action_probabilities(root, temperature=0.01, max_action_size=MAX_ACTION_SIZE)

        assert np.isfinite(dense_probs).all()
        assert dense_probs.sum() == pytest.approx(1.0, abs=1e-6)
        np.testing.assert_allclose(dense_probs[:4], sparse_probs, atol=1e-7)

    def test_probabilities_zero_on_illegal_actions(self, search_root):
        """Dense probs vector has mass only at sparse legal ids."""
        root, _ = search_root
        probs = get_action_probabilities(root, temperature=1.0, max_action_size=MAX_ACTION_SIZE)
        assert root.legal_actions is not None
        legal_mask = np.zeros(int(MAX_ACTION_SIZE), dtype=bool)
        legal_mask[root.legal_actions] = True
        assert (probs[~legal_mask] == 0).all()

    def test_greedy_leaf_value_bounded(self, search_root_deep):
        root, _ = search_root_deep
        val = get_greedy_leaf_value(root, num_players=NUM_PLAYERS)
        assert val.shape == (NUM_PLAYERS,)
        assert (val >= -1.0).all() and (val <= 1.0).all()

    def test_greedy_leaf_follows_max_visits(self, search_root_deep):
        """A0GB traversal should follow the most-visited child at each level."""
        root, _ = search_root_deep
        node = root
        expected_depth = 0
        while node.expanded() and not node.is_terminal:
            assert node.visit_counts is not None and node.legal_actions is not None
            best_idx = int(np.argmax(node.visit_counts))
            if node.visit_counts[best_idx] == 0:
                break
            best_action = int(node.legal_actions[best_idx])
            if best_action not in node.children:
                break
            node = node.children[best_action]
            expected_depth += 1

        expected = node.value_sum / node.visit_count
        actual = get_greedy_leaf_value(root, num_players=NUM_PLAYERS)
        np.testing.assert_array_almost_equal(actual, expected)
        assert get_greedy_leaf_depth(root) == expected_depth

    def test_nodes_have_pool_state_indices(self, search_root):
        """Every visited node has a valid state_idx into the pool."""
        root, _ = search_root
        assert root.state_idx == 0  # root is the first alloc
        for child in root.children.values():
            assert child.state_idx >= 0

    def test_lazy_expansion_has_fewer_children_than_legal(self, search_root):
        """Children dict is sparse — only visited legal actions appear."""
        root, _ = search_root
        assert root.legal_actions is not None
        assert len(root.children) <= len(root.legal_actions)
        assert len(root.children) <= 20  # sim budget bound

    def test_pending_slots_cleared_post_expand(self, search_root):
        """After expand, pending_* slots are reset on every non-terminal node."""
        root, _ = search_root
        stack = [root]
        while stack:
            node = stack.pop()
            if node.expanded() and not node.is_terminal:
                assert node.pending_n == 0
                assert node.pending_phase == -1
            stack.extend(node.children.values())

    def test_visit_count_invariant(self, search_root):
        """For every expanded node: visit_count == 1 + sum(visit_counts) - len(legal_actions) * 0.

        Children get 1 FPU virtual visit apiece on expand; real visits add to
        that. The Cython select_child treats FPU visits identically to real
        ones for the PUCT denominator, so `sum(visit_counts) + 1` equals
        `visit_count` on a fully-expanded node.
        """
        root, _ = search_root
        def check(node):
            if not node.expanded():
                return
            assert node.visit_counts is not None
            child_total = int(node.visit_counts.sum())
            assert node.visit_count == 1 + child_total, (
                f"visit_count={node.visit_count} != "
                f"1 + sum(child_visits)={1 + child_total}"
            )
            for c in node.children.values():
                check(c)
        check(root)

    def test_terminal_root_returns_immediately(self, evaluator):
        """Search on a game-over root returns with just the terminal eval."""
        state = GameState(3)
        state.initialize_game(3, seed=42)
        TURN.set_phase(state, GamePhases.PHASE_GAME_OVER)
        PLAYERS[0].set_net_worth(state, 500)
        PLAYERS[1].set_net_worth(state, 300)
        PLAYERS[2].set_net_worth(state, 100)

        config = MCTSConfig(num_simulations=100, num_players=NUM_PLAYERS)
        root = run_search(RSS_GAME, state, evaluator, config)

        assert root.is_terminal
        assert not root.expanded()
        assert root.visit_count == 1
        assert root.terminal_values is not None
        np.testing.assert_array_almost_equal(
            root.terminal_values, [0.8, 0.0, -0.8],
        )
        # Its one visit carries the result, which the A0GB target reads.
        np.testing.assert_array_equal(root.value_sum, root.terminal_values)
        np.testing.assert_array_equal(
            get_greedy_leaf_value(root, NUM_PLAYERS), root.terminal_values,
        )

    def test_run_search_requires_root_state_when_no_reuse(self, evaluator):
        """Fresh search with no root_state and no reuse raises."""
        config = MCTSConfig(num_simulations=5, num_players=NUM_PLAYERS)
        with pytest.raises(ValueError, match="root_state"):
            run_search(RSS_GAME, None, evaluator, config)

    def test_run_search_requires_pool_with_reuse(self, game_state, evaluator):
        """reuse_root without a state_pool should fail fast."""
        config = MCTSConfig(num_simulations=5, num_players=NUM_PLAYERS)
        dummy = MCTSNode(num_players=NUM_PLAYERS)
        with pytest.raises(ValueError, match="state_pool"):
            run_search(
                RSS_GAME,
                game_state, evaluator, config, reuse_root=dummy,
                state_pool=None,
            )

    def test_run_search_reports_nonfinite_leaf_values(
        self, game_state,
    ):
        config = MCTSConfig(
            num_simulations=1,
            dirichlet_epsilon=0.0,
            num_players=NUM_PLAYERS,
            search_batch_size=1,
        )

        with pytest.raises(MCTSNonFiniteError) as exc:
            run_search(
                RSS_GAME,
                game_state,
                _FiniteRootNanLeafEvaluator(),
                config,
                debug_context="unit-test step=7 phase=INVEST",
            )

        msg = str(exc.value)
        assert "unit-test step=7 phase=INVEST" in msg
        assert "evaluate_leaves.values" in msg
        assert "(0, 1)=np.float32(nan)" in msg

    def test_run_search_reports_nonfinite_virtual_backup_child(
        self, game_state,
    ):
        root = _make_expanded_node(
            active_player=0,
            num_actions=1,
            default_value=np.zeros(NUM_PLAYERS, dtype=np.float32),
        )
        child = MCTSNode(num_players=NUM_PLAYERS)
        child.visit_count = 1
        child.value_sum = np.array([0.0, np.nan, 0.0], dtype=np.float32)
        root.children[0] = child

        config = MCTSConfig(
            num_simulations=1,
            dirichlet_epsilon=0.0,
            num_players=NUM_PLAYERS,
        )
        pool = StatePool(RSS_GAME, 2, get_layout(NUM_PLAYERS).total_size)
        root.state_idx = pool.alloc(game_state._array)
        pool._root_state = game_state  # as the search root came from

        with pytest.raises(MCTSNonFiniteError) as exc:
            run_search(
                RSS_GAME,
                None,
                object(),
                config,
                state_pool=pool,
                reuse_root=root,
                debug_context="unit-test reuse",
            )

        msg = str(exc.value)
        assert "unit-test reuse" in msg
        assert "virtual_backup.child_value_sum" in msg
        assert "child_visit_count=1" in msg

    def test_run_search_can_disable_nonfinite_checks(
        self, game_state,
    ):
        config = MCTSConfig(
            num_simulations=1,
            dirichlet_epsilon=0.0,
            num_players=NUM_PLAYERS,
            search_batch_size=1,
            check_nonfinite=False,
        )

        root = run_search(
            RSS_GAME,
            game_state,
            _FiniteRootNanLeafEvaluator(),
            config,
            debug_context="unit-test disabled",
        )

        assert np.isnan(root.value_sum).any()


# ---------------------------------------------------------------------------
# Batched search
# ---------------------------------------------------------------------------

class TestBatchedSearch:
    @pytest.mark.parametrize("bs", [1, 2, 4, 8])
    def test_visit_count_stable_across_batch_sizes(
        self, game_state, evaluator, bs,
    ):
        config = MCTSConfig(
            num_simulations=20, search_batch_size=bs, num_players=NUM_PLAYERS,
        )
        root = run_search(RSS_GAME, game_state, evaluator, config)
        assert root.visit_count == 21

    def test_batched_action_probs_valid(self, game_state, evaluator):
        config = MCTSConfig(
            num_simulations=20, search_batch_size=4, num_players=NUM_PLAYERS,
        )
        root = run_search(RSS_GAME, game_state, evaluator, config)
        probs = get_action_probabilities(root, temperature=1.0, max_action_size=MAX_ACTION_SIZE)
        assert probs.sum() == pytest.approx(1.0, abs=1e-5)
        assert (probs >= 0).all()

    def test_large_batch_clamped_by_num_sims(self, game_state, evaluator):
        """batch_size > num_simulations still completes."""
        config = MCTSConfig(
            num_simulations=5, search_batch_size=16, num_players=NUM_PLAYERS,
        )
        root = run_search(RSS_GAME, game_state, evaluator, config)
        assert root.visit_count == 6

    def test_should_stop_ends_search_between_batches(
        self, game_state, evaluator,
    ):
        config = MCTSConfig(
            num_simulations=40, search_batch_size=4, num_players=NUM_PLAYERS,
        )
        polls = []

        def should_stop():
            polls.append(None)
            return len(polls) > 2

        root = run_search(
            RSS_GAME,
            game_state, evaluator, config, should_stop=should_stop,
        )
        # Two batches ran and were fully backed up before the stop.
        assert len(polls) == 3
        assert root.visit_counts is not None
        assert 1 < root.visit_count < 41
        assert root.visit_count == 1 + int(root.visit_counts.sum())

    def test_batched_visit_count_invariant(self, game_state, evaluator):
        """Visit count invariant holds across batched search too."""
        for bs in (2, 4, 8, 16):
            config = MCTSConfig(
                num_simulations=40, search_batch_size=bs,
                num_players=NUM_PLAYERS,
            )
            root = run_search(RSS_GAME, game_state, evaluator, config)
            assert root.visit_count == 41

            def check(node):
                if not node.expanded():
                    return
                assert node.visit_counts is not None
                total = int(node.visit_counts.sum())
                assert node.visit_count == 1 + total
                for c in node.children.values():
                    check(c)
            check(root)

    def test_no_duplicate_states_per_batch(self, game_state, evaluator):
        """No two leaves in the same eval batch share a pool row."""

        class DupTracker:
            def __init__(self, inner):
                self._inner = inner
                self.num_players = inner.num_players
                self.num_tokens = inner.num_tokens
                self.token_dim = inner.token_dim
                self.found_dup = False

            def evaluate(self, state):
                return self._inner.evaluate(state)

            def evaluate_leaves(self, state_arrays, legal_mask):
                addrs = [a.ctypes.data for a in state_arrays]
                if len(addrs) != len(set(addrs)):
                    self.found_dup = True
                return self._inner.evaluate_leaves(state_arrays, legal_mask)

            def evaluate_terminal(self, state):
                return self._inner.evaluate_terminal(state)

        tracker = DupTracker(evaluator)
        config = MCTSConfig(
            num_simulations=40, search_batch_size=16,
            dirichlet_epsilon=0.0, num_players=NUM_PLAYERS,
        )
        run_search(RSS_GAME, game_state, tracker, config)
        assert not tracker.found_dup, "Duplicate leaf in a batch"

    def test_leaf_lock_caps_first_batch_to_root_frontier(self, game_state, evaluator):
        """With batch_size > #legal at root, the first batch is the frontier size."""

        class BatchSizeTracker:
            def __init__(self, inner):
                self._inner = inner
                self.num_players = inner.num_players
                self.num_tokens = inner.num_tokens
                self.token_dim = inner.token_dim
                self.sizes: list[int] = []

            def evaluate(self, state):
                return self._inner.evaluate(state)

            def evaluate_leaves(self, state_arrays, legal_mask):
                self.sizes.append(len(state_arrays))
                return self._inner.evaluate_leaves(state_arrays, legal_mask)

            def evaluate_terminal(self, state):
                return self._inner.evaluate_terminal(state)

        scratch = np.empty(MAX_ACTION_SIZE, dtype=np.uint16)
        legal_count = int(enumerate_legal_actions_py(game_state, scratch))
        tracker = BatchSizeTracker(evaluator)
        config = MCTSConfig(
            num_simulations=legal_count,
            search_batch_size=legal_count + 16,
            dirichlet_epsilon=0.0, num_players=NUM_PLAYERS,
        )
        run_search(RSS_GAME, game_state, tracker, config)
        assert len(tracker.sizes) >= 1
        # First batch fills up to the frontier size; propagation locks the
        # root and the batch ships.
        assert tracker.sizes[0] == legal_count


# ---------------------------------------------------------------------------
# Propagation lock / unlock
# ---------------------------------------------------------------------------

class TestPropagationLock:
    @staticmethod
    def _neg_inf():
        return np.full(NUM_PLAYERS, -np.inf, dtype=np.float32)

    def test_no_propagation_when_siblings_unlocked(self):
        """Locking one of two parent edges should NOT propagate."""
        neg_inf = self._neg_inf()
        root = _make_expanded_node(active_player=0, num_actions=2)
        parent = _make_expanded_node(
            active_player=1, num_actions=2,
            value_sums=np.array([
                [0.1, -0.05, -0.05], [0.2, -0.1, -0.1],
            ], dtype=np.float32),
        )
        root.children[0] = parent

        assert parent.value_sums is not None
        assert root.value_sums is not None
        parent.value_sums[0] = neg_inf
        _propagate_lock([(root, 0, 0), (parent, 0, 0)])

        assert root.saved_count == 0
        assert not np.isinf(root.value_sums[0, 0])

    def test_propagation_when_all_siblings_locked(self):
        neg_inf = self._neg_inf()
        root = _make_expanded_node(active_player=0, num_actions=1)
        parent = _make_expanded_node(active_player=1, num_actions=2)
        root.children[0] = parent
        assert root.value_sums is not None
        assert parent.value_sums is not None
        root_q_before = root.value_sums[0].copy()

        parent.value_sums[0] = neg_inf
        _propagate_lock([(root, 0, 0), (parent, 0, 0)])
        assert root.saved_count == 0  # 1 of 2 locked

        parent.value_sums[1] = neg_inf
        _propagate_lock([(root, 0, 0), (parent, 1, 1)])

        assert root.saved_count == 1
        assert root.saved_mask is not None
        assert root.saved_value_sums is not None
        assert root.saved_mask[0] == 1
        np.testing.assert_array_equal(
            root.saved_value_sums[0], root_q_before,
        )
        assert root.value_sums[0, 0] == -np.inf

    def test_multi_level_propagation_cascades(self):
        neg_inf = self._neg_inf()
        root = _make_expanded_node(active_player=0, num_actions=1)
        mid = _make_expanded_node(active_player=1, num_actions=1)
        parent = _make_expanded_node(active_player=0, num_actions=2)
        root.children[0] = mid
        mid.children[0] = parent

        assert parent.value_sums is not None
        assert root.value_sums is not None
        parent.value_sums[0] = neg_inf
        _propagate_lock(
            [(root, 0, 0), (mid, 0, 0), (parent, 0, 0)],
        )
        assert mid.saved_count == 0

        parent.value_sums[1] = neg_inf
        _propagate_lock(
            [(root, 0, 0), (mid, 0, 0), (parent, 1, 1)],
        )
        assert mid.saved_count == 1
        assert mid.saved_mask is not None and mid.saved_mask[0] == 1
        assert root.saved_count == 1
        assert root.saved_mask is not None and root.saved_mask[0] == 1
        assert root.value_sums[0, 0] == -np.inf

    def test_unlock_restores_values(self):
        neg_inf = self._neg_inf()
        root = _make_expanded_node(active_player=0, num_actions=1)
        parent = _make_expanded_node(
            active_player=1, num_actions=2,
            value_sums=np.array([
                [0.3, -0.1, -0.2], [0.5, -0.2, -0.3],
            ], dtype=np.float32),
        )
        root.children[0] = parent
        assert root.value_sums is not None
        assert parent.value_sums is not None
        root_q_before = root.value_sums[0].copy()
        parent_q_a = parent.value_sums[0].copy()

        path_a = [(root, 0, 0), (parent, 0, 0)]
        path_b = [(root, 0, 0), (parent, 1, 1)]
        parent.value_sums[0] = neg_inf
        _propagate_lock(path_a)
        parent.value_sums[1] = neg_inf
        _propagate_lock(path_b)
        assert root.value_sums[0, 0] == -np.inf

        # Unlock A: restore parent edge, then the propagation unlock
        parent.value_sums[0] = parent_q_a
        _propagate_unlock(path_a)

        np.testing.assert_array_equal(root.value_sums[0], root_q_before)
        assert root.saved_count == 0
        # Parent B still locked (not restored by A's unlock)
        assert parent.value_sums[1, 0] == -np.inf

    def test_unlock_order_independent(self):
        """Unlocking in either order arrives at the same final state."""
        neg_inf = self._neg_inf()
        for order in [(0, 1), (1, 0)]:
            root = _make_expanded_node(active_player=0, num_actions=1)
            parent = _make_expanded_node(
                active_player=1, num_actions=2,
                value_sums=np.array([
                    [0.3, -0.1, -0.2], [0.5, -0.2, -0.3],
                ], dtype=np.float32),
            )
            root.children[0] = parent
            assert root.value_sums is not None
            assert parent.value_sums is not None
            root.value_sums[0] = np.array(
                [0.4, -0.2, -0.2], dtype=np.float32,
            )
            root_q_orig = root.value_sums[0].copy()
            parent_qs = [parent.value_sums[i].copy() for i in range(2)]

            paths = [
                [(root, 0, 0), (parent, 0, 0)],
                [(root, 0, 0), (parent, 1, 1)],
            ]
            for p in paths:
                aidx = p[-1][2]
                parent.value_sums[aidx] = neg_inf
                _propagate_lock(p)
            assert root.value_sums[0, 0] == -np.inf

            for i in order:
                parent.value_sums[paths[i][-1][2]] = parent_qs[i]
                _propagate_unlock(paths[i])

            np.testing.assert_array_equal(
                root.value_sums[0], root_q_orig,
            )
            assert root.saved_count == 0
            for j in range(2):
                np.testing.assert_array_equal(
                    parent.value_sums[j], parent_qs[j],
                )

    def test_no_residual_saves_after_search(self, game_state, evaluator):
        """No node should leak a propagation save after run_search returns."""
        config = MCTSConfig(
            num_simulations=50, search_batch_size=8, num_players=NUM_PLAYERS,
        )
        root = run_search(RSS_GAME, game_state, evaluator, config)

        stack = [root]
        while stack:
            node = stack.pop()
            assert node.saved_count == 0
            stack.extend(node.children.values())


# ---------------------------------------------------------------------------
# Subtree reuse
# ---------------------------------------------------------------------------

class TestSubtreeReuse:
    def test_collect_subtree_nodes_sorted_by_state_idx(self, game_state, evaluator):
        config = MCTSConfig(num_simulations=30, num_players=NUM_PLAYERS)
        root = run_search(RSS_GAME, game_state, evaluator, config)
        nodes = _collect_subtree_nodes(root)
        for n in nodes:
            assert n.state_idx >= 0
        indices = [n.state_idx for n in nodes]
        assert indices == sorted(indices)
        assert root in nodes

    def test_reset_root_for_reuse_zeros_visits_preserves_children(self):
        """_reset_root_for_reuse zeros visit stats but keeps children + default."""
        default = np.array([0.1, -0.1, 0.0], dtype=np.float32)
        node = _make_expanded_node(
            active_player=0, num_actions=3, default_value=default,
            visit_counts=np.array([5, 2, 0], dtype=np.int32),
            value_sums=np.array([
                [1.0, 0.5, -0.5],
                [0.2, -0.1, -0.1],
                default,
            ], dtype=np.float32),
        )
        # Simulate post-search visit totals (and dirty in-flight state)
        node.visit_count = 1 + 5 + 2 + 0
        node.in_flight_count = 2
        assert node.in_flight_counts is not None
        node.in_flight_counts[0] = 2
        node.value_sum = np.array([0.7, 0.1, -0.1], dtype=np.float32)
        # Add some bogus child entries to confirm they survive
        child_a = MCTSNode(num_players=3)
        child_a.visit_count = 5
        node.children[0] = child_a

        _reset_root_for_reuse(node)

        assert node.visit_count == 1
        assert node.in_flight_count == 0
        assert node.visit_counts is not None
        assert (node.visit_counts == 0).all()
        assert node.in_flight_counts is not None
        assert (node.in_flight_counts == 0).all()
        assert node.value_sums is not None and node.default_value is not None
        assert node.legal_actions is not None
        # FPU broadcast
        for i in range(len(node.legal_actions)):
            np.testing.assert_array_equal(
                node.value_sums[i], node.default_value,
            )
        np.testing.assert_array_equal(node.value_sum, default)
        # Children preserved
        assert 0 in node.children
        assert node.children[0] is child_a
        assert child_a.visit_count == 5

    def test_prepare_reuse_root_none_for_missing_action(self, game_state, evaluator):
        config = MCTSConfig(num_simulations=5, num_players=NUM_PLAYERS)
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 2 * (config.num_simulations + 1), total_size)
        root = run_search(RSS_GAME, game_state, evaluator, config, state_pool=pool)
        assert prepare_reuse_root(root, 99999, pool) is None

    def test_prepare_reuse_root_returns_child_with_reset_stats(
        self, game_state, evaluator,
    ):
        config = MCTSConfig(num_simulations=50, num_players=NUM_PLAYERS)
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 2 * (config.num_simulations + 1), total_size)
        root = run_search(RSS_GAME, game_state, evaluator, config, state_pool=pool)

        assert root.visit_counts is not None and root.legal_actions is not None
        best_idx = int(np.argmax(root.visit_counts))
        best_action = int(root.legal_actions[best_idx])
        old_children = dict(root.children[best_action].children)

        reuse = prepare_reuse_root(root, best_action, pool)
        assert reuse is not None
        assert reuse.expanded()
        assert reuse.visit_count == 1
        assert reuse.visit_counts is not None
        assert (reuse.visit_counts == 0).all()
        # Child dict preserved
        assert reuse.children == old_children
        # Pool compacted to exactly the subtree size
        subtree_size = len(_collect_subtree_nodes(reuse))
        assert pool._next == subtree_size

    def test_prepare_reuse_root_none_for_terminal_child(self, game_state):
        """If the chosen child is terminal, no reuse is possible."""
        total_size = get_layout(3).total_size
        pool = StatePool(RSS_GAME, 4, total_size)

        root = MCTSNode(num_players=NUM_PLAYERS)
        root.state_idx = pool.alloc(game_state._array)
        root.expand(
            np.array([7], dtype=np.uint16),
            1,
            np.array([1.0], dtype=np.float32),
            NUM_PLAYERS,
            np.zeros(NUM_PLAYERS, dtype=np.float32),
        )
        terminal_child = MCTSNode(num_players=NUM_PLAYERS, is_terminal=True)
        terminal_child.terminal_values = np.zeros(NUM_PLAYERS, dtype=np.float32)
        terminal_child.state_idx = pool.alloc_from_row(root.state_idx)
        root.children[7] = terminal_child

        assert prepare_reuse_root(root, 7, pool) is None


    def test_reuse_produces_valid_tree(self, game_state, evaluator):
        """End-to-end: search, reuse, search again, check new root."""
        total_size = get_layout(3).total_size
        config = MCTSConfig(num_simulations=100, num_players=NUM_PLAYERS)
        pool = StatePool(RSS_GAME, 2 * (config.num_simulations + 1), total_size)
        root = run_search(RSS_GAME, game_state, evaluator, config, state_pool=pool)

        assert root.visit_counts is not None and root.legal_actions is not None
        best_idx = int(np.argmax(root.visit_counts))
        best_action = int(root.legal_actions[best_idx])

        reuse = prepare_reuse_root(root, best_action, pool)
        assert reuse is not None

        next_state = GameState.from_array(game_state._array, NUM_PLAYERS)
        DRIVER.apply_action(next_state, best_action)

        root2 = run_search(
            RSS_GAME,
            next_state, evaluator, config, state_pool=pool, reuse_root=reuse,
        )
        assert root2 is reuse
        # Full sim budget after reset (virtual backups + real search)
        assert root2.visit_count >= config.num_simulations

        probs = get_action_probabilities(root2, temperature=1.0, max_action_size=MAX_ACTION_SIZE)
        assert probs.sum() == pytest.approx(1.0, abs=1e-5)
        val = get_greedy_leaf_value(root2, num_players=NUM_PLAYERS)
        assert val.shape == (NUM_PLAYERS,)
        assert (val >= -1.0).all() and (val <= 1.0).all()

    def test_reuse_saves_nn_evaluations(self, game_state, evaluator):
        """Reuse should reduce NN forward passes vs. a fresh search."""

        class EvalCounter:
            def __init__(self, inner):
                self._inner = inner
                self.num_players = inner.num_players
                self.num_tokens = inner.num_tokens
                self.token_dim = inner.token_dim
                self.count = 0

            def evaluate(self, state):
                self.count += 1
                return self._inner.evaluate(state)

            def evaluate_leaves(self, state_arrays, legal_mask):
                self.count += len(state_arrays)
                return self._inner.evaluate_leaves(state_arrays, legal_mask)

            def evaluate_terminal(self, state):
                return self._inner.evaluate_terminal(state)

        total_size = get_layout(3).total_size
        config = MCTSConfig(num_simulations=100, num_players=NUM_PLAYERS)

        # Fresh baseline
        counter_fresh = EvalCounter(evaluator)
        pool = StatePool(RSS_GAME, 2 * (config.num_simulations + 1), total_size)
        root = run_search(RSS_GAME, game_state, counter_fresh, config, state_pool=pool)
        fresh_evals = counter_fresh.count

        # Reuse
        assert root.visit_counts is not None and root.legal_actions is not None
        best_idx = int(np.argmax(root.visit_counts))
        best_action = int(root.legal_actions[best_idx])
        reuse = prepare_reuse_root(root, best_action, pool)
        assert reuse is not None
        next_state = GameState.from_array(game_state._array, NUM_PLAYERS)
        DRIVER.apply_action(next_state, best_action)

        counter_reuse = EvalCounter(evaluator)
        run_search(
            RSS_GAME,
            next_state, counter_reuse, config, state_pool=pool, reuse_root=reuse,
        )
        assert counter_reuse.count < fresh_evals, (
            f"Reuse ({counter_reuse.count}) should save vs fresh ({fresh_evals})"
        )

    def test_reuse_with_batched_search(self, game_state, evaluator):
        """Subtree reuse should work alongside batched leaf evaluation."""
        total_size = get_layout(3).total_size
        config = MCTSConfig(
            num_simulations=50, search_batch_size=4, num_players=NUM_PLAYERS,
        )
        pool = StatePool(RSS_GAME, 2 * (config.num_simulations + 1), total_size)
        root = run_search(RSS_GAME, game_state, evaluator, config, state_pool=pool)

        assert root.visit_counts is not None and root.legal_actions is not None
        best_idx = int(np.argmax(root.visit_counts))
        best_action = int(root.legal_actions[best_idx])
        reuse = prepare_reuse_root(root, best_action, pool)
        assert reuse is not None

        next_state = GameState.from_array(game_state._array, NUM_PLAYERS)
        DRIVER.apply_action(next_state, best_action)
        root2 = run_search(
            RSS_GAME,
            next_state, evaluator, config, state_pool=pool, reuse_root=reuse,
        )
        assert root2.visit_count >= config.num_simulations

    def test_multi_move_reuse_chain(self, game_state, evaluator):
        """Chained reuse over several moves exercises pool compaction."""
        total_size = get_layout(3).total_size
        config = MCTSConfig(num_simulations=50, num_players=NUM_PLAYERS)
        # 2*(num_sims+1) is the minimum safe pool size under reuse
        pool = StatePool(RSS_GAME, 2 * (config.num_simulations + 1), total_size)
        rng = np.random.default_rng(42)

        state = GameState.from_array(game_state._array, NUM_PLAYERS)
        reuse_root = None
        moves_played = 0
        for _ in range(5):
            root = run_search(
                RSS_GAME,
                state, evaluator, config, rng=rng,
                state_pool=pool, reuse_root=reuse_root,
            )
            probs = get_action_probabilities(root, temperature=1.0, max_action_size=MAX_ACTION_SIZE)
            action = int(rng.choice(int(MAX_ACTION_SIZE), p=probs))
            status = DRIVER.apply_action(state, action)
            moves_played += 1
            if status == 2:  # STATUS_GAME_OVER
                break
            reuse_root = prepare_reuse_root(root, action, pool)

        assert moves_played >= 2

    def test_virtual_backup_matches_child_q_after_reuse(
        self, game_state, evaluator,
    ):
        """After reuse, root Q for caught-up actions should match child Q."""
        total_size = get_layout(3).total_size
        config = MCTSConfig(num_simulations=100, num_players=NUM_PLAYERS)
        pool = StatePool(RSS_GAME, 2 * (config.num_simulations + 1), total_size)
        root = run_search(RSS_GAME, game_state, evaluator, config, state_pool=pool)

        assert root.visit_counts is not None and root.legal_actions is not None
        best_idx = int(np.argmax(root.visit_counts))
        best_action = int(root.legal_actions[best_idx])
        reuse = prepare_reuse_root(root, best_action, pool)
        assert reuse is not None

        # Snapshot child Q before second search
        pre_child_qs = {
            a: c.value_sum.copy() / c.visit_count
            for a, c in reuse.children.items() if c.visit_count > 0
        }

        next_state = GameState.from_array(game_state._array, NUM_PLAYERS)
        DRIVER.apply_action(next_state, best_action)
        root2 = run_search(
            RSS_GAME,
            next_state, evaluator, config, state_pool=pool, reuse_root=reuse,
        )
        assert root2.visit_counts is not None and root2.value_sums is not None
        assert root2.legal_actions is not None

        for i, action in enumerate(root2.legal_actions):
            a = int(action)
            if a not in root2.children or a not in pre_child_qs:
                continue
            child = root2.children[a]
            if root2.visit_counts[i] == 0:
                continue
            root_q = root2.value_sums[i] / root2.visit_counts[i]
            child_q = child.value_sum / child.visit_count
            np.testing.assert_allclose(root_q, child_q, atol=0.01)

    def test_reuse_noise_changes_visit_distribution(self, game_state, evaluator):
        """Different Dirichlet seeds produce different post-reuse distributions."""
        total_size = get_layout(3).total_size
        config = MCTSConfig(num_simulations=100, num_players=NUM_PLAYERS)

        dists = []
        for seed in (42, 123):
            pool = StatePool(
                RSS_GAME,
                2 * (config.num_simulations + 1), total_size,
            )
            root = run_search(
                RSS_GAME,
                game_state, evaluator, config, state_pool=pool,
                rng=np.random.default_rng(seed),
            )
            assert root.visit_counts is not None and root.legal_actions is not None
            best_idx = int(np.argmax(root.visit_counts))
            best_action = int(root.legal_actions[best_idx])
            reuse = prepare_reuse_root(root, best_action, pool)
            assert reuse is not None

            next_state = GameState.from_array(game_state._array, NUM_PLAYERS)
            DRIVER.apply_action(next_state, best_action)
            root2 = run_search(
                RSS_GAME,
                next_state, evaluator, config, state_pool=pool,
                reuse_root=reuse, rng=np.random.default_rng(seed + 1000),
            )
            dists.append(get_action_probabilities(root2, temperature=1.0, max_action_size=MAX_ACTION_SIZE))

        l1 = np.abs(dists[0] - dists[1]).sum()
        assert l1 > 0.05, f"Reuse should see different noise (L1={l1:.4f})"

    def test_batched_reuse_clears_in_flight_and_conserves_visits(
        self, game_state, evaluator,
    ):
        """Batched search (bs=8) with reuse leaves zero in-flight everywhere and conserves visits."""
        total_size = get_layout(3).total_size
        config = MCTSConfig(
            num_simulations=64, search_batch_size=8, num_players=NUM_PLAYERS,
        )
        pool = StatePool(RSS_GAME, 2 * (config.num_simulations + 1), total_size)
        rng = np.random.default_rng(7)
        state = GameState.from_array(game_state._array, NUM_PLAYERS)
        reuse_root = None

        def check_tree(node: MCTSNode) -> None:
            assert node.in_flight_count == 0
            assert node.saved_count == 0
            if node.expanded():
                assert node.visit_counts is not None
                assert node.in_flight_counts is not None
                assert not node.in_flight_counts.any()
                assert node.visit_count == 1 + int(node.visit_counts.sum())
            for child in node.children.values():
                check_tree(child)

        for _ in range(3):
            root = run_search(
                RSS_GAME,
                state if reuse_root is None else None,
                evaluator, config, rng=rng,
                state_pool=pool, reuse_root=reuse_root,
            )
            assert root.visit_count == 1 + config.num_simulations
            check_tree(root)

            assert root.visit_counts is not None and root.legal_actions is not None
            action = int(root.legal_actions[int(np.argmax(root.visit_counts))])
            status = DRIVER.apply_action(state, action)
            if status == 2:  # STATUS_GAME_OVER
                break
            reuse_root = prepare_reuse_root(root, action, pool)
            assert reuse_root is not None
            check_tree(reuse_root)

    def test_min_real_sims_fraction_enforces_real_leaf_floor_on_reused_root(
        self, game_state,
    ):
        """Reused root with 75-visit PV child runs >= 40 real evals at fraction=0.5."""
        from train.profile_stats import SearchStats

        class _CountingPeakedEvaluator(_PeakedRootEvaluator):
            def __init__(self) -> None:
                self.leaf_evals = 0

            def evaluate_leaves(self, state_arrays, legal_mask):
                self.leaf_evals += len(state_arrays)
                return super().evaluate_leaves(state_arrays, legal_mask)

        total_size = get_layout(NUM_PLAYERS).total_size
        num_sims = 80

        def _setup_reused_with_75_visit_pv():
            ev = _CountingPeakedEvaluator()
            pool = StatePool(RSS_GAME, 2 * (num_sims + 1), total_size)
            # First search builds a deep PV under action 0 (>85 visits on root->child0->grandchild).
            init_cfg = MCTSConfig(
                num_simulations=100, search_batch_size=1, dirichlet_epsilon=0.0,
                c_puct=1.0, num_players=NUM_PLAYERS,
            )
            root0 = run_search(RSS_GAME, game_state, ev, init_cfg, state_pool=pool)
            assert root0.legal_actions is not None and root0.visit_counts is not None
            best_action = int(root0.legal_actions[int(np.argmax(root0.visit_counts))])
            reused = prepare_reuse_root(root0, best_action, pool)
            assert reused is not None
            # Make reused root peaked on its top child and pin that child to 75 visits
            # so a num_sims=80 search would otherwise burn 75/80 sims on virtual backups.
            assert reused.legal_actions is not None and reused.priors is not None
            top_aidx = int(reused.legal_actions[0])
            top_child = reused.children[top_aidx]
            top_child.visit_count = 75
            top_child.value_sum = np.zeros(NUM_PLAYERS, dtype=np.float32)
            # Ensure reused root selects action 0 cleanly.
            reused.priors[:] = 0.001 / max(len(reused.priors) - 1, 1)
            reused.priors[0] = 0.999
            ev.leaf_evals = 0
            return ev, pool, reused

        # Baseline (min_real_sims_fraction = 0.0): almost all sims are virtual backups.
        ev0, pool0, reused0 = _setup_reused_with_75_visit_pv()
        stats0 = SearchStats()
        cfg0 = MCTSConfig(
            num_simulations=num_sims, search_batch_size=1, dirichlet_epsilon=0.0,
            c_puct=1.0, num_players=NUM_PLAYERS, min_real_sims_fraction=0.0,
        )
        root_plain = run_search(
            RSS_GAME, None, ev0, cfg0, state_pool=pool0, reuse_root=reused0, profile=stats0,
        )
        assert root_plain.visit_counts is not None
        assert stats0.virtual_backups >= 75
        assert ev0.leaf_evals <= 5
        assert int(root_plain.visit_counts.sum()) == num_sims

        # With min_real_sims_fraction = 0.5: >= 40 real leaf evaluations run!
        ev5, pool5, reused5 = _setup_reused_with_75_visit_pv()
        stats5 = SearchStats()
        cfg5 = MCTSConfig(
            num_simulations=num_sims, search_batch_size=1, dirichlet_epsilon=0.0,
            c_puct=1.0, num_players=NUM_PLAYERS, min_real_sims_fraction=0.5,
        )
        root_floor = run_search(
            RSS_GAME, None, ev5, cfg5, state_pool=pool5, reuse_root=reused5, profile=stats5,
        )
        assert root_floor.visit_counts is not None
        assert stats5.virtual_backups >= 75
        assert ev5.leaf_evals >= 40
        assert int(root_floor.visit_counts.sum()) >= num_sims
        assert root_floor.visit_count == 1 + int(root_floor.visit_counts.sum())
        assert root_floor.in_flight_count == 0

    @pytest.mark.parametrize("min_real_frac", [0.5, 1.0])
    def test_chained_15_move_reuse_with_min_real_sims_never_overflows_pool(
        self, game_state, min_real_frac,
    ):
        """15 chained reused moves with min_real_sims_fraction grow StatePool cleanly."""

        class _PeakedTreeEvaluator(_PeakedRootEvaluator):
            """Concentrates priors on the first legal action at leaves too so PV reuses deeply."""

            def evaluate_leaves(self, state_arrays, legal_mask):
                priors = np.zeros_like(legal_mask, dtype=np.float32)
                for i in range(len(state_arrays)):
                    legal = np.flatnonzero(legal_mask[i])
                    if len(legal) == 1:
                        priors[i, legal[0]] = 1.0
                    elif len(legal) > 1:
                        priors[i, legal] = 0.01 / (len(legal) - 1)
                        priors[i, legal[0]] = 0.99
                return priors, np.zeros((len(state_arrays), NUM_PLAYERS), dtype=np.float32)

        num_sims = 32
        initial_cap = 2 * (num_sims + 1)
        total_size = get_layout(NUM_PLAYERS).total_size
        pool = StatePool(RSS_GAME, initial_cap, total_size)
        ev = _PeakedTreeEvaluator()
        config = MCTSConfig(
            num_simulations=num_sims,
            search_batch_size=4,
            dirichlet_epsilon=0.0,
            c_puct=1.0,
            num_players=NUM_PLAYERS,
            fpu_reduction=0.25,
            min_real_sims_fraction=min_real_frac,
        )

        def _check_invariants(node: MCTSNode) -> None:
            assert node.in_flight_count == 0
            assert node.saved_count == 0
            if node.expanded():
                assert node.visit_counts is not None
                assert node.in_flight_counts is not None
                assert not node.in_flight_counts.any()
                assert node.visit_count == 1 + int(node.visit_counts.sum())
            for child in node.children.values():
                _check_invariants(child)

        state = GameState.from_array(game_state._array.copy(), NUM_PLAYERS)
        reuse_root = None
        moves_played = 0
        for _ in range(15):
            root = run_search(
                RSS_GAME,
                state if reuse_root is None else None,
                ev,
                config,
                state_pool=pool,
                reuse_root=reuse_root,
            )
            assert root.visit_counts is not None and root.legal_actions is not None
            assert int(root.visit_counts.sum()) >= num_sims
            _check_invariants(root)

            action = int(root.legal_actions[int(np.argmax(root.visit_counts))])
            status = DRIVER.apply_action(state, action)
            moves_played += 1
            if status == 2:  # STATUS_GAME_OVER
                break
            reuse_root = prepare_reuse_root(root, action, pool)
            assert reuse_root is not None
            _check_invariants(reuse_root)

        assert moves_played == 15
        assert pool.states.shape[0] > initial_cap
