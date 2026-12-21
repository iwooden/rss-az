"""End-to-end smoke tests for ``train/self_play.py::play_game``.

Covers the full loop: 3-player ``GameState`` + ``initialize_game(seed=0)``
→ MCTS search via in-process ``NNEvaluator`` (bypasses ``eval_server``) →
sparse policy targets + A0GB value targets → game terminates at
``STATUS_GAME_OVER``. A second test probes subtree-reuse correctness
after move 1: ``_reset_root_for_reuse`` rebuilds ``value_sums`` from
``default_value`` on the reuse root, and the caught-up virtual-backup
path inside ``run_search`` echoes each child's mean Q onto the root's
per-action value_sums.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from core.driver import DRIVER
from core.data import DecisionPhase
from core.state import GameState, get_layout
from entities.company import COMPANIES
from entities.player import PLAYERS
from games import get_game
from mcts.evaluator import NNEvaluator
from mcts.search import StatePool, policy_target_visits, prepare_reuse_root, run_search
from nn import RSSTransformerNet, TransformerConfig, create_model, get_model_input_spec
from nn.policy_layout import UNIFIED_LOGIT_DIM, build_action_lut
from train.config import EpochConfig, TrainingConfig
from train.policy_metrics import kl_to_prior
from train.self_play import (
    _active_temp_anneal_window,
    _compute_policy_target_temperature,
    _compute_td_returns,
    _compute_temperature,
    _stage_anneal_window,
    build_epoch_player_count_schedule,
    play_game,
)

RSS_GAME = get_game(TrainingConfig())


U_DIM = int(UNIFIED_LOGIT_DIM)
NUM_PLAYERS = 3


@pytest.fixture(scope="module")
def model():
    """Random-init transformer shared across tests in this module, tiny: they play
    whole games, and check the game loop, not the network."""
    torch.manual_seed(0)
    cfg = TransformerConfig(num_players=NUM_PLAYERS, d_model=32, num_heads=4, num_layers=1)
    return RSSTransformerNet(cfg).to(torch.device("cpu"))


@pytest.fixture(scope="module")
def evaluator(model):
    """In-process NNEvaluator — bypasses the shared-mem eval server path."""
    return NNEvaluator(RSS_GAME, model, torch.device("cpu"), num_players=NUM_PLAYERS)


def _assert_dense_policy_invariants(record) -> None:
    assert record.legal_masks.shape == (record.num_examples, U_DIM)
    assert record.legal_masks.dtype == np.uint8
    assert record.policy_targets.shape == (record.num_examples, U_DIM)
    for i in range(record.num_examples):
        mask = record.legal_masks[i].astype(bool)
        n_legal = int(mask.sum())
        assert 0 < n_legal <= U_DIM, f"move {i}: n_legal={n_legal} out of range"
        row = record.policy_targets[i]
        assert float(row.sum()) == pytest.approx(1.0, abs=1e-5), (
            f"move {i}: policy_target sum={float(row.sum())}"
        )
        # Target mass lives only on legal slots.
        assert not row[~mask].any(), (
            f"move {i}: policy_target nonzero on illegal slot"
        )


@pytest.mark.parametrize("v3_behavior", [False, True])
def test_play_game_full_3p_game_produces_valid_record(evaluator, v3_behavior, monkeypatch):
    """A full 3p self-play game completes and emits well-formed examples.

    play_game's loop only exits on STATUS_GAME_OVER (or raises), so
    returning a record at all proves terminal status was reached. Dense
    unified-slot invariants (policy sum, legal-slot coverage, value
    range) are checked per-move across the whole game.
    """
    config = TrainingConfig(num_players=NUM_PLAYERS, num_simulations=64,
                            v3_behavior=v3_behavior)
    evaluate = evaluator.evaluate
    seen = []

    def checked_evaluate(state):
        assert state.v3_behavior is v3_behavior
        seen.append(state.v3_behavior)
        return evaluate(state)

    monkeypatch.setattr(evaluator, "evaluate", checked_evaluate)
    rng = np.random.default_rng(0)

    record = play_game(evaluator, config, game_seed=0, rng=rng)

    assert seen
    assert record.total_moves > 0
    assert record.num_examples == record.total_moves
    assert len(record.net_worths) == NUM_PLAYERS
    # RSS's stats report each player's final hits at their finishing rank.
    ranked = sorted(range(NUM_PLAYERS), key=lambda p: record.net_worths[p], reverse=True)
    final_hits = [0.0] * NUM_PLAYERS
    for label, player in zip(("1st", "2nd", "3rd"), ranked):
        final_hits[player] = record.game_stats[f"invest_roundtrip_cap_hits_{label}"][0]
    assert all(hits >= 0 for hits in final_hits)
    assert record.game_stats["invest_roundtrip_cap_hits_per_game"] == (sum(final_hits), 1)
    # Lifetime totals cannot drop below any saved position, including when
    # MCTS explores cap-reaching branches that are not selected for play.
    previous = [0] * NUM_PLAYERS
    for array in record.states:
        state = GameState.from_array(array, NUM_PLAYERS, v3_behavior=v3_behavior)
        hits = [PLAYERS[p].get_invest_roundtrip_cap_hits(state) for p in range(NUM_PLAYERS)]
        assert all(a <= b <= c for a, b, c in zip(previous, hits, final_hits))
        previous = hits
    # Game-over invariant: player net worth is non-negative (RULES.md).
    assert all(nw >= 0 for nw in record.net_worths)

    # Dense policy invariants per move.
    _assert_dense_policy_invariants(record)
    assert record.policy_target_entropy_mean >= 0.0
    assert 0.0 <= record.policy_target_top1_fraction <= 1.0
    assert record.sample_policy_entropy_mean >= 0.0
    assert 0.0 <= record.sample_top1_action_fraction <= 1.0

    # Value targets per-player, clamped to the tanh head's [-1, +1] range.
    vt = record.value_targets
    assert vt.shape == (record.num_examples, NUM_PLAYERS)
    assert (vt >= -1.0 - 1e-6).all(), f"min value_target={vt.min()}"
    assert (vt <= 1.0 + 1e-6).all(), f"max value_target={vt.max()}"


@pytest.mark.parametrize("price_cap", [0, 8])
def test_v3_cross_player_self_play_completes_with_valid_training_examples(price_cap):
    torch.manual_seed(17)
    config = TrainingConfig(
        num_players=3, model_path="nn/transformer-v3.py",
        d_model=32, d_proj=8, num_heads=4, num_layers=1,
        num_simulations=4, v3_behavior=True, acq_same_president=False,
        max_acq_price_actions=price_cap,
    )
    model = create_model(config).eval()
    evaluator = NNEvaluator(RSS_GAME, model, torch.device("cpu"), 3)
    record = play_game(
        evaluator, config, game_seed=42, rng=np.random.default_rng(17),
        collect_strategy_trace=True,
    )
    assert record.total_moves > 0
    assert record.num_examples == record.total_moves
    _assert_dense_policy_invariants(record)
    trace = record.strategy_trace
    assert trace is not None
    assert not trace.nn_policy_pct[~record.legal_masks.astype(bool)].any()
    np.testing.assert_allclose(trace.nn_policy_pct.sum(axis=1), 100.0, atol=1e-4)
    # Compare cheap root capture against independent pre-search NN trace evals.
    # This exercises actual subtree reuse, root noise and acquisition masks.
    choices = record.legal_masks.sum(axis=1) > 1
    metrics = record.policy_metrics.scalars()
    assert metrics["policy/all/decision_count"] == choices.sum()
    assert metrics["policy/all/forced_count"] == (~choices).sum()
    assert metrics["policy/all/prior_top1_mean"] == pytest.approx(
        trace.nn_policy_pct[choices].max(axis=1).mean() / 100, abs=1e-6,
    )
    if price_cap:
        price_phase = int(DecisionPhase.DPHASE_ACQ_SELECT_PRICE)
        slots = build_action_lut()[price_phase].numpy()
        slots = slots[slots >= 0]
        price_masks = record.legal_masks[record.phase_ids == price_phase]
        price_counts = price_masks[:, slots].sum(axis=1)
        # A game need not encounter a range wide enough to saturate the cap;
        # cross-president price decisions now auto-chain directly to offers.
        assert (price_counts <= price_cap).all()


def test_play_game_strategy_trace_captures_root_outputs(evaluator):
    config = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=2,
        search_batch_size=2,
        dirichlet_epsilon=0.0,
    )
    epoch_config = EpochConfig(
        c_puct=config.c_puct_final,
        value_blend_alpha=1.0,
        num_simulations=config.num_simulations,
    )

    record = play_game(
        evaluator,
        config,
        game_seed=11,
        rng=np.random.default_rng(11),
        epoch_config=epoch_config,
        collect_strategy_trace=True,
        game_id=123,
        rng_seed=456,
    )

    trace = record.strategy_trace
    assert trace is not None
    assert record.game_id == 123
    assert record.rng_seed == 456
    assert record.final_state is not None
    assert record.final_state.shape == (get_layout(NUM_PLAYERS).total_size,)
    assert trace.nn_policy_pct.shape == record.policy_targets.shape
    assert trace.mcts_visit_counts.shape == record.policy_targets.shape
    assert trace.a0gb_values.shape == record.value_targets.shape
    assert trace.mcts_root_values.shape == record.value_targets.shape
    assert trace.selected_action_ids.shape == (record.num_examples,)
    assert trace.player_shares.shape == (
        record.num_examples,
        NUM_PLAYERS,
        8,
    )
    np.testing.assert_allclose(
        trace.nn_policy_pct.sum(axis=1),
        np.full(record.num_examples, 100.0, dtype=np.float32),
        atol=1e-4,
    )
    np.testing.assert_allclose(trace.a0gb_values, record.value_targets, atol=1e-6)
    assert trace.auction_events.shape[0] > 0
    auction_company_ids = trace.auction_events[:, 2]
    auction_prices = trace.auction_events[:, 4]
    auction_face_values = np.asarray(
        [COMPANIES[int(cid)].get_face_value() for cid in auction_company_ids],
        dtype=np.int32,
    )
    assert (auction_prices >= auction_face_values).all()
    if trace.acquisition_events.shape[0] > 0:
        assert (trace.acquisition_events[:, 5] >= 0).all()


@pytest.mark.parametrize(
    ("pruning", "forced_k"), [("forced", 2.0), ("raw_prior", 2.0), ("raw_prior", 0.0)],
)
def test_play_game_pruned_policy_targets(evaluator, pruning, forced_k):
    """Pruning only removes non-best visits, so targets keep the visit winner."""
    config = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=32,  # enough for raw_prior to prune a tiny model's searches
        forced_playouts_k=forced_k,
        policy_target_pruning=pruning,
    )
    record = play_game(
        evaluator, config, game_seed=3, rng=np.random.default_rng(3),
        collect_strategy_trace=True,
    )
    _assert_dense_policy_invariants(record)
    trace = record.strategy_trace
    assert trace is not None
    visits = trace.mcts_visit_counts
    targets = record.policy_targets
    assert not targets[visits == 0].any()
    rows = np.arange(record.num_examples)
    np.testing.assert_allclose(
        targets[rows, visits.argmax(axis=1)], targets.max(axis=1), atol=1e-6,
    )
    action_lut = build_action_lut().numpy()
    selected_slots = action_lut[record.phase_ids, trace.selected_action_ids]
    if pruning == "forced":  # sampling and targets prune alike
        assert (targets[rows, selected_slots] > 0.0).all()
    scalars = record.policy_metrics.scalars()
    assert scalars["policy/all/target_pruned_visit_fraction_mean"] > 0.0
    # Replay priority is KL(stored target || unnoised prior); the trace
    # re-evaluates each root, so allow batched-vs-single eval rounding.
    masks = record.legal_masks.astype(bool)
    priors = trace.nn_policy_pct / 100.0
    expected = [
        kl_to_prior(targets[i][masks[i]], priors[i][masks[i]])
        for i in range(record.num_examples)
    ]
    assert record.policy_priorities.shape == (record.num_examples,)
    np.testing.assert_allclose(record.policy_priorities, expected, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize(
    ("pruning", "forced_k"), [("forced", 2.0), ("raw_prior", 2.0), ("raw_prior", 0.0), ("none", 0.0)],
)
def test_play_game_samples_without_forced_visits_alone(evaluator, monkeypatch, pruning, forced_k):
    """Whatever the targets' pruning, moves are sampled from the visits less
    forced playouts': raw_prior strips more from the targets alone."""
    import train.self_play as sp_mod

    real_run_search = sp_mod.run_search
    expected: list[np.ndarray] = []
    raw: list[np.ndarray] = []
    legal: list[np.ndarray] = []

    def recording_run_search(game, state, ev, mcts_cfg, rng, **kwargs):
        root = real_run_search(game, state, ev, mcts_cfg, rng, **kwargs)
        assert mcts_cfg.forced_playouts_k == forced_k
        assert root.visit_counts is not None and root.priors is not None and root.legal_actions is not None
        kept = policy_target_visits(root, mcts_cfg.c_puct, "forced", root.priors, forced_k)
        expected.append(kept / kept.sum())
        raw.append(root.visit_counts / root.visit_counts.sum())
        legal.append(root.legal_actions.copy())
        return root

    monkeypatch.setattr(sp_mod, "run_search", recording_run_search)
    sampled: list[np.ndarray] = []

    class _RecordingRNG:
        def __init__(self) -> None:
            self._rng = np.random.default_rng(3)

        def choice(self, a, p=None):
            sampled.append(np.array(p))
            return self._rng.choice(a, p=p)

        def __getattr__(self, name: str):
            return getattr(self._rng, name)

    config = TrainingConfig(
        num_players=NUM_PLAYERS, num_simulations=32, forced_playouts_k=forced_k, policy_target_pruning=pruning,
        temp_initial=1.0, temp_final=1.0, policy_target_temp_initial=1.0, policy_target_temp_final=1.0,
    )
    record = play_game(evaluator, config, game_seed=3, rng=_RecordingRNG())  # type: ignore[arg-type]
    assert len(sampled) == len(expected) == record.num_examples
    slots = build_action_lut().numpy()
    targets = [
        target[slots[phase, actions]]
        for target, phase, actions in zip(record.policy_targets, record.phase_ids, legal)
    ]
    for probs, kept in zip(sampled, expected):
        np.testing.assert_allclose(probs, kept, atol=1e-6)
    unlike_targets = sum(not np.allclose(p, t, atol=1e-6) for p, t in zip(sampled, targets))
    unlike_raw = sum(not np.allclose(p, r, atol=1e-6) for p, r in zip(sampled, raw))
    assert (unlike_targets > 0) == (pruning == "raw_prior")
    assert (unlike_raw > 0) == (forced_k > 0)


def test_play_game_never_samples_an_action_with_only_forced_visits(evaluator, monkeypatch):
    """A forced action whose visits pruning takes to 0 is never sampled."""
    import train.self_play as sp_mod

    real_run_search = sp_mod.run_search
    injected = False

    def run_search_with_pruned_forced_visits(
        game, state, ev, mcts_cfg, rng, **kwargs,
    ):
        nonlocal injected
        root = real_run_search(game, state, ev, mcts_cfg, rng, **kwargs)
        if not injected and root.legal_actions is not None and len(root.legal_actions) >= 2:
            injected = True
            n = len(root.legal_actions)
            priors = np.zeros(n, dtype=np.float32)
            priors[0] = 0.85
            priors[1] = 0.15
            visits = np.zeros(n, dtype=np.int32)
            visits[0] = 95
            visits[1] = 4
            value_sums = np.zeros((n, NUM_PLAYERS), dtype=np.float32)
            value_sums[0, root.active_player_id] = 95.0 * 0.5
            value_sums[1, root.active_player_id] = 4.0 * (-0.5)
            root.priors = priors
            root.visit_counts = visits
            root.visit_count = 100
            root.value_sums = value_sums
            root_priors_out = kwargs.get("root_priors_out")
            if root_priors_out is not None:
                root_priors_out[:] = [priors.copy()]
        return root

    monkeypatch.setattr(sp_mod, "run_search", run_search_with_pruned_forced_visits)

    class _RecordingRNG:
        def __init__(self, seed: int) -> None:
            self._rng = np.random.default_rng(seed)
            self.recorded_probs: list[np.ndarray] = []

        def choice(self, a, p=None):
            assert p is not None
            self.recorded_probs.append(np.asarray(p, dtype=np.float32).copy())
            if len(self.recorded_probs) == 1:
                # Pick the highest-index nonzero action so any probability
                # leaked onto pruned action 1 would deterministically select it.
                return int(np.flatnonzero(p > 0.0)[-1])
            return int(self._rng.choice(a, p=p))

        def __getattr__(self, name: str):
            return getattr(self._rng, name)

    config = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=8,
        c_puct_initial=1.0,
        c_puct_final=1.0,
        temp_initial=1.0,
        temp_final=1.0,
        policy_target_temp_initial=1.0,
        policy_target_temp_final=1.0,
        forced_playouts_k=2.0,
        policy_target_pruning="forced",
    )
    rng = _RecordingRNG(seed=7)
    record = play_game(
        evaluator, config, game_seed=7, rng=rng,  # type: ignore[arg-type]
        collect_strategy_trace=True,
    )
    assert injected
    # On move 0, action 1 had 4 forced visits that pruning stripped to 0.
    move0_probs = rng.recorded_probs[0]
    assert move0_probs[0] == pytest.approx(1.0)
    assert move0_probs[1] == 0.0
    # With equal action and target temperatures (1.0), both distributions use
    # the exact same pruned counts, so their entropy and top-1 stats match.
    assert record.sample_policy_entropy_mean == pytest.approx(
        record.policy_target_entropy_mean, abs=1e-6,
    )
    assert record.sample_top1_action_fraction == pytest.approx(
        record.policy_target_top1_fraction, abs=1e-6,
    )
    trace = record.strategy_trace
    assert trace is not None
    action_lut = build_action_lut().numpy()
    selected_slots = action_lut[record.phase_ids, trace.selected_action_ids]
    rows = np.arange(record.num_examples)
    assert (record.policy_targets[rows, selected_slots] > 0.0).all()


def test_pruning_config_validation():
    assert TrainingConfig().policy_target_pruning == "none"
    with pytest.raises(ValueError, match="policy_target_pruning must be one of"):
        TrainingConfig(policy_target_pruning="katago")
    with pytest.raises(ValueError, match="requires policy_target_pruning"):
        TrainingConfig(forced_playouts_k=2.0)
    with pytest.raises(ValueError, match="set forced_playouts_k > 0"):
        TrainingConfig(policy_target_pruning="forced")
    with pytest.raises(ValueError, match="forced_playouts_k must be >= 0"):
        TrainingConfig(forced_playouts_k=-1.0, policy_target_pruning="raw_prior")


def test_value_blend_ramps_to_final_share():
    config = TrainingConfig(
        value_blend_start_epoch=10, value_blend_end_epoch=20, value_blend_final=0.6,
    )
    alphas = [config.compute_epoch_config(e).value_blend_alpha for e in (5, 15, 20, 100)]
    assert alphas == pytest.approx([0.0, 0.3, 0.6, 0.6])
    assert TrainingConfig().compute_epoch_config(500).value_blend_alpha == 1.0
    with pytest.raises(ValueError, match="value_blend_final"):
        TrainingConfig(value_blend_final=1.5)


def test_epoch_player_count_schedule_is_quota_round_robin():
    config = TrainingConfig(num_players=0, min_players=3, max_players=5)

    assert build_epoch_player_count_schedule(config, 10) == [
        3, 4, 5,
        3, 4, 5,
        3, 4, 5,
        3,
    ]


def test_epoch_player_count_schedule_puts_remainder_on_lowest_count():
    config = TrainingConfig(num_players=0, min_players=3, max_players=5)

    assert build_epoch_player_count_schedule(config, 5) == [3, 4, 5, 3, 3]
    assert build_epoch_player_count_schedule(config, 2) == [3, 3]


def test_mixed_play_game_requires_assigned_num_players():
    config = TrainingConfig(num_players=0, min_players=3, max_players=5)

    with pytest.raises(ValueError, match="explicit num_players"):
        play_game(object(), config, game_seed=0, rng=np.random.default_rng(0))


def test_temperature_helpers_use_player_count_specific_windows():
    config = TrainingConfig(
        num_players=0,
        min_players=3,
        max_players=5,
        temp_anneal_start=0,
        temp_anneal_end=0,
        temp_anneal_starts=[10, 20, 30],
        temp_anneal_ends=[20, 40, 60],
        policy_target_temp_anneal_start=0,
        policy_target_temp_anneal_end=0,
        policy_target_temp_anneal_starts=[5, 10, 15],
        policy_target_temp_anneal_ends=[15, 30, 45],
    )

    assert _compute_temperature(15, config, 3) == pytest.approx(0.75)
    assert _compute_temperature(15, config, 5) == pytest.approx(1.0)
    assert _compute_policy_target_temperature(
        10, config, 3,
    ) == pytest.approx(0.75)
    assert _compute_policy_target_temperature(
        10, config, 5,
    ) == pytest.approx(1.0)


def test_play_game_mixed_config_runs_3p_4p_5p_with_one_max_pool():
    torch.manual_seed(2)
    max_players = 5
    config = TrainingConfig(
        model_path="nn/transformer-v2.py",
        num_players=0,
        min_players=3,
        max_players=max_players,
        num_simulations=2,
        search_batch_size=2,
        dirichlet_epsilon=0.0,
        d_model=32, num_heads=4, num_layers=1,
    )
    model = create_model(config).to(torch.device("cpu"))
    evaluator = NNEvaluator(
        RSS_GAME,
        model,
        torch.device("cpu"),
        num_players=max_players,
        input_spec=get_model_input_spec(config),
    )
    state_pool = StatePool(
        RSS_GAME,
        2 * (config.max_simulations + 1),
        get_layout(max_players).total_size,
    )
    epoch_config = EpochConfig(
        c_puct=config.c_puct_final,
        value_blend_alpha=1.0,
        num_simulations=config.num_simulations,
    )

    for seed, expected_players in zip((0, 1, 2), (3, 4, 5), strict=True):
        record = play_game(
            evaluator,
            config,
            game_seed=seed,
            rng=np.random.default_rng(seed),
            state_pool=state_pool,
            epoch_config=epoch_config,
            num_players=expected_players,
        )

        assert record.num_players == expected_players
        assert record.states.shape == (
            record.num_examples,
            get_layout(max_players).total_size,
        )
        assert record.value_targets.shape == (
            record.num_examples,
            expected_players,
        )
        _assert_dense_policy_invariants(record)


def test_play_game_subtree_reuse_produces_sensible_q_after_move_1(evaluator):
    """Virtual backup through subtree reuse echoes child Q onto the root.

    Mirrors play_game's per-move flow out-of-line so we can inspect the
    reuse root between searches: run_search → prepare_reuse_root →
    DRIVER.apply_action → run_search(reuse_root=...). After reset the
    root's value_sums are rebroadcast from default_value; during the
    second search, virtual backups on caught-up children restore each
    per-action edge's Q to match its child's own mean Q.
    """
    config = TrainingConfig(num_players=NUM_PLAYERS, num_simulations=64)
    mcts_cfg = config.to_mcts_config()
    total_size = get_layout(NUM_PLAYERS).total_size
    pool = StatePool(RSS_GAME, 2 * (mcts_cfg.num_simulations + 1), total_size)

    state = GameState(NUM_PLAYERS)
    state.initialize_game(NUM_PLAYERS, seed=0)

    root = run_search(
        RSS_GAME,
        state, evaluator, mcts_cfg,
        rng=np.random.default_rng(0), state_pool=pool,
    )
    assert root.visit_counts is not None and root.legal_actions is not None
    best_idx = int(np.argmax(root.visit_counts))
    best_action = int(root.legal_actions[best_idx])

    reuse = prepare_reuse_root(root, best_action, pool)
    assert reuse is not None, "reuse should be available for the top action"

    # _reset_root_for_reuse contract: visits zeroed, value_sums broadcast
    # from default_value (FPU), children preserved.
    assert reuse.visit_count == 1
    assert reuse.visit_counts is not None and (reuse.visit_counts == 0).all()
    assert reuse.value_sums is not None and reuse.default_value is not None
    assert reuse.legal_actions is not None
    for i in range(len(reuse.legal_actions)):
        np.testing.assert_array_equal(
            reuse.value_sums[i], reuse.default_value,
        )

    # Snapshot per-action child Q before the reuse search so we can
    # compare after virtual backups catch up each edge.
    pre_child_qs = {
        int(a): c.value_sum.copy() / c.visit_count
        for a, c in reuse.children.items() if c.visit_count > 0
    }
    assert pre_child_qs, "reused subtree had no visited children to catch up"

    # Apply the chosen action on the real state and run search again with reuse.
    DRIVER.apply_action(state, best_action)
    root2 = run_search(
        RSS_GAME,
        state, evaluator, mcts_cfg,
        rng=np.random.default_rng(1), state_pool=pool, reuse_root=reuse,
    )
    assert root2 is reuse
    # Full sim budget absorbed via virtual backups + real search.
    assert root2.visit_count >= mcts_cfg.num_simulations

    # For each action that had real visits before the reuse search, the
    # root's caught-up edge Q should match the child's mean Q.
    assert root2.visit_counts is not None and root2.value_sums is not None
    assert root2.legal_actions is not None
    matched = 0
    for i, action in enumerate(root2.legal_actions):
        a = int(action)
        if a not in pre_child_qs or root2.visit_counts[i] == 0:
            continue
        child = root2.children.get(a)
        assert child is not None
        root_q = root2.value_sums[i] / root2.visit_counts[i]
        child_q = child.value_sum / child.visit_count
        np.testing.assert_allclose(root_q, child_q, atol=0.02)
        matched += 1
    assert matched > 0, "no caught-up edges observed — virtual backup path idle"


def test_stage_anneal_window_and_pct_stage_bucketing(evaluator):
    """PolicyMetrics stage buckets follow the active temperature schedule."""
    # Active policy-target annealing keeps using policy_target_temp_anneal_window.
    annealing_target = TrainingConfig(
        num_players=3,
        temp_anneal_start=10, temp_anneal_end=20,
        policy_target_temp_initial=1.0, policy_target_temp_final=0.5,
        policy_target_temp_anneal_start=5, policy_target_temp_anneal_end=15,
    )
    assert _stage_anneal_window(annealing_target, 3) == (5, 15)

    # Constant policy-target temp follows the active action-temp window,
    # including temp_anneal_*_pcts epoch windows, falling back on epoch 0 to
    # static temp_anneal_starts/_ends (or None when those are explicitly (0, 0)).
    pct_cfg = TrainingConfig(
        num_players=3,
        num_simulations=2,
        search_batch_size=2,
        dirichlet_epsilon=0.0,
        temp_initial=1.0, temp_final=0.5,
        temp_anneal_start=0, temp_anneal_end=0,
        temp_anneal_starts=[100], temp_anneal_ends=[200],
        temp_anneal_start_pcts=[0.3], temp_anneal_end_pcts=[0.6],
        policy_target_temp_initial=1.0, policy_target_temp_final=1.0,
        policy_target_temp_anneal_start=0, policy_target_temp_anneal_end=0,
        policy_target_temp_anneal_starts=[100], policy_target_temp_anneal_ends=[200],
    )
    ep0 = pct_cfg.compute_epoch_config(0, game_lengths={})
    ep1 = pct_cfg.compute_epoch_config(1, game_lengths={3: 10.0})
    assert _stage_anneal_window(pct_cfg, 3, ep0) == (100, 200)
    assert _stage_anneal_window(pct_cfg, 3, ep1) == (3, 6)
    assert _stage_anneal_window(pct_cfg, 3, None) == (100, 200)

    # End-to-end: play_game with ep1 buckets around (3, 6), not stale (100, 200).
    rec1 = play_game(
        evaluator, pct_cfg, game_seed=5, rng=np.random.default_rng(5), epoch_config=ep1,
    )
    s1 = rec1.policy_metrics.scalars()
    assert rec1.total_moves > 6
    assert s1.get("policy/stage/pre_anneal/decision_count", 0) + s1.get("policy/stage/pre_anneal/forced_count", 0) == 4
    assert s1.get("policy/stage/anneal/decision_count", 0) + s1.get("policy/stage/anneal/forced_count", 0) == 2
    assert s1.get("policy/stage/post_anneal/decision_count", 0) + s1.get("policy/stage/post_anneal/forced_count", 0) == rec1.total_moves - 6

    # When static window is explicitly (0, 0), epoch 0 has no fallback window
    # and all moves stay pre_anneal at temp_initial.
    no_fallback_cfg = TrainingConfig(
        num_players=3,
        num_simulations=2,
        search_batch_size=2,
        dirichlet_epsilon=0.0,
        temp_initial=1.0, temp_final=0.5,
        temp_anneal_start=0, temp_anneal_end=0,
        temp_anneal_starts=[0], temp_anneal_ends=[0],
        temp_anneal_start_pcts=[0.3], temp_anneal_end_pcts=[0.6],
        policy_target_temp_initial=1.0, policy_target_temp_final=1.0,
        policy_target_temp_anneal_start=0, policy_target_temp_anneal_end=0,
        policy_target_temp_anneal_starts=[100], policy_target_temp_anneal_ends=[200],
    )
    ep0_none = no_fallback_cfg.compute_epoch_config(0, game_lengths={})
    assert _stage_anneal_window(no_fallback_cfg, 3, ep0_none) is None
    rec0 = play_game(
        evaluator, no_fallback_cfg, game_seed=5, rng=np.random.default_rng(5),
        epoch_config=ep0_none,
    )
    s0 = rec0.policy_metrics.scalars()
    assert s0.get("policy/stage/pre_anneal/decision_count", 0) + s0.get("policy/stage/pre_anneal/forced_count", 0) == rec0.total_moves
    assert "policy/stage/anneal/decision_count" not in s0
    assert "policy/stage/post_anneal/decision_count" not in s0


def test_1889_self_play_saves_clean_cache_states():
    """1889 self-play with subtree reuse stores replay states with clean caches."""
    from g1889.state import get_global_fields as g1889_globals, get_layout as g1889_layout

    torch.manual_seed(0)
    config = TrainingConfig(
        game="1889",
        num_players=0,
        min_players=3,
        max_players=5,
        model_path="nn/transformer-1889-v2.py",
        d_model=32,
        num_heads=4,
        num_layers=1,
        num_simulations=4,
        search_batch_size=2,
        dirichlet_epsilon=0.0,
    )
    game = get_game(config)
    assert game.load_start_positions is not None
    starts = game.load_start_positions("g1889/data/human_starts.npz")
    # Pick a late 3p start so the game finishes quickly while exercising
    # track/train/route cache invalidations across subtree reuse.
    three_p = np.flatnonzero(starts.num_players == 3)
    pick = int(three_p[np.argmax(starts.start_moves[three_p])])

    model = create_model(config).eval()
    evaluator = NNEvaluator(
        game, model, torch.device("cpu"), num_players=config.effective_max_players,
        input_spec=get_model_input_spec(config),
    )
    record = play_game(
        evaluator,
        config,
        game_seed=1,
        rng=np.random.default_rng(1),
        num_players=3,
        start_row=starts.rows[pick],
        start_move=int(starts.start_moves[pick]),
    )
    assert record.num_examples > 5

    g_off = g1889_layout(0).global_offset
    gf = g1889_globals()
    assert (record.states[:, g_off + gf.conn_dirty] == 0).all()
    assert (record.states[:, g_off + gf.route_dirty] == 0).all()
    assert (record.states[:, g_off + gf.hyp_dirty] == 0).all()


def test_play_game_with_fpu_reduction_and_min_real_sims_fraction(evaluator):
    """Self-play runs cleanly end-to-end with FPU reduction and reused-root sim floor."""
    config = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=8,
        search_batch_size=4,
        dirichlet_epsilon=0.0,
        fpu_reduction=0.25,
        fpu_reduction_root=0.1,
        min_real_sims_fraction=0.5,
    )
    record = play_game(
        evaluator,
        config,
        game_seed=11,
        rng=np.random.default_rng(11),
    )
    assert record.num_examples > 10
    _assert_dense_policy_invariants(record)


def test_playout_cap_disabled_bit_exact_and_zero_rng_perturbation(evaluator):
    """At playout_cap_full_prob=1.0, play_game never calls rng.random() and is bit-exact."""
    class _NoRandomRNG:
        def __init__(self, seed: int) -> None:
            self._rng = np.random.default_rng(seed)

        def random(self, *args, **kwargs):
            raise AssertionError("rng.random() must not be called when playout_cap_full_prob == 1.0")

        def __getattr__(self, name: str):
            return getattr(self._rng, name)

    config_default = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=4,
        search_batch_size=2,
        dirichlet_epsilon=0.25,
    )
    config_explicit = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=4,
        search_batch_size=2,
        dirichlet_epsilon=0.25,
        playout_cap_full_prob=1.0,
        playout_cap_fast_ratio=0.2,
        playout_cap_fast_sims=1,
    )

    rec_a = play_game(
        evaluator, config_default, game_seed=19,
        rng=_NoRandomRNG(19),  # type: ignore[arg-type]
    )
    rec_b = play_game(
        evaluator, config_explicit, game_seed=19,
        rng=np.random.default_rng(19),
    )

    assert rec_a.total_moves == rec_b.total_moves == rec_a.num_examples == rec_b.num_examples
    assert rec_a.net_worths == rec_b.net_worths
    np.testing.assert_array_equal(rec_a.states, rec_b.states)
    np.testing.assert_array_equal(rec_a.phase_ids, rec_b.phase_ids)
    np.testing.assert_array_equal(rec_a.legal_masks, rec_b.legal_masks)
    np.testing.assert_array_equal(rec_a.policy_targets, rec_b.policy_targets)
    np.testing.assert_array_equal(rec_a.value_targets, rec_b.value_targets)
    np.testing.assert_array_equal(rec_a.policy_priorities, rec_b.policy_priorities)
    assert rec_a.policy_target_entropy_mean == rec_b.policy_target_entropy_mean
    assert rec_a.policy_target_top1_fraction == rec_b.policy_target_top1_fraction
    assert rec_a.sample_policy_entropy_mean == rec_b.sample_policy_entropy_mean
    assert rec_a.sample_top1_action_fraction == rec_b.sample_top1_action_fraction


def test_playout_cap_randomization_splits_full_and_fast_searches(evaluator, monkeypatch):
    """Playout cap runs full searches for recorded targets and noise-free fast searches otherwise."""
    import train.self_play as sp_mod

    real_run_search = sp_mod.run_search
    seen_configs = []

    def spy_run_search(game, state, ev, mcts_cfg, rng, **kwargs):
        seen_configs.append(mcts_cfg)
        return real_run_search(game, state, ev, mcts_cfg, rng, **kwargs)

    monkeypatch.setattr(sp_mod, "run_search", spy_run_search)

    config = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=8,
        search_batch_size=4,
        dirichlet_epsilon=0.25,
        forced_playouts_k=2.0,
        policy_target_pruning="forced",
        min_real_sims_fraction=0.5,
        playout_cap_full_prob=0.3,
        playout_cap_fast_sims=2,
    )
    record = play_game(
        evaluator, config, game_seed=5, rng=np.random.default_rng(5),
    )

    assert len(seen_configs) == record.total_moves
    full_calls = [c for c in seen_configs if c.num_simulations == 8]
    fast_calls = [c for c in seen_configs if c.num_simulations == 2]
    assert len(full_calls) + len(fast_calls) == record.total_moves
    assert len(full_calls) > 0 and len(fast_calls) > 0
    assert record.num_examples == len(record.states) == len(full_calls)
    assert record.num_examples < record.total_moves

    for c in full_calls:
        assert c.dirichlet_epsilon == pytest.approx(0.25)
        assert c.forced_playouts_k == pytest.approx(2.0)
        assert c.min_real_sims_fraction == pytest.approx(0.5)
    for c in fast_calls:
        assert c.dirichlet_epsilon == 0.0
        assert c.forced_playouts_k == 0.0
        assert c.min_real_sims_fraction == 0.0

    # PolicyMetrics only observes full (recorded) searches.
    pm = record.policy_metrics.scalars()
    observed = pm.get("policy/all/decision_count", 0) + pm.get("policy/all/forced_count", 0)
    assert observed == record.num_examples

    _assert_dense_policy_invariants(record)
    # Target entropy/top1 mean is over recorded rows, not diluted by fast moves.
    nonzero_entropies = []
    for row in record.policy_targets:
        nz = row[row > 0]
        nonzero_entropies.append(float(-np.sum(nz * np.log(nz))))
    assert record.policy_target_entropy_mean == pytest.approx(
        float(np.mean(nonzero_entropies)), abs=1e-5,
    )
    assert record.policy_target_top1_fraction == pytest.approx(
        float(np.mean(record.policy_targets.max(axis=1))), abs=1e-5,
    )

    # Ratio mode (fast_sims == 0) and clamping (fast_sims > full_sims).
    seen_configs.clear()
    ratio_cfg = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=8,
        search_batch_size=4,
        playout_cap_full_prob=0.3,
        playout_cap_fast_ratio=0.25,
        playout_cap_fast_sims=0,
    )
    play_game(evaluator, ratio_cfg, game_seed=5, rng=np.random.default_rng(5))
    assert {c.num_simulations for c in seen_configs} == {2, 8}

    seen_configs.clear()
    clamp_cfg = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=4,
        search_batch_size=2,
        playout_cap_full_prob=0.3,
        playout_cap_fast_sims=20,
    )
    play_game(evaluator, clamp_cfg, game_seed=5, rng=np.random.default_rng(5))
    assert {c.num_simulations for c in seen_configs} == {4}


def test_playout_cap_zero_recorded_examples_is_replay_safe(evaluator):
    """A game where every move is fast returns a valid 0-row record that ReplayBuffer accepts."""
    from train.replay_buffer import ReplayBuffer

    config = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=4,
        search_batch_size=2,
        dirichlet_epsilon=0.25,
        playout_cap_full_prob=1e-9,
        playout_cap_fast_sims=1,
    )
    epoch_cfg = EpochConfig(c_puct=2.5, value_blend_alpha=0.5, num_simulations=4)
    record = play_game(
        evaluator, config, game_seed=7, rng=np.random.default_rng(7),
        epoch_config=epoch_cfg,
    )

    state_size = get_layout(NUM_PLAYERS).total_size
    assert record.total_moves > 0
    assert record.num_examples == 0
    assert record.states.shape == (0, state_size)
    assert record.states.dtype == np.int16
    assert record.phase_ids.shape == (0,)
    assert record.legal_masks.shape == (0, U_DIM)
    assert record.policy_targets.shape == (0, U_DIM)
    assert record.value_targets.shape == (0, NUM_PLAYERS)
    assert record.value_targets.dtype == np.float32
    assert record.policy_priorities.shape == (0,)
    assert record.policy_target_entropy_mean == 0.0
    assert record.policy_target_top1_fraction == 0.0
    assert record.sample_policy_entropy_mean >= 0.0
    assert 0.0 <= record.sample_top1_action_fraction <= 1.0
    assert record.policy_metrics.scalars() == {}

    buf = ReplayBuffer(
        RSS_GAME, capacity=100, state_size_int16=state_size, num_players=NUM_PLAYERS,
    )
    buf.add_stacked(
        record.states,
        record.phase_ids,
        record.legal_masks,
        record.policy_targets,
        record.value_targets,
        num_players=record.num_players,
        priorities=record.policy_priorities,
        flags=record.flags,
        net_worths=record.net_worths,
    )
    assert len(buf) == 0


def test_analysis_helpers_force_full_playout_cap():
    """Logging and deviation analysis helpers disable playout cap randomization."""
    from utils_18xx.g1889_deviation import continuation_config
    from utils_18xx.g1889_selfplay_log import strict_config

    cfg = TrainingConfig(
        game="1889",
        playout_cap_full_prob=0.25,
        playout_cap_fast_ratio=0.1,
        playout_cap_fast_sims=50,
    )
    assert strict_config(cfg).playout_cap_full_prob == 1.0
    assert continuation_config(cfg).playout_cap_full_prob == 1.0


def test_td_returns_exact_backward_formula_and_zero_discounting():
    """Backward TD(lambda) with gamma=1.0 sums weights to 1 and preserves zero-sum."""
    root_vals = [
        np.array([0.2, -0.1, -0.1], dtype=np.float32),
        np.array([0.5, -0.2, -0.3], dtype=np.float32),
        np.array([-0.4, 0.1, 0.3], dtype=np.float32),
        np.array([0.8, -0.3, -0.5], dtype=np.float32),
    ]
    terminal = np.array([1.0, 0.0, -1.0], dtype=np.float32)

    lam = 0.8
    returns = _compute_td_returns(root_vals, terminal, lam)
    assert returns.shape == (4, 3)
    assert returns.dtype == np.float32
    # Last move before terminal receives exact terminal_values.
    np.testing.assert_allclose(returns[3], terminal, atol=1e-6)
    # Previous steps follow exact backward recursion with gamma = 1.0.
    expected_2 = (1.0 - lam) * root_vals[3] + lam * terminal
    expected_1 = (1.0 - lam) * root_vals[2] + lam * expected_2
    expected_0 = (1.0 - lam) * root_vals[1] + lam * expected_1
    np.testing.assert_allclose(returns[2], expected_2, atol=1e-6)
    np.testing.assert_allclose(returns[1], expected_1, atol=1e-6)
    np.testing.assert_allclose(returns[0], expected_0, atol=1e-6)
    # Zero-sum is preserved at every step (weights sum to 1.0, zero discounting).
    np.testing.assert_allclose(returns.sum(axis=1), np.zeros(4), atol=1e-6)

    # Constant value trajectory is invariant under any lambda (weights sum to 1.0).
    const_v = np.array([0.7, -0.3, 0.1], dtype=np.float32)
    const_returns = _compute_td_returns([const_v] * 25, const_v, 0.65)
    np.testing.assert_allclose(const_returns, np.tile(const_v, (25, 1)), atol=1e-6)

    # Boundary values: lambda=1.0 -> pure terminal; lambda=0.0 -> 1-step TD(0).
    lam1 = _compute_td_returns(root_vals, terminal, 1.0)
    np.testing.assert_allclose(lam1, np.tile(terminal, (4, 1)), atol=1e-6)
    lam0 = _compute_td_returns(root_vals, terminal, 0.0)
    np.testing.assert_allclose(lam0[3], terminal, atol=1e-6)
    np.testing.assert_allclose(lam0[2], root_vals[3], atol=1e-6)
    np.testing.assert_allclose(lam0[1], root_vals[2], atol=1e-6)
    np.testing.assert_allclose(lam0[0], root_vals[1], atol=1e-6)


def test_play_game_td_lambda_parity_and_playout_cap_interplay(evaluator, monkeypatch):
    """play_game applies exact TD(lambda) using both full and fast root values."""
    import train.self_play as sp_mod
    from mcts.evaluator import compute_terminal_values

    config = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=4,
        search_batch_size=2,
        dirichlet_epsilon=0.0,
    )
    # Exact parity at td_lambda=1.0 vs default EpochConfig.
    ep_default = EpochConfig(c_puct=2.5, value_blend_alpha=0.25, num_simulations=4)
    ep_lam1 = EpochConfig(
        c_puct=2.5, value_blend_alpha=0.25, num_simulations=4, td_lambda=1.0,
    )
    rec_default = play_game(
        evaluator, config, game_seed=9, rng=np.random.default_rng(9),
        epoch_config=ep_default,
    )
    rec_lam1 = play_game(
        evaluator, config, game_seed=9, rng=np.random.default_rng(9),
        epoch_config=ep_lam1,
    )
    np.testing.assert_array_equal(rec_default.value_targets, rec_lam1.value_targets)

    # Pure A0GB (blend_alpha=1.0) is unaffected by td_lambda < 1.0.
    ep_a0gb = EpochConfig(c_puct=2.5, value_blend_alpha=1.0, num_simulations=4, td_lambda=0.5)
    ep_a0gb_ref = EpochConfig(c_puct=2.5, value_blend_alpha=1.0, num_simulations=4, td_lambda=1.0)
    rec_a0gb = play_game(
        evaluator, config, game_seed=9, rng=np.random.default_rng(9),
        epoch_config=ep_a0gb,
    )
    rec_a0gb_ref = play_game(
        evaluator, config, game_seed=9, rng=np.random.default_rng(9),
        epoch_config=ep_a0gb_ref,
    )
    np.testing.assert_array_equal(rec_a0gb.value_targets, rec_a0gb_ref.value_targets)

    # Playout cap randomization: fast moves must still feed step_root_values[t]
    # into the backward TD(lambda) pass, and recorded examples get blended targets.
    real_run_search = sp_mod.run_search
    real_get_greedy = sp_mod.get_greedy_leaf_value
    captured_root_vals: list[np.ndarray] = []
    captured_full_steps: list[int] = []
    captured_a0gb: list[np.ndarray] = []

    def spy_run_search(game, state, ev, mcts_cfg, rng, **kwargs):
        root = real_run_search(game, state, ev, mcts_cfg, rng, **kwargs)
        captured_root_vals.append(
            (root.value_sum / float(root.visit_count)).astype(np.float32)
        )
        return root

    def spy_get_greedy(root, num_players):
        val = real_get_greedy(root, num_players)
        captured_full_steps.append(len(captured_root_vals) - 1)
        captured_a0gb.append(val.copy())
        return val

    monkeypatch.setattr(sp_mod, "run_search", spy_run_search)
    monkeypatch.setattr(sp_mod, "get_greedy_leaf_value", spy_get_greedy)

    cap_cfg = TrainingConfig(
        num_players=NUM_PLAYERS,
        num_simulations=6,
        search_batch_size=2,
        dirichlet_epsilon=0.0,
        playout_cap_full_prob=0.4,
        playout_cap_fast_sims=2,
    )
    alpha, lam = 0.3, 0.75
    ep_td = EpochConfig(
        c_puct=2.5, value_blend_alpha=alpha, num_simulations=6, td_lambda=lam,
    )
    rec_td = play_game(
        evaluator, cap_cfg, game_seed=5, rng=np.random.default_rng(5),
        epoch_config=ep_td,
    )

    assert len(captured_root_vals) == rec_td.total_moves
    assert 0 < len(captured_full_steps) < rec_td.total_moves
    assert len(captured_full_steps) == rec_td.num_examples

    terminal = compute_terminal_values(
        rec_td.net_worths, NUM_PLAYERS,
        getattr(evaluator, "terminal_rank_weight", 0.5),
        getattr(evaluator, "terminal_rank_tau", 0.0),
    )
    expected_td = _compute_td_returns(captured_root_vals, terminal, lam)
    expected_targets = (
        alpha * np.stack(captured_a0gb)
        + (1.0 - alpha) * expected_td[captured_full_steps]
    ).astype(np.float32)
    np.testing.assert_allclose(rec_td.value_targets, expected_targets, atol=1e-6)
    # Confirm TD(lambda) actually changed targets relative to pure terminal blend.
    pure_terminal_targets = (
        alpha * np.stack(captured_a0gb) + (1.0 - alpha) * terminal[None, :]
    ).astype(np.float32)
    assert not np.allclose(rec_td.value_targets, pure_terminal_targets)


def test_epoch0_temp_fallback_uses_static_window_unless_zero():
    """When temp_anneal_*_pcts has no length yet (Epoch 0), fall back to static window."""
    with_static = TrainingConfig(
        num_players=0,
        min_players=3,
        max_players=5,
        temp_initial=1.0,
        temp_final=0.5,
        temp_anneal_start=0,
        temp_anneal_end=0,
        temp_anneal_starts=[100, 120, 140],
        temp_anneal_ends=[200, 240, 280],
        temp_anneal_start_pcts=[0.3, 0.3, 0.3],
        temp_anneal_end_pcts=[0.6, 0.6, 0.6],
    )
    ep0 = with_static.compute_epoch_config(0, game_lengths={})
    assert ep0.temp_anneal_windows == {}
    assert _active_temp_anneal_window(with_static, 3, ep0) == (100, 200)
    assert _active_temp_anneal_window(with_static, 5, ep0) == (140, 280)
    assert _compute_temperature(150, with_static, 3, ep0) == pytest.approx(0.75)

    # Once lengths exist for a player count, dynamic pct window wins over static.
    ep1 = with_static.compute_epoch_config(1, game_lengths={3: 500.0})
    assert _active_temp_anneal_window(with_static, 3, ep1) == (150, 300)
    assert _active_temp_anneal_window(with_static, 4, ep1) == (120, 240)

    # Explicit (0, 0) static window disables fallback -> None (plays at temp_initial).
    no_static = TrainingConfig(
        num_players=0,
        min_players=3,
        max_players=5,
        temp_initial=1.0,
        temp_final=0.5,
        temp_anneal_start=0,
        temp_anneal_end=0,
        temp_anneal_starts=[0, 0, 0],
        temp_anneal_ends=[0, 0, 0],
        temp_anneal_start_pcts=[0.3, 0.3, 0.3],
        temp_anneal_end_pcts=[0.6, 0.6, 0.6],
    )
    ep0_no_static = no_static.compute_epoch_config(0, game_lengths={})
    assert _active_temp_anneal_window(no_static, 3, ep0_no_static) is None
    assert _compute_temperature(500, no_static, 3, ep0_no_static) == pytest.approx(1.0)
