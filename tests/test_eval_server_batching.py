from __future__ import annotations

import multiprocessing as mp
import threading
from time import perf_counter, sleep
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from core.attention_relations import (
    ATTENTION_RELATION_COORD_WIDTH,
    MAX_ATTENTION_RELATION_EDGES,
    NUM_ATTENTION_RELATIONS,
    AttentionRelation,
)
from core.state import GameState
from games import get_game
from nn import get_model_input_spec
from nn.model_contract import ModelKind
from nn.policy_layout import UNIFIED_LOGIT_DIM
from train.config import TrainingConfig
from train.eval_server import (
    EvaluationServer,
    RemoteEvaluator,
    RequestBatchGroup,
    SharedEvalBuffers,
    _next_power_of_two,
    _partition_request_groups,
    _resolve_actual_launch_cap,
    _resolve_launch_batch_size,
    _resolve_max_launch_batch_size,
    _select_launch_groups,
    get_worker_result,
)
from train.main import _sync_eval_servers

RSS_GAME = get_game(TrainingConfig())


NUM_PLAYERS = 3
U_DIM = int(UNIFIED_LOGIT_DIM)
# The buffers carry v2's input contract; these tests' models are stand-ins.
V2_SPEC = get_model_input_spec(
    TrainingConfig(num_players=NUM_PLAYERS, model_path="nn/transformer-v2.py"),
)


class SyncValueModel(torch.nn.Module):
    def __init__(self, num_players: int = NUM_PLAYERS) -> None:
        super().__init__()
        self.cfg = SimpleNamespace(num_players=num_players)
        self.values = torch.nn.Parameter(torch.zeros(num_players))

    def forward(
        self,
        tokens: torch.Tensor,
        legal_mask: torch.Tensor,
        relations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del tokens, relations
        legal = legal_mask.to(torch.bool)
        logits = torch.zeros(
            legal.shape[0],
            U_DIM,
            dtype=self.values.dtype,
            device=legal.device,
        )
        logits = logits.masked_fill(~legal, -1e9)
        values = self.values.to(legal.device).expand(legal.shape[0], -1)
        return logits, values


class StartupFailureModel(SyncValueModel):
    """Fails when the server process moves it to its device."""

    def to(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("model failed to load")


class ForwardFailureModel(SyncValueModel):
    """Fails on its first forward, after an uncompiled server is ready."""

    def forward(
        self,
        tokens: torch.Tensor,
        legal_mask: torch.Tensor,
        relations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise RuntimeError("forward failed")


def _cpu_server(model: torch.nn.Module) -> tuple[EvaluationServer, SharedEvalBuffers]:
    """An unstarted one-worker CPU eval server."""
    ctx = mp.get_context("spawn")
    shared_bufs = SharedEvalBuffers(
        RSS_GAME,
        num_workers=1,
        batch_size=1,
        num_players=NUM_PLAYERS,
        input_spec=V2_SPEC,
    )
    shared_bufs.init_bitmap([(0, 1)], ctx)
    server = EvaluationServer(
        model,
        torch.device("cpu"),
        shared_bufs,
        mp_context=ctx,
        no_compile=True,
    )
    return server, shared_bufs


def test_next_power_of_two_rounds_up() -> None:
    assert _next_power_of_two(1) == 1
    assert _next_power_of_two(2) == 2
    assert _next_power_of_two(3) == 4
    assert _next_power_of_two(5) == 8
    assert _next_power_of_two(513) == 1024


def test_next_power_of_two_rejects_non_positive_values() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        _next_power_of_two(0)


def test_resolve_actual_launch_cap_uses_explicit_bucket_cap_when_present() -> None:
    assert _resolve_actual_launch_cap(
        max_batch=1024,
        batch_shape_mode="bucketed",
        max_batch_size=512,
    ) == 512


def test_resolve_actual_launch_cap_uses_natural_max_when_dynamic_or_zero_cap() -> None:
    assert _resolve_actual_launch_cap(
        max_batch=1024,
        batch_shape_mode="dynamic",
        max_batch_size=0,
    ) == 1024
    assert _resolve_actual_launch_cap(
        max_batch=24,
        batch_shape_mode="bucketed",
        max_batch_size=0,
    ) == 24


def test_resolve_max_launch_batch_size_rounds_bucketed_cap_up_to_next_power_of_two() -> None:
    assert _resolve_max_launch_batch_size(
        max_batch=24,
        batch_shape_mode="bucketed",
        max_batch_size=0,
    ) == 32
    assert _resolve_max_launch_batch_size(
        max_batch=1024,
        batch_shape_mode="bucketed",
        max_batch_size=512,
    ) == 512


def test_resolve_launch_batch_size_keeps_dynamic_exact_and_buckets_bucketed() -> None:
    assert _resolve_launch_batch_size(actual_n=19, batch_shape_mode="dynamic") == 19
    assert _resolve_launch_batch_size(actual_n=19, batch_shape_mode="bucketed") == 32


def test_partition_request_groups_keeps_single_group_when_within_cap() -> None:
    groups = _partition_request_groups(
        np.array([5, 4, 3], dtype=np.int32),
        n_req=3,
        actual_launch_cap=16,
    )

    assert groups == [RequestBatchGroup(start=0, end=3, actual_n=12)]


def test_partition_request_groups_splits_513_into_512_and_1() -> None:
    groups = _partition_request_groups(
        np.array([256, 256, 1], dtype=np.int32),
        n_req=3,
        actual_launch_cap=512,
    )

    assert groups == [
        RequestBatchGroup(start=0, end=2, actual_n=512),
        RequestBatchGroup(start=2, end=3, actual_n=1),
    ]


def test_partition_request_groups_splits_contiguous_requests_greedily() -> None:
    groups = _partition_request_groups(
        np.array([400, 112, 128, 60], dtype=np.int32),
        n_req=4,
        actual_launch_cap=512,
    )

    assert groups == [
        RequestBatchGroup(start=0, end=2, actual_n=512),
        RequestBatchGroup(start=2, end=4, actual_n=188),
    ]


def test_partition_request_groups_rejects_request_larger_than_cap() -> None:
    with pytest.raises(ValueError, match="exceeds actual_launch_cap"):
        _partition_request_groups(
            np.array([8, 20], dtype=np.int32),
            n_req=2,
            actual_launch_cap=16,
        )


def test_evaluation_server_threads_batch_shape_mode_and_max_batch_size_into_process_kwargs() -> None:
    model = torch.nn.Linear(4, 4)
    shared_bufs = SharedEvalBuffers(
        RSS_GAME, num_workers=4, batch_size=8, num_players=3, input_spec=V2_SPEC,
    )

    server = EvaluationServer(
        model,
        torch.device("cpu"),
        shared_bufs,
        batch_shape_mode="bucketed",
        max_batch_size=64,
    )

    assert server._process_kwargs["batch_shape_mode"] == "bucketed"
    assert server._process_kwargs["max_batch_size"] == 64


@pytest.mark.slow
def test_evaluation_server_sync_weights_updates_remote_eval_outputs() -> None:
    ctx = mp.get_context("spawn")
    model = SyncValueModel()
    shared_bufs = SharedEvalBuffers(
        RSS_GAME,
        num_workers=1,
        batch_size=1,
        num_players=NUM_PLAYERS,
        input_spec=V2_SPEC,
    )
    shared_bufs.init_bitmap([(0, 1)], ctx)
    server = EvaluationServer(
        model,
        torch.device("cpu"),
        shared_bufs,
        mp_context=ctx,
        no_compile=True,
    )
    state = GameState(NUM_PLAYERS)
    state.initialize_game(NUM_PLAYERS, seed=123)
    legal_mask = np.zeros((1, U_DIM), dtype=np.uint8)
    legal_mask[0, 0] = 1

    try:
        server.start()
        assert server.wait_ready(timeout=15.0)
        evaluator = RemoteEvaluator(RSS_GAME, NUM_PLAYERS, shared_bufs, worker_idx=0)

        _priors, values = evaluator.evaluate_leaves([state._array], legal_mask)
        np.testing.assert_allclose(
            values,
            np.zeros((1, NUM_PLAYERS), dtype=np.float32),
        )

        with torch.no_grad():
            model.values.copy_(torch.tensor([0.25, -0.5, 0.75]))
        state_dict = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        server.sync_weights(state_dict, timeout=15.0)

        _priors, values = evaluator.evaluate_leaves([state._array], legal_mask)
        np.testing.assert_allclose(
            values,
            np.array([[0.25, -0.5, 0.75]], dtype=np.float32),
        )
    finally:
        server.stop()


@pytest.mark.slow
def test_wait_ready_returns_when_server_dies_during_startup() -> None:
    server, _shared_bufs = _cpu_server(StartupFailureModel())
    try:
        server.start()
        started = perf_counter()
        assert not server.wait_ready(timeout=600.0)
        assert perf_counter() - started < 60.0
        assert not server.is_alive()
        with pytest.raises(RuntimeError, match="exited with code 1"):
            server.check_alive()
    finally:
        server.stop()


@pytest.mark.slow
def test_worker_result_wait_fails_fast_when_server_dies_after_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RemoteEvaluator, "_EVAL_TIMEOUT", 2.0)
    server, shared_bufs = _cpu_server(ForwardFailureModel())
    state = GameState(NUM_PLAYERS)
    state.initialize_game(NUM_PLAYERS, seed=123)
    legal_mask = np.zeros((1, U_DIM), dtype=np.uint8)
    legal_mask[0, 0] = 1

    try:
        server.start()
        assert server.wait_ready(timeout=60.0)
        evaluator = RemoteEvaluator(RSS_GAME, NUM_PLAYERS, shared_bufs, worker_idx=0)
        # The forward kills the server; its worker only times out.
        with pytest.raises(RuntimeError, match="did not respond"):
            evaluator.evaluate_leaves([state._array], legal_mask)

        started = perf_counter()
        with pytest.raises(RuntimeError, match="exited with code 1"):
            get_worker_result(
                mp.get_context("spawn").Queue(), [server], timeout=600.0,
            )
        assert perf_counter() - started < 30.0
    finally:
        server.stop()


def test_attention_relation_count_matches_enum_members() -> None:
    assert NUM_ATTENTION_RELATIONS == len(AttentionRelation)


def test_shared_eval_buffers_allocates_uint8_relation_coords() -> None:
    shared_bufs = SharedEvalBuffers(
        RSS_GAME,
        num_workers=2,
        batch_size=4,
        num_players=3,
        input_spec=V2_SPEC,
    )

    assert shared_bufs.model_type == ModelKind.TRANSFORMER.value
    assert shared_bufs._states.dtype == torch.float16
    assert tuple(shared_bufs._states.shape) == (
        2,
        4,
        shared_bufs.num_tokens,
        shared_bufs.token_dim,
    )
    assert shared_bufs.num_relations == NUM_ATTENTION_RELATIONS
    assert shared_bufs.max_relation_edges == MAX_ATTENTION_RELATION_EDGES
    assert shared_bufs.relation_coord_width == ATTENTION_RELATION_COORD_WIDTH
    assert shared_bufs._relation_coords is not None
    assert shared_bufs._relation_coords.dtype == torch.uint8
    assert tuple(shared_bufs._relation_coords.shape) == (
        2,
        4,
        MAX_ATTENTION_RELATION_EDGES,
        ATTENTION_RELATION_COORD_WIDTH,
    )

    worker_coords = shared_bufs.get_input_relation_coords_np(1)
    assert worker_coords.dtype == np.uint8
    assert worker_coords.shape == (
        4,
        MAX_ATTENTION_RELATION_EDGES,
        ATTENTION_RELATION_COORD_WIDTH,
    )

    worker_coords[0, 2] = (2, 5, 7, 1)
    assert int(shared_bufs._relation_coords[1, 0, 2, 0].item()) == 2
    assert int(shared_bufs._relation_coords[1, 0, 2, 1].item()) == 5
    assert int(shared_bufs._relation_coords[1, 0, 2, 2].item()) == 7
    assert int(shared_bufs._relation_coords[1, 0, 2, 3].item()) == 1


def _materialize_relation_coords_(
    *,
    dense_rel: torch.Tensor,
    dense_rel_flat: torch.Tensor,
    relation_coords: torch.Tensor,
    flat_idx: torch.Tensor,
    flat_idx_flat: torch.Tensor,
    tmp_idx: torch.Tensor,
    batch_offsets: torch.Tensor,
    sentinel_flat: torch.Tensor,
    actual_n: int,
    launch_n: int,
    num_tokens: int,
) -> None:
    """Materialize sparse relation coordinates into dense relation planes.

    ``relation_coords`` is uint8 ``(B, max_edges, 4)`` where each row is
    ``(relation_id, query_token, key_token, value)``. Padding is all-zero;
    after filling all coordinates, the per-batch sentinel slot is cleared so
    padding cannot introduce a real edge.
    """
    dense_rel[:launch_n].zero_()
    if actual_n <= 0:
        return

    coords = relation_coords[:actual_n]
    idx = flat_idx[:actual_n]
    tmp = tmp_idx[:actual_n]

    relation_stride = num_tokens * num_tokens
    idx.copy_(coords[..., 0])
    idx.mul_(relation_stride)
    tmp.copy_(coords[..., 1])
    idx.add_(tmp, alpha=num_tokens)
    tmp.copy_(coords[..., 2])
    idx.add_(tmp)
    idx.add_(batch_offsets[:actual_n])

    dense_rel_flat.scatter_(
        0, flat_idx_flat[:idx.numel()], coords[..., 3].reshape(-1),
    )
    dense_rel_flat.index_fill_(0, sentinel_flat[:actual_n], 0)


def test_materialize_relation_coords_fills_dense_planes_and_clears_padding() -> None:
    batch_size = 3
    num_relations = NUM_ATTENTION_RELATIONS
    num_tokens = 57
    max_edges = 4
    coords = torch.zeros(batch_size, max_edges, ATTENTION_RELATION_COORD_WIDTH, dtype=torch.uint8)
    quantity_relation = int(AttentionRelation.PLAYER_CORP_SHARE_COUNT)
    coords[0, 0] = torch.tensor([2, 5, 7, 1], dtype=torch.uint8)
    coords[0, 1] = torch.tensor([0, 0, 0, 0], dtype=torch.uint8)
    coords[1, 0] = torch.tensor([quantity_relation, 54, 46, 7], dtype=torch.uint8)
    dense = torch.full(
        (batch_size, num_relations, num_tokens, num_tokens),
        9,
        dtype=torch.uint8,
    )
    flat_idx = torch.empty(batch_size, max_edges, dtype=torch.long)
    tmp_idx = torch.empty_like(flat_idx)
    batch_offsets = (
        torch.arange(batch_size, dtype=torch.long)
        * (num_relations * num_tokens * num_tokens)
    ).reshape(batch_size, 1)

    _materialize_relation_coords_(
        dense_rel=dense,
        dense_rel_flat=dense.reshape(-1),
        relation_coords=coords,
        flat_idx=flat_idx,
        flat_idx_flat=flat_idx.reshape(-1),
        tmp_idx=tmp_idx,
        batch_offsets=batch_offsets,
        sentinel_flat=batch_offsets.reshape(-1).contiguous(),
        actual_n=2,
        launch_n=3,
        num_tokens=num_tokens,
    )

    assert int(dense[0, 2, 5, 7].item()) == 1
    assert int(dense[1, quantity_relation, 54, 46].item()) == 7
    assert int(dense[0, 0, 0, 0].item()) == 0
    assert int(dense[1, 0, 0, 0].item()) == 0
    assert int(dense[2].sum().item()) == 0
    assert int(dense.sum().item()) == 8


@pytest.mark.slow
@pytest.mark.parametrize("min_batch_size", [0, 2])
def test_eval_server_record_idle_includes_idle_wait_sleep(min_batch_size: int) -> None:
    """record_idle measures the full idle interval including _idle_wait() sleep."""
    from train.profile_stats import IDLE

    ctx = mp.get_context("spawn")
    shared_bufs = SharedEvalBuffers(
        RSS_GAME,
        num_workers=1,
        batch_size=1,
        num_players=NUM_PLAYERS,
        input_spec=V2_SPEC,
    )
    shared_bufs.init_bitmap([(0, 1)], ctx)
    server = EvaluationServer(
        SyncValueModel(),
        torch.device("cpu"),
        shared_bufs,
        profile=True,
        mp_context=ctx,
        no_compile=True,
        min_batch_size=min_batch_size,
    )
    try:
        server.start()
        assert server.wait_ready(timeout=15.0)
        server.reset_profile_stats()
        sleep(0.15)
        snap = server.get_profile_stats()
        assert snap is not None
        assert snap.idle_polls >= 1
        assert snap.idle_secs >= 0.08
        assert snap.stage_secs[IDLE] >= 0.08
    finally:
        server.stop()


def test_select_launch_groups_retains_sub_floor_tail_unless_flushing() -> None:
    cnts = np.array([8, 8, 2], dtype=np.int32)
    launch, tail = _select_launch_groups(
        cnts,
        n_req=3,
        actual_launch_cap=16,
        min_batch_size=8,
        flush_tail=False,
    )
    assert launch == [RequestBatchGroup(start=0, end=2, actual_n=16)]
    assert tail == RequestBatchGroup(start=2, end=3, actual_n=2)

    # Timeout flush launches every group without retaining anything.
    flush_groups, flush_tail = _select_launch_groups(
        cnts,
        n_req=3,
        actual_launch_cap=16,
        min_batch_size=8,
        flush_tail=True,
    )
    assert flush_groups == [
        RequestBatchGroup(start=0, end=2, actual_n=16),
        RequestBatchGroup(start=2, end=3, actual_n=2),
    ]
    assert flush_tail is None

    # A tail meeting min_batch_size launches immediately.
    full_tail = np.array([8, 8, 8], dtype=np.int32)
    launch_full, tail_full = _select_launch_groups(
        full_tail,
        n_req=3,
        actual_launch_cap=16,
        min_batch_size=8,
        flush_tail=False,
    )
    assert launch_full == [
        RequestBatchGroup(start=0, end=2, actual_n=16),
        RequestBatchGroup(start=2, end=3, actual_n=8),
    ]
    assert tail_full is None

    # A single group never gets deferred.
    single = np.array([8, 2], dtype=np.int32)
    launch_single, tail_single = _select_launch_groups(
        single,
        n_req=2,
        actual_launch_cap=16,
        min_batch_size=8,
        flush_tail=False,
    )
    assert launch_single == [RequestBatchGroup(start=0, end=2, actual_n=10)]
    assert tail_single is None


@pytest.mark.slow
def test_eval_server_retains_tail_fragment_until_coalesced_or_timeout() -> None:
    """Draining 18 states with cap=16, min=8 launches 16 and retains the 2-state
    tail until more work coalesces it (or timeout flushes it)."""
    from mcts.mcts_core import worker_publish_request

    ctx = mp.get_context("spawn")
    shared_bufs = SharedEvalBuffers(
        RSS_GAME,
        num_workers=4,
        batch_size=8,
        num_players=NUM_PLAYERS,
        input_spec=V2_SPEC,
    )
    shared_bufs.init_bitmap([(0, 4)], ctx)
    server = EvaluationServer(
        SyncValueModel(),
        torch.device("cpu"),
        shared_bufs,
        profile=True,
        mp_context=ctx,
        no_compile=True,
        min_batch_size=8,
        min_batch_timeout_ms=250.0,
        batch_shape_mode="bucketed",
        max_batch_size=16,
    )
    submitted_masks, sig_counts = shared_bufs.get_bitmap_arrays()
    assert shared_bufs.worker_done_events is not None
    assert shared_bufs.server_events is not None
    done_events = shared_bufs.worker_done_events
    server_event = shared_bufs.server_events[0]

    # Give every worker slot a valid legal mask bit so softmax stays finite.
    for w in range(4):
        shared_bufs.get_input_legal_mask_np(w)[:, 0] = 1

    try:
        server.start()
        assert server.wait_ready(timeout=15.0)
        server.reset_profile_stats()

        # Publish workers 0 (8), 1 (8), 2 (2) atomically before waking the server
        # so the server drains all 18 states together.
        for w, cnt in ((0, 8), (1, 8), (2, 2)):
            done_events[w].clear()
            worker_publish_request(
                submitted_masks, sig_counts, w, 0, w, cnt, shared_bufs._num_words,
            )
        server_event.set()

        # Workers 0 and 1 (16 states) must finish immediately; worker 2 (2 states)
        # must be retained in the accumulator rather than flushed immediately.
        assert done_events[0].wait(timeout=5.0)
        assert done_events[1].wait(timeout=5.0)
        assert not done_events[2].is_set()
        assert not done_events[3].is_set()

        # Now worker 3 publishes 6 states: 2 + 6 = 8 >= min_batch_size -> both
        # workers 2 and 3 launch together in a single 8-state batch.
        done_events[3].clear()
        worker_publish_request(
            submitted_masks, sig_counts, 3, 0, 3, 6, shared_bufs._num_words,
        )
        server_event.set()
        assert done_events[2].wait(timeout=5.0)
        assert done_events[3].wait(timeout=5.0)

        snap = server.get_profile_stats()
        assert snap is not None
        assert snap.batch_count == 2
        assert snap.total_states == 24
        assert dict(snap.batch_size_hist) == {16: 1, 8: 1}

        # Anti-starvation: a lone sub-floor tail flushes once timeout expires.
        done_events[2].clear()
        started = perf_counter()
        worker_publish_request(
            submitted_masks, sig_counts, 2, 0, 2, 2, shared_bufs._num_words,
        )
        server_event.set()
        assert done_events[2].wait(timeout=5.0)
        elapsed = perf_counter() - started
        assert elapsed >= 0.15
    finally:
        server.stop()


@pytest.mark.slow
def test_eval_server_per_worker_done_events_targeted_and_concurrent() -> None:
    """Per-worker done events wake only served workers and complete concurrent
    multi-worker traffic with zero lost wakeups."""
    ctx = mp.get_context("spawn")
    num_workers = 8
    shared_bufs = SharedEvalBuffers(
        RSS_GAME,
        num_workers=num_workers,
        batch_size=2,
        num_players=NUM_PLAYERS,
        input_spec=V2_SPEC,
    )
    shared_bufs.init_bitmap([(0, num_workers)], ctx)
    model = SyncValueModel()
    with torch.no_grad():
        model.values.copy_(torch.tensor([0.1, 0.2, -0.3]))
    server = EvaluationServer(
        model,
        torch.device("cpu"),
        shared_bufs,
        mp_context=ctx,
        no_compile=True,
    )
    state = GameState(NUM_PLAYERS)
    state.initialize_game(NUM_PLAYERS, seed=7)
    legal_mask = np.zeros((1, U_DIM), dtype=np.uint8)
    legal_mask[0, 0] = 1
    assert shared_bufs.worker_done_events is not None

    try:
        server.start()
        assert server.wait_ready(timeout=15.0)

        # Targeted wakeup check: serving worker 0 sets only event 0.
        for ev in shared_bufs.worker_done_events:
            ev.clear()
        ev0 = RemoteEvaluator(RSS_GAME, NUM_PLAYERS, shared_bufs, worker_idx=0)
        _priors, values = ev0.evaluate_leaves([state._array], legal_mask)
        np.testing.assert_allclose(values, np.array([[0.1, 0.2, -0.3]], dtype=np.float32))
        assert shared_bufs.worker_done_events[0].is_set()
        for w in range(1, num_workers):
            assert not shared_bufs.worker_done_events[w].is_set()

        # Concurrent multi-worker stress: 8 workers × 20 back-to-back evals.
        errors: list[BaseException] = []

        def _worker_loop(widx: int) -> None:
            try:
                ev = RemoteEvaluator(RSS_GAME, NUM_PLAYERS, shared_bufs, worker_idx=widx)
                for _ in range(20):
                    _p, vals = ev.evaluate_leaves([state._array], legal_mask)
                    np.testing.assert_allclose(
                        vals, np.array([[0.1, 0.2, -0.3]], dtype=np.float32),
                    )
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        threads = [
            threading.Thread(target=_worker_loop, args=(w,))
            for w in range(num_workers)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)
            assert not t.is_alive()
        assert not errors
    finally:
        server.stop()


@pytest.mark.slow
def test_sync_eval_servers_pushes_cpu_snapshot_for_cpu_replicas() -> None:
    """CPU eval servers do not share CUDA IPC and must receive CPU snapshots."""
    model = SyncValueModel()
    server, shared_bufs = _cpu_server(model)
    assert not server.shares_cuda_ipc_with(model)
    state = GameState(NUM_PLAYERS)
    state.initialize_game(NUM_PLAYERS, seed=123)
    legal_mask = np.zeros((1, U_DIM), dtype=np.uint8)
    legal_mask[0, 0] = 1

    try:
        server.start()
        assert server.wait_ready(timeout=15.0)
        evaluator = RemoteEvaluator(RSS_GAME, NUM_PLAYERS, shared_bufs, worker_idx=0)
        with torch.no_grad():
            model.values.copy_(torch.tensor([0.5, -0.25, 0.75]))
        _sync_eval_servers([server], model, timeout=15.0)
        _priors, values = evaluator.evaluate_leaves([state._array], legal_mask)
        np.testing.assert_allclose(
            values, np.array([[0.5, -0.25, 0.75]], dtype=np.float32),
        )
    finally:
        server.stop()


@pytest.mark.gpu
def test_sync_eval_servers_skips_cpu_snapshot_for_same_device_cuda_ipc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-device CUDA eval servers observe in-place updates via CUDA IPC
    without pushing a CPU state-dict snapshot."""
    ctx = torch.multiprocessing.get_context("spawn")
    device = torch.device("cuda")
    model = SyncValueModel().to(device)
    shared_bufs = SharedEvalBuffers(
        RSS_GAME,
        num_workers=1,
        batch_size=1,
        num_players=NUM_PLAYERS,
        input_spec=V2_SPEC,
    )
    shared_bufs.init_bitmap([(0, 1)], ctx)
    server = EvaluationServer(
        model,
        device,
        shared_bufs,
        mp_context=ctx,
        no_compile=True,
    )
    assert server.shares_cuda_ipc_with(model)

    def _forbid_sync_weights(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("same-device CUDA-IPC server should skip CPU snapshot sync")

    monkeypatch.setattr(server, "sync_weights", _forbid_sync_weights)

    state = GameState(NUM_PLAYERS)
    state.initialize_game(NUM_PLAYERS, seed=123)
    legal_mask = np.zeros((1, U_DIM), dtype=np.uint8)
    legal_mask[0, 0] = 1

    try:
        server.start()
        assert server.wait_ready(timeout=30.0)
        evaluator = RemoteEvaluator(RSS_GAME, NUM_PLAYERS, shared_bufs, worker_idx=0)

        _priors, values = evaluator.evaluate_leaves([state._array], legal_mask)
        np.testing.assert_allclose(
            values, np.zeros((1, NUM_PLAYERS), dtype=np.float32),
        )

        # In-place update (matching optimizer.step()) on the trainer's GPU model.
        with torch.no_grad():
            model.values.copy_(torch.tensor([0.3, -0.6, 0.9], device=device))
        _sync_eval_servers([server], model, timeout=15.0)

        _priors, values = evaluator.evaluate_leaves([state._array], legal_mask)
        np.testing.assert_allclose(
            values, np.array([[0.3, -0.6, 0.9]], dtype=np.float32), atol=1e-6,
        )
    finally:
        server.stop()
