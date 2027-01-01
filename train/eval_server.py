"""Centralized NN evaluation server for multi-process self-play.

Each EvaluationServer runs as a separate process with its own Python GIL,
eliminating GIL contention that limited throughput when servers were threads.
The model's GPU parameter tensors are shared zero-copy via CUDA IPC
(torch.multiprocessing) when an eval server stays on the trainer's device.
Eval servers on other devices keep local replicas and reload a CPU weight
snapshot after each training phase.

Communication uses shared memory (torch tensors with share_memory_()):

  Worker → Server (inputs)
      states      : float16 (W, B, num_tokens, token_dim), or a packed
                    layout's (W, B, input_size)
      legal_mask  : uint8   (W, B, unified_dim)  — 1=legal slot
      relation_coords
                 : uint8   (W, B, max_relation_edges, 4); none for a packed
                    layout (relation format ``"none"``)
                    — sparse (relation_id, query_token, key_token, value) records.
                    The model builds per-layer attention bias directly from
                    these sparse coordinates. For a flat game
                    (``Game.relation_format``) the server flattens them on the
                    CPU as it gathers a batch, reading each state's records up
                    to its zero tail (``mcts_core.gather_flat_relations``), so
                    the GPU receives no padded records: only real ones, rounded
                    up to a launch shape with value-0 rows in bucketed mode.
                    A packed layout (1889's layout 3) sends one vector a state
                    and nothing else: the forward is ``(inputs, legal_mask)``,
                    and launches bucket by batch size alone.

  Server → Worker (outputs — dense over unified slots, softmaxed on GPU)
      priors  : float32 (W, B, unified_dim)  — legal slots sum to 1
      values  : float32 (W, B, num_players) — canonical player order

Dimensions come from the game's adapter (``games.Game``) and its policy
layout. Transformer token buffers are fp16 on the wire (half the shm + pinned
+ H→D bytes of the old fp32 path). The game's ``fill_tokens`` still fills fp32, and
the worker casts into fp16 once at the shm boundary (one vectorized numpy
astype per eval request). Under CUDA autocast (``eval_dtype``) the model
takes the fp16 tokens as they are; otherwise (no ``eval_dtype``, or a CPU
server) the server copies them into an fp32 device buffer, because the
token models' fp32 weights do not cast their inputs. A packed layout's model
casts its input to fp32 itself, so its device buffer stays fp16 in every
mode. All token feature values sit in [-1, ~3] post-normalization, so fp16
round-trip error is <1e-3 absolute (see scratchpad/fp16_token_precision.py).

The unified policy tensor (width ``unified_dim``) is the wire format.
Workers build a dense legal-mask (via the same ``build_action_lut`` mapping
the model uses) from the phase-local action ids they already enumerated for
MCTS, then ship the mask rather than the sparse (phase_id, action_ids,
n_legals) triple. The server feeds the mask straight into the model's
forward, which masks-then-softmaxes on-device; the returned row is a proper
distribution over legal slots (illegal slots carry near-zero mass from
softmax of -1e9). Workers gather the per-leaf legal prior slice out of
that dense row using the same LUT, without any softmax on the worker side.

Wins vs the old sparse IPC protocol (1024-wide sparse action buffers):
  * inbound action_ids/n_legals/phase_ids collapses to a
    unified_dim-wide uint8 mask.
  * outbound priors (1024 f32 = 4096 B/state) shrinks to
    unified_dim f32 values.
  * on-GPU per-phase gather and n_legals scan drop out of the model
    forward — torch.compile sees a fully static (B, unified_dim)
    policy path.

**Signaling protocol:**

Request submission is lockfree via per-server uint64 bitmap *arrays*
(Cython atomics in mcts_core.pyx). Each server owns ``W = ceil(max
partition size / 64)`` uint64 words, with each word padded to its own
64-byte cache line to avoid false sharing at partition sizes > 64.
Workers atomically set their bit in the appropriate word via fetch-or
(release); the server atomically exchanges each word to zero (acquire)
to claim all pending work in O(W + k ready). A per-server mp.Event
doorbell wakes idle servers. Done-notification uses a per-worker
mp.Event plus a shared-memory int64 ``result_gen`` counter: the scatter
thread (off the main GPU-launch critical path) increments
``result_gen[widx]`` and sets ``worker_done_events[widx]`` only for the
workers in that completed batch, avoiding shared-condition lock
contention and spurious wakeups across idle workers in the partition.

**Multi-server concurrency:**

Each EvaluationServer owns a static partition of workers [worker_start,
worker_end) and only scans its partition's bitmap. Each server process
has its own GIL, CUDA context, and default stream, so multiple servers
truly overlap. Gather/scatter between per-worker slots and contiguous
inference buffers uses Cython nogil memcpy (no per-worker Python loop).

Workers do zero torch operations on the hot path — pure numpy writes
into the shared input buffers, a single bitmap publish + Event wait,
then numpy reads of the already-softmaxed sparse priors and canonical values.

RemoteEvaluator is the worker-side proxy that implements the same
``evaluate`` / ``evaluate_leaves`` / ``evaluate_terminal`` interface as
NNEvaluator, writing to shared memory instead of serializing over pipes.
"""

from __future__ import annotations

import queue as _queue
import signal
import threading
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch._dynamo.decorators import mark_unbacked

from games import RELATION_RECORD_WIDTH
from mcts.evaluator import BaseEvaluator
from nn.model_contract import (
    FLAT_RELATION_RECORD_WIDTH,
    ModelInputSpec,
    input_spec_for,
    normalize_model_type,
    optional_inputs,
)
from train.profile_stats import (
    BUILD,
    FORWARD,
    GATHER,
    IDLE,
    SCATTER,
    EvalClientStats,
    EvalServerStats,
)

if TYPE_CHECKING:
    from games import Game

# Seconds between server liveness checks while the parent waits on a server.
_LIVENESS_POLL_SECS = 1.0

# The smallest K of a bucketed launch's B × K flat rows.
_MIN_FLAT_ROWS_PER_STATE = 256


@dataclass(frozen=True)
class RequestBatchGroup:
    start: int
    end: int
    actual_n: int


def _next_power_of_two(n: int) -> int:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return 1 << (n - 1).bit_length()


def _resolve_actual_launch_cap(
    *,
    max_batch: int,
    batch_shape_mode: str,
    max_batch_size: int,
) -> int:
    if batch_shape_mode == "bucketed" and max_batch_size > 0:
        return max_batch_size
    return max_batch


def _resolve_max_launch_batch_size(
    *,
    max_batch: int,
    batch_shape_mode: str,
    max_batch_size: int,
) -> int:
    actual_launch_cap = _resolve_actual_launch_cap(
        max_batch=max_batch,
        batch_shape_mode=batch_shape_mode,
        max_batch_size=max_batch_size,
    )
    if batch_shape_mode == "bucketed":
        return _next_power_of_two(actual_launch_cap)
    return actual_launch_cap


def _resolve_launch_batch_size(*, actual_n: int, batch_shape_mode: str) -> int:
    if batch_shape_mode == "bucketed":
        return _next_power_of_two(actual_n)
    return actual_n


def _resolve_flat_launch_rows(
    *, real_rows: int, launch_n: int, batch_shape_mode: str,
) -> int:
    """Flat rows a launch ships for its ``real_rows`` records.

    Dynamic mode ships them as they are. Bucketed mode, where CUDA graphs need
    the small repeated set of shapes ``train/gpu/nvidia.py`` assumes, ships
    B × K rows, for the smallest power of two K from
    ``_MIN_FLAT_ROWS_PER_STATE`` that holds them.
    """
    if batch_shape_mode != "bucketed":
        return real_rows
    rows_per_state = max(-(-real_rows // launch_n), _MIN_FLAT_ROWS_PER_STATE)
    return launch_n * _next_power_of_two(rows_per_state)


def _flat_filler_rows(rows: int, edges: int, num_tokens: int) -> np.ndarray:
    """``rows`` value-0 flat records, which the model gives no weight.

    A launch pads with a prefix of these. Each state takes ``edges`` rows in
    turn, so a launch of B states, which pads with at most B × ``edges``, names
    only its own states. Within a state each row has a cell of its own, so
    padding piles nothing onto one cell of the scatter.
    """
    index = np.arange(rows)
    in_state = index % edges
    filler = np.zeros((rows, FLAT_RELATION_RECORD_WIDTH), dtype=np.int16)
    filler[:, 0] = index // edges
    filler[:, 2] = in_state % num_tokens
    filler[:, 3] = in_state // num_tokens % num_tokens
    return filler


def _partition_request_groups(
    cnts: np.ndarray,
    *,
    n_req: int,
    actual_launch_cap: int,
) -> list[RequestBatchGroup]:
    if actual_launch_cap < 1:
        raise ValueError(
            f"actual_launch_cap must be >= 1, got {actual_launch_cap}"
        )
    groups: list[RequestBatchGroup] = []
    start = 0
    actual_n = 0
    for idx in range(n_req):
        cnt = int(cnts[idx])
        if cnt < 0:
            raise ValueError(f"request count must be >= 0, got {cnt}")
        if cnt > actual_launch_cap:
            raise ValueError(
                f"request count {cnt} exceeds actual_launch_cap {actual_launch_cap}"
            )
        if actual_n > 0 and actual_n + cnt > actual_launch_cap:
            groups.append(RequestBatchGroup(start=start, end=idx, actual_n=actual_n))
            start = idx
            actual_n = 0
        actual_n += cnt
    if actual_n > 0:
        groups.append(RequestBatchGroup(start=start, end=n_req, actual_n=actual_n))
    return groups


def _select_launch_groups(
    cnts: np.ndarray,
    *,
    n_req: int,
    actual_launch_cap: int,
    min_batch_size: int,
    flush_tail: bool = False,
) -> tuple[list[RequestBatchGroup], RequestBatchGroup | None]:
    """Partition requests into launch groups, optionally retaining a tiny tail.

    When ``min_batch_size > 0`` and ``not flush_tail``, if partitioning splits
    accumulated requests into multiple groups and the final group has fewer
    than ``min_batch_size`` states, return ``(groups[:-1], groups[-1])`` so the
    caller launches the full prefix groups and retains the sub-floor tail in
    its accumulator for the next drain or timeout flush.
    """
    groups = _partition_request_groups(
        cnts,
        n_req=n_req,
        actual_launch_cap=actual_launch_cap,
    )
    if (
        not flush_tail
        and min_batch_size > 0
        and len(groups) > 1
        and groups[-1].actual_n < min_batch_size
    ):
        return groups[:-1], groups[-1]
    return groups, None


def _canonical_device(device: torch.device) -> torch.device:
    """Resolve an unindexed ``cuda`` device to its concrete device index."""
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _cuda_ipc_state_ptrs(
    model: torch.nn.Module,
    server_device: torch.device,
) -> dict[str, int] | None:
    """Snapshot state-dict data pointers if ``model`` shares CUDA IPC storage
    with an eval server on ``server_device``.

    Returns ``None`` for CPU servers, empty state dicts, or models whose
    state-dict tensors live on a different device than ``server_device``.
    """
    if server_device.type != "cuda":
        return None
    target = _canonical_device(server_device)
    base_model = getattr(model, "_orig_mod", model)
    state = base_model.state_dict()
    if not state:
        return None
    ptrs: dict[str, int] = {}
    for name, tensor in state.items():
        if tensor.device.type != "cuda" or _canonical_device(tensor.device) != target:
            return None
        ptrs[name] = tensor.data_ptr()
    return ptrs


class SharedEvalBuffers:
    """Pre-allocated shared memory for zero-copy worker <-> server communication.

    All tensors are created once in the main process via ``share_memory_()``
    and picked up by worker/server processes after fork/spawn. Workers write
    into their own row of each per-worker tensor; the server reads those rows,
    runs inference, and writes already-softmaxed dense priors + model value
    outputs back into the same per-worker slot.

    Inputs (worker → server):
        states      (W, B, num_tokens, token_dim)       float16
                    or a packed layout's (W, B, input_size)
        legal_mask  (W, B, unified_dim)                 uint8 (1=legal slot)
        relation_coords
                    (W, B, max_relation_edges, 4)
                    uint8 sparse relation records with raw values; None for
                    a packed layout (``relation_format`` ``"none"``)

    Outputs (server → worker):
        priors  (W, B, unified_dim)  float32  (softmaxed over legal slots)
        values  (W, B, num_players)  float32 (canonical player order)

    The dense unified representation carries legality via a per-slot mask
    — no sparse action-id buffer appears in any shape here. Shared-mem
    output footprint is ``workers × batch × unified_dim × 4`` bytes.

    Sizes come from ``game``. The buffers keep its policy layout, which
    pickles, but not the game itself: each process builds its own.
    """

    def __init__(
        self,
        game: Game,
        num_workers: int,
        batch_size: int,
        num_players: int,
        input_spec: ModelInputSpec,
    ) -> None:
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.num_players = num_players
        self.policy = game.policy
        self.unified_dim = game.policy.unified_dim
        model_kind = normalize_model_type(input_spec.model_type)
        if input_spec.game != game.name:
            raise ValueError(
                f"input_spec game ({input_spec.game!r}) does not "
                f"match the buffers' game ({game.name!r})"
            )
        if int(input_spec.num_players) != num_players:
            raise ValueError(
                f"input_spec num_players ({input_spec.num_players}) does not "
                f"match num_players ({num_players})"
            )
        if int(input_spec.policy_dim) != self.unified_dim:
            raise ValueError(
                f"input_spec policy_dim ({input_spec.policy_dim}) does not "
                f"match the game's unified policy dim ({self.unified_dim})"
            )
        if int(input_spec.value_dim) != num_players:
            raise ValueError(
                f"input_spec value_dim ({input_spec.value_dim}) does not "
                f"match num_players ({num_players})"
            )
        self.model_type = model_kind.value
        self.num_tokens = int(input_spec.num_tokens)
        self.token_dim = int(input_spec.token_dim)
        self.input_size = int(input_spec.input_size)
        self.layout_version = input_spec.layout_version
        self.fill_options = input_spec.fill_options
        # A state's input: (num_tokens, token_dim), or a packed (input_size,).
        self.input_shape = input_spec.input_shape

        expected = input_spec_for(game, num_players, self.layout_version, self.model_type, **optional_inputs(input_spec))
        if input_spec.packed or expected.packed:
            if self.input_shape != expected.input_shape:
                raise ValueError(
                    f"Transformer input shape {self.input_shape} does not match "
                    f"layout {self.layout_version}'s {expected.input_shape} at {num_players} players"
                )
        elif self.num_tokens != expected.num_tokens:
            raise ValueError(
                f"Transformer num_tokens ({self.num_tokens}) does not "
                f"match game.num_tokens({num_players}) ({expected.num_tokens})"
            )
        elif self.token_dim != expected.token_dim:
            raise ValueError(
                f"Transformer token_dim ({self.token_dim}) does not "
                f"match layout {self.layout_version} width ({expected.token_dim})"
            )

        # "dense", "flat", or a packed layout's "none".
        self.relation_format = game.relation_format_of(self.layout_version)
        self.num_relations = game.num_relations
        self.max_relation_edges = game.max_relation_edges
        self.relation_coord_width = RELATION_RECORD_WIDTH

        # --- Inputs (worker → server) ---
        # fp16 on the wire halves shared-memory and transfer volume. Cython
        # fills fp32 scratch and the worker casts once at the boundary.
        self._states = torch.zeros(
            num_workers, batch_size, *self.input_shape,
            dtype=torch.float16,
        ).share_memory_()
        self._legal_mask = torch.zeros(
            num_workers, batch_size, self.unified_dim, dtype=torch.uint8,
        ).share_memory_()
        # Sparse Graphormer-style directed relation coordinates. The eval
        # model consumes these directly and builds dense SDPA bias tensors.
        self._relation_coords: torch.Tensor | None = (
            None if self.relation_format == "none"
            else torch.zeros(
                num_workers, batch_size,
                self.max_relation_edges, self.relation_coord_width,
                dtype=torch.uint8,
            ).share_memory_()
        )

        # --- Outputs (server → worker) ---
        # Dense priors over unified slots, already masked + softmaxed on the
        # GPU inside the server's autocast region. Illegal slots carry near-
        # zero mass (softmax of -1e9). Callers use the same ``action_lut``
        # that built the mask to gather the per-leaf legal prior slice.
        self._priors = torch.zeros(
            num_workers, batch_size, self.unified_dim, dtype=torch.float32,
        ).share_memory_()
        self._values = torch.zeros(
            num_workers, batch_size, num_players, dtype=torch.float32,
        ).share_memory_()

        # Per-worker state counts (how many states in current request).
        self._counts = torch.zeros(num_workers, dtype=torch.int32).share_memory_()

        # Monotonic per-worker completion counter (server → worker).
        # Incremented by the server after scattering outputs into shared
        # memory and before signaling ``worker_done_events[widx]``; checked
        # by the owning worker to guard against spurious Event wakeups.
        self._result_gen = torch.zeros(num_workers, dtype=torch.int64).share_memory_()

        # Bitmap signaling and events — initialized lazily via init_bitmap().
        self._submitted_masks: torch.Tensor | None = None
        self._num_words: int = 0
        self._worker_to_server: np.ndarray | None = None
        self._worker_to_local_idx: np.ndarray | None = None
        self.server_events: list[Any] | None = None
        self.worker_done_events: list[Any] | None = None

    # ------------------------------------------------------------------
    # Per-worker input accessors. Numpy views are created on-demand
    # because they don't survive pickling across spawn boundaries.
    # ------------------------------------------------------------------

    def get_input_states_np(self, worker_idx: int) -> np.ndarray:
        """View into this worker's model-input slot.

        Shape is ``(batch, num_tokens, token_dim)``, or a packed layout's
        ``(batch, input_size)``, float16.
        """
        return self._states[worker_idx].numpy()

    def get_input_legal_mask_np(self, worker_idx: int) -> np.ndarray:
        """(batch, unified_dim) uint8 view into this worker's legal-mask slot."""
        return self._legal_mask[worker_idx].numpy()

    def get_input_relation_coords_np(self, worker_idx: int) -> np.ndarray:
        """(batch, max_relation_edges, 4) uint8 (relation, query, key, value)
        records. A packed layout has none."""
        assert self._relation_coords is not None, "a packed layout sends no relations"
        return self._relation_coords[worker_idx].numpy()

    # ------------------------------------------------------------------
    # Per-worker output accessors.
    # ------------------------------------------------------------------

    def get_output_priors_np(self, worker_idx: int) -> np.ndarray:
        """(batch, unified_dim) float32 view of this worker's prior output slot."""
        return self._priors[worker_idx].numpy()

    def get_output_values_np(self, worker_idx: int) -> np.ndarray:
        """(batch, num_players) float32 view of this worker's value output slot."""
        return self._values[worker_idx].numpy()

    def init_bitmap(
        self,
        partitions: list[tuple[int, int]],
        mp_context: Any = None,
    ) -> None:
        """Initialize bitmap signaling and per-worker/server events.

        Must be called before passing SharedEvalBuffers to server/worker
        processes.

        Args:
            partitions: List of (worker_start, worker_end) per eval server.
            mp_context: Multiprocessing context for Event creation.
        """
        import multiprocessing
        ctx = mp_context or multiprocessing
        num_servers = len(partitions)

        # Per-server submitted bitmap: W = ceil(max_partition / 64) uint64
        # words per server, each word padded to its own 64-byte cache line
        # (column 0 is the live word; columns 1..7 are dead padding). Without
        # the padding, multiple (server, word) pairs share a cache line and
        # every publish triggers cross-partition RFO traffic that scales with
        # total worker count. Layout: ``(num_servers * W, 8)``; word ``w`` of
        # server ``s`` lives at row ``s*W + w``.
        #
        # Stored as int64 because torch lacks uint64; reinterpreted on the
        # Cython side via ``.view(np.uint64)``.
        max_partition = max(we - ws for ws, we in partitions)
        W = (max_partition + 63) // 64
        self._num_words = W
        self._submitted_masks = torch.zeros(
            num_servers * W, 8, dtype=torch.int64,
        ).share_memory_()

        # Worker -> server and worker -> local_idx mappings
        w2s = np.zeros(self.num_workers, dtype=np.int32)
        w2l = np.zeros(self.num_workers, dtype=np.int32)
        for server_id, (ws, we) in enumerate(partitions):
            for w in range(ws, we):
                w2s[w] = server_id
                w2l[w] = w - ws
        self._worker_to_server = w2s
        self._worker_to_local_idx = w2l

        # Per-server doorbell events (wake idle servers on new work)
        self.server_events = [ctx.Event() for _ in range(num_servers)]
        # Per-worker done events (one mp.Event per worker slot). Each worker
        # sleeps only on its own event, and the scatter thread wakes only the
        # workers in the completed batch — avoiding shared-condition lock
        # contention and thundering-herd wakeups across the whole partition.
        self.worker_done_events = [ctx.Event() for _ in range(self.num_workers)]

    def get_bitmap_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (submitted_masks_uint64, counts_int32) numpy views.

        Creates views on-demand (numpy views don't survive spawn pickling).
        ``submitted_masks`` is 2-D ``(num_servers * W, 8)`` uint64; the
        Cython helpers take the 2-D memoryview directly. Callers thread
        ``self._num_words`` through to the Cython publish/drain/peek calls.
        """
        assert self._submitted_masks is not None
        return self._submitted_masks.numpy().view(np.uint64), self._counts.numpy()

    def get_worker_mapping(self, worker_idx: int) -> tuple[int, int]:
        """Return (server_id, local_idx) for a given worker."""
        assert self._worker_to_server is not None
        assert self._worker_to_local_idx is not None
        return int(self._worker_to_server[worker_idx]), int(self._worker_to_local_idx[worker_idx])

    def get_result_gen_np(self) -> np.ndarray:
        """int64 (num_workers,) view of the shared per-worker completion counters.

        Numpy views over shared-memory torch tensors don't survive spawn
        pickling, so each process must call this for its own view.
        """
        return self._result_gen.numpy()


def _warmup_compiled_model(
    model: torch.nn.Module,
    shared_bufs: SharedEvalBuffers,
    device: torch.device,
    *,
    batch_shape_mode: str,
    max_launch_batch: int,
    autocast_dtype: torch.dtype | None,
    input_dtype: torch.dtype,
) -> None:
    """Trace a compiled model at the launch shapes the serve loop will use.

    A packed layout's calls are ``(inputs, legal_mask)``, with no relations to
    shape: bucketed, each power of two traces as the serve loop launches it,
    and the second batch makes the batch dimension dynamic for the rest.
    """
    num_tokens = shared_bufs.num_tokens
    u_dim = shared_bufs.unified_dim
    policy = shared_bufs.policy
    lut = policy.build_action_lut()
    relation_format = shared_bufs.relation_format
    flat_relations = relation_format == "flat"
    packed = relation_format == "none"
    if batch_shape_mode == "dynamic":
        # Warm up with the EXACT call signature the hot path uses —
        # (states, legal_mask, relations), or a packed layout's
        # (inputs, legal_mask). Dynamic-shape strategy (see
        # ``train/gpu/{amd,nvidia}.py`` for why we dropped global
        # ``dynamic=True``): the batch dim gets ``mark_unbacked`` so the
        # single compiled graph handles all batch sizes 1..max_batch, and
        # in particular sizes 0 and 1 don't get framework-level specialized.
        warmup_batches = [policy.num_phases]
    else:
        warmup_batches = []
        warmup_n = 1
        while warmup_n <= max_launch_batch:
            warmup_batches.append(warmup_n)
            warmup_n <<= 1
    with torch.inference_mode(), torch.autocast(
        device.type,
        dtype=autocast_dtype,
        enabled=autocast_dtype is not None,
        # Match the hot-path persistent context (see ``cache_enabled``
        # rationale below). Dynamo guards on the full autocast state,
        # including ``cache_enabled``; a mismatch between warmup and
        # hot path triggers a one-shot recompile on the first serve.
        cache_enabled=False,
    ):
        for warmup_n in warmup_batches:
            # The serve loop allocates its tensors outside inference mode, and
            # Dynamo guards on the dispatch keys that mode sets, so a flat
            # game's warmup and a packed layout's do too: inference tensors
            # would cost a recompile at the first launch.
            with torch.inference_mode(relation_format == "dense"):
                # A packed model clamps the codes it looks up, so random
                # inputs are safe to trace with.
                dummy_s = torch.randn(
                    warmup_n, *shared_bufs.input_shape, device=device,
                    dtype=input_dtype,
                )
                # A flat game's N differs across launches in both batch-shape
                # modes, so its records get ``mark_unbacked`` below: filler
                # rows in a launch's shape, with N past 1 so that it stays
                # unspecialized. Each mode's graph takes every N from here;
                # Inductor records a shape's CUDA graph in the serve loop.
                dummy_rel = (
                    None
                    if packed
                    else torch.from_numpy(_flat_filler_rows(
                        _resolve_flat_launch_rows(
                            real_rows=2 * warmup_n, launch_n=warmup_n,
                            batch_shape_mode=batch_shape_mode,
                        ),
                        shared_bufs.max_relation_edges, num_tokens,
                    )).to(device)
                    if flat_relations
                    else torch.zeros(
                        warmup_n, shared_bufs.max_relation_edges,
                        shared_bufs.relation_coord_width,
                        dtype=torch.uint8, device=device,
                    )
                )
                # Build one legal mask per phase so every phase's slots get
                # exercised at least once during compilation.
                dummy_mask = torch.zeros(
                    warmup_n, u_dim, dtype=torch.bool, device=device,
                )
                for i in range(warmup_n):
                    phase_id = i % policy.num_phases
                    n = policy.phase_sizes[phase_id]
                    dummy_mask[i, lut[phase_id, :n].to(device)] = True
            inputs = (dummy_s, dummy_mask) if dummy_rel is None else (dummy_s, dummy_mask, dummy_rel)
            if batch_shape_mode == "dynamic":
                for _t in inputs:
                    mark_unbacked(_t, 0)
            elif dummy_rel is not None and flat_relations:
                mark_unbacked(dummy_rel, 0)
            model(*inputs)
            del dummy_s, dummy_mask, dummy_rel, inputs


def _eval_server_main(
    model: torch.nn.Module,
    device: torch.device,
    shared_bufs: SharedEvalBuffers,
    stop_event: Any,
    ready_event: Any,
    stats_report_event: Any,
    stats_queue: Any,
    weight_sync_event: Any,
    weight_sync_done_event: Any,
    weight_sync_queue: Any,
    *,
    server_id: int,
    worker_start: int,
    worker_end: int,
    no_compile: bool,
    compile_kwargs: dict[str, Any] | None = None,
    gpu_vendor: str = "cpu",
    min_batch_size: int = 0,
    min_batch_timeout_ms: float = 10.0,
    batch_shape_mode: str = "dynamic",
    max_batch_size: int = 0,
    eval_dtype: str | None = None,
) -> None:
    """Eval server process entry point.

    Runs batched GPU inference in a loop, scanning shared-memory flags for
    requests from its assigned worker partition [worker_start, worker_end).
    Each process has its own GIL and CUDA default stream, so multiple
    servers truly overlap.
    """
    # Main drives shutdown via stop_event; Ctrl-C SIGINT would otherwise
    # interrupt GPU inference or the scatter thread's Condition notify and
    # leave the worker-side lock in an inconsistent state.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        _eval_server_serve(
            model, device, shared_bufs,
            stop_event, ready_event, stats_report_event, stats_queue,
            weight_sync_event, weight_sync_done_event, weight_sync_queue,
            server_id=server_id,
            worker_start=worker_start, worker_end=worker_end,
            no_compile=no_compile,
            compile_kwargs=compile_kwargs,
            gpu_vendor=gpu_vendor,
            min_batch_size=min_batch_size,
            min_batch_timeout_ms=min_batch_timeout_ms,
            batch_shape_mode=batch_shape_mode,
            max_batch_size=max_batch_size,
            eval_dtype=eval_dtype,
        )
    except Exception:
        import traceback
        traceback.print_exc()
        # A nonzero exit code tells the parent the server failed.
        raise SystemExit(1)


def _eval_server_serve(
    model: torch.nn.Module,
    device: torch.device,
    shared_bufs: SharedEvalBuffers,
    stop_event: Any,
    ready_event: Any,
    stats_report_event: Any,
    stats_queue: Any,
    weight_sync_event: Any,
    weight_sync_done_event: Any,
    weight_sync_queue: Any,
    *,
    server_id: int,
    worker_start: int,
    worker_end: int,
    no_compile: bool,
    compile_kwargs: dict[str, Any] | None = None,
    gpu_vendor: str = "cpu",
    min_batch_size: int = 0,
    min_batch_timeout_ms: float = 10.0,
    batch_shape_mode: str = "dynamic",
    max_batch_size: int = 0,
    eval_dtype: str | None = None,
) -> None:
    """Inner serve loop for an eval server process.

    Two scheduling modes based on min_batch_size:

    **Min-batch mode** (min_batch_size > 0): Accumulates drained requests
    until the sum of pending states reaches min_batch_size, then submits.
    If the accumulator is non-empty but below the floor, waits on the
    doorbell with ``min_batch_timeout_ms`` and flushes the partial batch
    on timeout (anti-starvation for epoch end / root eval). Any oversized
    drained work is partitioned into contiguous launch groups before
    gather/infer/scatter.

    **Greedy mode** (min_batch_size == 0): Drains all pending requests
    and submits immediately. Any oversized drain is still split into one
    or more contiguous launch groups before inference.
    """
    # Prevent OpenMP oversubscription (same as worker processes)
    torch.set_num_threads(1)

    use_cuda = device.type == "cuda"
    if use_cuda and device.index is not None:
        torch.cuda.set_device(device)

    model = model.to(device)
    model.eval()

    # Apply vendor-specific per-process GPU settings (TF32 for NVIDIA, etc.).
    if gpu_vendor != "cpu":
        from train.gpu import GpuConfig
        GpuConfig(vendor=gpu_vendor).apply_optimizations()

    # Autocast runs only on CUDA. Without it the token models' fp32 weights
    # need fp32 inputs, so the device token buffer upcasts the fp16 wire. A
    # packed layout's model casts its input itself: its buffer stays fp16.
    _dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    eval_autocast_dtype: torch.dtype | None = (
        _dtype_map.get(eval_dtype) if use_cuda and eval_dtype else None
    )
    relation_format = shared_bufs.relation_format
    packed = relation_format == "none"
    model_input_dtype = (
        torch.float16 if eval_autocast_dtype is not None or packed else torch.float32
    )

    partition_size = worker_end - worker_start
    max_batch = partition_size * shared_bufs.batch_size
    actual_launch_cap = _resolve_actual_launch_cap(
        max_batch=max_batch,
        batch_shape_mode=batch_shape_mode,
        max_batch_size=max_batch_size,
    )
    max_launch_batch = _resolve_max_launch_batch_size(
        max_batch=max_batch,
        batch_shape_mode=batch_shape_mode,
        max_batch_size=max_batch_size,
    )

    normalize_model_type(shared_bufs.model_type)
    num_tokens = shared_bufs.num_tokens
    u_dim = shared_bufs.unified_dim
    npl = shared_bufs.num_players

    # Optionally compile the model (per-process compilation).
    if not no_compile and use_cuda:
        ckw = compile_kwargs if compile_kwargs is not None else {}
        model = torch.compile(model, **ckw)  # type: ignore[assignment]
        model.eval()
        _warmup_compiled_model(
            model, shared_bufs, device,
            batch_shape_mode=batch_shape_mode,
            max_launch_batch=max_launch_batch,
            autocast_dtype=eval_autocast_dtype,
            input_dtype=model_input_dtype,
        )
        torch.cuda.synchronize()

    # Allocate pinned CPU buffers and GPU tensors in this process's CUDA context.
    alloc_batch = max_launch_batch

    # Ping-pong depth for pinned I/O buffers. While the GPU computes batch
    # N and the scatter thread reads slot N's pinned outputs, the main loop
    # writes slot N+1's pinned inputs. A single event per slot, recorded
    # after the D→H copies, covers both the input (H→D read of pin_s[slot])
    # and output (D→H write of pin_priors[slot]) halves.
    buf_depth = 2 if use_cuda else 1

    # --- Inputs: pinned CPU + GPU side ---
    # A state's tokens, or a packed layout's vector.
    input_shape = (alloc_batch, *shared_bufs.input_shape)
    input_flat_width = int(np.prod(shared_bufs.input_shape))
    input_dtype = torch.float16
    states_row_bytes = input_flat_width * 2  # fp16 == 2 bytes

    pin_s_list = [
        torch.empty(*input_shape, dtype=input_dtype, pin_memory=use_cuda)
        for _ in range(buf_depth)
    ]
    pin_s_np_list = [p.numpy() for p in pin_s_list]
    # Flat byte view for the dtype-agnostic Cython memcpy gather.
    pin_s_flat_bytes_list = [
        p.reshape(alloc_batch, input_flat_width).view(np.int8)
        for p in pin_s_np_list
    ]
    gpu_s = torch.empty(*input_shape, dtype=model_input_dtype, device=device)

    max_relation_edges = shared_bufs.max_relation_edges
    relation_coord_width = shared_bufs.relation_coord_width
    relation_coord_row_bytes = max_relation_edges * relation_coord_width
    flat_relations = relation_format == "flat"
    # A dense game ships its padded records, gathered here; a packed layout
    # ships no relations.
    dense_relations = relation_format == "dense"
    pin_rel_coord_list = [
        torch.empty(
            alloc_batch, max_relation_edges, relation_coord_width,
            dtype=torch.uint8, pin_memory=use_cuda,
        )
        for _ in range(buf_depth if dense_relations else 0)
    ]
    pin_rel_coord_flat_bytes_list = [
        p.numpy().reshape(alloc_batch, relation_coord_row_bytes).view(np.int8)
        for p in pin_rel_coord_list
    ]
    # A flat game ships flat rows, flattened straight out of shared memory:
    # room for a full batch's, of which a launch sends the first N.
    flat_rel_shape = (alloc_batch * max_relation_edges, FLAT_RELATION_RECORD_WIDTH)
    pin_rel_flat_list = [
        torch.empty(flat_rel_shape, dtype=torch.int16, pin_memory=use_cuda)
        for _ in range(buf_depth if flat_relations else 0)
    ]
    pin_rel_flat_np_list = [p.numpy() for p in pin_rel_flat_list]
    # What a bucketed launch rounds up with, memcpy'd in on the hot path.
    flat_filler = _flat_filler_rows(
        flat_rel_shape[0] if flat_relations and batch_shape_mode == "bucketed" else 0,
        max_relation_edges, num_tokens,
    )
    gpu_rel = (
        torch.empty(flat_rel_shape, dtype=torch.int16, device=device)
        if flat_relations
        else torch.empty(
            alloc_batch, max_relation_edges, relation_coord_width,
            dtype=torch.uint8, device=device,
        )
        if dense_relations
        else None
    )
    # Shared-memory mask gather stays uint8, but bucketed launches use a
    # preallocated bool tensor at the model call site so the GPU-visible
    # invocation shape is static apart from the chosen bucket size.
    pin_mask_list = [
        torch.empty(alloc_batch, u_dim, dtype=torch.uint8, pin_memory=use_cuda)
        for _ in range(buf_depth)
    ]
    pin_mask_np_list = [p.numpy() for p in pin_mask_list]
    gpu_mask = torch.zeros(alloc_batch, u_dim, dtype=torch.uint8, device=device)
    gpu_mask_bool = torch.zeros(alloc_batch, u_dim, dtype=torch.bool, device=device)

    # --- Outputs: pinned CPU + GPU side ---
    pin_priors_list = [
        torch.empty(
            alloc_batch, u_dim, dtype=torch.float32, pin_memory=use_cuda,
        )
        for _ in range(buf_depth)
    ]
    pin_priors_np_list = [p.numpy() for p in pin_priors_list]
    gpu_priors = torch.empty(
        alloc_batch, u_dim, dtype=torch.float32, device=device,
    )

    pin_val_list = [
        torch.empty(alloc_batch, npl, dtype=torch.float32, pin_memory=use_cuda)
        for _ in range(buf_depth)
    ]
    pin_val_np_list = [p.numpy() for p in pin_val_list]
    gpu_val = torch.empty(alloc_batch, npl, dtype=torch.float32, device=device)

    # Always kept; sent when the parent asks (``get_profile_stats``).
    stats = EvalServerStats()

    # Cython gather/scatter helpers (nogil memcpy, no per-worker Python loop).
    from mcts.mcts_core import (
        gather_flat_relations as _gather_flat_relations,
        gather_masks as _gather_masks,
        gather_states as _gather_states,
        scatter_results as _scatter_results,
        server_drain_bitmap as _drain,
        server_peek_bitmap as _peek,
    )
    # Contiguous views of the shared-memory tensors (views don't survive
    # pickling, so they're built per-process here).
    # Flatten token inputs and view them as bytes so the Cython gather is
    # dtype-agnostic (matching scatter_results).
    all_states_bytes = shared_bufs._states.numpy().reshape(
        shared_bufs.num_workers, shared_bufs.batch_size, input_flat_width,
    ).view(np.int8)
    # A flat game's records are read as records, each state's up to its tail.
    all_relation_coords_np = (
        None if shared_bufs._relation_coords is None else shared_bufs._relation_coords.numpy()
    )
    all_relation_coords_bytes = (
        None if all_relation_coords_np is None
        else all_relation_coords_np.reshape(
            shared_bufs.num_workers, shared_bufs.batch_size, relation_coord_row_bytes,
        ).view(np.int8)
    )
    all_masks_np = shared_bufs._legal_mask.numpy()
    all_priors_np = shared_bufs._priors.numpy()
    all_values_np = shared_bufs._values.numpy()
    priors_row_bytes = u_dim * 4  # f32 = 4 bytes per element

    # Bitmap and event handles
    submitted_masks, sig_counts = shared_bufs.get_bitmap_arrays()
    num_words = shared_bufs._num_words
    assert shared_bufs.worker_done_events is not None
    assert shared_bufs.server_events is not None
    worker_done_events = shared_bufs.worker_done_events
    result_gen_np = shared_bufs.get_result_gen_np()
    server_event = shared_bufs.server_events[server_id]

    # Pre-allocate request arrays (filled each drain, avoids per-batch alloc)
    _widx_buf = np.empty(partition_size, dtype=np.int32)
    _cnt_buf = np.empty(partition_size, dtype=np.int32)

    # --- Async-completion infrastructure ---------------------------------
    # The scatter thread takes the blocking cuda.synchronize() and the
    # per-worker done-event wakeups off the main serve loop's critical path
    # so they overlap with batch N+1's input prep and GPU launch.
    #
    # Slot ownership:
    #   main thread  — writes pin_*[slot] inputs, launches GPU work,
    #                  records a CUDA event after the D→H copies, hands
    #                  the slot off via _scatter_jobs.
    #   scatter thr  — event.synchronize() (releases GIL → main runs free),
    #                  reads pin_priors[slot]/pin_val[slot] into shared
    #                  memory, bumps result_gen and sets each completed
    #                  worker's done event, returns the slot via _free_slots.
    #
    # The single recorded event covers BOTH halves of the slot's lifetime:
    # the H→D copies must have completed (GPU copy engine finished reading
    # pin_s[slot]) before the model forward could run, and the D→H copies
    # must have completed before the event was visible. So by the time the
    # scatter thread wakes, pin_s[slot] is safe to overwrite AND
    # pin_priors[slot]/pin_val[slot] are fully populated.
    _free_slots: _queue.Queue[int] = _queue.Queue(maxsize=buf_depth)
    for _i in range(buf_depth):
        _free_slots.put(_i)
    # Sentinel `None` tells the scatter thread to exit.
    _scatter_jobs: _queue.Queue[Any] = _queue.Queue()
    # Serializes stats access between main (record_idle, copy+reset) and
    # scatter thread (record_batch).
    _stats_lock = threading.Lock()
    # When the GPU finished each slot's last launch, as its scatter saw it.
    _gpu_done = [0.0] * buf_depth

    def _scatter_worker() -> None:
        while True:
            job = _scatter_jobs.get()
            if job is None:
                return
            (event, slot, widx_copy, cnts_copy, n_req, actual_n, launch_n,
             start_ti) = job
            if event is not None:
                event.synchronize()
                _gpu_done[slot] = perf_counter()
            _scatter_results(
                pin_priors_np_list[slot].view(np.int8), pin_val_np_list[slot],
                all_priors_np.view(np.int8), all_values_np,
                widx_copy, cnts_copy, n_req, priors_row_bytes,
            )
            # Targeted per-worker wake: bump each completed worker's generation
            # counter, then set only its own Event (avoiding a shared-condition
            # thundering herd across all sleeping workers in the partition).
            for i in range(n_req):
                w = int(widx_copy[i])
                result_gen_np[w] += 1
                worker_done_events[w].set()
            with _stats_lock:
                stats.record_batch(actual_n, launch_n, perf_counter() - start_ti)
            _free_slots.put(slot)

    _scatter_thread = threading.Thread(
        target=_scatter_worker, name=f"eval-scatter-{server_id}", daemon=True,
    )
    _scatter_thread.start()

    # --- Shared helpers (closures over setup state) ---

    def _infer_and_scatter(widx: np.ndarray, cnts: np.ndarray,
                           n_req: int) -> int:
        """Gather inputs, launch GPU inference, hand off to scatter thread.

        Blocks on _free_slots.get() when all buf_depth slots are in flight;
        this is the backpressure that keeps the pipeline at depth
        ``buf_depth`` instead of letting the main loop run arbitrarily
        far ahead of the GPU.

        Args:
            widx: Worker indices array (length n_req). Copied before return.
            cnts: Per-worker state counts (length n_req). Copied before return.
            n_req: Number of workers in this batch.

        Returns:
            actual_n: Actual number of states processed.
        """
        # Acquire a free ping-pong slot. Blocks until the scatter thread
        # finishes processing an in-flight slot (the GPU sync happens
        # there, not here).
        slot = _free_slots.get()
        # The wait for a slot is on the GPU until it finished the slot's last
        # launch, then on that launch's scatter.
        stats.charge(FORWARD, until=_gpu_done[slot])
        stats.charge(SCATTER)

        pin_s_slot = pin_s_list[slot]
        pin_s_flat_bytes = pin_s_flat_bytes_list[slot]
        pin_mask_slot = pin_mask_list[slot]
        pin_mask_np = pin_mask_np_list[slot]
        pin_priors_slot = pin_priors_list[slot]
        pin_val_slot = pin_val_list[slot]

        # Gather model inputs + masks into the pinned buffers via Cython
        # memcpy. Inputs go through the byte-level fp16 token-row path.
        actual_n = _gather_states(
            pin_s_flat_bytes, all_states_bytes, widx, cnts, n_req,
            states_row_bytes,
        )
        # The relations' real rows: a flat game's records, as flat rows in
        # this slot's pinned buffer, each state's zero tail left in shared
        # memory; a dense game's padded records, a row per state; a packed
        # layout's none.
        real_rows = 0
        if flat_relations:
            real_rows = _gather_flat_relations(
                pin_rel_flat_np_list[slot], all_relation_coords_np,
                widx, cnts, n_req,
            )
        elif dense_relations:
            real_rows = _gather_states(
                pin_rel_coord_flat_bytes_list[slot], all_relation_coords_bytes,
                widx, cnts, n_req, relation_coord_row_bytes,
            )
            if real_rows != actual_n:
                raise AssertionError(
                    f"relation coord gather count {real_rows} "
                    f"!= state gather count {actual_n}"
                )
        _gather_masks(pin_mask_np, all_masks_np, widx, cnts, n_req)
        start_ti = stats.charge(GATHER)
        launch_n = _resolve_launch_batch_size(
            actual_n=actual_n,
            batch_shape_mode=batch_shape_mode,
        )

        # Snapshot widx/cnts — the caller reuses these arrays for the next
        # drain, so the scatter thread must work from its own copy.
        widx_copy = widx[:n_req].copy()
        cnts_copy = cnts[:n_req].copy()

        gpu_s_batch = gpu_s[:launch_n]
        gpu_s_batch[:actual_n].copy_(pin_s_slot[:actual_n], non_blocking=True)
        # A packed layout's one input is the batch's vectors.
        relation_rows = 0
        if flat_relations:
            assert gpu_rel is not None
            # A launch's scratch rows have no records. Its flat rows ship from
            # this slot's pinned buffer, which the next launch mustn't overwrite.
            relation_rows = _resolve_flat_launch_rows(
                real_rows=real_rows, launch_n=launch_n,
                batch_shape_mode=batch_shape_mode,
            )
            pin_rel_flat_np_list[slot][real_rows:relation_rows] = (
                flat_filler[:relation_rows - real_rows]
            )
            gpu_rel[:relation_rows].copy_(
                pin_rel_flat_list[slot][:relation_rows],
                non_blocking=True,
            )
        elif dense_relations:
            assert gpu_rel is not None
            relation_rows = launch_n
            gpu_rel[:actual_n].copy_(
                pin_rel_coord_list[slot][:actual_n],
                non_blocking=True,
            )
        gpu_mask[:actual_n].copy_(pin_mask_slot[:actual_n], non_blocking=True)
        if launch_n > actual_n:
            gpu_s_batch[actual_n:launch_n].zero_()
            if dense_relations:
                assert gpu_rel is not None
                gpu_rel[actual_n:launch_n].zero_()
            gpu_mask[actual_n:launch_n].zero_()
            gpu_mask_bool[actual_n:launch_n].zero_()

        if batch_shape_mode == "bucketed":
            gpu_mask_bool[:launch_n].copy_(gpu_mask[:launch_n], non_blocking=True)
            mask_batch = gpu_mask_bool[:launch_n]
        else:
            mask_batch = gpu_mask[:launch_n].to(torch.bool)
        stats.charge(BUILD)

        with torch.inference_mode():
            # Autocast region is already active (entered once for the whole
            # serve loop). The model sees ``launch_n`` rows, but only the first
            # ``actual_n`` rows contain real gathered work and only those rows
            # are copied back to shared memory.
            if packed:
                logits, values = model(gpu_s_batch, mask_batch)
            else:
                assert gpu_rel is not None
                logits, values = model(
                    gpu_s_batch, mask_batch, gpu_rel[:relation_rows],
                )
            gpu_priors[:actual_n] = (
                logits[:actual_n].softmax(dim=1).to(torch.float32)
            )
            gpu_val[:actual_n] = values[:actual_n].to(torch.float32)

            pin_priors_slot[:actual_n].copy_(gpu_priors[:actual_n], non_blocking=True)
            pin_val_slot[:actual_n].copy_(gpu_val[:actual_n], non_blocking=True)

        if use_cuda:
            event = torch.cuda.Event()
            event.record()
            _scatter_jobs.put((
                event, slot, widx_copy, cnts_copy, n_req, actual_n, launch_n,
                start_ti,
            ))
            stats.charge(FORWARD)
        else:
            # CPU path: no event, scatter inline to keep semantics simple.
            stats.charge(FORWARD)
            _scatter_results(
                pin_priors_np_list[slot].view(np.int8), pin_val_np_list[slot],
                all_priors_np.view(np.int8), all_values_np,
                widx_copy, cnts_copy, n_req, priors_row_bytes,
            )
            for i in range(n_req):
                w = int(widx_copy[i])
                result_gen_np[w] += 1
                worker_done_events[w].set()
            stats.record_batch(actual_n, launch_n, perf_counter() - start_ti)
            _free_slots.put(slot)
            stats.charge(SCATTER)
        return actual_n

    def _check_stats_report() -> None:
        """Send stats to main process if requested.

        Held under ``_stats_lock`` so the scatter thread's in-flight
        ``record_batch`` calls can't interleave a half-updated state into
        the snapshot or get lost across the reset.
        """
        if stats_report_event is not None and stats_report_event.is_set():
            with _stats_lock:
                snap = stats.report()
            stats_queue.put(snap)
            stats_report_event.clear()

    def _check_weight_sync() -> None:
        """Reload trainer weights when the main process requests a sync."""
        if not weight_sync_event.is_set():
            return
        try:
            state_payload = weight_sync_queue.get(timeout=1.0)
        except _queue.Empty:
            return

        base_model = getattr(model, "_orig_mod", model)
        current_state = base_model.state_dict()
        state_dict: dict[str, torch.Tensor] = {}
        for name, value in state_payload.items():
            target = current_state.get(name)
            if target is None:
                state_dict[name] = torch.as_tensor(value, device=device)
            else:
                state_dict[name] = torch.as_tensor(
                    value,
                    dtype=target.dtype,
                    device=target.device,
                )
        base_model.load_state_dict(state_dict, strict=True)
        base_model.eval()
        if use_cuda:
            torch.cuda.synchronize(device)
        weight_sync_event.clear()
        weight_sync_done_event.set()

    def _idle_wait() -> None:
        """Lost-wakeup-safe doorbell wait when no work is pending."""
        server_event.clear()
        if _peek(submitted_masks, server_id, num_words):
            return
        server_event.wait(timeout=0.1)

    # Signal ready only after all initialization (imports, buffer allocation,
    # event validation) has succeeded. This ensures workers won't be spawned
    # against a server that's about to die from e.g. a missing Cython rebuild.
    ready_event.set()

    # Persistent autocast context — entered once for the entire serve loop
    # rather than per-batch, to avoid accumulated context-manager state from
    # thousands of enter/exit cycles.
    #
    # cache_enabled=False is critical: the autocast cache stores bf16 weight
    # casts keyed by TensorImpl* and only clears on __exit__ (which never
    # happens here).  Since the main process updates fp32 weights in-place
    # via CUDA IPC (optimizer.step()), a stale cache makes weight updates
    # invisible to the eval server — the model would use epoch-0 weights
    # for the entire training run.
    _autocast_ctx = (
        torch.autocast(
            device.type,
            dtype=eval_autocast_dtype,
            enabled=eval_autocast_dtype is not None,
            cache_enabled=False,
        )
        if use_cuda else None
    )
    if _autocast_ctx is not None:
        _autocast_ctx.__enter__()

    if min_batch_size > 0:
        # --- Min-batch accumulation loop ---
        # Accumulator holds drained (widx, cnt) pairs whose total pending
        # state count is still below ``min_batch_size``. Units are states
        # throughout — no worker-level accounting — because the downstream
        # forward pass is sized in states and a worker's per-request state
        # count is a ceiling, not a hard value (locked MCTS frontier can
        # publish fewer than search_batch_size states).
        _accum_widx = np.empty(partition_size, dtype=np.int32)
        _accum_cnts = np.empty(partition_size, dtype=np.int32)
        _accum_n = 0          # number of worker entries in accumulator
        _accum_states = 0     # sum of cnts across accumulator entries
        _partial_deadline: float | None = None
        _timeout_s = max(min_batch_timeout_ms, 0.0) / 1000.0

        while not stop_event.is_set():
            _tp = perf_counter()

            # Drain bitmap into accumulation buffer.
            num_drained = _drain(
                submitted_masks, sig_counts,
                _widx_buf, _cnt_buf, server_id, worker_start, num_words,
            )
            if num_drained > 0:
                if _accum_n == 0:
                    _partial_deadline = perf_counter() + _timeout_s
                _accum_widx[_accum_n:_accum_n + num_drained] = _widx_buf[:num_drained]
                _accum_cnts[_accum_n:_accum_n + num_drained] = _cnt_buf[:num_drained]
                _accum_n += num_drained
                _accum_states += int(_cnt_buf[:num_drained].sum())

            # Submit once the accumulator crosses the floor. If partitioning
            # into launch-cap chunks leaves a sub-floor tail group, retain it
            # in the accumulator so it coalesces with the next drain (or
            # flushes on timeout) instead of launching a tiny tail batch.
            if _accum_states >= min_batch_size:
                stats.charge(GATHER)
                launch_groups, tail_group = _select_launch_groups(
                    _accum_cnts,
                    n_req=_accum_n,
                    actual_launch_cap=actual_launch_cap,
                    min_batch_size=min_batch_size,
                    flush_tail=False,
                )
                for group in launch_groups:
                    _infer_and_scatter(
                        _accum_widx[group.start:group.end],
                        _accum_cnts[group.start:group.end],
                        group.end - group.start,
                    )
                if tail_group is not None:
                    rem = tail_group.end - tail_group.start
                    _accum_widx[:rem] = _accum_widx[tail_group.start:tail_group.end].copy()
                    _accum_cnts[:rem] = _accum_cnts[tail_group.start:tail_group.end].copy()
                    _accum_n = rem
                    _accum_states = tail_group.actual_n
                    _partial_deadline = perf_counter() + _timeout_s
                else:
                    _accum_n = 0
                    _accum_states = 0
                    _partial_deadline = None

            # Idle / doorbell handling.
            if _accum_n == 0:
                _check_stats_report()
                _check_weight_sync()
                _idle_wait()
                if num_drained == 0:
                    with _stats_lock:
                        stats.record_idle(perf_counter() - _tp)
                stats.charge(IDLE)
            else:
                # Have partial work — wait up to the cumulative deadline for
                # more arrivals, then flush all accumulated groups on timeout
                # (anti-starvation for epoch end and single-worker root evals).
                _check_stats_report()
                _check_weight_sync()
                assert _partial_deadline is not None
                remaining = _partial_deadline - perf_counter()
                if remaining > 0.0:
                    server_event.clear()
                    if _peek(submitted_masks, server_id, num_words):
                        continue
                    if server_event.wait(timeout=remaining):
                        continue
                extra = _drain(
                    submitted_masks, sig_counts,
                    _widx_buf, _cnt_buf, server_id, worker_start, num_words,
                )
                if extra > 0:
                    _accum_widx[_accum_n:_accum_n + extra] = _widx_buf[:extra]
                    _accum_cnts[_accum_n:_accum_n + extra] = _cnt_buf[:extra]
                    _accum_n += extra
                    _accum_states += int(_cnt_buf[:extra].sum())
                stats.charge(GATHER)
                for group in _partition_request_groups(
                    _accum_cnts,
                    n_req=_accum_n,
                    actual_launch_cap=actual_launch_cap,
                ):
                    _infer_and_scatter(
                        _accum_widx[group.start:group.end],
                        _accum_cnts[group.start:group.end],
                        group.end - group.start,
                    )
                _accum_n = 0
                _accum_states = 0
                _partial_deadline = None
    else:
        # --- Greedy loop (no min batch, no accumulation, no timeout) ---
        while not stop_event.is_set():
            _tp = perf_counter()

            num_requests = _drain(
                submitted_masks, sig_counts,
                _widx_buf, _cnt_buf, server_id, worker_start, num_words,
            )

            if num_requests == 0:
                _check_stats_report()
                _check_weight_sync()
                _idle_wait()
                with _stats_lock:
                    stats.record_idle(perf_counter() - _tp)
                stats.charge(IDLE)
                continue

            stats.charge(GATHER)
            for group in _partition_request_groups(
                _cnt_buf,
                n_req=num_requests,
                actual_launch_cap=actual_launch_cap,
            ):
                _infer_and_scatter(
                    _widx_buf[group.start:group.end],
                    _cnt_buf[group.start:group.end],
                    group.end - group.start,
                )
            _check_stats_report()
            _check_weight_sync()

    # Drain the scatter thread: any batches launched before stop_event was
    # observed must finish signaling their worker_done_events so workers aren't
    # left stuck waiting. The sentinel tells the thread to exit once it's
    # worked through the queue.
    _scatter_jobs.put(None)
    _scatter_thread.join()

    if _autocast_ctx is not None:
        _autocast_ctx.__exit__(None, None, None)


class EvaluationServer:
    """Process-based centralized NN evaluator using shared memory.

    Each server owns a contiguous partition of workers [worker_start,
    worker_end) and claims pending requests via atomic bitmap exchange.
    A per-server doorbell event wakes idle servers; per-worker done
    events signal completion to workers.

    Each EvaluationServer runs in its own process with a separate GIL,
    eliminating GIL contention between servers. Servers on the trainer's
    device can observe shared CUDA IPC parameter storage; servers on other
    devices keep replicas that the trainer synchronizes between epochs.

    ``profile`` lets the parent fetch the server's stats
    (``get_profile_stats``), which the server keeps either way.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        shared_bufs: SharedEvalBuffers,
        *,
        server_id: int = 0,
        worker_start: int = 0,
        worker_end: int | None = None,
        profile: bool = False,
        mp_context: Any = None,
        no_compile: bool = False,
        compile_kwargs: dict[str, Any] | None = None,
        gpu_vendor: str = "cpu",
        min_batch_size: int = 0,
        min_batch_timeout_ms: float = 10.0,
        batch_shape_mode: str = "dynamic",
        max_batch_size: int = 0,
        eval_dtype: str | None = None,
    ) -> None:
        import multiprocessing
        ctx = mp_context or multiprocessing
        if worker_end is None:
            worker_end = shared_bufs.num_workers
        self._stop_event = ctx.Event()
        self._ready_event = ctx.Event()
        self._stats_report_event: Any = ctx.Event() if profile else None
        self._stats_queue: Any = ctx.Queue() if profile else None
        self._weight_sync_event = ctx.Event()
        self._weight_sync_done_event = ctx.Event()
        self._weight_sync_queue: Any = ctx.Queue()
        self._process: Any | None = None
        self._process_args = (
            model, device, shared_bufs,
            self._stop_event, self._ready_event,
            self._stats_report_event, self._stats_queue,
            self._weight_sync_event, self._weight_sync_done_event,
            self._weight_sync_queue,
        )
        self._process_kwargs = {
            "server_id": server_id,
            "worker_start": worker_start,
            "worker_end": worker_end,
            "no_compile": no_compile,
            "compile_kwargs": compile_kwargs,
            "gpu_vendor": gpu_vendor,
            "min_batch_size": min_batch_size,
            "min_batch_timeout_ms": min_batch_timeout_ms,
            "batch_shape_mode": batch_shape_mode,
            "max_batch_size": max_batch_size,
            "eval_dtype": eval_dtype,
        }
        self._mp_context = ctx
        self._server_id = server_id
        self._shared_bufs = shared_bufs
        self.device = device
        self._ipc_device: torch.device | None = (
            _canonical_device(device) if device.type == "cuda" else None
        )
        self._ipc_state_ptrs: dict[str, int] | None = _cuda_ipc_state_ptrs(
            model, device,
        )

    def shares_cuda_ipc_with(self, model: torch.nn.Module) -> bool:
        """Whether this server observes ``model``'s live GPU storage via CUDA IPC.

        True only when the server started on the same CUDA device as ``model``
        (so spawn passed every state-dict tensor via CUDA IPC and the server's
        ``model.to(device)`` was a no-op) and every tensor in ``model``'s
        current state dict still resides at the same device address.
        """
        if self._ipc_state_ptrs is None or self._ipc_device is None:
            return False
        return _cuda_ipc_state_ptrs(model, self._ipc_device) == self._ipc_state_ptrs

    def start(self) -> None:
        """Start the server process."""
        self._stop_event.clear()
        p = self._mp_context.Process(
            target=_eval_server_main,
            args=self._process_args,
            kwargs=self._process_kwargs,
            daemon=True,
        )
        p.start()
        self._process = p

    def wait_ready(self, timeout: float = 120.0) -> bool:
        """Block until the server has finished compilation and warmup.

        Returns True if the server signaled ready. Returns False on timeout,
        or as soon as the server process exits without signaling;
        ``check_alive`` then reports the exit code.
        """
        deadline = perf_counter() + timeout
        while True:
            remaining = deadline - perf_counter()
            if self._ready_event.wait(
                timeout=max(0.0, min(_LIVENESS_POLL_SECS, remaining))
            ):
                return True
            if remaining <= 0 or not self.is_alive():
                return self._ready_event.is_set()

    def is_alive(self) -> bool:
        """Whether the server process has started and not exited."""
        return self._process is not None and self._process.is_alive()

    def check_alive(self) -> None:
        """Raise RuntimeError if the started server process has exited."""
        if self._process is not None and not self._process.is_alive():
            raise RuntimeError(
                f"eval server {self._server_id} exited with code "
                f"{self._process.exitcode} (check stderr)"
            )

    def stop(self) -> None:
        """Signal the server to stop and wait for it."""
        self._stop_event.set()
        if self._shared_bufs.server_events is not None:
            self._shared_bufs.server_events[self._server_id].set()
        if self._process is not None:
            self._process.join(timeout=5.0)
            if self._process.is_alive():
                self._process.terminate()
            self._process = None

    def sync_weights(
        self,
        state_dict: dict[str, Any],
        *,
        timeout: float = 300.0,
    ) -> None:
        """Synchronize this eval-server replica to a CPU state-dict snapshot."""
        if self._process is None or not self._process.is_alive():
            raise RuntimeError(
                f"eval server {self._server_id} is not running; "
                "cannot synchronize weights"
            )
        payload: dict[str, np.ndarray] = {}
        for name, value in state_dict.items():
            if torch.is_tensor(value):
                payload[name] = value.detach().cpu().numpy().copy()
            else:
                payload[name] = np.array(value, copy=True)
        self._weight_sync_done_event.clear()
        self._weight_sync_queue.put(payload)
        self._weight_sync_event.set()
        if self._shared_bufs.server_events is not None:
            self._shared_bufs.server_events[self._server_id].set()
        if not self._weight_sync_done_event.wait(timeout=timeout):
            raise RuntimeError(
                f"eval server {self._server_id} did not synchronize weights "
                f"within {timeout:g}s"
            )
        self._weight_sync_done_event.clear()

    def get_profile_stats(self) -> EvalServerStats | None:
        """Request stats from the server process and return them.

        Signals the server to report, and rings its doorbell so an idle
        server answers at once, then reads from the shared queue. Returns
        None if profiling is disabled or the server doesn't respond.
        """
        if self._stats_report_event is None:
            return None
        self._stats_report_event.set()
        if self._shared_bufs.server_events is not None:
            self._shared_bufs.server_events[self._server_id].set()
        try:
            return self._stats_queue.get(timeout=2.0)
        except _queue.Empty:
            return None

    def reset_profile_stats(self) -> None:
        """Reset profile stats for a new epoch.

        Drains any leftover stats from a previous collection, then takes and
        discards a report, which resets the server's stats: the next report
        covers only what follows, idle time and wall time included.
        """
        if self._stats_queue is not None:
            while not self._stats_queue.empty():
                try:
                    self._stats_queue.get_nowait()
                except _queue.Empty:
                    break
            self.get_profile_stats()


def get_worker_result(
    result_queue: Any,
    eval_servers: list[EvaluationServer],
    *,
    timeout: float,
) -> Any:
    """Return the next worker result, raising if an eval server dies first.

    Workers waiting on a dead server block until
    ``RemoteEvaluator._EVAL_TIMEOUT``, so the parent checks the servers
    between short waits on the queue. Raises ``queue.Empty`` after
    ``timeout`` seconds, like ``Queue.get``.
    """
    deadline = perf_counter() + timeout
    while True:
        for server in eval_servers:
            server.check_alive()
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise _queue.Empty
        try:
            return result_queue.get(timeout=min(_LIVENESS_POLL_SECS, remaining))
        except _queue.Empty:
            pass


class RemoteEvaluator(BaseEvaluator):
    """Worker-side proxy that evaluates states via shared memory + EvaluationServer.

    Implements the same evaluate / evaluate_leaves / evaluate_terminal
    interface as NNEvaluator, so it can be used as a drop-in replacement.

    Hot path is pure numpy: workers fill transformer token buffers and their
    relation records, or a packed layout's vectors, and a dense
    ``unified_dim`` legal mask into shared-memory slots, publish a bitmap
    bit, and sleep on their own per-worker ``mp.Event`` until the server
    bumps their shared-memory ``result_gen`` counter and signals it. Returned
    priors are already masked and softmaxed on the GPU; values are in
    canonical player order.

    Communication uses per-server uint64 bitmap arrays (W cache-line-padded
    words each) for lockfree request submission (atomic fetch-or) and
    per-worker ``mp.Event`` + shm ``result_gen`` counters for targeted done
    notification (waking only the workers in each completed batch).

    Invariant: each worker may have at most one outstanding eval request
    at a time. Output slots are keyed by worker_idx alone (no request id),
    so a second request before the first completes would overwrite the
    output buffer. The sequential submit → wait → read flow enforces this.
    """

    # Seconds to wait for eval server response before raising.
    _EVAL_TIMEOUT = 1200.0

    def __init__(
        self,
        game: Game,
        num_players: int,
        shared_bufs: SharedEvalBuffers,
        worker_idx: int,
        *,
        profile: bool = False,
        terminal_rank_weight: float = 0.5,
        terminal_rank_tau: float = 0.0,
        terminal_margin_scale: float = 0.0,
    ) -> None:
        super().__init__(
            game, num_players, terminal_rank_weight, terminal_rank_tau,
            terminal_margin_scale,
        )
        self._worker_idx = worker_idx
        normalize_model_type(shared_bufs.model_type)
        self.layout_version = shared_bufs.layout_version
        self._fill_options = shared_bufs.fill_options
        self.token_dim = shared_bufs.token_dim
        self._packed = shared_bufs.relation_format == "none"
        # The fills: a packed layout's vectors, or tokens and records.
        if self._packed:
            assert game.fill_inputs is not None and game.fill_inputs_batch is not None
            self._fill_one, self._fill_batch = game.fill_inputs, game.fill_inputs_batch
        else:
            self._fill_one, self._fill_batch = game.fill_tokens, game.fill_tokens_batch

        # Input views (worker writes these).
        # ``_in_states_np`` is fp16 on the wire. The fills write fp32, so
        # keep scratch and cast into the slot at the boundary.
        self._in_states_np = shared_bufs.get_input_states_np(worker_idx)
        self._in_legal_mask_np = shared_bufs.get_input_legal_mask_np(worker_idx)
        self._in_relation_coords_np = (
            None if self._packed else shared_bufs.get_input_relation_coords_np(worker_idx)
        )
        self._states_scratch_fp32 = np.empty(
            self._in_states_np.shape, dtype=np.float32,
        )

        # Output views (worker reads these).
        self._out_priors_np = shared_bufs.get_output_priors_np(worker_idx)
        self._out_values_np = shared_bufs.get_output_values_np(worker_idx)

        # Worker-local LUT (phase_id, phase-local action id) → unified slot.
        # Used in the single-state ``evaluate`` path to set legal-mask bits
        # pre-publish and gather the sparse prior slice post-forward; the
        # dense ``evaluate_leaves`` path bypasses it entirely.
        self._action_lut_np: np.ndarray = game.policy.build_action_lut().numpy()
        # Scratch for enumerate_policy_actions on the single-state path.
        self._enum_scratch: np.ndarray = np.empty(
            game.policy.max_action_size, dtype=np.uint16,
        )
        self._unified_dim = game.policy.unified_dim

        self._profile = profile
        self._stats: EvalClientStats | None = EvalClientStats() if profile else None

        # Bitmap signaling: atomic fetch-or to publish, per-worker Event +
        # shm result_gen counter for targeted completion wakeups.
        from mcts.mcts_core import worker_publish_request
        self._submitted_masks, self._sig_counts = shared_bufs.get_bitmap_arrays()
        self._num_words = shared_bufs._num_words
        self._publish = worker_publish_request
        self._server_id, self._local_idx = shared_bufs.get_worker_mapping(worker_idx)
        assert shared_bufs.worker_done_events is not None, (
            "SharedEvalBuffers.init_bitmap() must be called before creating RemoteEvaluator"
        )
        assert shared_bufs.server_events is not None
        self._done_event = shared_bufs.worker_done_events[worker_idx]
        self._result_gen_np = shared_bufs.get_result_gen_np()
        self._server_event = shared_bufs.server_events[self._server_id]

    def _fill_mask_row(
        self, i: int, phase_id: int, action_ids_legal: np.ndarray,
    ) -> None:
        """Zero shm mask row ``i``, then flip legal unified slots to 1.

        ``action_ids_legal`` is the phase-local id slice; the LUT maps
        each id into its slot in the ``unified_dim``-wide mask.
        """
        self._in_legal_mask_np[i] = 0
        slots = self._action_lut_np[phase_id, action_ids_legal]
        self._in_legal_mask_np[i, slots] = 1

    def _request_eval(self, n: int) -> None:
        """Publish request via bitmap, wake server if needed, sleep until done.

        Uses a per-worker ``mp.Event`` paired with a monotonic shared-memory
        ``result_gen`` counter. Clearing the event strictly before publishing
        the bitmap bit makes lost wakeups impossible because each worker has
        at most one outstanding request at a time, so the server cannot
        complete this request and call ``set()`` before ``clear()``.
        """
        widx = self._worker_idx
        expected_gen = int(self._result_gen_np[widx]) + 1
        self._done_event.clear()
        became_nonempty = self._publish(
            self._submitted_masks, self._sig_counts,
            widx, self._server_id, self._local_idx, n,
            self._num_words,
        )
        if became_nonempty:
            self._server_event.set()
        deadline = perf_counter() + self._EVAL_TIMEOUT
        while int(self._result_gen_np[widx]) != expected_gen:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise RuntimeError(
                    f"Eval server did not respond within {self._EVAL_TIMEOUT}s "
                    f"(worker {widx}, batch {n})"
                )
            self._done_event.wait(timeout=remaining)

    def evaluate(
        self, state: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Evaluate a single game state via the remote server.

        Writes the model input / phase_id / legal action ids straight into
        the worker's shared-mem input slot, then blocks on the server's done
        event. Returns sparse softmax priors + canonical values.

        Returns:
            (priors_legal, values_canonical, action_ids_legal, n_legal, phase_id):
            - priors_legal: (n_legal,) float32 softmax over legal actions.
            - values_canonical: (num_players,) float32 in canonical order.
            - action_ids_legal: (n_legal,) uint16 phase-local legal action ids
              from ``game.enumerate_policy_actions`` (the state's runtime
              flags, such as RSS's ACQ price cap, apply).
            - n_legal: count of legal actions.
            - phase_id: decision phase id.
        """
        game = self.game
        actual_num_players = self._actual_num_players(state)
        phase_id = game.decision_phase(state)
        self._fill_one(
            state, self._states_scratch_fp32[0],
            max_players=self.num_players,
            **self._fill_options,
        )
        self._in_states_np[0] = self._states_scratch_fp32[0].astype(np.float16)
        if self._in_relation_coords_np is not None:
            game.fill_relations_sparse(
                state, self._in_relation_coords_np[0],
                max_players=self.num_players,
            )
        n = game.enumerate_policy_actions(state, self._enum_scratch)
        self._fill_mask_row(0, phase_id, self._enum_scratch[:n])

        self._request_eval(1)

        slots = self._action_lut_np[phase_id, self._enum_scratch[:n]]
        values = self._out_values_np[:1].copy()
        return (
            self._out_priors_np[0, slots].copy(),
            values[0, :actual_num_players].copy(),
            self._enum_scratch[:n].copy(),
            n,
            phase_id,
        )

    def evaluate_leaves(
        self,
        state_arrays: list[np.ndarray],
        legal_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate pre-masked leaf data in a single round-trip to the server.

        MCTS has already built the dense per-leaf legal mask during
        selection, so we copy model inputs + masks into shared memory and
        submit one batch. The server returns dense priors over unified slots;
        this method hands them back as a contiguous ``(n, unified_dim)``
        view — the caller gathers the sparse legal slice (if needed) via
        whatever LUT they used to build the mask.

        Args:
            state_arrays: Raw int16 state arrays (pool row views), one per
                leaf. Each ``(total_size,)`` int16.
            legal_mask: Dense legal slot mask, shape
                ``(n, unified_dim)`` uint8 or bool.

        Returns:
            ``(priors, values)`` where ``priors`` is
            ``(n, unified_dim)`` float32 (softmaxed on the GPU with
            illegal slots near zero) and ``values`` is
            ``(n, num_players)`` float32 in canonical order. Both are
            fresh copies — the shared-mem slots are free after return.
        """
        n = len(state_arrays)
        if n == 0:
            return (
                np.empty((0, self._unified_dim), dtype=np.float32),
                np.empty((0, self.num_players), dtype=np.float32),
            )
        actual_num_players = self._actual_num_players_for_rows(state_arrays)

        _stats = self._stats
        _t0 = _t1 = _t2 = 0.0
        if _stats is not None:
            _t0 = perf_counter()

        # Batched input fill amortizes Python dispatch and state wrapper
        # construction. Cast the fp32 scratch into the fp16 wire slot once.
        game = self.game
        self._fill_batch(
            state_arrays, self._states_scratch_fp32[:n],
            max_players=self.num_players,
            **self._fill_options,
        )
        self._in_states_np[:n] = self._states_scratch_fp32[:n].astype(
            np.float16
        )
        if self._in_relation_coords_np is not None:
            game.fill_relations_sparse_batch(
                state_arrays, self._in_relation_coords_np[:n],
                max_players=self.num_players,
            )
        # Caller already has the dense mask — copy it straight into shm.
        np.copyto(self._in_legal_mask_np[:n], legal_mask, casting="unsafe")

        if _stats is not None:
            _t1 = perf_counter()
            _stats.prepare_secs += _t1 - _t0

        self._request_eval(n)

        if _stats is not None:
            _t2 = perf_counter()
            _stats.wait_secs += _t2 - _t1

        priors = self._out_priors_np[:n].copy()
        values = self._out_values_np[:n].copy()

        if _stats is not None:
            _stats.result_secs += perf_counter() - _t2
            _stats.num_calls += 1
            _stats.total_states += n

        return priors, values[:, :actual_num_players].copy()

    def reset_profile_stats(self) -> None:
        """Reset profile stats for a new game."""
        if self._profile:
            self._stats = EvalClientStats()

    def get_profile_stats(self) -> EvalClientStats | None:
        """Return accumulated profile stats (None if profiling disabled)."""
        return self._stats
