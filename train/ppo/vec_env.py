"""Thousands of 1889 games stepped in parallel by worker processes.

The parent holds shared arrays. Each worker owns a contiguous block of
environments in every group and steps it in place, so the parent can run the
network on one group while the workers step the other.

    with VecEnv(config, num_envs=2048, num_workers=14) as env:
        while training:
            for g in range(env.groups):
                env.wait(g)
                s = env.slice(g)
                ... read env.done[s], env.terminal_values[s], ... about the last actions,
                ... copy env.inputs[s], env.legal[s], env.actor[s] to the device, and
                env.actions[s] = unified slots
                env.send(g)

An array's slice belongs to the parent between ``wait(g)`` and ``send(g)`` and
to the workers otherwise, so copy what must outlive ``send``.

Workers are plain subprocesses of this module: they fork no process that has a
GPU context and import no ``__main__``. They share one anonymous memfd mapping,
are signalled with one-byte pipe messages, and exit when the parent does.
"""

from __future__ import annotations

import json
import mmap
import os
import random
import select
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from games import STATUS_GAME_OVER, get_game
from train.config import TrainingConfig

if TYPE_CHECKING:
    from types import TracebackType

ROOT = Path(__file__).resolve().parents[2]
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
TIMING_NAMES = ("apply", "reset", "enumerate", "fill", "idle")
_FILL_CHUNK = 32  # rows filled per float16 conversion: 640 KB, within a core's L2


def packed_layout(config: TrainingConfig) -> int:
    """The config's model input layout, which must be one packed vector a state."""
    from nn import get_model_input_spec

    version = get_model_input_spec(config).layout_version
    if config.game != "1889" or version not in get_game(config).packed_layouts:
        raise ValueError(f"PPO needs a 1889 model with a packed input layout, not {config.game!r} layout {version}")
    return version


def _array_spec(shapes: dict[str, tuple[tuple[int, ...], str]]) -> tuple[dict[str, Any], int]:
    """Page-aligned offsets for the arrays, and the mapping's size."""
    spec, end = {}, 0
    for name, (shape, dtype) in shapes.items():
        spec[name] = (shape, dtype, end)
        end += -(-int(np.prod(shape)) * np.dtype(dtype).itemsize // 4096) * 4096
    return spec, max(end, 4096)


def _map_arrays(fd: int, spec: dict[str, Any], size: int) -> dict[str, np.ndarray]:
    memory = mmap.mmap(fd, size)
    return {
        name: np.frombuffer(memory, dtype, int(np.prod(shape)), offset).reshape(shape)
        for name, (shape, dtype, offset) in spec.items()
    }


class VecEnv:
    def __init__(
        self,
        config: TrainingConfig,
        *,
        num_envs: int,
        num_workers: int,
        groups: int = 2,
        seed: int | str = 0,
        starts: Sequence[tuple[np.ndarray, float]] = (),
        opening_weight: float = 1.0,
        player_count_weights: Sequence[float] | None = None,
        inputs_dtype: str = "float16",
        sides: np.ndarray | None = None,
        side_options: Sequence[dict[str, bool]] = (),
    ) -> None:
        """A finished game's environment draws its next start from the opening or
        a set of ``starts`` (state rows, weight), in proportion to
        ``opening_weight`` and the weights, and within a set uniformly.
        ``player_count_weights`` are the player counts' from the opening, from
        the config's fewest to its most. An environment's starts depend on
        ``seed`` and its index, not on the worker count.

        With ``sides`` (num_envs, max_players), the player to act in environment
        ``i`` chooses among the moves that ``side_options[sides[i, player]]``
        allow: ``games.g1889_tournament.SEAT_OPTIONS``, which only take moves
        away."""
        self.game = game = get_game(config)
        self.layout_version = packed_layout(config)
        self.max_players = max_players = config.effective_max_players
        counts = range(config.effective_min_players, max_players + 1)
        weights = list(player_count_weights if player_count_weights is not None else [1.0] * len(counts))
        if num_envs % groups or num_envs < groups:
            raise ValueError(f"num_envs {num_envs} is not a multiple of groups {groups}")
        if inputs_dtype not in ("float32", "float16"):
            raise ValueError(f"inputs_dtype must be float32 or float16, got {inputs_dtype!r}")
        if len(weights) != len(counts) or min(weights) < 0 or not sum(weights) > 0:
            raise ValueError(f"player_count_weights needs {len(counts)} weights, for {counts[0]}-{counts[-1]} players")
        sources = [opening_weight, *(weight for _, weight in starts)]
        if min(sources) < 0 or not sum(sources) > 0:
            raise ValueError(f"start weights must be >= 0 and not all 0, got {sources}")
        assert game.input_size is not None
        self.num_envs, self.num_workers, self.groups = num_envs, num_workers, groups
        self.group_size = num_envs // groups
        self.state_size = game.state_size(max_players)
        self.input_size = game.input_size(max_players, layout_version=self.layout_version)
        for rows, _ in starts:
            self._check_starts(rows)
        n, i32 = num_envs, "int32"
        spec, size = _array_spec({
            "inputs": ((n, self.input_size), inputs_dtype),
            "states": ((n, self.state_size), "int16"),
            "legal": ((n, game.policy.unified_dim), "uint8"),
            "actions": ((n,), i32),
            "actor": ((n,), i32), "num_players": ((n,), i32), "phase": ((n,), i32),
            "start_kind": ((n,), i32), "start_row": ((n,), i32), "decisions": ((n,), i32),
            "done": ((n,), "uint8"),
            "terminal_values": ((n, max_players), "float32"),
            "net_worths": ((n, max_players), i32),
            "stats": ((n, len(STAT_NAMES)), "float32"),
            "timing": ((num_workers, len(TIMING_NAMES)), "float64"),
            "start_rows": ((sum(len(rows) for rows, _ in starts), self.state_size), "int16"),
            "sides": ((n, max_players), "uint8"),
        })
        fd = os.memfd_create("vec_env")
        os.ftruncate(fd, size)
        arrays = _map_arrays(fd, spec, size)

        # Each environment's current state, awaiting an action.
        self.inputs, self.legal, self.states = arrays["inputs"], arrays["legal"], arrays["states"]
        self.actor, self.num_players, self.phase = arrays["actor"], arrays["num_players"], arrays["phase"]
        self.start_kind = arrays["start_kind"]  # 0 the opening, else the set's index in starts + 1
        self.start_row = arrays["start_row"]    # its row there; -1 for the opening
        self.decisions = arrays["decisions"]    # made so far in the current game
        # Written by the parent: unified slots.
        self.actions = arrays["actions"]
        # What the last action did; all but ``done`` are valid only where it is set.
        self.done, self.terminal_values = arrays["done"], arrays["terminal_values"]
        self.net_worths, self.stats = arrays["net_worths"], arrays["stats"]
        self._timing = arrays["timing"]
        if sides is not None:
            assert sides.max() < len(side_options), "a side without options"
            arrays["sides"][:] = sides

        offsets = [0]
        for rows, _ in starts:
            arrays["start_rows"][offsets[-1]:offsets[-1] + len(rows)] = rows
            offsets.append(offsets[-1] + len(rows))
        shared = dict(
            config=config.to_json(), spec=spec, size=size, fd=fd, groups=groups, group_size=self.group_size,
            seed=seed, layout_version=self.layout_version, player_counts=list(counts), player_count_weights=weights,
            source_weights=sources, start_offsets=offsets, side_options=list(side_options),
        )
        environ = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
        self._go: list[int] = []
        self._workers: list[subprocess.Popen[bytes]] = []
        pipes = [os.pipe() for _ in range(groups)]
        self._ready = [read for read, _ in pipes]
        ready_fds = [write for _, write in pipes]
        cuts = np.linspace(0, self.group_size, num_workers + 1).astype(int).tolist()
        for w in range(num_workers):
            read, go = os.pipe()
            worker = dict(shared, worker=w, block=cuts[w:w + 2], go_fd=read, ready_fds=ready_fds)
            self._workers.append(subprocess.Popen(
                [sys.executable, "-m", "train.ppo.vec_env", json.dumps(worker)],
                pass_fds=(fd, read, *ready_fds), env=environ, cwd=ROOT,
            ))
            os.close(read)
            self._go.append(go)
        os.close(fd)
        for write in ready_fds:
            os.close(write)
        self._pending = [num_workers] * groups  # workers yet to finish each group
        self._closed = False

    def _check_starts(self, rows: np.ndarray) -> None:
        """Each start must offer the policy a move under this run's engine options,
        which need not be those its file was made under."""
        game, ids = self.game, np.zeros(self.game.policy.max_action_size, np.uint16)
        root = game.new_game(self.max_players, self.max_players, 0)
        for i, row in enumerate(rows):
            state = game.scratch_state(root, row.copy())
            if game.is_terminal(state) or game.enumerate_policy_actions(state, ids) < 1:
                raise ValueError(f"start position {i} is not a decision with a policy move")

    def slice(self, group: int) -> slice:
        return slice(group * self.group_size, (group + 1) * self.group_size)

    def wait(self, group: int) -> None:
        """Block until ``group``'s workers have finished; at once if it was not sent."""
        while self._pending[group]:
            if not select.select([self._ready[group]], [], [], 2.0)[0]:
                for w, worker in enumerate(self._workers):
                    if worker.poll() is not None:
                        self.close()
                        raise RuntimeError(f"environment worker {w} died with code {worker.returncode}")
                continue
            message = os.read(self._ready[group], self._pending[group])
            if message.strip(b"\0"):
                self.close()
                raise RuntimeError("an environment worker failed; its traceback is on stderr")
            self._pending[group] -= len(message)

    def send(self, group: int) -> None:
        """Have the workers apply ``actions`` for ``group``."""
        assert not self._pending[group], f"send({group}) before wait({group})"
        self._pending[group] = self.num_workers
        for go in self._go:
            try:
                os.write(go, bytes((group,)))
            except BrokenPipeError:
                pass  # the worker died: wait() reports it

    def timing(self, reset: bool = False) -> dict[str, float]:
        """Seconds by ``TIMING_NAMES``, summed over workers since the start or the
        last reset. Approximate while workers run."""
        total: dict[str, float] = dict(zip(TIMING_NAMES, self._timing.sum(0).tolist()))
        if reset:
            self._timing[:] = 0
        return total

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for go in self._go:
            os.close(go)  # EOF: the worker exits after its current step
        for worker in self._workers:
            try:
                worker.wait(5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        for fd in self._ready:
            os.close(fd)

    def __enter__(self) -> VecEnv:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_closed"):
            self.close()


class _Worker:
    def __init__(self, shared: dict[str, Any]) -> None:
        import torch

        from g1889.state import get_global_fields, get_layout

        torch.set_num_threads(1)
        self.shared = shared
        self.config = config = TrainingConfig.from_json(shared["config"])
        self.game = game = get_game(config)
        self.max_players = config.effective_max_players
        self.arrays = arrays = _map_arrays(shared["fd"], shared["spec"], shared["size"])
        self.phase_offsets = np.array(game.policy.offsets)
        base, fields = get_layout(0).global_offset, get_global_fields()
        self.columns = (("actor", base + fields.active_player), ("num_players", base + fields.num_players))
        first, last = shared["block"]
        self.n = last - first
        self.blocks = [slice(g * shared["group_size"] + first, g * shared["group_size"] + last)
                       for g in range(shared["groups"])]
        self.rngs: dict[int, random.Random] = {}
        self.states: list[list[Any]] = []
        self.rows: list[list[np.ndarray]] = []
        # Per environment: [decisions made in the auction, each player's opening cash];
        # None once the game has left the auction, or if it started after it.
        self.auctions: dict[int, list[Any] | None] = {}
        self.auction_stats: dict[int, tuple[int, int]] = {}
        root = game.new_game(self.max_players, self.max_players, 0)
        for block in self.blocks:
            rows = [arrays["states"][i] for i in range(block.start, block.stop)]
            for i, row in zip(range(block.start, block.stop), rows):
                self.rngs[i] = random.Random(f"{shared['seed']}/{i}")
                row[:] = root._array
            self.rows.append(rows)
            self.states.append([game.scratch_state(root, row) for row in rows])
        # By side, the same rows seen under the side's options.
        self.views: list[list[list[Any]]] = []
        for options in shared["side_options"]:
            for name, value in options.items():
                assert hasattr(root, name), name
                setattr(root, name, value)
            self.views.append([[game.scratch_state(root, row) for row in rows] for rows in self.rows])
        self.ids = np.zeros((self.n, game.policy.max_action_size), np.uint16)
        self.id_rows = list(self.ids)
        self.id_range = np.arange(self.ids.shape[1])
        self.scratch: np.ndarray | None = None
        if arrays["inputs"].dtype == np.float16:
            self.scratch = np.zeros((_FILL_CHUNK, arrays["inputs"].shape[1]), np.float32)
            self.torch_scratch, self.torch_inputs = torch.from_numpy(self.scratch), torch.from_numpy(arrays["inputs"])
        self.timing = arrays["timing"][shared["worker"]]

    def reset(self, i: int, state: Any) -> None:
        import g1889.constants as K
        from g1889.entities.player import PLAYERS
        from g1889.entities.turn import TURN

        shared, rng, arrays = self.shared, self.rngs[i], self.arrays
        kind, row = rng.choices(range(len(shared["source_weights"])), shared["source_weights"])[0], -1
        if kind == 0:
            count = rng.choices(shared["player_counts"], shared["player_count_weights"])[0]
            state.initialize_game(count, seed=rng.getrandbits(30), max_players=self.max_players)
        else:
            first, last = shared["start_offsets"][kind - 1:kind + 1]
            row = rng.randrange(last - first)
            arrays["states"][i] = arrays["start_rows"][first + row]
        arrays["start_kind"][i], arrays["start_row"][i], arrays["decisions"][i] = kind, row, 0
        opening = kind == 0 and TURN.round(state) == K.ROUND_AUCTION
        self.auctions[i] = [0, [PLAYERS[p].cash(state) for p in range(TURN.num_players(state))]] if opening else None
        self.auction_stats[i] = (0, 0)

    def watch_auction(self, i: int, state: Any) -> None:
        """Count the auction's decisions, and take what each player spent when it ends."""
        import g1889.constants as K
        from g1889.entities.player import PLAYERS
        from g1889.entities.turn import TURN

        auction = self.auctions[i]
        assert auction is not None
        auction[0] += 1
        if TURN.round(state) != K.ROUND_AUCTION:
            spent = max(cash - PLAYERS[p].cash(state) for p, cash in enumerate(auction[1]))
            self.auctions[i], self.auction_stats[i] = None, (auction[0], spent)

    def finish(self, i: int, state: Any) -> None:
        """Record environment ``i``'s finished game."""
        import g1889.data.tables as D
        from g1889.constants import END_REASON_BANKRUPT
        from g1889.entities.bank import BANK
        from g1889.entities.corp import CORPS
        from g1889.entities.phase import PHASE
        from g1889.entities.trains import TRAINS
        from g1889.entities.turn import TURN
        from mcts.evaluator import compute_terminal_values

        arrays, config = self.arrays, self.config
        scores = self.game.final_scores(state)
        n = len(scores)
        arrays["done"][i] = 1
        arrays["net_worths"][i] = 0
        arrays["net_worths"][i, :n] = scores
        arrays["terminal_values"][i] = 0
        arrays["terminal_values"][i, :n] = compute_terminal_values(
            scores, n, config.terminal_blend, config.terminal_rank_tau, config.terminal_margin_scale)
        corps = range(D.NUM_CORPS)
        pars = [CORPS[c].par_price(state) for c in corps if CORPS[c].par_index(state) >= 0]
        arrays["stats"][i] = (
            arrays["decisions"][i], arrays["start_kind"][i] == 0, n,
            *(sum(TRAINS.corp_trains(state, c, t) for c in corps) for t in (D.TRAIN_5, D.TRAIN_6, D.TRAIN_D)),
            PHASE.current(state), sum(pars) / max(len(pars), 1), len(pars),
            sum(CORPS[c].floated(state) for c in corps),
            BANK.broken(state), TURN.end_reason(state) == END_REASON_BANKRUPT, max(scores), sum(scores) / n,
            *self.auction_stats[i],
        )

    def step(self, group: int) -> None:
        """Apply the group's actions and start new games where they ended one."""
        start = time.perf_counter()
        arrays, block, states = self.arrays, self.blocks[group], self.states[group]
        actions, phases, legal = arrays["actions"][block], arrays["phase"][block], arrays["legal"][block]
        in_range = (actions >= 0) & (actions < legal.shape[1])
        illegal = np.flatnonzero(~(in_range & (legal[np.arange(self.n), np.where(in_range, actions, 0)] != 0)))
        if len(illegal):
            i = int(illegal[0])
            raise ValueError(f"environment {block.start + i}: slot {actions[i]} is not legal in phase {phases[i]}")
        apply_action, finished = self.game.apply_action, []
        arrays["decisions"][block] += 1
        arrays["done"][block] = 0
        for i, action in enumerate((actions - self.phase_offsets[phases]).tolist()):
            status = apply_action(states[i], action)
            if self.auctions[block.start + i] is not None:
                self.watch_auction(block.start + i, states[i])
            if status:
                assert status == STATUS_GAME_OVER, f"action {action} is invalid in phase {phases[i]}"
                finished.append(i)
        applied = time.perf_counter()
        for i in finished:
            self.finish(block.start + i, states[i])
            self.reset(block.start + i, states[i])
        self.timing[0] += applied - start
        self.timing[1] += time.perf_counter() - applied

    def observe(self, group: int) -> None:
        """Write the group's current masks, columns, and inputs."""
        start = time.perf_counter()
        arrays, block, states, rows = self.arrays, self.blocks[group], self.states[group], self.rows[group]
        enumerate_actions, decision_phase = self.game.enumerate_policy_actions, self.game.decision_phase
        for name, column in self.columns:
            arrays[name][block] = arrays["states"][block, column]
        if self.views:
            sides = arrays["sides"][np.arange(block.start, block.stop), arrays["actor"][block]].tolist()
            states = [self.views[side][group][i] for i, side in enumerate(sides)]
        counts = np.array([enumerate_actions(state, ids) for state, ids in zip(states, self.id_rows)])
        phases = np.array([decision_phase(state) for state in states])
        assert counts.min() > 0 and phases.min() >= 0, "a state without a decision"
        env, k = np.nonzero(self.id_range < counts[:, None])
        legal = arrays["legal"][block]
        legal[:] = 0
        legal[env, self.phase_offsets[phases[env]] + self.ids[env, k]] = 1
        arrays["phase"][block] = phases
        enumerated = time.perf_counter()
        fill, version = self.game.fill_inputs_batch, self.shared["layout_version"]
        assert fill is not None
        if self.scratch is None:
            fill(rows, arrays["inputs"][block], self.max_players, layout_version=version)
        else:
            for i in range(0, self.n, _FILL_CHUNK):
                chunk = rows[i:i + _FILL_CHUNK]
                fill(chunk, self.scratch, self.max_players, layout_version=version)
                at = block.start + i
                self.torch_inputs[at:at + len(chunk)].copy_(self.torch_scratch[:len(chunk)])
        self.timing[2] += enumerated - start
        self.timing[3] += time.perf_counter() - enumerated

    def run(self) -> None:
        import gc
        import signal

        signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent's EOF stops it
        gc.collect()
        gc.freeze()
        go, ready = self.shared["go_fd"], self.shared["ready_fds"]
        for group, block in enumerate(self.blocks):
            for i, state in zip(range(block.start, block.stop), self.states[group]):
                self.reset(i, state)
            if self.n:
                self.observe(group)
            os.write(ready[group], b"\0")
        while True:
            start = time.perf_counter()
            message = os.read(go, 1)
            self.timing[4] += time.perf_counter() - start
            if not message:
                return
            if self.n:
                self.step(message[0])
                self.observe(message[0])
            os.write(ready[message[0]], b"\0")


def _worker_main(shared: dict[str, Any]) -> None:
    try:
        _Worker(shared).run()
    except BrokenPipeError:
        pass  # the parent is gone
    except BaseException:
        import traceback

        print(f"environment worker {shared['worker']}:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        for fd in shared["ready_fds"]:
            os.write(fd, b"\1")
        sys.exit(1)


if __name__ == "__main__":
    _worker_main(json.loads(sys.argv[1]))
