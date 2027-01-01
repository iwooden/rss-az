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

import ctypes
import json
import math
import mmap
import os
import random
import select
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from games import STATUS_GAME_OVER, STATUS_OK, get_game
from train.config import TrainingConfig
from train.ppo.config import SELF, PPOConfig, all_personalities

if TYPE_CHECKING:
    from types import TracebackType

    from games.g1889_personalities import Personality

ROOT = Path(__file__).resolve().parents[2]
TIMING_NAMES = ("apply", "reset", "enumerate", "fill", "idle")
_PR_SET_PDEATHSIG = 1  # prctl's, <linux/prctl.h>
_FILL_CHUNK = 32  # rows filled per float16 conversion: 700 KB, within a core's L2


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
        envs_per_start: int = 1,
        sides: np.ndarray | None = None,
        side_options: Sequence[Mapping[str, int]] = (),
        personalities: Sequence[Sequence[Any]] = (),
        personality_share: float | np.ndarray = 0.0,
        seat_personalities: np.ndarray | None = None,
        own_personality: Sequence[Any] = (),
        own_goal: str = "finish",
        block_company_chance: float = 0.0,
        opponents: Sequence[Sequence[Any]] = (),
        opponent_share: float = 0.0,
        opponent_draw: str = "game",
        opponent_alike: float = 0.0,
        opponent_temperature: tuple[float, float] = (1.0, 1.0),
        private_prices: Sequence[float] | np.ndarray = (),
        tweaker_spread: int = PPOConfig.tweaker_spread,
        gobbler_premium: float = PPOConfig.gobbler_premium,
    ) -> None:
        """A finished game's environment draws its next start from the opening or
        a set of ``starts`` (state rows, weight), in proportion to
        ``opening_weight`` and the weights, and within a set uniformly.
        ``player_count_weights`` are the player counts' from the opening, from
        the config's fewest to its most. An environment's starts depend on
        ``seed`` and its index, not on the worker count. With ``envs_per_start``
        k, each k environments in a row get the same starts.

        The last options are ``PPOConfig``'s: who has the seats of a game, drawn as it
        starts, and their rules' options. Seat ``p`` of environment ``i`` is played by
        ``networks[i, p]``, 0 for the network being trained and k for the k-th checkpoint
        among ``opponents``, from 1, under ``personalities[i, p]``, the k-th of
        ``all_personalities``, or 0 for none.
        ``own_goal`` is what ``terminal_values`` count, for all seats.
        ``personality_share`` may be one for each environment. ``sides`` and
        ``seat_personalities``, (num_envs, max_players), set the two for all games instead.
        The draws have a random stream of their own, so the starts don't depend on them.

        With ``side_options``, one for each network, the player to act chooses among the
        moves that its network's allow: ``games.g1889_tournament.SEAT_OPTIONS``, which only
        take moves away or shift a train's top price by ¥1."""
        self.layout_version = packed_layout(config)
        self.game = game = get_game(config)

        from games.g1889_personalities import with_chances
        from games.g1889_ppo import PRIVATE_VALUES, STAT_NAMES
        from nn import get_model_input_spec

        assert not (personalities and own_personality), "the network being trained has one or draws them"
        self.cast = cast = with_chances(all_personalities(personalities, own_personality, opponents))  # (name, weight, chance)
        self._second_chances = np.array([0.0, *(chance * (name == "second") for name, _, chance in cast)], np.float32)
        own, network, kind = int(bool(own_personality)), 0, len(personalities) + bool(own_personality)
        seatings = []  # by opponent: its network, weight, and personality
        for path, weight, *rule in opponents:
            network, kind = network + (path != SELF), kind + bool(rule)
            seatings.append((0 if path == SELF else network, weight, kind if rule else own * (path == SELF)))
        self.stat_names = STAT_NAMES
        self.max_players = max_players = config.effective_max_players
        counts = range(config.effective_min_players, max_players + 1)
        weights = list(player_count_weights if player_count_weights is not None else [1.0] * len(counts))
        if num_envs % groups or num_envs < groups:
            raise ValueError(f"num_envs {num_envs} is not a multiple of groups {groups}")
        if num_workers < 1:
            raise ValueError(f"num_workers must be at least 1, got {num_workers}")
        if inputs_dtype not in ("float32", "float16"):
            raise ValueError(f"inputs_dtype must be float32 or float16, got {inputs_dtype!r}")
        if len(weights) != len(counts) or min(weights) < 0 or not sum(weights) > 0:
            raise ValueError(f"player_count_weights needs {len(counts)} weights, for {counts[0]}-{counts[-1]} players")
        sources = [opening_weight, *(weight for _, weight in starts)]
        if min(sources) < 0 or not sum(sources) > 0:
            raise ValueError(f"start weights must be >= 0 and not all 0, got {sources}")
        self.num_envs, self.num_workers, self.groups = num_envs, num_workers, groups
        self.group_size = num_envs // groups
        self.state_size = game.state_size(max_players)
        input_spec = get_model_input_spec(config)
        self.input_size = input_spec.input_size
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
            "networks": ((n, max_players), "uint8"), "ended_networks": ((n, max_players), "uint8"),
            "temperatures": ((n, max_players), "float32"),
            "trains": ((n,), "uint8"), "blocked": ((n,), i32), "personality_share": ((n,), "float64"),
            "personalities": ((n, max_players), "uint8"),
            "ended_personalities": ((n, max_players), "uint8"), "rule_acts": ((n, max_players), i32),
            "acted": ((n,), "uint8"),
            "private_prices": ((max_players + 1, len(PRIVATE_VALUES)), "float64"),
            "private_sales": ((num_workers, max_players + 1, len(PRIVATE_VALUES), 2), "int64"),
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
        self.networks, self.personalities = arrays["networks"], arrays["personalities"]  # each seat's in the current game
        self.temperatures = arrays["temperatures"]  # of each checkpoint's seat
        # 0: a decision that can't train the policy, a checkpoint's or one under a drawn personality.
        self.trains = arrays["trains"]
        self.blocked = arrays["blocked"]  # a legal slot that the seat, which learns, may not choose, or -1
        # Written by the parent: unified slots, and where the rule "second" chose them.
        self.actions, self.acted = arrays["actions"], arrays["acted"]
        # And what privates go for by the number of players, which the tweakers of the games
        # that start next go by. The option may also be one list for any number.
        self.private_prices = arrays["private_prices"]
        self.private_prices[:] = private_prices if len(private_prices) else PRIVATE_VALUES
        # What the last action did; all but ``done`` are valid only where it is set.
        self.done, self.terminal_values = arrays["done"], arrays["terminal_values"]
        self.net_worths, self.stats = arrays["net_worths"], arrays["stats"]
        self.ended_networks, self.ended_personalities = arrays["ended_networks"], arrays["ended_personalities"]
        self.rule_acts = arrays["rule_acts"]
        self._timing, self._private_sales = arrays["timing"], arrays["private_sales"]
        # The environments with opponents: as many of each group, which play in turn.
        tables = round(opponent_share * self.group_size)
        if sides is not None:
            assert sides.max() < len(side_options) and not opponents, "a side without options, or opponents beside sides"
            self.networks[:] = sides
        self.temperatures[:] = 1
        arrays["personality_share"][:] = personality_share
        if opponent_draw == "game":
            arrays["personality_share"][np.arange(n) % self.group_size < tables] = 0
        if seat_personalities is not None:
            assert seat_personalities.max() <= len(cast), "a seat's personality is not among them"
            self.personalities[:] = seat_personalities

        offsets = [0]
        for rows, _ in starts:
            arrays["start_rows"][offsets[-1]:offsets[-1] + len(rows)] = rows
            offsets.append(offsets[-1] + len(rows))
        shared = dict(
            config=config.to_json(), spec=spec, size=size, fd=fd, groups=groups, group_size=self.group_size,
            seed=seed, fill_options=input_spec.fill_options, player_counts=list(counts),
            player_count_weights=weights, source_weights=sources, start_offsets=offsets, side_options=list(side_options),
            envs_per_start=envs_per_start, cast=cast, drawn=len(personalities), own=own, opponents=seatings, tables=tables,
            opponent_draw=opponent_draw, opponent_alike=opponent_alike, log_temperatures=[math.log(t) for t in opponent_temperature],
            fixed_personalities=seat_personalities is not None, goal=own_goal,
            rule_options=dict(tweaker_spread=tweaker_spread, gobbler_premium=gobbler_premium),
            block_company_chance=block_company_chance,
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

    def second_chances(self, s: slice) -> np.ndarray | None:
        """``train.ppo.learner.second_choices``'s, for the environments in ``s``. None if no seat can have that rule."""
        if not self._second_chances.any():
            return None
        return self._second_chances[self.personalities[np.arange(s.start, s.stop), self.actor[s]]]

    def take_private_sales(self) -> np.ndarray:
        """By the number of players and the private, how many were sold and for how much in all,
        since the last call: in auctions from the opening, to the network being trained at seats
        without a personality. Call it between ``wait`` and ``send`` for every group."""
        sales = self._private_sales.sum(0)
        self._private_sales[:] = 0
        return sales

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

        from games.g1889_ppo import ClosedCompany, GameStats

        torch.set_num_threads(1)
        self.shared = shared
        self.config = config = TrainingConfig.from_json(shared["config"])
        self.game = game = get_game(config)
        self.max_players = config.effective_max_players
        self.arrays = arrays = _map_arrays(shared["fd"], shared["spec"], shared["size"])
        self.phase_offsets = np.array(game.policy.offsets)
        first, last = shared["block"]
        self.n = last - first
        self.blocks = [slice(g * shared["group_size"] + first, g * shared["group_size"] + last)
                       for g in range(shared["groups"])]
        self.rngs: dict[int, random.Random] = {}
        self.states: list[list[Any]] = []
        self.rows: list[list[np.ndarray]] = []
        self.stats = {i: GameStats() for block in self.blocks for i in range(block.start, block.stop)}
        root = game.new_game(self.max_players, self.max_players, 0)
        for block in self.blocks:
            rows = [arrays["states"][i] for i in range(block.start, block.stop)]
            for i, row in zip(range(block.start, block.stop), rows):
                self.rngs[i] = random.Random(f"{shared['seed']}/{i // shared['envs_per_start']}")
                row[:] = root._array
            self.rows.append(rows)
            self.states.append([game.scratch_state(root, row) for row in rows])
        # By network, the same rows seen under its options.
        self.views: list[list[list[Any]]] = []
        for options in shared["side_options"]:
            for name, value in options.items():
                assert hasattr(root, name), name
                setattr(root, name, value)
            self.views.append([[game.scratch_state(root, row) for row in rows] for rows in self.rows])
        self.cast: list[tuple[str, float, float]] = shared["cast"]
        self.fixed_personalities = arrays["personalities"].copy() if shared["fixed_personalities"] else None
        self.parts: dict[int, dict[int, Personality]] = {}  # by environment, and by seat
        self.part_rngs = {i: random.Random(f"{shared['seed']}/{i}/seats") for i in self.rngs}
        self.closed = {i: ClosedCompany(shared["block_company_chance"], random.Random(f"{shared['seed']}/{i}/closed"))
                       for i in self.rngs}
        self.ids = np.zeros((self.n, game.policy.max_action_size), np.uint16)
        self.id_rows = list(self.ids)
        self.id_range = np.arange(self.ids.shape[1])
        self.scratch: np.ndarray | None = None
        if arrays["inputs"].dtype == np.float16:
            self.scratch = np.zeros((_FILL_CHUNK, arrays["inputs"].shape[1]), np.float32)
            self.torch_scratch, self.torch_inputs = torch.from_numpy(self.scratch), torch.from_numpy(arrays["inputs"])
        self.timing, self.private_sales = arrays["timing"][shared["worker"]], arrays["private_sales"][shared["worker"]]

    def reset(self, i: int, state: Any) -> None:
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
        arrays["num_players"][i] = self.game.num_players_from_row(arrays["states"][i])
        self.stats[i].start(state, from_opening=kind == 0)
        self.closed[i].start()
        if self.cast or shared["opponents"]:
            self.seat(i, state)

    def seat(self, i: int, state: Any) -> None:
        """Draw the networks and personalities of environment ``i``'s new game."""
        from games.g1889_personalities import PERSONALITIES

        shared, arrays, rng, n = self.shared, self.arrays, self.part_rngs[i], int(self.arrays["num_players"][i])
        opponents, drawn = shared["opponents"], [weight for _, weight, _ in self.cast[:shared["drawn"]]]
        learner, opponent, kinds = rng.randrange(n), None, [shared["own"]] * n
        if opponents:
            arrays["networks"][i] = 0
        alike = shared["opponent_draw"] == "game"
        if shared["opponent_alike"]:
            alike = rng.random() < shared["opponent_alike"]
        for p in range(n):
            if p == learner:
                continue
            if i % shared["group_size"] < shared["tables"]:
                if opponent is None or not alike:
                    entry, = rng.choices(opponents, [weight for _, weight, _ in opponents])
                    opponent = *entry, math.exp(rng.uniform(*shared["log_temperatures"]))
                arrays["networks"][i, p], _, kinds[p], arrays["temperatures"][i, p] = opponent
            if not kinds[p] and rng.random() < arrays["personality_share"][i]:
                kinds[p], = rng.choices(range(1, len(drawn) + 1), drawn)
        if self.fixed_personalities is not None:
            kinds = self.fixed_personalities[i, :n].tolist()
        self.parts[i], arrays["personalities"][i] = {}, 0
        options = dict(shared["rule_options"], private_prices=arrays["private_prices"][n])
        for p, kind in enumerate(kinds):
            if kind:
                name, _, chance = self.cast[kind - 1]
                part = PERSONALITIES[name](p, chance, rng, options)
                if part.ready(state):
                    self.parts[i][p], arrays["personalities"][i, p] = part, kind

    def finish(self, i: int, state: Any) -> None:
        """Record environment ``i``'s finished game."""
        from mcts.evaluator import compute_terminal_values

        arrays, config = self.arrays, self.config
        scores = self.game.final_scores(state)
        n = len(scores)
        arrays["done"][i] = 1
        arrays["net_worths"][i] = 0
        arrays["net_worths"][i, :n] = scores
        arrays["terminal_values"][i] = 0
        arrays["terminal_values"][i, :n] = compute_terminal_values(
            scores, n, config.terminal_blend, config.terminal_rank_tau, config.terminal_margin_scale, self.shared["goal"])
        arrays["stats"][i] = self.stats[i].finish(state, int(arrays["decisions"][i]), scores)
        arrays["ended_networks"][i] = arrays["networks"][i]
        if self.cast:
            arrays["ended_personalities"][i], arrays["rule_acts"][i] = arrays["personalities"][i], 0
            for p, part in self.parts[i].items():
                arrays["rule_acts"][i, p] = part.acts

    def count_sales(self, i: int, sales: list[tuple[int, int, int]]) -> None:
        """Those of ``VecEnv.take_private_sales``, among environment ``i``'s."""
        for private, player, yen in sales:
            if not self.arrays["networks"][i, player] and not self.arrays["personalities"][i, player]:
                self.private_sales[self.arrays["num_players"][i], private] += 1, yen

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
        stats = [self.stats[i] for i in range(block.start, block.stop)]
        arrays["decisions"][block] += 1
        arrays["done"][block] = 0
        for i in np.flatnonzero(arrays["acted"][block]).tolist():
            self.parts[block.start + i][int(arrays["actor"][block.start + i])].count += 1
        for i, action in enumerate((actions - self.phase_offsets[phases]).tolist()):
            in_auction = stats[i].in_auction
            if in_auction:
                stats[i].before_auction_move(states[i], int(phases[i]), action)
            status = apply_action(states[i], action)
            if in_auction:
                self.count_sales(block.start + i, stats[i].after_auction_move(states[i]))
            if status:
                assert status == STATUS_GAME_OVER, f"action {action} is invalid in phase {phases[i]}"
                finished.append(i)
        applied = time.perf_counter()
        for i in finished:
            self.finish(block.start + i, states[i])
            self.reset(block.start + i, states[i])
        self.timing[0] += applied - start
        self.timing[1] += time.perf_counter() - applied

    def seen(self, group: int) -> list[Any]:
        """Write the group's actors, and whether their network learns, and return its states
        under their options."""
        arrays, block, states, active_player = self.arrays, self.blocks[group], self.states[group], self.game.active_player
        arrays["actor"][block] = [active_player(state) for state in states]
        networks = arrays["networks"][np.arange(block.start, block.stop), arrays["actor"][block]]
        arrays["trains"][block] = networks == 0
        if not self.views:
            return states
        return [self.views[network][group][i] for i, network in enumerate(networks.tolist())]

    def limit(self, block: slice, states: list[Any], phases: np.ndarray, counts: np.ndarray) -> None:
        """Leave the seats with a personality only the moves it allows. Unless it is the
        trained network's own, their decisions don't train the policy."""
        actors = self.arrays["actor"][block].tolist()
        for k, (state, phase, actor) in enumerate(zip(states, phases.tolist(), actors)):
            i = block.start + k
            part = self.parts[i].get(actor)
            if part is None or part.over(state):
                continue
            if phase in part.phases:
                ids = self.id_rows[k]
                kept = part.allowed(state, phase, ids[:counts[k]].tolist())
                if kept:
                    ids[:len(kept)], counts[k] = kept, len(kept)
            if not self.shared["own"]:
                self.arrays["trains"][i] = 0

    def close_company(self, block: slice, states: list[Any], phases: np.ndarray, counts: np.ndarray) -> None:
        """Keep everyone from starting the stock round's closed company: a seat that learns
        is told the slot, and another loses the move, unless it is its only one."""
        from games.g1889_ppo import STOCK

        for k in np.flatnonzero((phases == STOCK) & (counts > 1)).tolist():
            i, ids = block.start + k, self.id_rows[k]
            kept = ids[:counts[k]] != self.closed[i].action(states[k])
            if kept.all():
                continue
            if self.arrays["trains"][i]:
                self.arrays["blocked"][i] = self.phase_offsets[STOCK] + ids[kept.argmin()]
            else:
                counts[k] -= 1
                ids[:counts[k]] = ids[:counts[k] + 1][kept]

    def observe(self, group: int) -> None:
        """Write the group's current masks, columns, and inputs."""
        from games.g1889_ppo import follow_prices, settled_bid

        start = time.perf_counter()
        arrays, block, rows = self.arrays, self.blocks[group], self.rows[group]
        enumerate_actions, decision_phase = self.game.enumerate_policy_actions, self.game.decision_phase
        states = self.seen(group)
        bids = [settled_bid(state) for state in states]
        if max(bids) >= 0:
            for state, bid in zip(self.states[group], bids):
                if bid >= 0:
                    status = self.game.apply_action(state, bid)
                    assert status == STATUS_OK
            states = self.seen(group)
        if self.views:
            follow_prices(self.states[group], states)
        counts = np.array([enumerate_actions(state, ids) for state, ids in zip(states, self.id_rows)])
        phases = np.array([decision_phase(state) for state in states])
        assert counts.min() > 0 and phases.min() >= 0, "a state without a decision"
        if self.cast:
            self.limit(block, states, phases, counts)
        arrays["blocked"][block] = -1
        if self.shared["block_company_chance"]:
            self.close_company(block, states, phases, counts)
        env, k = np.nonzero(self.id_range < counts[:, None])
        legal = arrays["legal"][block]
        legal[:] = 0
        legal[env, self.phase_offsets[phases[env]] + self.ids[env, k]] = 1
        arrays["phase"][block] = phases
        enumerated = time.perf_counter()
        fill, options = self.game.fill_inputs_batch, dict(self.shared["fill_options"])
        assert fill is not None
        keep_one = np.array([state.train_price_keep_one for state in states], np.uint8)  # each actor's own
        if self.scratch is None:
            fill(rows, arrays["inputs"][block], self.max_players, **options | {"train_price_keep_one": keep_one})
        else:
            for i in range(0, self.n, _FILL_CHUNK):
                chunk = rows[i:i + _FILL_CHUNK]
                options["train_price_keep_one"] = keep_one[i:i + _FILL_CHUNK]
                fill(chunk, self.scratch, self.max_players, **options)
                at = block.start + i
                self.torch_inputs[at:at + len(chunk)].copy_(self.torch_scratch[:len(chunk)])
        self.timing[2] += enumerated - start
        self.timing[3] += time.perf_counter() - enumerated

    def run(self) -> None:
        import gc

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
    # A worker exits on its parent's EOF; if it hangs instead, the kernel kills
    # it with the parent.
    ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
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
