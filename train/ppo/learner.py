"""PPO: rollouts by the current policy, advantages, and the update.

Every seat of every game plays the network's own move probabilities, but for other
networks' seats (``train.ppo.opponents``), and where a personality limits the moves or
makes them (``PPOConfig.personalities``). An iteration has each game make
``rollout_steps`` decisions, then trains on them once and throws them away.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import time
from collections import deque
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import torch
from torch.nn import functional as F

from nn import create_model
from nn.model_contract import OPTIONAL_INPUTS, optional_inputs
from train.config import TrainingConfig
from train.gpu import detect_gpu
from train.optimizers import BatchedMuon, make_optimizers
from train.ppo.config import SELF, PPOConfig, all_personalities
from train.ppo.vec_env import ROOT, VecEnv


def forward(
    model: torch.nn.Module, inputs: torch.Tensor, legal: torch.Tensor, amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 logits (illegal slots at about -1e9) and every player's value."""
    with torch.autocast(inputs.device.type, amp_dtype, enabled=amp_dtype is not None):
        logits, values = model(inputs, legal)
    return logits.float(), values.float()


def second_choices(
    logits: torch.Tensor, legal: torch.Tensor, chances: torch.Tensor, actions: torch.Tensor,
    floor: float = PPOConfig.second_floor, generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``actions``, (N, 1), as drawn from ``logits`` at any temperature, but by the personality
    "second" in the rows that have it, and where its rule acted. With p1 and p2 the chances of
    the two likeliest legal moves at temperature 1, it plays the second with the chance
    ``chances`` * p2 / p1 if p2 is at least ``floor``. ``chances``, (N,), are
    ``VecEnv.second_chances``: 0 in the rows without it."""
    top, moves = logits.masked_fill(~legal, float("-inf")).softmax(-1).topk(2)
    first, second = top.split(1, 1)
    draws = torch.rand(first.shape, device=first.device, generator=generator)
    acted = (second >= floor) & (draws * first < chances[:, None] * second)
    return moves[:, 1:].where(acted, actions), acted


Forward = Callable[
    [torch.nn.Module, torch.Tensor, torch.Tensor, "torch.dtype | None"], tuple[torch.Tensor, torch.Tensor]]


def compiles(ppo: PPOConfig, device: torch.device) -> bool:
    return detect_gpu(device.type).vendor == "nvidia" if ppo.compile is None else ppo.compile


def make_forward(ppo: PPOConfig, device: torch.device) -> Forward:
    """``forward``, compiled if the run ``compiles``: once for each architecture and
    batch size it meets, so give it few. The networks stay plain modules, so
    checkpoints are the same either way."""
    return torch.compile(forward, dynamic=False) if compiles(ppo, device) else forward


def amp_dtype(ppo: PPOConfig, device: torch.device) -> torch.dtype | None:
    return getattr(torch, ppo.amp_dtype) if ppo.amp_dtype and device.type == "cuda" else None


def advantages(
    values: torch.Tensor, terminal: torch.Tensor, done: torch.Tensor, gae_lambda: float,
    forced: torch.Tensor | None = None,
) -> torch.Tensor:
    """GAE for every player at every decision, undiscounted, over all players' decisions.

    ``values`` is (T + 1, N, P), the last row for the states the rollout stops
    at. ``done[t, n]`` marks a decision that ended its game, whose outcome is
    ``terminal[t, n]``. Added to ``values[:T]`` it is the critic's target. What
    follows a ``forced`` decision counts for it, but not for those before it, which
    end at the critic's value of the position it was made in.
    """
    out = torch.zeros_like(terminal)
    last, cut = torch.zeros_like(values[0]), torch.zeros_like(done[0])[:, None]
    for t in reversed(range(len(terminal))):
        over = done[t][:, None]
        following = torch.where(over, terminal[t], values[t + 1])
        last = following - values[t] + gae_lambda * last.masked_fill(over | cut, 0.0)
        out[t] = last
        if forced is not None:
            cut = forced[t][:, None]
    return out


def draw_around(logits: torch.Tensor, actions: torch.Tensor, blocked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``actions`` (N, 1), drawn from ``logits``, but where one is its row's ``blocked`` slot
    (N; -1 for none), another drawn from the rest; and which those are."""
    forced = actions == blocked[:, None]
    rest = torch.where(forced, logits.scatter(1, actions, float("-inf")), logits)
    return torch.where(forced, torch.multinomial(rest.float().softmax(-1), 1), actions), forced.squeeze(1)


def keep_chances(sizes: torch.Tensor, useful: torch.Tensor, fraction: float, floor: float) -> torch.Tensor:
    """The chance to train on each row: ``clip(c * size, floor, 1)``, with ``c``
    set so that they average ``fraction``; 0 for rows that are not ``useful``.
    Where those leave too few, the useful ones that have a size are all kept.

    With each kept row weighted by 1 / chance, the expected gradient is that of
    all rows, and chances in proportion to a row's gradient make its noise the
    least for this many rows. The floor bounds the weights, and keeps rows that
    matter only to the critic.
    """
    if fraction >= 1:
        return useful.to(sizes.dtype)
    low, high = -30.0, 30.0  # log c
    for _ in range(50):
        middle = (low + high) / 2
        if ((sizes * np.exp(middle)).clamp(floor, 1.0) * useful).mean() < fraction:
            low = middle
        else:
            high = middle
    return (sizes * np.exp(high)).clamp(floor, 1.0) * useful


def personality_metrics(
    names: list[str], players: np.ndarray, kinds: np.ndarray, results: np.ndarray, acts: np.ndarray,
) -> dict[str, float]:
    """By personality, over finished games (rows; a seat's personality is the k-th of
    ``names``, from 1, or 0): its seats' mean result, that of the seats without any in
    the same games, and how often a game its rule acted."""
    plain = (kinds == 0) & (np.arange(kinds.shape[1]) < players[:, None])
    metrics = {}
    for k, name in enumerate(names, 1):
        seats = kinds == k
        if seats.any():
            metrics[f"{name}_result"] = float(results[seats].mean())
            metrics[f"{name}_others_result"] = float(results[plain & seats.any(1, keepdims=True)].mean())
            metrics[f"{name}_acts"] = float(acts[seats].mean())
    return metrics


def opponent_metrics(networks: np.ndarray, learns: np.ndarray, results: np.ndarray) -> dict[str, float]:
    """Over finished games (rows; a seat's network is the one being trained, 0, or a
    checkpoint, from 1): the mean result of the seats that learn where a checkpoint has
    a seat, and that of each checkpoint's seats."""
    learns = learns & (networks > 0).any(1, keepdims=True)
    metrics = {"result_against_opponents": float(results[learns].mean())} if learns.any() else {}
    return metrics | {f"opponent_{k}_result": float(results[networks == k].mean()) for k in np.unique(networks[networks > 0])}


def _print_seats(ppo: PPOConfig, cast: list[tuple[str, float, float]]) -> None:
    """Who has the games' seats, for the start of the log. ``cast`` is ``VecEnv``'s."""
    acts = iter([f"acts with chance {chance:g}" for *_, chance in cast])
    if ppo.block_move_chance or ppo.block_company_chance:
        print(f"Blocked: the likeliest move at {ppo.block_move_chance:.3g} of the decisions that train the policy, and a "
              f"company's start in {ppo.block_company_chance:.3g} of the stock rounds")
    if ppo.own_goal != "finish":
        print(f"The network being trained plays for one thing: {ppo.own_goal}")
    if ppo.own_personality:
        print(f"The network being trained has the personality {ppo.own_personality[0]} ({next(acts)}) at all its seats")
    if ppo.personalities:
        where = "" if not ppo.opponents else (
            " in the games without opponents" if ppo.opponent_draw == "game" else ", unless its opponent comes with one")
        print(f"Every seat but one has a personality with chance {ppo.personality_share:g}{where}: "
              + ", ".join(f"{name} (weight {weight:g}, {next(acts)})" for name, weight, *_ in ppo.personalities))
    if ppo.opponents:
        entries, k = [], 0
        for path, weight, *rule in ppo.opponents:
            k += path != SELF
            has = f", {rule[0]}, {next(acts)}" if rule else ""
            entries.append(f"{path if path == SELF else f'{k}. {path}'} (weight {weight:g}{has})")
        others = "each other seat draws" if ppo.opponent_draw == "seat" else "the others all have"
        if ppo.opponent_alike:
            others += f" (in {ppo.opponent_alike:.0%} of the games: the others all have)"
        print(f"In {ppo.opponent_share:.0%} of the environments one seat learns, and {others} one of: {', '.join(entries)}")


class Rollout:
    """The games in progress and the last iteration's decisions, on the device."""

    def __init__(
        self, config: TrainingConfig, ppo: PPOConfig, device: torch.device, seed: int | str,
        private_sales: deque[np.ndarray] | None = None,
    ) -> None:
        """``private_sales`` are ``Learner``'s, which the rollouts add theirs to."""
        from games.g1889_ppo import PRIVATE_VALUES, withhold_probe
        from games.g1889_starts import load_start_positions
        from train.ppo.opponents import Opponents, load_opponent

        self.ppo, self.opponents = ppo, Opponents(config, ppo, device)
        others = list(self.opponents.models)
        if ppo.anchor:
            others.append(load_opponent(ppo.anchor, config, torch.device("cpu"))[0].model)
        # The games' inputs serve every network.
        config = dataclasses.replace(config, **optional_inputs(config, *(cast(Any, model).cfg for model in others)))
        counts = list(config.iter_player_counts())
        starts = []
        for path, weight in ppo.starts:
            positions = load_start_positions(ROOT / path, config.effective_max_players)
            starts.append((positions.rows[np.isin(positions.num_players, counts)], weight))
            if not len(starts[-1][0]):
                raise ValueError(f"{path} has no positions with {counts} players")
        self.private_sales: deque[np.ndarray] = (
            deque(maxlen=ppo.private_price_iterations) if private_sales is None else private_sales)
        self.first_prices, self.players = np.array(ppo.private_prices or PRIVATE_VALUES, float), config.effective_max_players
        self.env = env = VecEnv(
            config, num_envs=ppo.num_envs, num_workers=config.num_workers, seed=seed,
            opening_weight=ppo.opening_weight,
            starts=starts,
            player_count_weights=ppo.player_count_weights or None,
            side_options=self.opponents.side_options,
            personalities=ppo.personalities, personality_share=ppo.personality_share, own_personality=ppo.own_personality,
            own_goal=ppo.own_goal, block_company_chance=ppo.block_company_chance,
            opponents=ppo.opponents, opponent_share=ppo.opponent_share, opponent_draw=ppo.opponent_draw,
            opponent_alike=ppo.opponent_alike, opponent_temperature=ppo.opponent_temperature,
            private_prices=self.private_prices(), tweaker_spread=ppo.tweaker_spread, gobbler_premium=ppo.gobbler_premium,
        )
        _print_seats(ppo, env.cast)
        steps, envs, players = ppo.rollout_steps, ppo.num_envs, env.max_players
        self.steps, self.device, self.amp_dtype = steps, device, amp_dtype(ppo, device)
        self.forward = make_forward(ppo, device)

        def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype, device=device)

        # One row more than the steps: the states the rollout stops at.
        self.inputs = zeros(steps + 1, envs, env.input_size, dtype=torch.float16)
        self.legal = zeros(steps + 1, envs, env.legal.shape[1], dtype=torch.bool)
        self.values = zeros(steps + 1, envs, players)
        self.actions = zeros(steps, envs, dtype=torch.long)
        self.own = zeros(steps, envs, dtype=torch.bool)  # those that train the policy: VecEnv.trains
        self.forced = zeros(steps, envs, dtype=torch.bool)  # those made because another move was blocked
        # The trained network's, whoever chose the action; a forced one's among the rest.
        self.log_probs = zeros(steps, envs)
        # Length of the policy loss's gradient on the logits, for an advantage of 1.
        self.gradients = zeros(steps, envs)
        self.actors = zeros(steps, envs, dtype=torch.long)
        self.num_players = zeros(steps, envs, dtype=torch.long)
        self.done = zeros(steps, envs, dtype=torch.bool)
        self.terminal = zeros(steps, envs, players)
        self.dividend_phase, self.withhold_slot = withhold_probe(env.game)

    def private_prices(self) -> np.ndarray:
        """By the number of players, what each private has gone for in the iterations kept, or else by the config."""
        sales = sum(self.private_sales, np.zeros((self.players + 1, len(self.first_prices), 2)))
        return np.where(sales[..., 0], sales[..., 1] / np.maximum(sales[..., 0], 1), self.first_prices)

    def _private_metrics(self) -> dict[str, float]:
        """Take in the iteration's sales of privates: their average prices, over all numbers of players."""
        from games.g1889_ppo import PRIVATE_NAMES

        self.private_sales.append(sales := self.env.take_private_sales())
        self.env.private_prices[:] = self.private_prices()
        return {f"price_{name}": yen / sold for name, (sold, yen) in zip(PRIVATE_NAMES, sales.sum(0).tolist()) if sold}

    def collect(self, model: torch.nn.Module) -> tuple[np.ndarray, dict[str, float]]:
        """Have ``model``, and the opponents at their seats, make ``steps``
        decisions in every game. Returns the stats of the finished games without
        opponents (rows of ``env.stat_names``), and metrics."""
        env, ppo, opponents, finished = self.env, self.ppo, self.opponents, []
        withheld, dividends = torch.zeros((), device=self.device), 0
        blocking, blocked = bool(ppo.block_move_chance or ppo.block_company_chance), torch.empty(0)
        model.eval()
        with torch.no_grad():
            for t in range(self.steps + 1):
                for g in range(env.groups):
                    # At t = 0 the group still shows the states the last rollout
                    # stopped at, and what led to them is already recorded.
                    env.wait(g)
                    s = env.slice(g)
                    if t > 0:
                        self._put(self.done[t - 1, s], env.done[s])
                        self._put(self.terminal[t - 1, s], env.terminal_values[s])
                        over = np.flatnonzero(env.done[s]) + s.start
                        finished.append([a[over] for a in (
                            env.stats, env.ended_networks, env.ended_personalities, env.terminal_values, env.rule_acts)])
                    self._put(self.inputs[t, s], env.inputs[s])
                    self._put(self.legal[t, s], env.legal[s])
                    if t == self.steps:
                        _, self.values[t, s] = self.forward(
                            model, self.inputs[t, s], self.legal[t, s], self.amp_dtype)
                        continue
                    # Every copy to the device comes before the networks: it waits for
                    # the work queued there, which the opponents' would then not join.
                    self._put(self.actors[t, s], env.actor[s])
                    self._put(self.num_players[t, s], env.num_players[s])
                    self._put(self.own[t, s], env.trains[s])
                    dividend = (env.phase[s] == self.dividend_phase) & (env.networks[s] == 0).all(1) & (env.trains[s] == 1)
                    dividends += int(dividend.sum())
                    dividend = torch.from_numpy(dividend).to(self.device)
                    chances = env.second_chances(s)
                    second = None if chances is None else torch.from_numpy(chances).to(self.device)
                    if blocking:
                        blocked = torch.from_numpy(env.blocked[s]).to(self.device, torch.long)
                    turns = opponents.turns(env, s)
                    logits, self.values[t, s] = self.forward(
                        model, self.inputs[t, s], self.legal[t, s], self.amp_dtype)
                    log_probs = F.log_softmax(logits, -1)
                    probs = log_probs.exp()
                    action = torch.multinomial(probs, 1)
                    acted = None
                    if second is not None:
                        action, acted = second_choices(logits, self.legal[t, s], second, action, ppo.second_floor)
                    if blocking:
                        drawn = torch.rand(len(action), device=self.device) < ppo.block_move_chance
                        drawn &= self.own[t, s] & (self.legal[t, s].sum(1) > 1) & (blocked < 0)
                        blocked = torch.where(drawn, logits.argmax(1), blocked)
                        action, forced = draw_around(logits, action, blocked)
                        self.forced[t, s] = forced
                        # A forced move trains the choice among the rest: on all moves it would
                        # teach, far more often than the policy plays them, that they are worse.
                        out = torch.zeros_like(self.legal[t, s]).scatter(1, blocked.clamp_min(0)[:, None], forced[:, None])
                        self.legal[t, s] &= ~out
                        log_probs = F.log_softmax(logits.masked_fill(out, -1e9), -1)
                    opponents.play(turns, self.inputs[t, s], self.legal[t, s], action, self.amp_dtype, second, acted)
                    env.actions[s] = action.squeeze(1).cpu().numpy()
                    if acted is not None:
                        env.acted[s] = acted.squeeze(1).cpu().numpy()
                    env.send(g)
                    withheld += (probs[:, self.withhold_slot] * dividend).sum()
                    probs = log_probs.exp()
                    self.actions[t, s] = action.squeeze(1)
                    self.log_probs[t, s] = log_probs.gather(1, action).squeeze(1)
                    chosen = probs.gather(1, action).squeeze(1)
                    others = (probs.square().sum(1) - chosen.square()).clamp_min(0)
                    self.gradients[t, s] = (others + (1 - chosen).square()).sqrt()
        stats, networks, kinds, results, acts = map(np.concatenate, zip(*finished))
        players = stats[:, env.stat_names.index("num_players")]
        learns = (networks == 0) & (np.arange(env.max_players) < players[:, None])
        if not ppo.own_personality:
            learns &= kinds == 0
        names = [name for name, *_ in all_personalities(ppo.personalities, ppo.own_personality, ())]
        metrics = {"withhold_probability": float(withheld) / max(dividends, 1)} | self._private_metrics()
        metrics |= opponent_metrics(networks, learns, results) | personality_metrics(names, players, kinds, results, acts)
        return stats[(networks == 0).all(1)], metrics

    @staticmethod
    def _put(target: torch.Tensor, source: np.ndarray) -> None:
        target.copy_(torch.from_numpy(source))

    def close(self) -> None:
        self.env.close()


class FinalResults:
    """Decisions held back until their games end, to train the critic on the results.

    They keep their places in fixed blocks of memory: on ROCm, blocks that grow
    and shrink with the games fill the card within a few iterations.
    """

    def __init__(self, share: float, rollout: Rollout) -> None:
        steps, envs, players = rollout.terminal.shape
        # Room for 12 rollouts' decisions; a game lasts about 7, and one waits for half of it.
        room, device = int(12 * share * steps * envs) + 1, rollout.done.device
        self.share = share
        self.inputs = rollout.inputs.new_zeros(room, rollout.inputs.shape[2])
        self.legal = rollout.legal.new_zeros(room, rollout.legal.shape[2])
        self.results = rollout.terminal.new_zeros(room, players)
        self.players, self.env, self.game = torch.zeros(3, room, dtype=torch.long, device=device)
        self.waiting, self.ready = torch.zeros(2, room, dtype=torch.bool, device=device)
        self.over = torch.zeros(envs, dtype=torch.long, device=device)  # games each environment has finished

    def add(self, rollout: Rollout) -> None:
        """Hold back a share of the rollout's decisions, and give those held
        whose games it ended their results."""
        done = rollout.done.long()
        chosen = torch.nonzero((torch.rand(done.shape, device=done.device) < self.share) & ~rollout.forced)
        places = torch.nonzero(~(self.waiting | self.ready)).squeeze(1)[:len(chosen)]
        t, n = chosen[torch.randperm(len(chosen), device=done.device)[:len(places)]].unbind(1)
        games = self.over + done.cumsum(0) - done  # each decision's game, counted in its environment
        self.inputs[places], self.legal[places] = rollout.inputs[t, n], rollout.legal[t, n]
        self.players[places], self.env[places], self.game[places] = rollout.num_players[t, n], n, games[t, n]
        self.waiting[places] = True

        ended = done.sum(0)
        results = rollout.terminal.new_zeros(len(ended), int(ended.max()) + 1, rollout.terminal.shape[2])
        at, env = torch.nonzero(done, as_tuple=True)
        results[env, (games - self.over)[at, env]] = rollout.terminal[at, env]
        order = self.game - self.over[self.env]  # among the games the environment ended in this rollout
        now = torch.nonzero(self.waiting & (order < ended[self.env])).squeeze(1)
        self.results[now] = results[self.env[now], order[now]]
        self.waiting[now], self.ready[now] = False, True
        self.over += ended

    def take(self, batches: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The places of ready decisions, (batches, size), and which players of
        them to train on: none where there were too few. They are free again at the next ``add``."""
        ready = torch.nonzero(self.ready).squeeze(1)
        ready = ready[torch.randperm(len(ready), device=ready.device)[:batches * size]]
        self.ready[ready] = False
        # Spread over the batches, the short ones filled up with place 0.
        places = torch.zeros(batches * size, dtype=torch.long, device=ready.device)
        places[:len(ready)] = ready
        seated = torch.arange(self.results.shape[1], device=ready.device) < self.players[places][:, None]
        seated[len(ready):] = False
        return places.view(size, batches).T, seated.view(size, batches, -1).transpose(0, 1).float()


class Learner:
    """The network, its average, the optimizers, and the PPO update.

    ``model`` is trained and plays the games. ``average``, a moving average of
    its weights, is what evaluation, checkpoints, and play use.
    """

    def __init__(self, config: TrainingConfig, ppo: PPOConfig, device: torch.device) -> None:
        self.config, self.ppo, self.device = config, ppo, device
        self.model = create_model(config).to(device)
        self.average = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.forward = make_forward(ppo, device)
        muon = BatchedMuon if compiles(ppo, device) else torch.optim.Muon
        self.optimizers = [o for o in make_optimizers(self.model, config, muon) if o is not None]
        self.amp_dtype = amp_dtype(ppo, device)
        self.scaler = torch.amp.GradScaler(  # type: ignore[attr-defined]
            device.type, init_scale=1024.0, enabled=self.amp_dtype == torch.float16)
        self.anchor: torch.nn.Module | None = None
        if ppo.anchor:
            from train.ppo.opponents import load_opponent
            self.anchor = load_opponent(ppo.anchor, config, device)[0].model
        self.final_results: FinalResults | None = None
        self.iteration = 0  # finished
        self.epoch = 0  # finished
        self.epoch_start = 0  # iterations before the epoch in progress
        self.games = 0
        self.decisions = 0
        self.lr_scale = 1.0
        # The last iterations' VecEnv.take_private_sales, which Rollout adds to.
        self.private_sales: deque[np.ndarray] = deque(maxlen=ppo.private_price_iterations)

    @property
    def learning_rate(self) -> float:
        warmup = min(1.0, (self.iteration + 1) / max(self.ppo.warmup_iterations, 1))
        return self.config.learning_rate * warmup * self.lr_scale

    def iterate(self, rollout: Rollout) -> dict[str, float]:
        """One iteration: play, then train on it. Returns its metrics by TensorBoard tag."""
        start = time.perf_counter()
        finished, played = rollout.collect(self.model)
        collected = time.perf_counter()
        metrics = self.update(rollout)
        self.iteration += 1
        if self.iteration - self.epoch_start >= self.ppo.iterations_per_epoch:
            self.epoch, self.epoch_start = self.epoch + 1, self.iteration
        self.games += int(rollout.done.sum())
        self.decisions += rollout.done.numel()
        metrics |= {f"games/{name}": value for name, value in played.items()}
        metrics |= {
            "progress/games": self.games,
            "progress/decisions": self.decisions,
            "time/collect_seconds": collected - start,
            "time/train_seconds": time.perf_counter() - collected,
        }
        # Games from other positions start partway, so only the opening's are comparable.
        names = rollout.env.stat_names
        opening = finished[finished[:, names.index("from_opening")] == 1]
        if len(opening):
            means = zip(names, opening.mean(0).tolist())
            metrics |= {f"games/{name}": mean for name, mean in means if name not in ("from_opening", "num_players")}
        return metrics

    def update(self, rollout: Rollout) -> dict[str, float]:
        """One pass over (a share of) the rollout's decisions, in minibatches."""
        config, ppo, device = self.config, self.ppo, self.device
        steps, size = rollout.steps, ppo.minibatch_size
        gae = advantages(rollout.values, rollout.terminal, rollout.done, ppo.gae_lambda, rollout.forced)
        old_values = rollout.values[:steps].flatten(0, 1)
        inputs, legal = rollout.inputs[:steps].flatten(0, 1), rollout.legal[:steps].flatten(0, 1)
        targets, actions = gae.flatten(0, 1) + old_values, rollout.actions.flatten()
        old_log_probs = rollout.log_probs.flatten()
        # The policy trains on the actor's own advantage, where it had a choice.
        choice = (legal.sum(1) > 1) & rollout.own.flatten()
        advantage = gae.flatten(0, 1).gather(1, rollout.actors.flatten()[:, None]).squeeze(1)
        forced = advantage[rollout.forced.flatten()]
        advantage = (advantage - advantage[choice].mean()) / (advantage[choice].std() + 1e-8)
        # The critic trains on every player in the game.
        seated = (torch.arange(targets.shape[1], device=device) < rollout.num_players.flatten()[:, None]).float()
        seated *= ~rollout.forced.flatten()[:, None]  # what the policy didn't choose says little of the position
        errors = ((targets - old_values).square() * seated).sum()
        explained = 1 - errors / (targets.square() * seated).sum()

        # On final results the critic has rows of its own. These then train only
        # the policy, and one without a choice of its own, such as an opponent's, nothing.
        on_results = ppo.value_targets == "final" and self.iteration >= ppo.final_from
        chances = keep_chances(
            advantage.abs() * rollout.gradients.flatten() * choice, choice if on_results else torch.ones_like(choice),
            ppo.keep_fraction, ppo.keep_floor)
        rows = torch.randperm(len(actions), device=device)
        rows = rows[torch.rand(len(rows), device=device) < chances[rows]]
        minibatches = rows[:len(rows) // size * size].view(-1, size)
        assert len(minibatches), "an iteration keeps less than a minibatch"
        final = None
        places, in_final = torch.zeros(2, len(minibatches), 0, device=device)
        if ppo.value_targets == "final" and not self.final_results:
            # Before final_from too: a run short of memory for them fails at its start.
            self.final_results = FinalResults(ppo.final_share, rollout)
        if self.final_results and on_results:
            # Up to a quarter more than are held back an iteration, so that when
            # many games end at once the critic catches up.
            final = self.final_results
            final.add(rollout)
            places, in_final = final.take(len(minibatches), round(1.25 * size * ppo.final_share / ppo.keep_fraction))

        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                group["lr"] = self.learning_rate
        self.model.train()
        history = []
        for i, j, players in zip(minibatches, places, in_final, strict=True):
            x, mask = inputs[i], legal[i]
            if final:
                x, mask = torch.cat([x, final.inputs[j]]), torch.cat([mask, final.legal[j]])
            logits, values = self.forward(self.model, x, mask, self.amp_dtype)
            logits = logits[:size]
            weight = 1 / chances[i]
            log_probs = F.log_softmax(logits, -1)
            log_ratio = log_probs.gather(1, actions[i][:, None]).squeeze(1) - old_log_probs[i]
            # An opponent's move can be so unlikely here that its ratio overflows.
            log_ratio = log_ratio.where(choice[i], 0.0)
            ratio = log_ratio.exp()
            decided = choice[i] * weight
            decided = decided / decided.sum().clamp_min(1e-8)
            clipped = ratio.clamp(1 - ppo.clip, 1 + ppo.clip)
            policy_loss = -(torch.min(ratio * advantage[i], clipped * advantage[i]) * decided).sum()
            entropy = -((log_probs.exp() * log_probs.clamp_min(-50)).sum(1) * decided).sum()
            if final:
                values, wanted, valued = values[size:], final.results[j], players
            else:
                wanted, valued = targets[i], seated[i] * weight[:, None]
            value_loss = ((values - wanted).square() * valued).sum() / valued.sum().clamp_min(1e-8)
            loss = policy_loss - ppo.entropy_weight * entropy + config.value_loss_weight * value_loss
            away = torch.zeros((), device=device)  # the KL to the anchor
            if self.anchor:
                with torch.no_grad():
                    anchored, _ = self.forward(self.anchor, inputs[i], legal[i], self.amp_dtype)
                    anchored = F.log_softmax(anchored, -1).clamp_min(ppo.anchor_min_log_prob)
                away = ((log_probs.exp() * (log_probs.clamp_min(-50) - anchored)).sum(1) * decided).sum()
                loss = loss + ppo.anchor_weight * away
            if ppo.withhold_floor:
                withhold = log_probs[:, rollout.withhold_slot].where(legal[i, rollout.withhold_slot], 0.0)
                shortfall = (math.log(ppo.withhold_floor) - withhold).clamp_min(0)
                loss = loss + ppo.withhold_floor_weight * (shortfall * decided).sum()
            if ppo.certainty_cap:
                moves = legal[i].sum(1, keepdim=True)
                floors = -(ppo.certainty_cap * (moves - 1).clamp_min(1)).log()
                shortfall = (floors - log_probs.where(legal[i], 0.0)).clamp_min(0).sum(1)
                loss = loss + ppo.certainty_cap_weight * (shortfall * decided).sum()
            norm = self._step(loss)
            with torch.no_grad():
                likely = old_log_probs[i] > ppo.kl_min_log_prob
                kl = ((ratio - 1 - log_ratio) * decided * likely).sum()
                history.append(torch.stack([policy_loss, value_loss, entropy, kl, norm, away]))
        steps_taken = torch.stack(history)
        skipped = int((~steps_taken[:, 4].isfinite()).sum())
        # How far the policy got: the KL over the pass's last quarter.
        final_kl = float(steps_taken[-max(1, len(steps_taken) // 4):, 3].nanmean())
        steps_taken[~steps_taken.isfinite()] = float("nan")
        policy_loss, value_loss, entropy, _, norm, away = steps_taken.nanmean(0).tolist()
        metrics = {
            "ppo/policy_loss": policy_loss,
            "ppo/value_loss": value_loss,
            "ppo/explained_variance": float(explained),
            "ppo/entropy": entropy,
            "ppo/kl": final_kl,
            "ppo/grad_norm": norm,
            "ppo/learning_rate": self.learning_rate,
            "ppo/skipped_steps": skipped,
            "ppo/trained_share": minibatches.numel() / len(actions),
            "ppo/final_rows": int(in_final[..., 0].sum()) if final else 0,
        }
        if len(forced):
            metrics |= {
                "ppo/forced_share": len(forced) / int(choice.sum()),
                "ppo/forced_advantage": float(forced.mean()),
                "ppo/forced_better": float((forced > 0).float().mean()),
            }
        if self.anchor:
            metrics["ppo/anchor_kl"] = away
        self._adapt_learning_rate(final_kl)
        self._update_average()
        return metrics

    def _step(self, loss: torch.Tensor) -> torch.Tensor:
        """An optimizer step, or none if a gradient overflowed. Returns the gradient's norm."""
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        for optimizer in self.optimizers:
            self.scaler.unscale_(optimizer)
        limit = self.config.grad_clip or float("inf")
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), limit)
        # The scaler would skip only the optimizer whose own gradients overflowed.
        if norm.isfinite():
            for optimizer in self.optimizers:
                self.scaler.step(optimizer)
        self.scaler.update()
        return norm

    def _adapt_learning_rate(self, kl: float) -> None:
        ppo = self.ppo
        low, high = ppo.lr_scale_range
        if kl < ppo.target_kl / ppo.target_kl_band:
            self.lr_scale = min(high, self.lr_scale * ppo.lr_scale_up)
        elif kl > ppo.target_kl * ppo.target_kl_band:
            self.lr_scale = max(low, self.lr_scale / ppo.lr_scale_down)

    def _update_average(self) -> None:
        # Early on, a shorter average forgets the untrained weights.
        decay = min(self.ppo.ema_decay, (self.iteration + 1) / (self.iteration + 10))
        with torch.no_grad():
            for average, weight in zip(self.average.parameters(), self.model.parameters(), strict=True):
                average.lerp_(weight, 1 - decay)

    def start_from(self, weights: dict[str, Any], config: TrainingConfig) -> None:
        """Begin training at ``weights``, a network of ``config``'s, instead of random ones."""
        for option in ("dividend_record", *OPTIONAL_INPUTS, "skip_repeats"):
            if getattr(config, option) and not getattr(self.config, option):
                raise ValueError(f"the starting weights have {option}: this run needs {option} too")
        weights = cast(Any, self.model).weights_from(weights, config)
        self.model.load_state_dict(weights)
        self.average.load_state_dict(weights)

    def state_dict(self) -> dict[str, Any]:
        """What a resume needs besides ``average``, a checkpoint's model."""
        return {
            "model": self.model.state_dict(),
            "optimizers": [optimizer.state_dict() for optimizer in self.optimizers],
            "scaler": self.scaler.state_dict(),
            "iteration": self.iteration,
            "epoch": self.epoch,
            "epoch_start": self.epoch_start,
            "games": self.games,
            "decisions": self.decisions,
            "lr_scale": self.lr_scale,
            "private_sales": [sales.tolist() for sales in self.private_sales],
        }

    def load_state_dict(self, average: dict[str, Any], state: dict[str, Any]) -> None:
        self.average.load_state_dict(average)
        self.model.load_state_dict(state["model"])
        for optimizer, saved in zip(self.optimizers, state["optimizers"], strict=True):
            # The settings are this run's config's, not the checkpoint's.
            settings = [{k: v for k, v in group.items() if k != "params"} for group in optimizer.param_groups]
            optimizer.load_state_dict(saved)
            for group, configured in zip(optimizer.param_groups, settings, strict=True):
                group.update(configured)
        if state["scaler"]:  # empty from a run without fp16
            self.scaler.load_state_dict(state["scaler"])
        self.iteration, self.games = state["iteration"], state["games"]
        self.epoch, self.epoch_start = state["epoch"], state["epoch_start"]
        self.decisions, self.lr_scale = state["decisions"], state["lr_scale"]
        self.private_sales.extend(map(np.array, state.get("private_sales", ())))  # older checkpoints lack them
