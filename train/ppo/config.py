"""``PPOConfig``: the ``"ppo"`` section of a training config's JSON file.

The rest of the file is a ``TrainingConfig``, which PPO shares with the search
pipeline and stores in its checkpoints. PPO reads from it the game, its engine
options and player range, the model, ``terminal_*``, ``optimizer``,
``learning_rate``, ``weight_decay``, ``grad_clip``, ``value_loss_weight``,
``num_epochs``, ``num_workers``, ``seed``, and the checkpoint and TensorBoard
directories. Its search settings are for tournaments and analysis later.

``num_workers`` belongs to the machine, not to the recipe: on a remote one, at
least the number of logical processors (AGENTS.md, "Remote machines"). The games'
starts do not depend on it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from mcts.evaluator import GOALS
from train.config import TrainingConfig

AMP_DTYPES = (None, "float16", "bfloat16")
VALUE_TARGETS = ("gae", "final")
EVAL_POSITIONS = ("opening", "sr1", "q1", "q2", "q3", "q4")
OPPONENT_DRAWS = ("game", "seat")
SELF = "self"  # among ``opponents``: the network being trained


def all_personalities(
    personalities: Sequence[Sequence[Any]], own_personality: Sequence[Any], opponents: Sequence[Sequence[Any]],
) -> list[tuple[Any, ...]]:
    """Those of ``PPOConfig``'s three options as (name, weight) or (name, weight, chance).
    A seat's is known by its place in this order, from 1."""
    own = [(own_personality[0], 1.0, *own_personality[1:])] if own_personality else []
    return [*map(tuple, personalities), *own, *((rule[0], weight, *rule[1:]) for _, weight, *rule in opponents if rule)]


@dataclass(frozen=True)
class PPOConfig:
    # --- Games ---
    num_envs: int = 2048      # games in progress
    rollout_steps: int = 64   # decisions a game makes in one iteration
    # Where new games start: the opening, or a position drawn from a file
    # (path, weight; paths are relative to the repo root).
    opening_weight: float = 1.0
    starts: list[tuple[str, float]] = field(default_factory=list)
    # From the opening, one weight a player count, fewest first; empty = equal.
    player_count_weights: list[float] = field(default_factory=list)
    # In opponent_share of the environments, one seat a game, drawn at random, learns, and
    # opponents play the others: (checkpoint path, weight), or with a personality (below)
    # that its seats always have, (path, weight, name) or (path, weight, name, chance).
    # opponent_draw "game": one of them, drawn by weight, has all the other seats. "seat":
    # each is drawn by itself, and the path "self" stands for the network being trained,
    # which learns there too unless the seat has a personality. With the chance
    # opponent_alike, a game's first draw has all the other seats with "seat" too.
    opponents: list[tuple[str, float] | tuple[str, float, str] | tuple[str, float, str, float]] = field(
        default_factory=list)
    opponent_share: float = 0.0
    opponent_draw: str = "game"
    opponent_alike: float = 0.0
    # The temperature of the checkpoints' moves, drawn with each opponent between these
    # two, evenly in its logarithm. The network being trained always plays at 1.
    opponent_temperature: tuple[float, float] = (1.0, 1.0)
    # Personalities: (name, weight) or (name, weight, chance). In each game every seat but
    # one, drawn at random, has one with the chance personality_share, drawn by weight. The
    # network at the seat plays it, but its rule (games/g1889_personalities.py) limits the
    # moves it may choose from, or chooses, with ``chance`` each time that it can. Those
    # seats' decisions don't train the policy. In opponents' environments only "seat" draws
    # them, for the seats that have none by their entry in opponents.
    personalities: list[tuple[str, float] | tuple[str, float, float]] = field(default_factory=list)
    personality_share: float = 0.0
    # A tweaker values a private at the average price over the last private_price_iterations
    # iterations of those that the network being trained won at seats without a personality,
    # with as many players, plus an offset of up to tweaker_spread either way. private_prices,
    # in yen from the first private to the last, stand in where there are none, and so in a
    # run's first games; empty = the face values.
    private_prices: list[float] = field(default_factory=list)
    private_price_iterations: int = 10
    tweaker_spread: int = 10
    # A gobbler pays up to this share of a private's face value more than that. At 0.25 the
    # others outbid it too often: at 4 players, among three of our best network, it ends with
    # 2.3 privates, at 0.5 with 3.3, and at 0.6 or more with 3.9. Four such networks have 1.75.
    gobbler_premium: float = 0.6
    # A second-choice player leaves the likeliest move only for one of at least this chance.
    second_floor: float = 0.05
    # Instead: (name) or (name, chance), a personality of every seat that the network being
    # trained plays. These seats learn, from the decisions that the rule leaves open.
    own_personality: tuple[()] | tuple[str] | tuple[str, float] = ()
    # Blocked moves, so that the network also tries, and trains on, what it has all but
    # ruled out. With block_move_chance, a decision of a seat that learns has its likeliest
    # move blocked: if it draws that, it draws again from the rest. With block_company_chance,
    # a stock round has a company, drawn at random, that nobody may start in it. A move made
    # because another was blocked trains against all moves, the blocked one too, and the
    # advantages of the decisions before it don't count what it led to.
    block_move_chance: float = 0.0
    block_company_chance: float = 0.0
    # What the network being trained plays for (mcts/evaluator.py's GOALS): "finish", as
    # high a place as it can, "first", that place alone, or "not last". The other two make
    # opponents with another attitude to risk. This run alone has the goal: its matches, and
    # all else that reads the checkpoints, count every place.
    own_goal: str = "finish"

    # --- Update ---
    iterations_per_epoch: int = 60
    minibatch_size: int = 1024
    gae_lambda: float = 0.98  # over every player's decisions, not only one's own
    # The critic's targets. "gae": the advantage's own, which bootstrap from the
    # critic within gae_lambda's reach. "final": the games' results, for
    # final_share of the decisions, once their games are over. "final" makes a
    # trained network stronger, and one that starts from random weights weaker:
    # final_from has that many iterations use "gae" first.
    value_targets: str = "gae"
    final_share: float = 0.125
    final_from: int = 0
    clip: float = 0.2         # of the new/old probability ratio
    entropy_weight: float = 0.005
    # Pull the policy towards that of anchor, a checkpoint: anchor_weight times the KL from
    # the policy to it is a loss at every decision that trains the policy.
    anchor: str = ""
    anchor_weight: float = 0.05
    # A move's log-probability by the anchor counts as at least this, e^-12 being 1 in
    # 160,000: one that it rules out costs no more, however unlikely it finds it.
    anchor_min_log_prob: float = -12.0
    # Keep the chance of withholding at or above this at every dividend with a
    # choice (0 = off). Withholding loses on average, so a policy left alone
    # drops it within minutes, and then never sees the cases where it pays.
    withhold_floor: float = 0.0
    # The loss on a chance below the floor is this times ln(floor / chance).
    withhold_floor_weight: float = 0.5
    # N: at every choice, keep at least 1 in N for the moves other than the likeliest
    # (100: it gets at most 99%; 0 = off), as a floor under each legal move, an equal
    # share of that. A move that is all but ruled out is never tried, so the policy
    # can't learn that it was wrong about it.
    certainty_cap: int = 0
    # The loss on each move below its floor is this times ln(floor / chance). It holds a
    # move at its floor unless the others are better by more than this / floor, in
    # standard deviations of the advantage: 0.6 for 0.002 at 1 in 300. A network trained
    # without the cap has most moves far below their floors, and a hard push flattens its
    # play: 0.02 lost it 0.9 a game within 30 iterations, and it was still weaker after
    # 960 than with 0.002, which was level with no cap in matches.
    certainty_cap_weight: float = 0.002
    # The learning rate is scaled up or down, within lr_scale_range, to keep the
    # KL from the policy that played to the updated one near target_kl: times
    # lr_scale_up after an iteration whose KL is below target_kl / target_kl_band, and
    # divided by lr_scale_down after one above target_kl * target_kl_band. At 1 the
    # first never raises it, and the second never lowers it.
    target_kl: float = 0.02
    target_kl_band: float = 1.5
    lr_scale_up: float = 1.1
    lr_scale_down: float = 1.3
    lr_scale_range: tuple[float, float] = (0.1, 3.0)
    # That KL counts only moves whose chance, when played, had a logarithm above this:
    # e^-6 is 1 in 403. A rarer move's chance changes by large factors without mattering.
    # So a move held at certainty_cap's floor doesn't count where that floor is lower: at
    # 100 with six or more legal moves, at 500 always.
    kl_min_log_prob: float = -6.0
    warmup_iterations: int = 5
    # Train on this share of the decisions, drawn by the size of their policy
    # gradient, each with at least keep_floor's chance (0 if it can train nothing),
    # and reweighted so the expected gradient is unchanged (1889/v3-design.md §2.11). 1 = all.
    keep_fraction: float = 0.33
    keep_floor: float = 0.2
    # Evaluation, checkpoints, and play use an average of the weights over about
    # 1 / (1 - ema_decay) iterations.
    ema_decay: float = 0.98
    amp_dtype: str | None = "float16"  # autocast on a GPU; None = fp32

    # --- Evaluation: raw-policy matches, two seats against two at 4 players ---
    eval_interval: int = 1  # epochs; 0 = never
    eval_opponents: list[str] = field(default_factory=list)  # checkpoint paths
    eval_positions: list[str] = field(default_factory=lambda: ["opening", "sr1", "q1", "q2"])
    eval_positions_path: str = "g1889/data/human_starts_v3_test.npz"
    eval_games: int = 256
    eval_temperature: float = 0.5

    # --- Operation ---
    # torch.compile the networks, which takes a minute at the start, and batch Muon's
    # steps. None = on NVIDIA alone: ROCm's compiler is unreliable.
    compile: bool | None = None
    # Exit with every thread's traceback if an iteration or evaluation takes
    # longer, so that a wrapper can resume a hung run. 0 = never.
    stall_minutes: float = 10.0

    def __post_init__(self) -> None:
        def require(ok: bool, message: str) -> None:
            if not ok:
                raise ValueError(f"ppo: {message}")

        for name in ("num_envs", "rollout_steps", "iterations_per_epoch", "minibatch_size", "eval_games"):
            value = getattr(self, name)
            require(isinstance(value, int) and not isinstance(value, bool) and value >= 1,
                    f"{name} must be an integer >= 1, got {value!r}")
        require(self.num_envs % 2 == 0 and self.eval_games % 2 == 0, "num_envs and eval_games must be even")
        require(self.minibatch_size <= self.num_envs * self.rollout_steps * self.keep_fraction / 2,
                "minibatch_size must be at most half the rows an iteration trains on")
        weights = [weight for _, weight, *_ in self.opponents]
        require(not weights or min(weights) >= 0 and sum(weights) > 0, "opponents' weights must be >= 0 and not all 0")
        require(bool(self.opponents) == (self.opponent_share > 0) and self.opponent_share <= 1,
                f"opponents need an opponent_share in (0, 1], and it needs opponents, got {self.opponent_share}")
        require(not weights or round(self.opponent_share * (self.num_envs // 2)) > 0,
                "opponent_share gives no environment")
        require(0 < self.opponent_temperature[0] <= self.opponent_temperature[1],
                f"opponent_temperature must be a range above 0, got {self.opponent_temperature}")
        require(self.opponent_draw in OPPONENT_DRAWS, f"opponent_draw must be one of {OPPONENT_DRAWS}, got {self.opponent_draw!r}")
        require(0 <= self.opponent_alike <= (self.opponent_draw == "seat"),
                f'opponent_alike must be in [0, 1], and 0 without opponent_draw "seat", got {self.opponent_alike}')
        own = [rule for path, _, *rule in self.opponents if path == SELF]
        require(not own or self.opponent_draw == "seat", f'"{SELF}" among opponents needs opponent_draw "seat"')
        if rules := all_personalities(self.personalities, self.own_personality, self.opponents):
            from games.g1889_personalities import with_chances
            from games.g1889_ppo import BID_STEP, PRIVATE_NAMES

            chances = [chance for *_, chance in with_chances(rules)]
            require(0 < min(chances) and max(chances) <= 1, f"personalities' chances must be in (0, 1], got {chances}")
            require(len(self.private_prices) in (0, len(PRIVATE_NAMES)) and min(self.private_prices, default=0) >= 0,
                    f"private_prices must be {len(PRIVATE_NAMES)} of at least 0, or none, got {self.private_prices}")
            require(self.tweaker_spread >= 0 and self.tweaker_spread % BID_STEP == 0,
                    f"tweaker_spread must be a multiple of {BID_STEP}, got {self.tweaker_spread}")
        if self.personalities:
            names, weights = zip(*((name, weight) for name, weight, *_ in self.personalities))
            require(len(set(names)) == len(names), f"personalities must differ, got {names}")
            require(min(weights) >= 0 and sum(weights) > 0, "personalities' weights must be >= 0 and not all 0")
            require(round(self.opponent_share * (self.num_envs // 2)) < self.num_envs // 2
                    or self.opponent_draw == "seat" and any(len(entry) == 2 for entry in self.opponents),
                    'personalities need environments without opponents, or opponent_draw "seat" and an opponent without one')
            require(not self.own_personality, "own_personality can't be combined with personalities")
        require(self.own_personality[:1] != ("second",),
                'own_personality can\'t be "second": it would learn from moves that its policy did not draw')
        require(isinstance(self.private_price_iterations, int) and self.private_price_iterations >= 1,
                f"private_price_iterations must be an integer >= 1, got {self.private_price_iterations!r}")
        require(self.gobbler_premium >= 0, f"gobbler_premium must be >= 0, got {self.gobbler_premium}")
        require(0 <= self.second_floor <= 0.5, f"second_floor must be in [0, 0.5], got {self.second_floor}")
        require(not (self.own_personality and any(own)), f'"{SELF}" can\'t have a personality beside own_personality')
        for name in ("block_move_chance", "block_company_chance"):
            require(0 <= getattr(self, name) <= 1, f"{name} must be in [0, 1], got {getattr(self, name)}")
        require(self.own_goal in GOALS, f"own_goal must be one of {GOALS}, got {self.own_goal!r}")
        require(bool(self.personalities) == (self.personality_share > 0) and self.personality_share <= 1,
                f"personalities need a personality_share in (0, 1], and it needs them, got {self.personality_share}")
        require(0 <= self.gae_lambda <= 1, f"gae_lambda must be in [0, 1], got {self.gae_lambda}")
        require(self.value_targets in VALUE_TARGETS, f"value_targets must be one of {VALUE_TARGETS}")
        require(0 < self.final_share <= self.keep_fraction, "final_share must be in (0, keep_fraction]")
        require(isinstance(self.final_from, int) and self.final_from >= 0,
                f"final_from must be an integer >= 0, got {self.final_from!r}")
        require(not self.final_from or self.value_targets == "final", 'final_from needs value_targets "final"')
        require(self.clip > 0 and self.target_kl > 0, "clip and target_kl must be positive")
        require(self.entropy_weight >= 0, "entropy_weight must be >= 0")
        require(0 < self.anchor_weight < float("inf"), f"anchor_weight must be finite and above 0, got {self.anchor_weight}")
        require(float("-inf") < self.anchor_min_log_prob < 0,
                f"anchor_min_log_prob must be finite and below 0, got {self.anchor_min_log_prob}")
        require(0 <= self.withhold_floor < 0.5, f"withhold_floor must be in [0, 0.5), got {self.withhold_floor}")
        require(isinstance(self.certainty_cap, int) and (self.certainty_cap == 0 or self.certainty_cap > 2),
                f"certainty_cap must be 0 or an integer above 2 (1 in N), got {self.certainty_cap!r}")
        for name in ("withhold_floor_weight", "certainty_cap_weight"):
            value = getattr(self, name)
            require(0 < value < float("inf"), f"{name} must be finite and above 0, got {value}")
        require(float("-inf") < self.kl_min_log_prob < 0,
                f"kl_min_log_prob must be finite and below 0, got {self.kl_min_log_prob}")
        for name in ("target_kl_band", "lr_scale_up", "lr_scale_down"):
            value = getattr(self, name)
            require(1 <= value < float("inf"), f"{name} must be finite and at least 1, got {value}")
        low, high = self.lr_scale_range
        require(0 < low <= 1 <= high, f"lr_scale_range must hold 1, got {self.lr_scale_range}")
        require(0 < self.keep_floor <= self.keep_fraction <= 1,
                f"need 0 < keep_floor <= keep_fraction <= 1, got {self.keep_floor} and {self.keep_fraction}")
        require(0 <= self.ema_decay < 1, f"ema_decay must be in [0, 1), got {self.ema_decay}")
        require(self.compile in (None, False, True), f"compile must be null, false, or true, got {self.compile!r}")
        require(self.amp_dtype in AMP_DTYPES, f"amp_dtype must be one of {AMP_DTYPES}, got {self.amp_dtype!r}")
        unknown = sorted(set(self.eval_positions) - set(EVAL_POSITIONS))
        require(not unknown, f"unknown eval_positions {unknown}; choose from {EVAL_POSITIONS}")
        require(self.eval_temperature > 0, "eval_temperature must be positive")
        require(self.eval_interval >= 0 and self.stall_minutes >= 0 and self.warmup_iterations >= 0,
                "eval_interval, stall_minutes, and warmup_iterations must be >= 0")

    @property
    def frozen(self) -> list[str]:
        """The paths of the networks among ``opponents``, which are numbered in this order, from 1."""
        return [path for path, *_ in self.opponents if path != SELF]

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> PPOConfig:
        if unknown := sorted(set(values) - {f.name for f in fields(cls)}):
            raise ValueError(f"ppo: unknown fields {unknown}")
        values = dict(values)
        if "starts" in values:
            values["starts"] = [(str(path), float(weight)) for path, weight in values["starts"]]
        if "opponents" in values:
            values["opponents"] = [(str(path), float(weight), *map(str, rule[:1]), *map(float, rule[1:]))
                                   for path, weight, *rule in values["opponents"]]
        if "personalities" in values:
            values["personalities"] = [(str(name), *map(float, rest)) for name, *rest in values["personalities"]]
        if "private_prices" in values:
            values["private_prices"] = [float(price) for price in values["private_prices"]]
        if values.get("own_personality"):
            name, *chance = values["own_personality"]
            values["own_personality"] = (str(name), *map(float, chance))
        for name in {"lr_scale_range", "opponent_temperature"} & set(values):
            low, high = values[name]
            values[name] = (float(low), float(high))
        return cls(**values)


def load_config(path: str | Path) -> tuple[TrainingConfig, PPOConfig]:
    """A JSON file's training config and its ``"ppo"`` section."""
    data = json.loads(Path(path).read_text())
    if "ppo" not in data:
        raise ValueError(f'{path} has no "ppo" section: it is not a config for train.ppo')
    ppo = PPOConfig.from_dict(data.pop("ppo"))
    if unknown := sorted(set(data) - set(TrainingConfig.__dataclass_fields__)):
        raise ValueError(f"{path}: unknown fields {unknown}")
    config = TrainingConfig(**data)
    if config.aux_nw_loss_weight:
        raise ValueError(f"{path}: PPO does not train the auxiliary net-worth head; set aux_nw_loss_weight to 0")
    if config.checkpoint_interval < 1 or config.num_workers < 1:
        raise ValueError(f"{path}: checkpoint_interval and num_workers must be at least 1")
    if config.value_head_lr_scale != 1.0:
        raise ValueError(f"{path}: PPO has one learning rate; set value_head_lr_scale to 1")
    return config, ppo
