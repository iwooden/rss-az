"""Shikoku 1889 for live play on 18xx.games (1889/live-play.md).

Each time a bot is to act, its turn is planned afresh from the game's log, one
18xx.games action at a time:

1. Ruby loads the game, and our state is built from Ruby's (``load_state``), not
   by replaying the log through our engine: so whatever people did, undid, or did
   out of turn is in it. It must then agree with Ruby's, legal moves included.
2. The network decides under the options it was trained with (``_seen``), on the
   real state, whose own options are off, until its decisions make up an action.
3. Ruby makes the action and applies it to the game. Its state must be the one our
   engine expects after the decision. Only then is the action posted.

Anything else raises ``NeedsPerson``, and nothing is posted.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

import g1889.actions as A
import g1889.constants as K
from g1889.driver import DRIVER, STATUS_INVALID
from g1889.entities.turn import TURN
from g1889.state import GameState
from games import get_game
from games.g1889 import _scratch_state
from games.g1889_ppo import settled_bid
from games.g1889_starts import engine_options
from mcts.evaluator import NNEvaluator
from nn import get_model_input_spec
from train.checkpoint import load_model_from_checkpoint
from train.config import TrainingConfig

from .auto_actions import strip_post_action_metadata
from .g1889_ruby import RubyEngine
from .g1889_selfplay_log import Intent, action_label, decision_intent, only_dr_or_mf_besides_pass, route_intent
from .g1889_snapshot import Snapshot, compare, load_state
from .live_game import CheckpointRegistry, LiveGame, NeedsPerson, StaleGameState, raise_if_stale, resolve_eval_dtype

logger = logging.getLogger(__name__)

GAME = "1889"  # as 18xx.games titles it, and as our configs and models.json name it
MAX_POSTS = 200  # a president of every corp can need 70 in a row
TOP_CHOICES = 5  # of a decision's moves, in the output


@dataclass
class Choice:
    """A decision: the legal ids with their chances, and the one chosen. ``values``
    is what each player can expect, from -1 to 1, unless the chooser didn't look."""

    action: int
    ids: np.ndarray
    chances: np.ndarray
    values: np.ndarray | None = None


class Chooser(Protocol):
    """How the bot picks its moves. One that looks ahead belongs here; it should
    check ``should_stop`` now and then (``raise_if_stale``)."""

    def choose(self, view: GameState, should_stop: Callable[[], bool] | None) -> Choice:
        """Pick among two or more ``enumerate_policy_actions`` of ``view``, a state
        that is the chooser's to change."""
        ...


class PolicyChooser:
    """Plays the network's policy, as it was trained: no search. Samples a move in
    proportion to its chance to the power of 1 / ``temperature``, 0 meaning the
    likeliest."""

    def __init__(self, evaluator: NNEvaluator, temperature: float, rng: np.random.Generator | None = None) -> None:
        if temperature < 0:
            raise ValueError(f"the policy temperature must be 0 or more, not {temperature}")
        self._evaluator = evaluator
        self._temperature = temperature
        self._rng = rng or np.random.default_rng()

    def choose(self, view: GameState, should_stop: Callable[[], bool] | None) -> Choice:
        del should_stop
        priors, values, ids, _, _ = self._evaluator.evaluate(view)
        best = int(priors.argmax())
        if self._temperature == 0:
            return Choice(int(ids[best]), ids, priors, values)
        weights = (priors.astype(np.float64) / priors[best]) ** (1 / self._temperature)
        return Choice(int(self._rng.choice(ids, p=weights / weights.sum())), ids, priors, values)


def load_position(snap: Snapshot, max_players: int) -> GameState:
    """Our state of Ruby's position, all engine options off, as people may make the
    moves our training leaves out."""
    state = load_state(snap, len(snap["players"]), max_players)
    # Our engine asks for the private moves before the lay, where Ruby takes both.
    if snap["game"]["step"] == "Track" and TURN.step(state) == K.STEP_TRACK:
        TURN.set_step(state, K.STEP_BUY_PRIVATE_PRE)
        if len(_legal(state)) == 1:
            TURN.set_step(state, K.STEP_TRACK)
    elif TURN.step(state) == K.STEP_ER_BONUS and TURN.return_step(state) == K.STEP_TRACK:
        TURN.set_return_step(state, K.STEP_BUY_PRIVATE_PRE)
    return state


class G1889LiveEngine:
    """One checkpoint, playing live."""

    def __init__(self, config: TrainingConfig, chooser: Chooser, ruby: RubyEngine, *, model_output: bool = False) -> None:
        self.config = config
        self.min_players = config.effective_min_players
        self.max_players = config.effective_max_players
        self._chooser = chooser
        self._ruby = ruby
        self._options = engine_options(config)
        self._model_output = model_output

    @classmethod
    def from_checkpoint(cls, path: Path, device: torch.device, ruby: RubyEngine, *, temperature: float,
                        eval_dtype: str | None = None, model_output: bool = False) -> G1889LiveEngine:
        model, config, checkpoint = load_model_from_checkpoint(path, device)
        if config.game != GAME:
            raise ValueError(f"{path} is a checkpoint of {config.game}, not {GAME}")
        model.eval()
        evaluator = NNEvaluator(
            get_game(config), model, device, num_players=config.effective_max_players,
            eval_dtype=resolve_eval_dtype(config, eval_dtype), input_spec=get_model_input_spec(config),
        )
        engine = cls(config, PolicyChooser(evaluator, temperature), ruby, model_output=model_output)
        logger.info("Loaded 1889 model %s, epoch %s: %d-%d players, temperature %s, engine options %s", path,
                    checkpoint.get("epoch", "?"), engine.min_players, engine.max_players, temperature, engine._options)
        return engine

    def validate_player_count(self, num_players: int) -> None:
        if not self.min_players <= num_players <= self.max_players:
            raise ValueError(f"the 1889 checkpoint plays with {self.min_players}-{self.max_players} players, not {num_players}")

    # ------------------------------------------------------------------ turns

    def process_turn(self, game_data: dict, bot_player_idx: int, *, bot_user_id: Any = None,
                     should_stop: Callable[[], bool] | None = None, **_: Any) -> list[dict]:
        """The bot's next action, which leads where our engine expects by Ruby's
        account; none when Ruby waits for another player."""
        synced = self._sync(game_data)
        if str(bot_user_id) not in map(str, synced["acting"]):
            return []
        with _at(synced):
            state = self._load(synced)
            if TURN.active_player(state) != bot_player_idx:
                raise NeedsPerson(f"our engine waits for player {TURN.active_player(state)}, not for {bot_player_idx}")
            intent, rests = self._plan(state, synced, should_stop)
            action = self._propose(game_data, intent, rests)
            raise_if_stale(should_stop)
            return [action]

    def evaluate_turn(self, game_data: dict, request: Any = None) -> bool:
        """Print the decisions up to the next action, whoever's turn it is, and the
        action as Ruby takes it; False once the game is over."""
        del request
        synced = self._sync(game_data)
        if not synced["acting"]:
            return False
        with _at(synced):
            intent, rests = self._plan(self._load(synced), synced, None, show=True)
            print(f"  Action: {self._propose(game_data, intent, rests)}", flush=True)
        return True

    # ------------------------------------------------------------------- sync

    def _sync(self, game_data: dict) -> dict[str, Any]:
        """Ruby's account of the game as it stands (``g1889_live.rb``)."""
        synced = self._ruby.request("sync", game=game_data)
        if "refused" in synced:
            raise NeedsPerson(synced["refused"])
        return synced

    def _load(self, synced: dict[str, Any]) -> GameState:
        """Our state of the position, which agrees with Ruby's."""
        state = load_position(synced["state"], self.max_players)
        if differences := compare(state, synced["state"]):
            raise NeedsPerson(f"our state is not Ruby's: {'; '.join(differences)}")
        return state

    # ------------------------------------------------------------------- plan

    def _plan(self, start: GameState, synced: dict[str, Any], should_stop: Callable[[], bool] | None,
              show: bool = False, first: int | None = None) -> tuple[Intent, list[GameState]]:
        """Decide from ``start`` on, beginning with ``first`` if given, until the decisions
        complete an action. Returns it as the composer's intent, with every state that Ruby
        may wait at after it: ``start`` itself, if the action only closes a step our engine
        is past, and from the decision on each that the driver passed by itself, and where
        it stopped."""
        state, given = self._copy(start), first
        while True:
            raise_if_stale(should_stop)
            history: list[tuple[np.ndarray, int, int]] = []
            if A.get_decision_phase_py(state) < 0:  # Ruby's Route step, which our engine runs by itself
                DRIVER.advance(state, history)
            else:
                chosen = self._decide(state, synced, should_stop, show) if given is None else given
                given = None
                if DRIVER.apply_action(state, chosen, history) == STATUS_INVALID:
                    raise NeedsPerson("our engine refused the move chosen")
            for i, (row, phase, action) in enumerate(history):
                view = self._view_of(row, state)
                intent = (decision_intent(view, phase, action, forced=i > 0) if phase >= 0
                          else route_intent(view) if action == K.STEP_ROUTE else None)
                if intent is not None:
                    if first is None and (sooner := self._sooner(start, state, synced, should_stop, show)) is not None:
                        return self._plan(start, synced, should_stop, show, sooner)
                    later = [self._view_of(row, state) for row, phase, action in history[i + 1:]
                             if phase >= 0 or action == K.STEP_ROUTE]
                    return _by_user(intent, synced["players"]), [start, *later, *self._skip_sr_turns(state)]

    def _sooner(self, start: GameState, after: GameState, synced: dict[str, Any],
                should_stop: Callable[[], bool] | None, show: bool) -> int | None:
        """DR's exchange or MF's port tile, if the player at ``start`` must make it before the
        action that leads to ``after``: Ruby ends their SR turn with the action, or skips
        their next, as nothing else is left to do there, and the network would make it then."""
        if A.get_decision_phase_py(start) != K.DPHASE_STOCK:
            return None
        offered = set(_legal(start)) & {K.STOCK_DR, K.STOCK_MF}
        for state in self._skip_sr_turns(after) if offered else ():
            if (A.get_decision_phase_py(state) == K.DPHASE_STOCK and only_dr_or_mf_besides_pass(state)
                    and TURN.active_player(state) == TURN.active_player(start)
                    and (action := self._decide(state, synced, should_stop, show)) in offered):
                return action
        return None

    def _decide(self, state: GameState, synced: dict[str, Any], should_stop: Callable[[], bool] | None,
                show: bool) -> int:
        """The network's choice at ``state``, under the options it was trained with."""
        state.train_price_keep_one = self.config.train_price_keep_one  # a price stands for what the network meant
        view = self._seen(state, synced["state"]["game"]["pass_payouts"][1])
        if (bid := settled_bid(view)) >= 0:  # training makes this bid by itself
            return bid
        ids = _legal(view, A.enumerate_policy_actions_py)
        if not len(ids):
            logger.warning("The checkpoint's options leave no move at %s; choosing from every legal one", _describe(synced))
            view = self._copy(state)
            ids = _legal(view)
        phase = A.get_decision_phase_py(view)
        choice = (Choice(int(ids[0]), ids, np.ones(1)) if len(ids) == 1
                  else self._chooser.choose(self._copy(view), should_stop))
        if show or self._model_output:
            print(_format_choice(view, phase, choice, synced), flush=True)
        return choice.action

    def _seen(self, state: GameState, payouts_since_sale: int) -> GameState:
        """A copy of ``state`` under the checkpoint's engine options."""
        view = self._copy(state)
        for name, value in self._options.items():
            setattr(view, name, value)
        if self.config.auction_pass_limit > 0:  # then the engine counts the payouts since the last sale
            TURN.set_auction_pass_payouts(view, payouts_since_sale)
        return view

    def _copy(self, state: GameState) -> GameState:
        return _scratch_state(state, state._array.copy())

    def _view_of(self, row: np.ndarray, state: GameState) -> GameState:
        view = GameState.from_array(row, TURN.num_players(state), self.max_players)
        view.train_price_keep_one = state.train_price_keep_one
        return view

    def _skip_sr_turns(self, state: GameState) -> Iterator[GameState]:
        """``state``, and where the game goes on from it past the SR turns that offer
        nothing but DR's exchange or MF's port tile, which Ruby skips."""
        state = self._copy(state)
        yield self._copy(state)
        while A.get_decision_phase_py(state) == K.DPHASE_STOCK and only_dr_or_mf_besides_pass(state):
            DRIVER.apply_action(state, K.STOCK_PASS)
            yield self._copy(state)

    # ---------------------------------------------------------------- propose

    def _propose(self, game_data: dict, intent: Intent, rests: list[GameState]) -> dict[str, Any]:
        """``intent``'s next action, once Ruby took it and stands where we expect."""
        reply = self._ruby.request("propose", game=game_data, intent=intent)
        if "refused" in reply:
            raise NeedsPerson(f"Ruby refuses {intent}: {reply['refused']}")
        differences: list[list[str]] = []
        for rest in rests if reply["closing"] else rests[1:]:
            differences.append(compare(rest, reply["state"]))
            if not differences[-1]:
                return strip_post_action_metadata(reply["action"])
        raise NeedsPerson(f"after {reply['action']} our state is not Ruby's: {'; '.join(min(differences, key=len))}")


class _at:
    """Turns any failure inside into a ``NeedsPerson`` that says where the game stood."""

    def __init__(self, synced: dict[str, Any]) -> None:
        self._synced = synced

    def __enter__(self) -> None:
        pass

    def __exit__(self, kind: Any, error: BaseException | None, trace: Any) -> None:
        if isinstance(error, NeedsPerson):
            error.position = _describe(self._synced)
        elif isinstance(error, Exception) and not isinstance(error, StaleGameState):
            raise NeedsPerson(f"{type(error).__name__}: {error}", _describe(self._synced)) from error


def _legal(state: GameState, enumerate_actions: Callable[[GameState, np.ndarray], int] = A.enumerate_legal_actions_py,
           ) -> np.ndarray:
    ids = np.empty(K.MAX_ACTION_SIZE, dtype=np.uint16)
    return ids[:enumerate_actions(state, ids)]


def _by_user(intent: Intent, users: list) -> Intent:
    """``intent`` with 18xx.games' user ids in place of the self-play log's seat + 1."""
    players = {"player"} | ({"entity"} if intent.get("entity_type") == "player" else set())
    return {key: users[value - 1] if key in players else value for key, value in intent.items()}


def _describe(synced: dict[str, Any]) -> str:
    """Where the game stands: ``OR 3.1, step BuyTrain of AR, waiting for anna``."""
    snap: Snapshot = synced["state"]
    game = snap["game"]
    number = f"{game['turn']}.{game['round_num']}" if game["round"] == "OR" else game["turn"]
    names = [player["name"] for player in snap["players"] if player["id"] in synced["acting"]]
    return (f"{game['round']} {number}, step {game['step']} of {(game['current_entity'] or {}).get('id')}, "
            f"waiting for {', '.join(names)}")


def _format_choice(view: GameState, phase: int, choice: Choice, synced: dict[str, Any]) -> str:
    order = np.argsort(-choice.chances, kind="stable")
    moves = [f"{'*' if choice.ids[i] == choice.action else ''}{action_label(view, phase, int(choice.ids[i]))} "
             f"{choice.chances[i]:.1%}" for rank, i in enumerate(order)
             if rank < TOP_CHOICES or choice.ids[i] == choice.action]
    lines = [f"### 1889, {_describe(synced)}: {K.DecisionPhase(phase).name.removeprefix('DPHASE_')}",
             f"  Moves: {', '.join(moves)}"]
    if choice.values is not None:
        names = [player["name"] for player in synced["state"]["players"]]
        lines.append("  Values: " + ", ".join(f"{name} {value:+.2f}" for name, value in zip(names, choice.values)))
    return "\n".join(lines)


class G1889ModelRegistry(CheckpointRegistry):
    """Loads 1889's checkpoints as games need them. All share one Ruby program."""

    def __init__(self, models_config: dict[str, str], checkpoint_dir: Path | None, device: torch.device,
                 **options: Any) -> None:
        super().__init__(models_config, checkpoint_dir)
        self._device = device
        self._options = options
        self._ruby = RubyEngine()
        self._engines: dict[Path, G1889LiveEngine] = {}

    def get_engine(self, num_players: int) -> G1889LiveEngine:
        if not self._config:
            raise ValueError(f'models.json names no checkpoint for {GAME}, as in {{"{GAME}": {{"3-5": "PATH"}}}}')
        path = self._resolve_checkpoint_path(num_players)
        if path not in self._engines:
            self._engines[path] = G1889LiveEngine.from_checkpoint(path, self._device, self._ruby, **self._options)
        engine = self._engines[path]
        engine.validate_player_count(num_players)
        return engine


def live_game(models_config: dict[str, str], checkpoint_dir: Path | None, device: torch.device, *,
              temperature: float, eval_dtype: str | None = None, model_output: bool = False) -> LiveGame:
    """1889 for the move worker. ``models_config`` is its part of ``models.json``."""
    registry = G1889ModelRegistry(models_config, checkpoint_dir, device, temperature=temperature, eval_dtype=eval_dtype,
                                  model_output=model_output)
    return LiveGame(registry, max_posts=MAX_POSTS, strict=True)
