"""A stand-in for 18xx.games, for live play tests: one 1889 game, kept by the Ruby
engine as the site keeps it (``site.rb``), behind the API client's methods, with
the game feed and the move worker of ``utils_18xx`` listening to it. No network,
no threads: ``play`` runs the worker's queue until no bot has anything to do."""

from __future__ import annotations

import copy
import queue
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from utils_18xx.api_client import ApiClient, PermanentError, RequestAborted
from utils_18xx.auto_actions import strip_post_action_metadata
from utils_18xx.g1889_live import GAME
from utils_18xx.g1889_ruby import RubyEngine
from utils_18xx.game_feed import GameFeedManager, StatusFn
from utils_18xx.live import MoveWorker
from utils_18xx.live_game import AttentionLog, LiveGame

PLAYERS = [{"id": 101 + i, "name": name} for i, name in enumerate(("anna", "ben", "cleo", "dirk", "emma"))]


def new_game(num_players: int, seed: int, **settings: Any) -> dict[str, Any]:
    """A game as the site has it once started."""
    return {
        "id": seed, "title": GAME, "description": "", "players": PLAYERS[:num_players], "actions": [], "status": "active",
        "settings": {"seed": seed, "optional_rules": [], **settings}, "user_settings": None, "created_at": 0,
    }


class _Bus:
    def subscribe(self, channel: str, position: int = -1) -> None:
        pass

    def unsubscribe(self, channel: str) -> None:
        pass


class Site:
    """``game`` is the site's JSON of the game so far, and ``bots`` are the seats the bots hold."""

    def __init__(self, ruby: RubyEngine, game: dict[str, Any], live_game: LiveGame, bots: list[int], feed_dir: Path,
                 status_fn: StatusFn | None = None) -> None:
        self.ruby = ruby
        self.game = ruby.request("start", game=game)
        self.fetches = 0
        self.posts: list[tuple[int, dict[str, Any]]] = []  # every action taken, by whom
        self.before_post: Callable[[], None] | None = None  # runs once, before the next post of a bot arrives
        users = [game["players"][i] for i in bots]
        self._tokens = {f"token {user['name']}": user["id"] for user in users}
        auth = {user["name"]: {"token": f"token {user['name']}", "user_id": user["id"]} for user in users}
        self._states: dict[int, dict[str, Any]] = {}
        self._messages = 100
        self.queue: queue.Queue = queue.Queue()
        self.attention = AttentionLog()
        self.feed = GameFeedManager(cast(ApiClient, self), auth, feed_dir, self.queue, bus=_Bus(), attention=self.attention,
                                    status_fn=status_fn or self._status)
        self.worker = MoveWorker(self.queue, cast(ApiClient, self), auth, live_game.engines, game_feeds=self.feed,
                                 games={GAME: live_game}, attention=self.attention)

    # ---------------------------------------------------- the API client's methods

    def fetch_game(self, game_id: Any, token: str) -> dict[str, Any]:
        del game_id, token
        self.fetches += 1
        return copy.deepcopy(self.game)

    def post_action(self, game_id: Any, action: dict[str, Any], token: str, abort_if: Callable[[], bool] | None = None,
                    retries: int = 3) -> dict[str, Any]:
        assert retries == 1, "1889 must not send a post twice"
        before, self.before_post = self.before_post, None
        if before is not None:
            before()
        if abort_if is not None and abort_if():
            raise RequestAborted("not sent")
        self.act(self._tokens[token], action)
        return {}

    # ----------------------------------------------------------------- the game

    @property
    def last_id(self) -> int:
        return max((action["id"] for action in self.game["actions"]), default=0)

    def act(self, user: int, action: dict[str, Any]) -> None:
        """Take an action as the site does, and publish it."""
        reply = self.ruby.request("post", game=self.game, user=user, action=action)
        if "illegal" in reply:
            raise PermanentError(f"HTTP 500: Illegal action: {reply['illegal']}")
        taken = reply["action"]
        self.posts.append((user, taken))
        self.game = {**self.game, **reply["fields"], "actions": [*self.game["actions"], {**taken, "user": user}]}
        self._states[len(self.game["actions"])] = {**reply["fields"], "finished": self.game["status"] == "finished", "user": reply["user"]}
        self._messages += 1
        self.feed.on_bus_message(f"/game/{self.game['id']}", self._messages, copy.deepcopy(taken))
        self.feed.pump()

    def _status(self, game: dict[str, Any], from_count: int | None) -> list[dict[str, Any]]:
        """``compute_game_status`` without a Ruby program for each action."""
        counts = range(len(game["actions"]) if from_count is None else from_count, len(game["actions"]) + 1)
        fields = {key: self.game[key] for key in ("round", "turn", "acting", "result")}
        return [{"action_count": count, **fields, "finished": False, **self._states.get(count, {})} for count in counts]

    # ----------------------------------------------------------------- the bots

    def listen(self) -> None:
        game_id, channel = self.game["id"], f"/game/{self.game['id']}"
        self.feed.listen(game_id)
        self.feed.pump()
        self.feed.on_bus_status(channel, self._messages, True)
        self.feed.on_bus_synced({channel})
        self.feed.pump()

    def play(self, until: int | None = None) -> None:
        """Run the worker on every queued turn, until action ``until`` if given."""
        while not self.queue.empty() and (until is None or self.last_id < until):
            self.worker._process(*self.queue.get_nowait())


def auto_actions(ruby: RubyEngine) -> Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]:
    """``attach_expected_auto_actions`` without a Ruby program for each action."""
    def attach(game: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
        auto = ruby.request("auto", game=game, action=action)["auto_actions"]
        return {**action, "auto_actions": [strip_post_action_metadata(a) for a in auto]} if auto else action
    return attach
