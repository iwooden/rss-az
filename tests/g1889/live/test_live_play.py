"""Live play of 1889 (1889/live-play.md), from the game feed to the posts, against a
local stand-in for 18xx.games (``site.py``). The bots' network is tiny and untrained."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import g1889.constants as K
from g1889.entities.bank import BANK, BANK_ACCOUNT
from g1889.entities.corp import CORPS
from g1889.state import GameState
from games import get_game
from mcts.evaluator import NNEvaluator
from nn import create_model, get_model_input_spec
from train.config import TrainingConfig

from tests.g1889.live.site import Site, auto_actions, new_game
from tests.g1889.replay.extracts import load_fixture
from utils_18xx import g1889_live, live
from utils_18xx.api_client import TransientError
from utils_18xx.g1889_live import Choice, G1889LiveEngine, G1889ModelRegistry, PolicyChooser
from utils_18xx.g1889_ruby import RubyEngine, RubyError
from utils_18xx.g1889_snapshot import CORP
from utils_18xx.game_feed import compute_game_status
from utils_18xx.live_game import LiveGame, NeedsPerson, game_models

pytestmark = pytest.mark.skipif(shutil.which("ruby") is None, reason="requires ruby")

CONFIG = TrainingConfig(
    game="1889", num_players=0, min_players=3, max_players=5, model_path="nn/transformer-1889-v2.py", d_model=32,
    num_heads=4, num_layers=1, auction_pass_limit=3, auction_no_self_raise=True, auction_minimum_bids=True,
    train_price_keep_one=True, no_voluntary_bankruptcy=True,
)
HUMAN_GAMES = sorted((Path(__file__).parents[1] / "games/data").glob("*.json"))


@pytest.fixture(scope="module")
def ruby():
    engine = RubyEngine(Path(__file__).with_name("site.rb"))
    yield engine
    engine.close()


@pytest.fixture(scope="module")
def engine():
    torch.manual_seed(0)
    evaluator = NNEvaluator(get_game(CONFIG), create_model(CONFIG).eval(), torch.device("cpu"), num_players=5,
                            input_spec=get_model_input_spec(CONFIG))
    ruby = RubyEngine()
    yield G1889LiveEngine(CONFIG, PolicyChooser(evaluator, 0.5, np.random.default_rng(0)), ruby)
    ruby.close()


class _Engines:
    def __init__(self, engine: G1889LiveEngine) -> None:
        self.engine = engine

    def get_engine(self, num_players: int) -> G1889LiveEngine:
        self.engine.validate_player_count(num_players)
        return self.engine


@pytest.fixture
def make_site(ruby, engine, tmp_path, monkeypatch) -> Callable[..., Site]:
    monkeypatch.setattr(live, "attach_expected_auto_actions", auto_actions(ruby))

    def make(game: dict[str, Any], bots: list[int], **options: Any) -> Site:
        return Site(ruby, game, LiveGame(_Engines(engine), max_posts=200, strict=True), bots, tmp_path, **options)
    return make


def up_to(name: str, count: int) -> dict[str, Any]:
    """A fixture's game as it stood after its first ``count`` actions."""
    game = load_fixture(name)
    return {**game, "id": 1, "status": "active", "result": {}, "actions": game["actions"][:count]}


def reasons(site: Site) -> list[str]:
    return [turn["reason"] for turn in site.attention.status()["needs_person"]]


# ------------------------------------------------------------------ whole games


@pytest.mark.slow
@pytest.mark.parametrize("num_players", [3, 4, 5])
def test_bots_hold_every_seat_to_the_end(make_site, num_players):
    site = make_site(new_game(num_players, seed=num_players), list(range(num_players)))
    site.listen()
    site.play()
    assert site.game["status"] == "finished" and len(site.game["result"]) == num_players, site.attention.status()
    assert site.fetches == 1 and site.attention.status() == {"needs_person": [], "notices": []}


@pytest.mark.parametrize("name, count", [
    ("314", 10), ("314", 104), ("314", 162), ("314", 260), ("314", 330), ("962", 58), ("962", 255), ("hs_jmmljkbw_17502", 45),
])
def test_bots_take_over_a_game(make_site, name, count):
    """Bots in every seat play on for a while from a game between people."""
    game = up_to(name, count)
    site = make_site(game, list(range(len(game["players"]))))
    site.listen()
    site.play(until=count + 8)
    assert site.last_id >= count + 8 or site.game["status"] == "finished", site.attention.status()
    assert site.fetches == 1 and not reasons(site)


def test_two_games_at_once(make_site):
    sites = [make_site(new_game(players, seed=players), list(range(players))) for players in (3, 4)]
    for site in sites:
        site.listen()
    for until in range(1, 9):
        for site in sites:
            site.play(until=until)
    assert all(site.last_id == 8 and site.fetches == 1 and not reasons(site) for site in sites)


def check_human_game(engine: G1889LiveEngine, game: dict[str, Any], step: int) -> int:
    """At every ``step``-th action of the game, the player to act would post something legal."""
    users = [player["id"] for player in game["players"]]
    decisions = 0
    for count in range(0, len(game["actions"]), step):
        now = {**game, "status": "active", "actions": game["actions"][:count]}
        try:
            acting = engine._sync(now)["acting"]
        except NeedsPerson as e:  # a move undone since, which 18xx.games once allowed
            assert "Ruby can't load the game" in str(e)
            continue
        for user in acting:
            assert len(engine.process_turn(now, users.index(user), bot_user_id=user)) == 1
            decisions += 1
    return decisions


@pytest.mark.parametrize("name", ["314", "962"])
def test_every_kind_of_position_gets_a_move(engine, name):
    assert check_human_game(engine, load_fixture(name), step=23) > 15


@pytest.mark.slow
@pytest.mark.parametrize("path", HUMAN_GAMES[::20], ids=lambda path: path.stem)
def test_human_games_get_moves(engine, path):
    game = json.loads(path.read_text())
    if not 3 <= len(game["players"]) <= 5:
        pytest.skip("the bots play with 3 to 5 players")
    assert check_human_game(engine, game, step=10) > 20


# --------------------------------------------------------- outside one's own turn


@pytest.mark.parametrize("count, kinds", [(338, {"discard_train"}), (89, {"lay_tile", "pass"})])
def test_the_bot_answers_outside_its_turn(engine, count, kinds):
    """In 314 another's purchase crowds player 344's company, and ER's seller, 344, may lay its tile."""
    game = up_to("314", count)
    assert engine._sync(game)["acting"] == [344]
    (action,) = engine.process_turn(game, 2, bot_user_id=344)
    assert action["type"] in kinds
    assert engine.process_turn(game, 1, bot_user_id=90) == []


@pytest.mark.parametrize("wanted", [True, False])
def test_dr_is_exchanged_before_the_purchase_that_ends_the_turn(make_site, engine, monkeypatch, wanted):
    """In 314 player 90, DR's owner, has the cash for one share of KO. Our engine would then offer the
    exchange in what is left of the turn, which 18xx.games ends with the purchase."""
    purchase = K.STOCK_IPO + CORP["KO"]

    def choose(view, should_stop):
        ids = range(K.ACTION_SIZE_STOCK)
        rest = K.STOCK_DR if wanted else K.STOCK_PASS
        return Choice(purchase if CORPS[CORP["KO"]].ipo_shares(view) == ipo else rest, np.array(ids), np.ones(len(ids)))
    site = make_site(up_to("314", 7), [1])
    ipo = CORPS[CORP["KO"]].ipo_shares(engine._load(engine._sync(site.game)))
    site.listen()
    monkeypatch.setattr(engine, "_chooser", SimpleNamespace(choose=choose))
    site.play()
    assert [(user, action["type"], action["entity"]) for user, action in site.posts] == [
        *([(90, "buy_shares", "DR")] if wanted else []), (90, "buy_shares", 90)]
    assert site.game["acting"] != [90] and not reasons(site)


def test_a_purchase_from_the_bot_is_noticed_and_played_on(make_site):
    """18xx.games lets a company buy any other's train for ¥1, and asks no one."""
    site = make_site(up_to("314", 43), [0], status_fn=compute_game_status)
    site.listen()
    buyer, seller = site.game["players"][2]["id"], site.game["players"][0]["name"]
    site.act(buyer, {"type": "log", "entity": buyer, "entity_type": "player", "message": "consent received"})
    site.act(buyer, {"type": "buy_train", "entity": "SR", "entity_type": "corporation", "train": "2-0", "variant": "2",
                     "price": 1})
    site.play()
    (notice,) = site.attention.status()["notices"]
    assert notice["action"] == 45 and f"SR bought 2-0 from {seller} for 1" in notice["text"]
    assert not reasons(site) and [user for user, _ in site.posts] == [buyer, buyer]  # the bot said nothing


def test_the_post_carries_other_players_programmed_moves(engine, monkeypatch):
    """Player 671 has programmed purchases, which the site makes after the pass before
    their turn, and checks the post against."""
    game = up_to("hs_jmmljkbw_17502", 40)
    (user,) = engine._sync(game)["acting"]
    passing = SimpleNamespace(choose=lambda view, should_stop: Choice(0, np.array([0]), np.ones(1)))
    monkeypatch.setattr(engine, "_chooser", passing)
    (action,) = engine.process_turn(game, [p["id"] for p in game["players"]].index(user), bot_user_id=user)
    assert action["type"] == "pass"
    posted = live.attach_expected_auto_actions(game, action)
    assert [auto["type"] for auto in posted["auto_actions"]] == ["buy_shares", "pass"]


# ------------------------------------------------------ others act in between


@pytest.mark.parametrize("moment", ["thinking", "posting"])
def test_an_undo_in_between_drops_the_plan(make_site, engine, monkeypatch, moment):
    site = make_site(new_game(3, seed=1), [])
    first = site.game["acting"][0]
    site.act(first, {"type": "pass", "entity": first, "entity_type": "player"})
    second = site.game["acting"][0]
    seat = [player["id"] for player in site.game["players"]].index(second)
    site = make_site(site.game, [seat])
    site.listen()

    def undo() -> None:
        site.act(first, {"type": "undo", "entity": first, "entity_type": "player"})

    if moment == "posting":
        site.before_post = undo
    else:
        choose, interrupted = engine._chooser.choose, []

        def interrupting(view, should_stop):
            if not interrupted:
                interrupted.append(True)
                undo()
            return choose(view, should_stop)
        monkeypatch.setattr(engine._chooser, "choose", interrupting)
    site.play()
    assert [action["type"] for _, action in site.posts] == ["undo"] and site.game["acting"] == [first]

    site.act(first, {"type": "pass", "entity": first, "entity_type": "player"})
    site.play()
    assert site.posts[-1][0] == second and site.game["acting"] != [second]
    assert site.fetches == 1 and not reasons(site)


def test_chat_does_not_disturb_the_bot(make_site):
    site = make_site(new_game(3, seed=1), [0, 1, 2])
    site.listen()
    site.before_post = lambda: site.act(103, {"type": "message", "entity": 103, "entity_type": "player", "message": "hi"})
    site.play(until=4)
    assert [action["type"] for _, action in site.posts][0] == "message" and site.last_id >= 4 and not reasons(site)


def test_a_restart_in_the_middle_of_a_turn(make_site, engine, monkeypatch):
    """The saved feed resumes without a download, and the bot goes on with its turn."""
    class Killed(BaseException):
        pass

    site = make_site(up_to("314", 104), [0, 1, 2])
    site.listen()
    choose, choices = engine._chooser.choose, []

    def dying(view, should_stop):
        choices.append(view)
        if len(choices) == 6:
            raise Killed
        return choose(view, should_stop)
    with monkeypatch.context() as patch, pytest.raises(Killed):
        patch.setattr(engine._chooser, "choose", dying)
        site.play()
    assert site.last_id > 104

    restarted = make_site(site.game, [0, 1, 2])
    restarted.feed.load_persisted()
    restarted.feed.on_bus_synced({"/game/1"})
    restarted.feed.pump()
    restarted.play(until=site.last_id + 5)
    assert restarted.last_id >= site.last_id + 5 and restarted.fetches == 0 and not reasons(restarted)


# ---------------------------------------------------------- what goes to a person


@pytest.mark.parametrize("game, settings, reason", [
    (new_game(3, 1, optional_rules=["beginner_game"]), {}, "beginner_game"),
    (new_game(2, 1), {}, "3-5 players"),
    (new_game(3, 1), {"pin": "abc123"}, "pinned"),
])
def test_nothing_is_posted_in_a_game_we_cannot_play(make_site, game, settings, reason):
    site = make_site(game, [0, 1])
    site.game["settings"].update(settings)
    site.listen()
    site.play()
    assert site.posts == [] and len(reasons(site)) == 1 and reason in reasons(site)[0]


def test_a_game_is_played_only_while_it_is_followed(make_site):
    site = make_site(new_game(3, seed=1), [0, 1, 2])
    bot = next(player["name"] for player in site.game["players"] if player["id"] in site.game["acting"])
    site.worker._process(bot, "1")
    assert site.posts == [] and "listen" in reasons(site)[0]


@pytest.mark.parametrize("when", ["before", "after"])
def test_a_mismatch_goes_to_a_person_and_the_bot_plays_on_after_them(make_site, engine, monkeypatch, when):
    site = make_site(up_to("314", 104), [0, 1, 2])
    site.listen()
    bot = site.game["acting"][0]

    def one_yen_off(snap, *args, load=g1889_live.load_state) -> GameState:
        state = load(snap, *args)
        BANK.transfer(state, BANK_ACCOUNT, 0, 1)
        return state

    def request(op, ask=engine._ruby.request, **fields):
        reply = ask(op, **fields)
        if op == "propose":
            reply["state"]["players"][0]["cash"] += 1
        return reply

    with monkeypatch.context() as patch:
        if when == "before":
            patch.setattr(g1889_live, "load_state", one_yen_off)
        else:
            patch.setattr(engine._ruby, "request", request)
        site.play()
        (turn,) = site.attention.status()["needs_person"]
        assert site.posts == [] and "our state is not Ruby's" in turn["reason"] and "players[0].cash" in turn["reason"]
        assert turn["after_action"] == 104 and "step BuySellParShares" in turn["position"]

    # A person ends the turn with the bot's account, and the bots play the turns after it.
    site.act(bot, {"type": "pass", "entity": bot, "entity_type": "player"})
    assert not reasons(site)
    site.play(until=110)
    assert site.last_id >= 110 and not reasons(site)


def test_a_bot_still_to_act_after_a_persons_move_goes_on(make_site, engine, monkeypatch):
    """A person skips 314's SR company's track by hand, and the turn is still the bot's."""
    site = make_site(up_to("314", 42), [2])
    site.listen()
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_decide", lambda *args: 1 / 0)
        site.play()
    assert reasons(site) == ["ZeroDivisionError: division by zero"]
    site.act(344, {"type": "pass", "entity": "SR", "entity_type": "corporation"})
    site.play(until=46)
    assert site.last_id >= 44 and not reasons(site)


def _feed_by_hand(site: Site, monkeypatch) -> None:
    """Without the feed's thread, waiting for a post that got lost is a download at once."""
    def wait(game_id, user_id, after_id, count):
        del user_id, after_id, count
        site.feed.request_resync(game_id)
        site.feed.pump()
        return site.feed.snapshot(game_id)
    monkeypatch.setattr(site.feed, "wait_for_posted_actions", wait)


@pytest.mark.parametrize("arrived", [True, False])
def test_a_post_without_a_reply_is_not_sent_twice(make_site, monkeypatch, arrived):
    site = make_site(new_game(3, seed=1), [0, 1, 2])
    site.listen()
    _feed_by_hand(site, monkeypatch)
    post, lost = site.post_action, []

    def losing(*args, **kwargs):
        if arrived or lost:
            post(*args, **kwargs)
        if not lost:
            lost.append(args[1])
            raise TransientError("timed out")
        return {}
    monkeypatch.setattr(site, "post_action", losing)
    first = site.game["acting"][0]
    site.play(until=1)
    assert site.posts[0][0] == first and [user for user, _ in site.posts].count(first) <= 2
    assert all(a[0] != b[0] for a, b in zip(site.posts, site.posts[1:]))  # each bid or pass moves the auction on
    assert not reasons(site)


def test_a_server_that_does_not_answer_or_refuses(make_site, monkeypatch):
    site = make_site(new_game(3, seed=1), [0, 1, 2])
    site.listen()
    _feed_by_hand(site, monkeypatch)
    attempts = []

    def failing(*args, **kwargs):
        attempts.append(args)
        raise TransientError("HTTP 502")
    with monkeypatch.context() as patch:
        patch.setattr(site, "post_action", failing)
        site.play()
    assert len(attempts) == 4 and "4 posts in a row failed" in reasons(site)[0]

    site.feed.request_resync(1)  # as the feed does by itself once a download works again
    site.feed.pump()
    with monkeypatch.context() as patch:
        patch.setattr(live, "attach_expected_auto_actions", lambda game, action: {**action, "type": "par"})
        site.play()
    assert site.posts == [] and "the server refused" in reasons(site)[0]


# ----------------------------------------------------------------- the pieces


def test_the_policy_chooser_s_temperature(engine):
    priors, ids = np.array([0.2, 0.5, 0.3], np.float32), np.array([4, 7, 9], np.uint16)
    evaluator: Any = SimpleNamespace(evaluate=lambda view: (priors, np.zeros(3), ids, 3, 0))
    view: Any = None
    assert {PolicyChooser(evaluator, 0).choose(view, None).action for _ in range(20)} == {7}
    chooser = PolicyChooser(evaluator, 0.5, np.random.default_rng(0))
    drawn = np.bincount([chooser.choose(view, None).action for _ in range(4000)], minlength=10)[ids] / 4000
    assert np.allclose(drawn, priors ** 2 / (priors ** 2).sum(), atol=0.03)
    with pytest.raises(ValueError, match="temperature"):
        PolicyChooser(evaluator, -1)


def test_evaluate_prints_the_policy_and_posts_nothing(engine, capsys):
    assert engine.evaluate_turn(up_to("314", 104))
    printed = capsys.readouterr().out
    assert "SR 4, step BuySellParShares of 90" in printed and "Moves:" in printed and "Action: {" in printed
    finished = load_fixture("314")
    assert not engine.evaluate_turn(finished)


def test_models_json_names_checkpoints_by_game():
    assert game_models({"3-5": "a.pt"}, "rss") == {"3-5": "a.pt"}  # the format from before 1889
    both = {"3": "a.pt", "default": "b.pt", "1889": {"3-5": "c.pt"}}
    assert game_models(both, "rss") == {"3": "a.pt", "default": "b.pt"} and game_models(both, "1889") == {"3-5": "c.pt"}
    assert game_models({"rss": {"4": "a.pt"}, "1889": {"*": "c.pt"}}, "rss") == {"4": "a.pt"}
    with pytest.raises(ValueError, match="must map player counts"):
        game_models({"1889": "c.pt"}, "1889")


def test_the_registry_refuses_another_game_s_checkpoint(monkeypatch):
    monkeypatch.setattr(g1889_live, "load_model_from_checkpoint", lambda path, device: (None, TrainingConfig(), {}))
    registry = G1889ModelRegistry({"3-5": "rss.pt"}, None, torch.device("cpu"), temperature=0.5)
    with pytest.raises(ValueError, match="not 1889"):
        registry.get_engine(4)
    with pytest.raises(ValueError, match="names no checkpoint for 1889"):
        G1889ModelRegistry({}, None, torch.device("cpu"), temperature=0.5).get_engine(4)


def test_ruby_starts_again_after_it_died():
    ruby = RubyEngine()
    game = new_game(3, seed=1)
    assert ruby.request("sync", game=game)["players"] == [101, 102, 103]
    assert ruby._process is not None
    ruby._process.kill()
    ruby._process.wait()
    assert ruby.request("sync", game=game)["players"] == [101, 102, 103]
    with pytest.raises(RubyError, match="unknown op"):
        ruby.request("nonsense")
    ruby._timeout = 0.0
    with pytest.raises(RubyError, match="no answer"):
        ruby.request("sync", game=game)
    ruby.close()


def test_a_position_ruby_cannot_load_needs_a_person(engine):
    game = new_game(3, seed=1)
    game["actions"] = [{"type": "pass", "entity": 999, "entity_type": "player", "id": 1, "created_at": 0}]
    with pytest.raises(NeedsPerson, match="Ruby can't load the game"):
        engine.process_turn(game, 0, bot_user_id=101)
