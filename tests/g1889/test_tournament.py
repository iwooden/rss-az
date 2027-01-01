"""1889 tournaments (``train/tournament.py``; 1889/v1-design.md §8): games through the
``Game`` adapter on a seat-balanced schedule, seats counted from the player who acts
first, a pairwise score with its standard error, and checkpoints of one game, each
searching under its own move filters (``games/g1889_tournament.py``); v0 and v1, on
their two token layouts, in one game; and v1 and v2, on layout 2's tokens and records
and layout 3's packed vectors (1889/v2-design.md §7.2)."""

from __future__ import annotations

import dataclasses
import itertools
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import g1889.actions as A
import g1889.constants as K
from g1889.entities.corp import CORPS
from g1889.entities.player import PLAYERS
from g1889.entities.turn import TURN
from games import get_game
from games.g1889_tournament import SEAT_OPTIONS, EngineRules
from nn import create_model
from train import tournament
from train.checkpoint import save_checkpoint
from train.config import MCTSConfig, TrainingConfig
from train.tournament import ModelEntry, ModelPlayer, _resolve_game_rules

CONFIG = TrainingConfig(
    game="1889", model_path="nn/transformer-1889.py", num_players=0, min_players=3, max_players=5,
    d_model=32, num_heads=4, num_layers=1, zero_sum_values=True,
)
GAME = get_game(CONFIG)
V1_CONFIG = dataclasses.replace(CONFIG, model_path="nn/transformer-1889-v1.py", terminal_rank_tau=0.05)
V2_CONFIG = dataclasses.replace(V1_CONFIG, model_path="nn/transformer-1889-v2.py")
V2B_CONFIG = dataclasses.replace(V2_CONFIG, auction_no_self_raise=True, no_voluntary_bankruptcy=True)


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> dict[str, Path]:
    out = tmp_path_factory.mktemp("tournament")
    configs = {
        "a": CONFIG,
        "b": dataclasses.replace(CONFIG, terminal_rank_tau=0.05),
        "uncapped": dataclasses.replace(CONFIG, auction_pass_payout_cap=0),
        "v1": V1_CONFIG,
        "v2": V2_CONFIG,
        "v2b": V2B_CONFIG,
        "record": dataclasses.replace(V2B_CONFIG, dividend_record=True),
        "offers": dataclasses.replace(V2B_CONFIG, track_offers=True, planning_inputs=True, lay_distances=True),
    }
    for seed, (name, config) in enumerate(configs.items()):
        torch.manual_seed(seed)
        save_checkpoint(out / f"{name}.pt", seed, create_model(config), {}, config, {}, {})
    return {name: out / f"{name}.pt" for name in configs}


def _groups(pattern: str, text: str) -> tuple[str, ...]:
    match = re.search(pattern, text)
    assert match is not None, pattern
    return match.groups()


def _tournament(monkeypatch, capsys, *args: str) -> str:
    monkeypatch.setattr(sys, "argv", ["tournament", *args])
    tournament.main()
    return capsys.readouterr().out


def _even_arrangements(num_players: int) -> list[tuple[int, ...]]:
    """Both models in every game, as evenly split as the seats allow: at an odd
    count, each model is the majority in half the games."""
    return [s for s in itertools.product((0, 1), repeat=num_players) if abs(s.count(0) - s.count(1)) <= 1]


@pytest.mark.slow
@pytest.mark.parametrize(("num_players", "workers"), [(3, 1), (4, 1), (5, 3)])
def test_two_models_play_every_even_arrangement_and_get_a_pairwise_score(
    checkpoints, monkeypatch, capsys, num_players, workers,
):
    out = _tournament(
        monkeypatch, capsys, f"{checkpoints['a']},{checkpoints['b']}", "--device", "cpu",
        "--simulations", "1", "--games-per-pair", "1", "--num-players", str(num_players),
        "--sample-moves", "10", "--workers", str(workers),
    )
    games = re.findall(r"Game \d+/\d+ \([\d.]+s\): (.*) → ", out)
    seatings = sorted(tuple(int(m) for m in re.findall(r"P\d=\[(\d)\]", g)) for g in games)
    assert seatings == _even_arrangements(num_players)
    assert f"All {len(seatings)} games completed" in out
    assert "Moves sampled from search visits: each game's first 10" in out
    assert "input layout 1" in out

    mean, se, played = _groups(r"\[0\] vs \[1\]: (\d\.\d+) ± (\d\.\d+)  \((\d+) games\)", out)
    assert 0 <= float(mean) <= 1 and float(se) > 0 and int(played) == len(seatings)
    per_seat = len(seatings) // 2
    for model in range(2):
        counts = _groups(rf"\[{model}\] transformer-1889 epoch {model + 1} +([\d ]+)\n", out)[0].split()
        assert counts == [str(per_seat)] * num_players
    seat_scores = _groups(r"Seat score \(0\.5 = even\) +([\d. ]+)\n", out)[0].split()
    assert len(seat_scores) == num_players
    assert np.mean([float(s) for s in seat_scores]) == pytest.approx(0.5, abs=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("num_players", [3, 4, 5])
def test_v0_and_v1_share_a_game_each_on_its_own_layout(checkpoints, monkeypatch, capsys, num_players):
    """The evaluators of one game fill different layouts, under their own terminal
    values, and v1's trunk runs without the candidate rows."""
    fills: list[set[tuple[int, int]]] = []
    trunk_rows: list[set[int]] = []
    evaluators: list[tournament.NNEvaluator] = []

    class Spy(tournament.NNEvaluator):
        def __init__(self, game, model, *args, **kwargs):
            filled: set[tuple[int, int]] = set()
            rows: set[int] = set()

            def spy(fill):
                def wrapped(state, out, *, max_players, layout_version):
                    filled.add((layout_version, out.shape[-1]))
                    fill(state, out, max_players=max_players, layout_version=layout_version)
                return wrapped

            game = dataclasses.replace(
                game, fill_tokens=spy(game.fill_tokens), fill_tokens_batch=spy(game.fill_tokens_batch),
            )
            model.blocks[0].register_forward_hook(lambda _block, inputs, _output: rows.add(inputs[0].shape[1]))
            super().__init__(game, model, *args, **kwargs)
            fills.append(filled)
            trunk_rows.append(rows)
            evaluators.append(self)

    monkeypatch.setattr(tournament, "NNEvaluator", Spy)
    # Two of the round's arrangements, for time: every one seats both models.
    schedule = tournament._balanced_schedule
    monkeypatch.setattr(tournament, "_balanced_schedule", lambda *args: list(schedule(*args))[:2])
    # Leaf batches of 2, so the single-state and the batch fills both run.
    out = _tournament(
        monkeypatch, capsys, f"{checkpoints['a']},{checkpoints['v1']}", "--device", "cpu",
        "--simulations", "2", "--search-batch-size", "2", "--games-per-pair", "1",
        "--num-players", str(num_players), "--sample-moves", "10",
    )
    assert "All 2 games completed" in out
    assert "[0] transformer-1889 epoch 1:" in out and "input layout 1" in out
    assert "[1] transformer-1889-v1 epoch 4:" in out and "input layout 2" in out
    mean, played = _groups(r"\[0\] vs \[1\]: (\d\.\d+) ± \d\.\d+  \((\d+) games\)", out)
    assert 0 <= float(mean) <= 1 and int(played) == 2

    assert fills == [{(1, 108)}, {(2, 109)}]
    assert trunk_rows == [{95}, {80}]
    assert [(e.layout_version, e.token_dim, e.terminal_rank_tau) for e in evaluators] == [(1, 108, 0.0), (2, 109, 0.05)]


@pytest.mark.parametrize("reader, row, slots", [("record", "PLAYER", {54, 56}), ("offers", "CORP", {197, 201 + 8 + 25})])
def test_networks_with_and_without_optional_inputs_share_a_game(checkpoints, monkeypatch, capsys, reader, row, slots):
    """Each reading what its config says."""
    widths: list[set[int]] = []

    class Spy(tournament.NNEvaluator):
        def __init__(self, game, model, *args, **kwargs):
            seen: set[int] = set()
            model.row_proj[row].register_forward_pre_hook(lambda _, inputs: seen.add(inputs[0].shape[2]))
            widths.append(seen)
            super().__init__(game, model, *args, **kwargs)

    monkeypatch.setattr(tournament, "NNEvaluator", Spy)
    schedule = tournament._balanced_schedule
    monkeypatch.setattr(tournament, "_balanced_schedule", lambda *args: list(schedule(*args))[:2])
    out = _tournament(
        monkeypatch, capsys, f"{checkpoints['v2b']},{checkpoints[reader]}", "--device", "cpu",
        "--simulations", "1", "--games-per-pair", "1", "--num-players", "3", "--sample-moves", "10",
    )
    assert "All 2 games completed" in out and widths == [{min(slots)}, {max(slots)}]


@pytest.mark.slow
@pytest.mark.parametrize("num_players", [3, 4, 5])
def test_v1_and_v2_share_a_game_each_on_its_own_layout(checkpoints, monkeypatch, capsys, num_players):
    """v1's evaluator fills tokens and records and v2's packed vectors, in one
    game: each forward takes its own model's arguments, v2's two, and v2's trunk
    is its 45 rows."""
    fills: list[set[tuple[str, int, int]]] = []
    trunk_rows: list[set[int]] = []
    arguments: list[set[int]] = []
    evaluators: list[tournament.NNEvaluator] = []

    class Spy(tournament.NNEvaluator):
        def __init__(self, game, model, *args, **kwargs):
            filled: set[tuple[str, int, int]] = set()
            rows: set[int] = set()
            counts: set[int] = set()

            def spy(kind, fill):
                def wrapped(state, out, *, max_players, layout_version):
                    filled.add((kind, layout_version, out.shape[-1]))
                    fill(state, out, max_players=max_players, layout_version=layout_version)
                return wrapped

            game = dataclasses.replace(
                game, fill_tokens=spy("tokens", game.fill_tokens), fill_tokens_batch=spy("tokens", game.fill_tokens_batch),
                fill_inputs=spy("vectors", game.fill_inputs), fill_inputs_batch=spy("vectors", game.fill_inputs_batch),
            )
            model.blocks[0].register_forward_hook(lambda _block, inputs, _output: rows.add(inputs[0].shape[1]))
            model.register_forward_pre_hook(lambda _model, inputs: counts.add(len(inputs)))
            super().__init__(game, model, *args, **kwargs)
            fills.append(filled)
            trunk_rows.append(rows)
            arguments.append(counts)
            evaluators.append(self)

    monkeypatch.setattr(tournament, "NNEvaluator", Spy)
    schedule = tournament._balanced_schedule
    monkeypatch.setattr(tournament, "_balanced_schedule", lambda *args: list(schedule(*args))[:2])
    out = _tournament(
        monkeypatch, capsys, f"{checkpoints['v1']},{checkpoints['v2']}", "--device", "cpu",
        "--simulations", "2", "--search-batch-size", "2", "--games-per-pair", "1",
        "--num-players", str(num_players), "--sample-moves", "10",
    )
    assert "All 2 games completed" in out
    assert "[0] transformer-1889-v1 epoch 4:" in out and "input layout 2" in out
    assert "[1] transformer-1889-v2 epoch 5:" in out and "input layout 3" in out
    mean, played = _groups(r"\[0\] vs \[1\]: (\d\.\d+) ± \d\.\d+  \((\d+) games\)", out)
    assert 0 <= float(mean) <= 1 and int(played) == 2

    assert fills == [{("tokens", 2, 109)}, {("vectors", 3, 5805)}]
    assert trunk_rows == [{80}, {45}]
    assert arguments == [{3}, {2}]
    assert [(e.layout_version, e.input_spec.packed, e.terminal_rank_tau) for e in evaluators] == [
        (2, False, 0.05), (3, True, 0.05),
    ]


@pytest.mark.slow
def test_worker_processes_play_the_games_the_seed_gives(checkpoints, monkeypatch):
    cpu = torch.device("cpu")
    entries = [
        ModelEntry(path, 0, *tournament._load_model(path, cpu)[:2], path.name)
        for path in (checkpoints["a"], checkpoints["b"])
    ]
    rules = _resolve_game_rules(entries)
    configs = [MCTSConfig(num_simulations=1, num_players=3, search_batch_size=1)] * 2
    results, _ = tournament.run_tournament(entries, cpu, 3, 5, configs, 1, 42, [0.75, 0.25], rules, 5, workers=2)
    assert [tuple(r.seat_to_model) for r in results] == _even_arrangements(3)

    # Any process plays a scheduled game the same way.
    monkeypatch.setattr(tournament, "_worker", {})
    tournament._init_worker([(e.path, e.c_puct) for e in entries], "cpu", 3, 5, configs, [0.75, 0.25], rules, 5)
    for game_num in (1, 6):
        result = results[game_num - 1]
        task = (game_num, tuple(result.seat_to_model), result.seed, 42)
        assert tournament._play_task(task)[:3] == (game_num, result.seed, result.scores)


@pytest.mark.parametrize("num_players", [3, 4, 5])
def test_seats_count_from_the_player_who_acts_first(monkeypatch, num_players):
    searched: list[tuple[str, int]] = []
    canonical: list[list[int]] = []

    def fake_run_search(game, state, evaluator, mcts_config, rng, *, state_pool=None):
        del game, mcts_config, state_pool
        searched.append((evaluator, TURN.active_player(state)))
        legal = np.empty(GAME.policy.max_action_size, dtype=np.uint16)
        n = GAME.enumerate_policy_actions(state, legal)
        return SimpleNamespace(legal_actions=legal[:n].copy(), visit_counts=rng.random(n))

    def final_scores(state):
        canonical.append(GAME.final_scores(state))
        return canonical[-1]

    monkeypatch.setattr(tournament, "run_search", fake_run_search)
    game = dataclasses.replace(GAME, final_scores=final_scores)
    config = MCTSConfig(num_simulations=1, num_players=num_players)
    players = [ModelPlayer(name, config) for name in ("a", "b")]
    seat_to_model = [1] + [0] * (num_players - 1)
    for seed in range(6):
        first = GAME.active_player(GAME.new_game(num_players, 5, seed))
        searched.clear()
        scores = tournament._play_game(
            game, players, seat_to_model, num_players, 5, seed, np.random.default_rng(seed), None,  # type: ignore[arg-type]
        )
        # Only seat 0, the first player, is "b": it makes the game's first decision.
        assert searched[0] == ("b", first)
        assert all((name == "b") == (player == first) for name, player in searched)
        assert scores == [canonical[-1][(seat + first) % num_players] for seat in range(num_players)]


def test_checkpoints_of_two_games_or_unlike_engine_options_are_refused(
    checkpoints, monkeypatch, capsys,
):
    def entry(name: str, config: TrainingConfig) -> ModelEntry:
        return ModelEntry(Path(name), 0, torch.nn.Identity(), config, name)

    a, b = entry("a.pt", CONFIG), entry("b.pt", dataclasses.replace(CONFIG, terminal_rank_tau=0.05))
    rules = _resolve_game_rules([a, b])
    assert rules == EngineRules({
        name: getattr(CONFIG, name)
        for name in (
            "private_sale_same_president", "train_sale_same_president", "auction_pass_payout_cap",
            "auction_no_self_raise", "auction_no_stalling", "auction_minimum_bids", "train_price_keep_one",
            "no_voluntary_bankruptcy", "auction_pass_limit",
        )
    })
    assert rules.describe() == (
        "private_sale_same_president=True, train_sale_same_president=True, auction_pass_payout_cap=1, "
        "auction_no_self_raise=False, auction_no_stalling=False, auction_minimum_bids=False, "
        "train_price_keep_one=False, no_voluntary_bankruptcy=False, auction_pass_limit=0"
    )
    with pytest.raises(ValueError, match="different games: a.pt 1889, rss.pt rss"):
        _resolve_game_rules([a, entry("rss.pt", TrainingConfig())])
    with pytest.raises(ValueError, match="RSS options"):
        _resolve_game_rules([a, b], acq_same_president=True)
    unlike = dataclasses.replace(
        CONFIG, train_sale_same_president=False, auction_pass_payout_cap=2, auction_no_self_raise=True,
    )
    with pytest.raises(ValueError, match=(
        r"different 1889 engine options, which a tournament does not mix: "
        r"train_sale_same_president: a.pt True, c.pt False; auction_pass_payout_cap: a.pt 1, c.pt 2$"
    )):
        _resolve_game_rules([a, entry("c.pt", unlike)])

    with pytest.raises(SystemExit):
        _tournament(monkeypatch, capsys, f"{checkpoints['a']},{checkpoints['uncapped']}", "--device", "cpu")
    assert "auction_pass_payout_cap: a.pt 1, uncapped.pt 0" in capsys.readouterr().out
    entries = [entry(f"{limit}.pt", dataclasses.replace(CONFIG, auction_pass_limit=limit)) for limit in (0, 3, 2)]
    rules = _resolve_game_rules(entries)
    assert isinstance(rules, EngineRules) and rules.options["auction_pass_limit"] == 3  # a seat's is its own
    state = get_game(rules.game_config(CONFIG)).new_game(4, 5, 0)
    assert [rules.seat(e.config, None, 4, 5)[1](state).auction_pass_limit for e in entries] == [0, 3, 2]


def test_a_game_drops_only_the_moves_every_checkpoint_was_trained_without():
    entries = {
        name: ModelEntry(
            Path(name), 0, None,
            TrainingConfig.from_json(Path(f"train_configs/1889-{name}.json").read_text()), name,
        )
        for name in ("v1", "v2", "v2b")
    }

    def rules(*names: str) -> tuple[bool, ...]:
        resolved = _resolve_game_rules([entries[name] for name in names])
        assert isinstance(resolved, EngineRules)
        return tuple(resolved.options[name] for name in SEAT_OPTIONS)

    assert rules("v1", "v2", "v2b") == rules("v2b", "v2") == (False,) * 6
    assert rules("v2b", "v2b") == (True, False, False, False, True, False)
    mixed = _resolve_game_rules([entries["v2"], entries["v2b"]])
    assert [mixed.seat(entries[name].config, None, 4, 5)[2] for name in ("v2", "v2b")] == [
        "", "searches with auction_no_self_raise=True, no_voluntary_bankruptcy=True",
    ]


def _policy_actions(state) -> list[int]:
    legal = np.empty(GAME.policy.max_action_size, dtype=np.uint16)
    return legal[:GAME.enumerate_policy_actions(state, legal)].tolist()


@pytest.mark.parametrize("num_players", [3, 4, 5])
def test_each_seat_searches_under_its_own_move_filters(monkeypatch, num_players):
    """Random games of v2, free to raise its own bid and go bankrupt, and v2b."""
    entries = [ModelEntry(Path(n), 0, None, c, n) for n, c in (("v2", V2_CONFIG), ("v2b", V2B_CONFIG))]
    rules = _resolve_game_rules(entries)
    game = get_game(rules.game_config(V2B_CONFIG))
    config = MCTSConfig(num_simulations=1, num_players=num_players)
    v2b_view = rules.seat(V2B_CONFIG, None, num_players, 5)[1]
    removed = {"v2": 0, "v2b": 0}  # decisions at which v2b's filters take moves away

    def player(entry: ModelEntry) -> ModelPlayer:
        evaluator, view, _ = rules.seat(entry.config, entry.label, num_players, 5)

        def checked(state):
            seen = view(state)
            assert not state.auction_no_self_raise and not state.no_voluntary_bankruptcy
            filtered = entry.label == "v2b"
            assert (seen.auction_no_self_raise, seen.no_voluntary_bankruptcy) == (filtered, filtered)
            assert seen.auction_pass_payout_cap == 1
            assert seen.private_sale_same_president and seen.train_sale_same_president
            np.testing.assert_array_equal(seen._array, state._array)
            allowed, offered = _policy_actions(state), _policy_actions(seen)
            assert set(offered) <= set(allowed) and (filtered or offered == allowed)
            removed[entry.label] += len(_policy_actions(v2b_view(state))) < len(allowed)
            return seen

        return ModelPlayer(evaluator, config, checked)

    def fake_run_search(game, state, evaluator, mcts_config, rng, *, state_pool=None):
        del game, mcts_config, state_pool
        assert state.auction_no_self_raise == (evaluator == "v2b")
        legal = np.array(_policy_actions(state))
        return SimpleNamespace(legal_actions=legal, visit_counts=rng.random(len(legal)))

    monkeypatch.setattr(tournament, "run_search", fake_run_search)
    players = [player(entry) for entry in entries]
    for seed in range(6):
        tournament._play_game(
            game, players, [seat % 2 for seat in range(num_players)], num_players, 5, seed,
            np.random.default_rng(seed), None,  # type: ignore[arg-type]
        )
    # Both met decisions where the filters matter.
    assert min(removed.values()) > 0


@pytest.mark.parametrize("num_players", [3, 4, 5])
def test_a_seat_with_minimum_bids_searches_no_prices(monkeypatch, num_players):
    """Random games of v2 and of v2 with ``auction_minimum_bids``: the second never
    searches the amount of a bid, and only v2 bids over the minimum or twice."""
    configs = {"v2": V2_CONFIG, "minimum": dataclasses.replace(V2_CONFIG, auction_minimum_bids=True)}
    rules = _resolve_game_rules([ModelEntry(Path(n), 0, None, c, n) for n, c in configs.items()])
    assert isinstance(rules, EngineRules) and not rules.options["auction_minimum_bids"]
    searched: Counter[tuple[str, str]] = Counter()

    def fake_run_search(game, state, evaluator, mcts_config, rng, *, state_pool=None):
        del game, mcts_config, state_pool
        legal = _policy_actions(state)
        assert state.auction_minimum_bids == (evaluator == "minimum")
        if TURN.step(state) == K.STEP_BID:
            closed = TURN.auction_private(state) >= 0
            searched[evaluator, "raise" if closed else "amount"] += 1
            assert evaluator == "v2" or (closed and legal == [K.BID_DROP, K.BID_POINT])
        elif TURN.step(state) == K.STEP_AUCTION:
            bidding = PLAYERS[TURN.active_player(state)]
            again = [a for a in legal if a >= K.AUCTION_BID and bidding.bid(state, a - K.AUCTION_BID + 1)]
            searched[evaluator, "second bid"] += len(again)
        return SimpleNamespace(legal_actions=np.array(legal), visit_counts=rng.random(len(legal)))

    monkeypatch.setattr(tournament, "run_search", fake_run_search)
    players = [ModelPlayer(evaluator, MCTSConfig(num_simulations=1, num_players=num_players), view)
               for evaluator, view, _ in (rules.seat(c, n, num_players, 5) for n, c in configs.items())]
    for seed in range(6):
        tournament._play_game(
            get_game(rules.game_config(V2_CONFIG)), players, [seat % 2 for seat in range(num_players)], num_players, 5,
            seed, np.random.default_rng(seed), None,  # type: ignore[arg-type]
        )
    assert set(+searched) == {("v2", "amount"), ("v2", "raise"), ("v2", "second bid"), ("minimum", "raise")}


def test_each_seat_pays_the_price_it_chose(monkeypatch):
    """The top price for a train is the treasury for v2, and ¥1 less for v2 with
    ``train_price_keep_one``, in one game."""
    configs = {"v2": V2_CONFIG, "keep": dataclasses.replace(V2_CONFIG, train_price_keep_one=True)}
    rules = _resolve_game_rules([ModelEntry(Path(n), 0, None, c, n) for n, c in configs.items()])
    assert isinstance(rules, EngineRules) and not rules.options["train_price_keep_one"]
    game = get_game(rules.game_config(V2_CONFIG))
    actor, left = "", Counter()

    def fake_run_search(game, state, evaluator, mcts_config, rng, *, state_pool=None):
        nonlocal actor
        del game, mcts_config, state_pool
        actor, legal = evaluator, _policy_actions(state)
        assert state.train_price_keep_one == (evaluator == "keep")
        weights = rng.random(len(legal)) + (np.array(legal) == TOP) * (TURN.step(state) == K.STEP_TRAIN_PRICE)
        return SimpleNamespace(legal_actions=np.array(legal), visit_counts=weights)

    def apply_action(state, action):
        if TURN.step(state) == K.STEP_TRAIN_PRICE and action == TOP:
            cash = CORPS[TURN.operating_corp(state)].cash(state)
            left[actor, cash - A.price_amount_py(state, action)] += 1
        return game.apply_action(state, action)

    TOP = K.TRAIN_PRICE_POINTS - 1
    monkeypatch.setattr(tournament, "run_search", fake_run_search)
    players = [ModelPlayer(evaluator, MCTSConfig(num_simulations=1, num_players=3), view)
               for evaluator, view, _ in (rules.seat(c, n, 3, 5) for n, c in configs.items())]
    for seed in range(8):
        tournament._play_game(
            dataclasses.replace(game, apply_action=apply_action), players, [(seat + seed) % 2 for seat in range(3)],
            3, 5, seed, np.random.default_rng(seed), None,  # type: ignore[arg-type]
        )
    assert set(left) == {("v2", 0), ("keep", 1)}


@pytest.mark.slow
@pytest.mark.parametrize("workers", [1, 2])
def test_v2b_plays_v1_and_v2(checkpoints, monkeypatch, capsys, workers):
    out = _tournament(
        monkeypatch, capsys, ",".join(str(checkpoints[name]) for name in ("v1", "v2", "v2b")), "--device", "cpu",
        "--simulations", "1", "--games-per-pair", "1", "--num-players", "3",
        "--sample-moves", "10", "--workers", str(workers),
    )
    assert "All 6 games completed" in out
    assert ("auction_no_self_raise=False, auction_no_stalling=False, auction_minimum_bids=False, "
            "train_price_keep_one=False, no_voluntary_bankruptcy=False, auction_pass_limit=0") in out
    assert out.count("; searches with auction_no_self_raise=True, no_voluntary_bankruptcy=True") == 1
