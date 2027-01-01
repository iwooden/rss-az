"""``python -m train.ppo`` end to end on the CPU: checkpoints, resuming, and matches."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import g1889.constants as K
from g1889.state import get_layout
from games import get_game
from games.g1889_ppo import human_positions
from games.g1889_starts import load_start_positions
from mcts.evaluator import NNEvaluator
from nn import create_model
from train.checkpoint import load_checkpoint, load_model_from_checkpoint, save_checkpoint
from train.config import TrainingConfig
from train.ppo.__main__ import train
from train.ppo.config import EVAL_POSITIONS, load_config
from train.ppo.learner import Learner
from train.ppo.match import Player, play_match
from train.ppo.vec_env import ROOT

from tests.ppo.conftest import CONFIGS, DATA, tiny_config, tiny_ppo

CPU = torch.device("cpu")
HUMANS = DATA / "human_starts_v2b.npz"


def test_the_v3_config_loads_and_its_files_exist():
    config, ppo = load_config(CONFIGS / "1889-v3.json")
    assert config.auction_minimum_bids and config.auction_pass_limit == 3 and config.aux_nw_loss_weight == 0
    for path, _ in ppo.starts:
        assert load_start_positions(ROOT / path, config.effective_max_players).rows.shape[1] == get_layout(5).total_size
    tested = load_start_positions(ROOT / ppo.eval_positions_path, 5)
    for path, _ in ppo.starts:
        if "human" in path:
            trained = load_start_positions(ROOT / path, 5)
            assert not set(trained.source_games[trained.source_game]) & set(tested.source_games[tested.source_game])


def test_a_search_config_is_refused(tmp_path):
    with pytest.raises(ValueError, match='no "ppo" section'):
        load_config(CONFIGS / "1889-v2b.json")
    data = json.loads((CONFIGS / "1889-v3.json").read_text())
    for changes, message in ((dict(learning_rat=1), "learning_rat"), (dict(aux_nw_loss_weight=0.1), "auxiliary"),
                             (dict(checkpoint_interval=0), "checkpoint_interval")):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(data | changes))
        with pytest.raises(ValueError, match=message):
            load_config(path)


def test_training_checkpoints_and_resumes(tmp_path, capsys):
    config = tiny_config(num_epochs=2, num_workers=2, checkpoint_interval=1, keep_last_n=5,
                         checkpoint_dir=str(tmp_path / "checkpoints"), tensorboard_dir=str(tmp_path / "runs"))
    ppo = tiny_ppo(iterations_per_epoch=2)
    first = train(config, ppo, CPU, resume="latest")  # none yet: starts afresh
    path = Path(config.checkpoint_dir) / "checkpoint_epoch_0001.pt"
    assert sorted(p.name for p in path.parent.iterdir()) == ["checkpoint_epoch_0000.pt", path.name]
    assert first.iteration == 4 and first.decisions == 4 * ppo.num_envs * ppo.rollout_steps

    # The checkpoint's model is the average, and any loader of checkpoints takes it.
    model, saved_config, checkpoint = load_model_from_checkpoint(path, CPU)
    assert checkpoint["epoch"] == 1 and saved_config == config
    for a, b in zip(model.parameters(), first.average.parameters(), strict=True):
        assert torch.equal(a, b)
    game = get_game(saved_config)
    state = game.new_game(4, 5, 0)
    NNEvaluator(game, model.eval(), CPU, 5).evaluate(state)

    # An older checkpoint, or a new run, would be mixed up with the later ones.
    with pytest.raises(ValueError, match="already has checkpoint_epoch_0001"):
        train(config, ppo, CPU, resume=str(path.with_name("checkpoint_epoch_0000.pt")))
    with pytest.raises(ValueError, match="already has checkpoint_epoch_0001"):
        train(config, ppo, CPU)

    # Two more iterations go on from the same weights, optimizer, and counts.
    resumed = train(dataclasses.replace(config, num_epochs=3), ppo, CPU, resume="latest")
    assert "Resumed" in capsys.readouterr().out
    assert resumed.iteration == 6 and resumed.games >= first.games
    saved: Any = load_checkpoint(path, CPU)["trainer_state"]["ppo"]
    assert saved["iteration"] == 4 and saved["lr_scale"] == first.lr_scale
    assert _logged_iterations(config) == [1, 2, 3, 4, 5, 6]
    path.with_name("checkpoint_epoch_0002.pt").unlink()
    done = train(config, ppo, CPU, resume=str(path))  # finished already
    assert done.iteration == 4
    for a, b in zip(done.model.parameters(), first.model.parameters(), strict=True):
        assert torch.equal(a, b)
    for mine, theirs in zip(done.optimizers, first.optimizers, strict=True):
        a, b = mine.state_dict()["state"], theirs.state_dict()["state"]
        assert a.keys() == b.keys() and a
        assert all(torch.equal(torch.as_tensor(a[k][n]), torch.as_tensor(b[k][n])) for k in a for n in a[k])
    # What was logged after the checkpoint is dropped.
    assert _logged_iterations(config) == [1, 2, 3, 4]


def _logged_iterations(config: TrainingConfig) -> list[int]:
    events = EventAccumulator(config.tensorboard_dir)
    events.Reload()
    return [event.step for event in events.Scalars("ppo/value_loss")]


def test_stopping_partway_saves_and_resumes_in_the_same_epoch(tmp_path, monkeypatch):
    config = tiny_config(num_epochs=1, num_workers=2, checkpoint_interval=1,
                         checkpoint_dir=str(tmp_path / "checkpoints"), tensorboard_dir=str(tmp_path / "runs"))
    ppo = tiny_ppo(iterations_per_epoch=3)

    class Stop:
        checks = 0

        def is_set(self) -> bool:
            self.checks += 1
            return self.checks > 2

    with monkeypatch.context() as patched:
        patched.setattr("train.ppo.__main__._start_shutdown_listener", Stop)
        assert train(config, ppo, CPU).iteration == 2
    path = tmp_path / "checkpoints" / "checkpoint_epoch_0000.pt"
    state: Any = load_checkpoint(path, CPU)["trainer_state"]["ppo"]
    assert state["iteration"] == 2
    assert train(config, ppo, CPU, resume="latest").iteration == 3
    state = load_checkpoint(path, CPU)["trainer_state"]["ppo"]
    assert state["iteration"] == 3 and len(list(path.parent.iterdir())) == 1


def test_longer_epochs_after_a_resume_keep_the_numbers_rising(tmp_path):
    config = tiny_config(num_epochs=3, num_workers=2, checkpoint_interval=1, keep_last_n=2,
                         checkpoint_dir=str(tmp_path / "checkpoints"), tensorboard_dir=str(tmp_path / "runs"))
    train(config, tiny_ppo(iterations_per_epoch=1), CPU)
    longer = train(dataclasses.replace(config, num_epochs=4), tiny_ppo(iterations_per_epoch=2), CPU, resume="latest")
    assert (longer.iteration, longer.epoch) == (5, 4)
    names = sorted(path.name for path in (tmp_path / "checkpoints").iterdir())
    assert names == ["checkpoint_epoch_0002.pt", "checkpoint_epoch_0003.pt"]


def test_a_resume_follows_the_config_s_optimizer_settings(tmp_path):
    config = tiny_config()
    first = Learner(config, tiny_ppo(), CPU)
    state = first.state_dict()
    state["scaler"] = {}  # as a run without fp16 saves it
    changed = Learner(dataclasses.replace(config, weight_decay=0.1), tiny_ppo(), CPU)
    changed.load_state_dict(first.average.state_dict(), state)
    decays = {group["weight_decay"] for optimizer in changed.optimizers for group in optimizer.param_groups}
    assert decays == {0.0, 0.1}


def test_an_opponent_that_cannot_be_played_fails_at_once(tmp_path):
    config = tiny_config(num_epochs=1, num_workers=2, checkpoint_dir=str(tmp_path / "checkpoints"),
                         tensorboard_dir=str(tmp_path / "runs"))
    for changes, message in (
        (dict(max_players=4), "different inputs"), (dict(auction_pass_payout_cap=2), "auction_pass_payout_cap"),
        (dict(model_path="nn/transformer-1889-v1.py"), "packed input layout"),
    ):
        other = dataclasses.replace(config, **changes)  # type: ignore[arg-type]
        path = tmp_path / "other" / "checkpoint_epoch_0000.pt"
        save_checkpoint(path, 0, create_model(other), {}, other, {}, {})
        with pytest.raises(ValueError, match=message):
            train(config, tiny_ppo(eval_interval=1, eval_opponents=[str(path)]), CPU)
    assert not (tmp_path / "runs").exists()  # no games were started


def test_matches_run_at_their_interval(tmp_path):
    """Against its own first checkpoint, by the config's path, which pruning spares."""
    config = tiny_config(num_epochs=1, num_workers=2, checkpoint_interval=1,
                         checkpoint_dir=str(tmp_path / "a"), tensorboard_dir=str(tmp_path / "runs_a"))
    ppo = tiny_ppo(iterations_per_epoch=1)
    train(config, ppo, CPU)
    opponent = tmp_path / "a" / "checkpoint_epoch_0000.pt"
    config = dataclasses.replace(config, num_epochs=3, keep_last_n=1, tensorboard_dir=str(tmp_path / "runs_b"))
    train(config, tiny_ppo(iterations_per_epoch=1, eval_interval=2, eval_opponents=[str(opponent)], eval_games=4,
                           eval_positions=["opening", "q4"]), CPU, resume="latest")
    assert sorted(path.name for path in opponent.parent.iterdir()) == [
        "checkpoint_epoch_0000.pt", "checkpoint_epoch_0002.pt"]
    events = EventAccumulator(config.tensorboard_dir)
    events.Reload()
    tags = [tag for tag in events.Tags()["scalars"] if tag.startswith("match/")]
    assert sorted(tags) == ["match/a@0000/opening", "match/a@0000/q4"]
    assert [event.step for event in events.Scalars(tags[0])] == [2]


def test_init_takes_only_the_weights(tmp_path):
    config = tiny_config(num_epochs=1, num_workers=2, checkpoint_interval=1,
                         checkpoint_dir=str(tmp_path / "a"), tensorboard_dir=str(tmp_path / "runs"))
    ppo = tiny_ppo(iterations_per_epoch=1)
    first = train(config, ppo, CPU)
    path = tmp_path / "a" / "checkpoint_epoch_0000.pt"
    started = train(dataclasses.replace(config, checkpoint_dir=str(tmp_path / "b"), learning_rate=1e-12,
                                        weight_decay=0.0), ppo, CPU, init=str(path))
    assert started.iteration == 1
    for a, b in zip(started.average.parameters(), first.average.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


@pytest.mark.parametrize("option, name, added", [  # the columns of its slots, and of a price for each center
    ("dividend_record", "PLAYER", range(19, 21)), ("track_offers", "CORP", range(75, 79)),
    ("planning_inputs", "CORP", [*range(75, 83), *range(190, 215)]),
])
def test_init_can_add_optional_inputs_but_not_drop_them(tmp_path, option, name, added):
    configs = [tiny_config(num_epochs=1, num_workers=2, checkpoint_interval=1, learning_rate=1e-12, weight_decay=0.0,
                           checkpoint_dir=str(tmp_path / str(read)), tensorboard_dir=str(tmp_path / "runs"),
                           **{option: read}) for read in (False, True)]
    ppo = tiny_ppo(iterations_per_epoch=1)
    before = train(configs[0], ppo, CPU).average
    after = train(configs[1], ppo, CPU, init=str(tmp_path / "False" / "checkpoint_epoch_0000.pt")).average
    old, new = (model.get_parameter(f"row_proj.{name}.weight") for model in (before, after))
    kept = [column for column in range(new.shape[1]) if column not in added]
    assert new[:, list(added)].abs().max() < 1e-6
    torch.testing.assert_close(new[:, kept], old, atol=1e-6, rtol=0)
    refused = dataclasses.replace(configs[0], checkpoint_dir=str(tmp_path / "other"))
    with pytest.raises(ValueError, match=f"this run needs {option} too"):
        train(refused, ppo, CPU, init=str(tmp_path / "True" / "checkpoint_epoch_0000.pt"))


def test_a_hung_worker_does_not_outlive_its_run():
    code = """
import os, signal
from tests.ppo.conftest import tiny_config
from train.ppo.vec_env import VecEnv
env = VecEnv(tiny_config(), num_envs=2, num_workers=1)
env.wait(0); env.wait(1)
worker = env._workers[0].pid
os.kill(worker, signal.SIGSTOP)
print(worker, flush=True)
os._exit(1)
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=30)
    status = Path(f"/proc/{int(result.stdout)}/status")

    def alive() -> bool:
        try:
            return "State:\tZ" not in status.read_text()  # Z: dead, and not yet reaped
        except (FileNotFoundError, ProcessLookupError):
            return False

    deadline = time.monotonic() + 10
    while alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive()


def test_a_stalled_run_exits():
    code = ("import time; from train.ppo.__main__ import Watchdog; w = Watchdog(0.01); w.pat(); "
            "time.sleep(0.3); w.pat(); time.sleep(30)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=25)
    assert result.returncode == 1 and "Timeout" in result.stderr and "time.sleep" not in result.stdout


def test_human_positions():
    file = load_start_positions(HUMANS, 5)
    index = {row.tobytes(): i for i, row in enumerate(file.rows)}
    total = 0
    for position in EVAL_POSITIONS[1:]:
        rows = np.array([index[row.tobytes()] for row in human_positions(HUMANS, position, 4, 5)])
        assert (file.num_players[rows] == 4).all()
        if position == "sr1":
            assert len(set(file.source_game[rows])) == len(rows) > 20
            assert (file.round_type[rows] == int(K.ROUND_STOCK)).all()
        else:
            total += len(rows)
    assert total == (file.num_players == 4).sum()


@pytest.mark.parametrize(("players", "a_seats"), [(4, 1), (4, 2), (3, 1), (5, 2)])
def test_a_match_cancels_the_lead_its_positions_give(config, players, a_seats):
    """Players who move alike play a position the same with every seating, so they come out even."""

    class First(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, inputs: torch.Tensor, legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logits = -torch.arange(legal.shape[1]).float().expand(legal.shape).masked_fill(~legal, 1e9)
            return logits, torch.zeros(len(inputs), 5)

    a, b = Player("a", First(), config), Player("b", First(), config)
    result = play_match(a, b, players=players, a_seats=a_seats, games=24, positions=("q3",), positions_path=str(HUMANS),
                        temperature=0.01, num_workers=2)["q3"]
    assert result.games in (24, 30) and result.top_share == pytest.approx(a_seats / players)
    assert result.stats["num_players"] == players
    assert result.value == pytest.approx(0, abs=1e-6) and result.standard_error == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("options, count, pairs", [
    (["dividend_record"], 2, 0), (["track_offers"], 4, 0), (["planning_inputs"], 8, 25),
    (["planning_inputs", "lay_distances"], 8, 25),
])
def test_networks_with_and_without_optional_inputs_play_a_match(config, options, count, pairs):
    """Each reads the same vectors, which hold what either needs, and takes from them what its config says."""
    seen: dict[int, bool] = {}
    players = []

    def look(_: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:
        width = inputs[0].shape[2]  # of a CORP row, whose own slots end with the optional ones, from 76
        seen[width] = seen.get(width, False) or bool(inputs[0][..., 75:75 + count].any())

    for read in (False, True):
        own = dataclasses.replace(config, **dict.fromkeys(options, read))
        model = create_model(own).eval()
        model.get_submodule("row_proj.CORP").register_forward_pre_hook(look)
        players.append(Player(str(read), model, own))
    result = play_match(players[0], players[1], games=6, positions=("q4",), num_workers=2)["q4"]
    assert result.games == 6 and np.isfinite(result.value) and set(seen) == {197, 197 + count + pairs}
    assert seen[197 + count + pairs]


def test_a_match_counts_every_game_and_seats_both_models(config):
    """A plays its first legal move and B a random one, so A's turns can be told from B's.
    A was trained with ``auction_minimum_bids`` and B without, so only B is asked for a bid's amount."""
    turns, bid = {"a": 0, "b": 0}, get_game(config).policy.offsets[int(K.DPHASE_BID)]

    class Fixed(torch.nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name, self.weight = name, torch.nn.Parameter(torch.zeros(1))

        def forward(self, inputs: torch.Tensor, legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            turns[self.name] += len(inputs)
            assert self.name == "b" or not (legal[:, bid + K.BID_POINT] & ~legal[:, bid + K.BID_DROP]).any()
            logits = torch.zeros(legal.shape).masked_fill(~legal, -1e9)
            return logits, torch.zeros(len(inputs), 5)

    loose = dataclasses.replace(config, auction_no_stalling=False, auction_no_self_raise=False)
    strict = dataclasses.replace(config, auction_minimum_bids=True)
    a, b = Player("a", Fixed("a"), strict), Player("b", Fixed("b"), loose)
    results = play_match(a, b, games=16, positions=("opening", "q3"), num_workers=2)
    assert sum(r.games for r in results.values()) == 36  # 32, rounded up to whole sets of seatings
    assert results["opening"].stats["from_opening"] == 1 and results["q3"].stats["from_opening"] == 0
    assert results["q3"].stats["decisions"] < results["opening"].stats["decisions"]
    for r in results.values():
        assert r.stats["num_players"] == 4 and -1 <= r.value <= 1 and 0 <= r.top_share <= 1
    assert 0.6 < turns["a"] / turns["b"] < 1.6
