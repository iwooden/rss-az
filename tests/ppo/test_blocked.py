"""Blocked moves (``PPOConfig.block_move_chance``, ``block_company_chance``): what may be played, and what trains."""

from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import g1889.constants as K
import g1889.data.tables as D
from g1889.entities.corp import CORPS
from g1889.entities.turn import TURN
from train.ppo.__main__ import train
from train.ppo.config import PPOConfig
from train.ppo.learner import FinalResults, Learner, Rollout, advantages, draw_around, forward
from train.ppo.vec_env import VecEnv

from tests.ppo.conftest import tiny_config, tiny_ppo
from tests.ppo.test_learner import _fake_rollout
from tests.ppo.test_personalities import MAX_PLAYERS, _copy, _engine_moves

CPU = torch.device("cpu")
STARTS = range(K.STOCK_PAR, K.STOCK_PAR + D.NUM_CORPS)


def test_what_a_forced_move_led_to_counts_only_from_it_on():
    """The decisions before it get what they would had the rollout stopped at it."""
    rng = torch.Generator().manual_seed(0)
    values, terminal = torch.randn(13, 4, 3, generator=rng), torch.randn(12, 4, 3, generator=rng)
    done, forced = torch.rand(12, 4, generator=rng) < 0.1, torch.zeros(12, 4, dtype=torch.bool)
    forced[7] = True
    got, plain = advantages(values, terminal, done, 0.9, forced), advantages(values, terminal, done, 0.9)
    torch.testing.assert_close(got[7:], plain[7:])
    torch.testing.assert_close(got[:7], advantages(values[:8], terminal[:7], done[:7], 0.9))
    assert not torch.allclose(got[:7], plain[:7])


def test_another_move_is_drawn_only_where_the_blocked_one_was():
    logits = torch.tensor([3.0, 1.0, 0.0, float("-inf")]).expand(30_000, 4)
    torch.manual_seed(0)
    drawn = torch.multinomial(logits.softmax(-1), 1)
    blocked = torch.tensor([0, -1, 1]).repeat(10_000)
    actions, forced = draw_around(logits, drawn, blocked)
    assert torch.equal(forced, drawn.squeeze(1) == blocked) and torch.equal(actions[~forced], drawn[~forced])
    assert not (actions.squeeze(1) == blocked).any() and (actions < 3).all()
    for slot, others in ((0, [1, 2]), (1, [0, 2])):
        got = actions.squeeze(1)[forced & (blocked == slot)]
        want = logits[0, others].softmax(-1)
        assert float((got == others[0]).float().mean()) == pytest.approx(float(want[0]), abs=0.04)


def test_nobody_starts_a_stock_round_s_closed_company():
    """Seats that learn are told of it, and the payers, which don't, aren't offered it."""
    config, rng = tiny_config(), np.random.default_rng(0)
    told: dict[tuple[int, int, int], set[int]] = defaultdict(set)
    hidden: dict[tuple[int, int, int], set[int]] = defaultdict(set)
    game = np.zeros(64, int)
    with VecEnv(config, num_envs=64, num_workers=2, seed=1, opening_weight=1.0, personalities=[("payer", 1)],
                personality_share=0.5, block_company_chance=0.7) as env:
        root = env.game.new_game(MAX_PLAYERS, MAX_PLAYERS, 0)
        offset = env.game.policy.offsets[K.DPHASE_STOCK]
        for _ in range(400):
            for g in range(env.groups):
                env.wait(g)
                s = env.slice(g)
                game[s] += env.done[s]
                for i in range(s.start, s.stop):
                    slots, blocked = np.flatnonzero(env.legal[i]), int(env.blocked[i])
                    if env.phase[i] == K.DPHASE_STOCK:
                        state = _copy(env.states[i], root)
                        key, moves = (i, int(game[i]), TURN.turn(state)), _engine_moves(state)
                        missing = set(moves) - set((slots - offset).tolist())
                        assert not missing or not env.trains[i] and len(missing) == 1 and missing <= set(STARTS)
                        hidden[key] |= missing
                        if blocked >= 0:
                            assert env.trains[i] and blocked in slots and CORPS[blocked - offset - K.STOCK_PAR].president(state) < 0
                            told[key].add(blocked - offset)
                    else:
                        assert blocked == -1
                    env.actions[i] = rng.choice(slots[slots != blocked])
                env.send(g)
    both = [key for key in told if hidden[key]]
    assert len(both) > 20 and all(told[key] == hidden[key] and len(told[key]) == 1 for key in both)
    first = Counter(corp for (_, _, turn), corps in told.items() if turn == 1 for corp in corps)
    assert len(first) == D.NUM_CORPS, first


@pytest.mark.parametrize("options", [dict(block_move_chance=0.3), dict(block_company_chance=1.0), {}])
def test_only_seats_that_learn_are_forced_and_then_the_blocked_move_counts_as_illegal(config, options, monkeypatch):
    ppo = tiny_ppo(num_envs=32, rollout_steps=40, minibatch_size=64, opening_weight=1.0 if "block_company_chance" in options else 0.5,
                   personalities=[["payer", 1]], personality_share=0.5, **options)
    seen = []  # by group and step: the logits over every legal move, and what was blocked

    def draw(logits, actions, blocked):
        seen.append((logits, blocked))
        return draw_around(logits, actions, blocked)

    monkeypatch.setattr("train.ppo.learner.draw_around", draw)
    torch.manual_seed(0)
    learner, rollout = Learner(config, ppo, CPU), Rollout(config, ppo, CPU, seed=0)
    try:
        rollout.collect(learner.model)
        forced, legal, actions = rollout.forced, rollout.legal[:-1], rollout.actions[..., None]
        assert bool(forced.any()) == bool(options) and not (forced & ~rollout.own).any()
        with torch.no_grad():
            logits, _ = forward(learner.model, rollout.inputs[:-1].flatten(0, 1), legal.flatten(0, 1), None)
        log_probs = logits.log_softmax(-1).view(*forced.shape, -1)
        torch.testing.assert_close(rollout.log_probs, log_probs.gather(2, actions).squeeze(2), atol=1e-3, rtol=1e-3)
        assert legal.gather(2, actions).all() and len(seen) == (rollout.env.groups * 40 if options else 0)
        every, blocked = legal, torch.full(forced.shape, -1)
        if options:
            steps = [list(zip(*seen[i:i + rollout.env.groups])) for i in range(0, len(seen), rollout.env.groups)]
            every = torch.stack([torch.cat(logits) for logits, _ in steps]) > -1e8
            blocked = torch.stack([torch.cat(slots) for _, slots in steps])
            out = torch.zeros_like(every).scatter(2, blocked.clamp_min(0)[..., None], forced[..., None])
            assert torch.equal(legal, every & ~out) and (every & out).sum() == forced.sum()
        if "block_move_chance" in options:
            chosen = rollout.own & (every.sum(2) > 1)
            assert float((blocked >= 0)[chosen].float().mean()) == pytest.approx(0.3, abs=0.06) and (blocked[~chosen] < 0).all()
        metrics = learner.update(rollout)
        assert ("ppo/forced_better" in metrics) == bool(options)
    finally:
        rollout.close()


def test_forced_moves_still_train_the_policy(config):
    """Nothing else trains it here, as every decision is a forced one."""
    torch.manual_seed(0)
    learner = Learner(dataclasses.replace(config, learning_rate=0.003), tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64, target_kl=0.1), CPU)
    chances = []
    for i in range(13):
        rollout, good = _fake_rollout(8, learner, seed=i)
        with torch.no_grad():
            logits, _ = forward(learner.model, rollout.inputs[0, :1], rollout.legal[0, :1], None)
        chances.append(float(logits.softmax(-1)[0, good]))
        rollout.forced[:] = True
        learner.update(rollout)
        learner.iteration += 1
    assert chances[-1] > chances[0] + 0.1, chances


def test_the_critic_skips_forced_decisions(config):
    learner = Learner(config, tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64), CPU)
    rollout, _ = _fake_rollout(8, learner)
    rollout.forced[:, ::2] = True
    held = FinalResults(1.0, rollout)
    held.add(rollout)
    assert held.ready.sum() == 8 * 32 and (held.env[held.ready] % 2 == 1).all()
    plain = learner.update(rollout)["ppo/explained_variance"]
    rollout.terminal[:, ::2] = 50.0
    assert learner.update(rollout)["ppo/explained_variance"] == pytest.approx(plain)


def test_a_run_with_blocked_moves_resumes(tmp_path, capsys):
    config = tiny_config(num_epochs=1, num_workers=2, checkpoint_interval=1, checkpoint_dir=str(tmp_path / "run"),
                         tensorboard_dir=str(tmp_path / "runs"))
    ppo = tiny_ppo(num_envs=16, rollout_steps=50, minibatch_size=64, iterations_per_epoch=3, value_targets="final",
                   opening_weight=1.0, starts=[], block_move_chance=0.1, block_company_chance=0.5,
                   personalities=[["second", 1], ["tweaker", 1], ["gobbler", 1]], personality_share=0.5)
    assert train(config, ppo, CPU).iteration == 3
    assert "Blocked: the likeliest move at 0.1 of" in capsys.readouterr().out
    learner = train(dataclasses.replace(config, num_epochs=2), ppo, CPU, resume="latest")
    assert learner.iteration == 6 and all(p.isfinite().all() for p in learner.model.parameters())
    events = EventAccumulator(config.tensorboard_dir)
    events.Reload()
    shares = [event.value for event in events.Scalars("ppo/forced_share")]
    assert len(shares) == 6 and 0 < min(shares) and max(shares) < 0.2


@pytest.mark.parametrize("name", ["block_move_chance", "block_company_chance"])
def test_bad_chances_are_refused(name):
    for chance in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match=name):
            PPOConfig.from_dict({name: chance})
