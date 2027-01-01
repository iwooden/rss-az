"""``train.ppo.learner``: rollouts, advantages, row sampling, and the update."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector

from games import get_game
from nn.model_contract import OPTIONAL_INPUTS
from train.optimizers import BatchedMuon
from train.ppo.config import PPOConfig
from train.ppo.learner import FinalResults, Learner, Rollout, advantages, forward, keep_chances

from tests.ppo.conftest import tiny_config, tiny_ppo

CPU = torch.device("cpu")


def test_advantages_are_gae_over_all_decisions():
    """Against the definition: a lambda-weighted mix of the n-step returns."""
    rng, lam = np.random.default_rng(0), 0.9
    steps, envs = 12, 5
    values = rng.normal(size=(steps + 1, envs, 3))
    terminal, done = rng.normal(size=(steps, envs, 3)), rng.random((steps, envs)) < 0.2
    got = advantages(torch.from_numpy(values), torch.from_numpy(terminal), torch.from_numpy(done), lam).numpy()
    for n in range(envs):
        for t in range(steps):
            # Returns after 1, 2, ... decisions, to the game's or the rollout's end.
            returns = []
            for k in range(t, steps):
                returns.append(terminal[k, n] if done[k, n] else values[k + 1, n])
                if done[k, n]:
                    break
            weights = [(1 - lam) * lam ** j for j in range(len(returns) - 1)] + [lam ** (len(returns) - 1)]
            want = sum(w * r for w, r in zip(weights, returns)) - values[t, n]
            np.testing.assert_allclose(got[t, n], want, atol=1e-12)


def test_decisions_wait_for_their_own_game_s_result():
    """Games of known length and result; each input is its game's number."""
    rng, steps, envs = np.random.default_rng(3), 6, 40
    ends = np.where(rng.random((5 * steps, envs)) < 0.12, 1, 0)
    ends[-1] = 1
    game = (np.cumsum(ends, 0) - ends) * envs + np.arange(envs) + 1
    # The rollout in which each game ends.
    last = {int(g): t // steps for t, row in enumerate(np.where(ends, game, -1)) for g in row if g >= 0}
    held, count = None, 0
    for k in range(5):
        s = slice(k * steps, (k + 1) * steps)
        numbers, over = torch.from_numpy(game[s]).float()[..., None], torch.from_numpy(ends[s]).bool()
        rollout = cast(Rollout, SimpleNamespace(
            inputs=numbers, legal=numbers > 0, num_players=torch.full((steps, envs), 2), done=over, forced=torch.zeros_like(over),
            # What a decision that ends no game leaves here must not matter.
            terminal=torch.where(over[..., None], numbers, torch.nan).expand(-1, -1, 3)))
        held = held or FinalResults(0.5, rollout)
        held.add(rollout)
        places, seated = held.take(4, 150)
        assert places.shape == (4, 150) and seated.shape == (4, 150, 3)
        real = seated[..., 0] == 1
        assert (seated[real] == torch.tensor([1, 1, 0])).all() and not seated[~real].any()
        assert real.sum(1).max() - real.sum(1).min() <= 1  # spread evenly
        got = held.inputs[places[real]]
        assert torch.equal(held.results[places[real]], got.expand(-1, 3))
        assert {last[int(g)] for g in got} <= {k}
        assert not held.ready.any()
        count += len(got)
    assert held is not None and not held.waiting.any()  # every game has ended
    assert 0.4 < count / game.size < 0.6


def test_keep_chances_follow_the_sizes_and_average_the_fraction():
    sizes = torch.from_numpy(np.random.default_rng(1).lognormal(-4, 3, 20000)).float()
    useful = torch.ones(len(sizes), dtype=torch.bool)
    chances = keep_chances(sizes, useful, 0.33, 0.2)
    assert float(chances.mean()) == pytest.approx(0.33, abs=1e-3)
    assert float(chances.min()) == pytest.approx(0.2) and float(chances.max()) == 1
    order = sizes.argsort()
    assert (chances[order].diff() >= 0).all()
    between = (chances > 0.21) & (chances < 0.99)
    ratio = chances[between] / sizes[between]
    assert float(ratio.max() / ratio.min()) == pytest.approx(1, abs=1e-4)
    assert (keep_chances(sizes, useful, 1.0, 0.2) == 1).all()
    # Nothing to tell the rows apart: the floor.
    assert keep_chances(torch.zeros(10), useful[:10], 0.33, 0.2).tolist() == pytest.approx([0.2] * 10)
    # Rows of no use make room for the others, up to all of those.
    for share, mean in ((0.5, 0.33), (0.25, 0.25)):
        useful = torch.arange(len(sizes)) % 4 < 4 * share
        chances = keep_chances(sizes, useful, 0.33, 0.2)
        assert (chances[~useful] == 0).all() and float(chances[useful].min()) >= 0.2
        assert float(chances.mean()) == pytest.approx(mean, abs=1e-3)
        assert torch.equal(keep_chances(sizes, useful, 1.0, 0.2), useful.float())


def test_a_rollout_records_what_the_policy_saw_and_did(config):
    """Two rollouts: the second goes on from the states the first stopped at."""
    ppo = tiny_ppo(num_envs=8, rollout_steps=40)
    torch.manual_seed(0)
    learner = Learner(config, ppo, CPU)
    rollout = Rollout(config, ppo, CPU, seed=0)
    try:
        last = None
        for _ in range(2):
            rollout.collect(learner.model)
            if last is not None:
                assert torch.equal(rollout.inputs[0], last)
            last = rollout.inputs[-1].clone()
            legal, actions = rollout.legal[:-1].flatten(0, 1), rollout.actions.flatten()
            assert legal.gather(1, actions[:, None]).all()
            logits, values = forward(learner.model, rollout.inputs[:-1].flatten(0, 1), legal, None)
            logits.requires_grad_()
            log_probs = F.log_softmax(logits, -1).gather(1, actions[:, None]).squeeze(1)
            torch.testing.assert_close(rollout.log_probs.flatten(), log_probs.detach(), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(rollout.values[:-1].flatten(0, 1), values, atol=1e-4, rtol=1e-4)
            # The policy loss's gradient on the logits, for an advantage of 1.
            gradient, = torch.autograd.grad(log_probs.sum(), logits)
            torch.testing.assert_close(rollout.gradients.flatten(), gradient.norm(dim=1), atol=1e-3, rtol=1e-3)
            np.testing.assert_array_less(-1, rollout.actors.numpy())
            assert (rollout.actors < rollout.num_players).all()
    finally:
        rollout.close()


def test_start_files_give_only_the_config_s_player_counts():
    ppo = tiny_ppo(num_envs=32, opening_weight=0.0)
    rollout = Rollout(dataclasses.replace(tiny_config(), min_players=4), ppo, CPU, seed=0)
    try:
        for g in range(2):
            rollout.env.wait(g)
        assert set(rollout.env.num_players.tolist()) == {4, 5}
    finally:
        rollout.close()


def _fake_rollout(rollout_steps: int, learner: Learner, seed: int = 0, lose: float | None = 0.5) -> tuple[Rollout, int]:
    """A rollout of the opening's first decision over and over, in which one move
    (returned) always wins and one other, played with chance ``lose`` (None: the
    policy's), always loses."""
    torch.manual_seed(seed)
    ppo, model = learner.ppo, learner.model
    steps, envs, players = rollout_steps, ppo.num_envs, learner.config.effective_max_players
    rollout = object.__new__(Rollout)
    game = get_game(learner.config)
    state = game.new_game(3, players, 0)
    ids = np.zeros(game.policy.max_action_size, np.uint16)
    good, bad = game.policy.offsets[game.decision_phase(state)] + ids[:game.enumerate_policy_actions(state, ids)][:2].astype(int)
    assert game.input_size is not None and game.fill_inputs is not None
    inputs = np.zeros(game.input_size(players, layout_version=3), np.float32)
    game.fill_inputs(state, inputs, players, layout_version=3)
    rollout.steps, rollout.withhold_slot = steps, int(bad)
    rollout.inputs = torch.from_numpy(inputs).half().expand(steps + 1, envs, -1).clone()
    rollout.legal = torch.zeros(steps + 1, envs, game.policy.unified_dim, dtype=torch.bool)
    rollout.legal[..., [good, bad]] = True
    with torch.no_grad():
        logits, values = forward(model, rollout.inputs.flatten(0, 1), rollout.legal.flatten(0, 1), None)
    rollout.values = values.view(steps + 1, envs, players)
    log_probs = F.log_softmax(logits, -1).view(steps + 1, envs, -1)[:-1]
    lost = (torch.rand(steps, envs) < (log_probs[..., bad].exp() if lose is None else lose)).long()
    rollout.actions = torch.where(lost == 1, bad, good)
    rollout.log_probs = log_probs.gather(2, rollout.actions[..., None]).squeeze(2)
    rollout.gradients = torch.ones(steps, envs)
    rollout.actors = torch.zeros(steps, envs, dtype=torch.long)
    rollout.own = torch.ones(steps, envs, dtype=torch.bool)
    rollout.forced = torch.zeros(steps, envs, dtype=torch.bool)
    rollout.num_players = torch.full((steps, envs), 3)
    rollout.done = torch.ones(steps, envs, dtype=torch.bool)
    rollout.terminal = torch.zeros(steps, envs, players)
    rollout.terminal[..., 0] = 1.0 - 2.0 * lost
    return rollout, int(good)


@pytest.mark.parametrize("keep, value_targets", [(1.0, "gae"), (0.5, "gae"), (0.5, "final")])
def test_updates_learn_the_better_move_and_the_values(config, keep, value_targets):
    ppo = tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64, keep_fraction=keep, target_kl=0.1,
                   value_targets=value_targets, final_share=0.5)
    torch.manual_seed(0)
    learner = Learner(dataclasses.replace(config, learning_rate=0.003), ppo, CPU)
    chances = []

    @torch.no_grad()
    def chance(model: torch.nn.Module, rollout: Rollout, slot: int) -> float:
        logits, _ = forward(model, rollout.inputs[0, :1], rollout.legal[0, :1], None)
        return float(logits.softmax(-1)[0, slot])

    rollout, good = _fake_rollout(8, learner)
    for i in range(12):
        rollout, good = _fake_rollout(8, learner, seed=i)
        metrics = learner.update(rollout)
        learner.iteration += 1
        assert metrics["ppo/trained_share"] == pytest.approx(keep, abs=0.15) and metrics["ppo/skipped_steps"] == 0
        chances.append(chance(learner.model, rollout, good))
    assert chances[-1] > 0.75 > 0.65 > chances[0]
    # The average trails the trained weights, and moves toward them.
    assert 0.55 < chance(learner.average, rollout, good) < chances[-1]


@pytest.mark.parametrize("floor", [0.0, 0.2])
def test_the_withhold_floor_keeps_a_losing_move_in_play(config, floor):
    """The floor's slot is the move that always loses: with no floor it goes."""
    torch.manual_seed(0)
    ppo = tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64, target_kl=0.1, withhold_floor=floor)
    learner = Learner(dataclasses.replace(config, learning_rate=0.003), ppo, CPU)
    for i in range(20):
        learner.update(_fake_rollout(8, learner, seed=i, lose=None)[0])
        learner.iteration += 1
    rollout, good = _fake_rollout(8, learner)
    with torch.no_grad():
        logits, _ = forward(learner.model, rollout.inputs[0, :1], rollout.legal[0, :1], None)
    chance = 1 - float(logits.softmax(-1)[0, good])
    assert 0.1 < chance < 0.3 if floor else chance < 0.05


@pytest.mark.parametrize("cap", [0, 100])
def test_the_certainty_cap_brings_back_a_move_ruled_out(config, cap):
    """Once the losing move is all but gone it is never tried, and only the cap moves it:
    not to its full 1%, as with a single decision its losses count for more."""
    torch.manual_seed(0)
    ppo = tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64, target_kl=0.1)
    learner = Learner(dataclasses.replace(config, learning_rate=0.003), ppo, CPU)

    def chance_after(iterations, lose):
        for _ in range(iterations):
            learner.update(_fake_rollout(8, learner, seed=learner.iteration, lose=lose)[0])
            learner.iteration += 1
        rollout, good = _fake_rollout(8, learner)
        with torch.no_grad():
            logits, _ = forward(learner.model, rollout.inputs[0, :1], rollout.legal[0, :1], None)
        return 1 - float(logits.double().softmax(-1)[0, good])

    assert chance_after(25, 0.5) < 0.0005
    learner.ppo = dataclasses.replace(ppo, certainty_cap=cap)
    after = chance_after(25, None)
    assert 0.0001 < after < 0.03 if cap else after < 0.00005


def test_a_floor_s_loss_is_its_weight_times_the_log_of_the_shortfall(config, monkeypatch):
    """Both floors at 1 in 5, and one of two moves below them, at 1 in 1 + e^5."""
    ppo = tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64)
    learner = Learner(config, ppo, CPU)
    rollout, _ = _fake_rollout(8, learner)

    def rarely_withholds(model, inputs, legal, amp_dtype):
        logits = torch.zeros(legal.shape).where(legal, -1e9)
        logits[:, rollout.withhold_slot] = -5
        return logits, torch.zeros(len(inputs), config.effective_max_players)

    losses = []
    monkeypatch.setattr(learner, "forward", rarely_withholds)
    monkeypatch.setattr(learner, "_step", lambda loss: losses.append(float(loss)) or torch.zeros(()))

    def first_loss(**changes):
        torch.manual_seed(0)
        losses.clear()
        learner.ppo = dataclasses.replace(ppo, **changes)
        learner.update(rollout)
        return losses[0]

    without = first_loss()
    for weight in (0.5, 0.02):
        want = pytest.approx(weight * np.log(0.2 * (1 + np.exp(5))), rel=1e-3)
        assert first_loss(withhold_floor=0.2, withhold_floor_weight=weight) - without == want
        assert first_loss(certainty_cap=5, certainty_cap_weight=weight) - without == want


def test_the_critic_switches_to_final_results(config):
    """Before final_from, a run is the one on GAE targets."""
    options = dict(num_envs=64, rollout_steps=8, minibatch_size=64, keep_fraction=0.5)
    weights, final_rows = [], []
    for changes in (dict(), dict(value_targets="final", final_from=2)):
        torch.manual_seed(0)
        learner = Learner(config, tiny_ppo(**options, **changes), CPU)
        for i in range(3):
            final_rows.append(learner.update(_fake_rollout(8, learner, seed=i)[0])["ppo/final_rows"])
            learner.iteration += 1
            weights.append(torch.cat([p.detach().flatten() for p in learner.model.parameters()]))
    assert final_rows[:5] == [0] * 5 and final_rows[5] > 0
    assert [torch.equal(a, b) for a, b in zip(weights[:3], weights[3:])] == [True, True, False]


def test_an_overflowed_gradient_changes_no_weights(config):
    learner = Learner(config, tiny_ppo(), CPU)
    before = [p.detach().clone() for p in learner.model.parameters()]
    first = next(p for p in learner.model.parameters())
    norm = learner._step((first * float("inf")).sum())
    assert not norm.isfinite()
    assert all(torch.equal(a, b) for a, b in zip(before, learner.model.parameters()))


def test_the_learning_rate_follows_the_kl(config):
    learner = Learner(config, tiny_ppo(target_kl=0.02, lr_scale_range=(0.5, 1.2), warmup_iterations=4), CPU)
    assert learner.learning_rate == pytest.approx(config.learning_rate / 4)
    learner.iteration = 10
    scales = []
    for kl in (0.02, 0.001, 0.001, 0.05, 0.05, 0.05, 0.05):
        learner._adapt_learning_rate(kl)
        scales.append(learner.lr_scale)
    assert scales == pytest.approx([1, 1.1, 1.2, 1.2 / 1.3, 1.2 / 1.69, 1.2 / 2.197, 0.5])
    assert learner.learning_rate == pytest.approx(config.learning_rate / 2)
    learner.ppo = tiny_ppo(target_kl=0.02, target_kl_band=1.0, lr_scale_up=1.5, lr_scale_down=2.0)
    for kl, scale in ((0.019, 0.75), (0.02, 0.75), (0.021, 0.375)):
        learner._adapt_learning_rate(kl)
        assert learner.lr_scale == pytest.approx(scale)


def test_the_kl_leaves_out_moves_that_were_rare(config):
    """The move that loses had a chance of e^-5 when played, and now has about a half."""
    learner = Learner(config, tiny_ppo(num_envs=64, rollout_steps=8, minibatch_size=64), CPU)
    rollout, good = _fake_rollout(8, learner)
    rollout.log_probs[rollout.actions != good] = -5
    for least, counts in ((-6, True), (-4, False)):
        learner.ppo = dataclasses.replace(learner.ppo, kl_min_log_prob=least)
        assert (learner.update(rollout)["ppo/kl"] > 1) == counts


def test_config_checks():
    for changes, message in (
        (dict(num_envs=7), "even"), (dict(keep_floor=0.5), "keep_floor"), (dict(amp_dtype="float8"), "amp_dtype"),
        (dict(minibatch_size=60_000), "half the rows"), (dict(eval_positions=["q9"]), "q9"),
        (dict(lr_scale_range=[2, 3]), "hold 1"), (dict(typo=1), "typo"), (dict(rollout_steps=2.5), "rollout_steps"),
        (dict(final_from=300), "needs value_targets"), (dict(value_targets="final", final_from=-1), ">= 0"),
        (dict(withhold_floor=0.5), "withhold_floor"),
        (dict(certainty_cap=0.99), "certainty_cap"),
        (dict(withhold_floor_weight=0), "withhold_floor_weight"),
        (dict(certainty_cap_weight=-0.02), "certainty_cap_weight"),
        (dict(certainty_cap_weight=float("inf")), "certainty_cap_weight"),
        (dict(certainty_cap_weight=float("nan")), "certainty_cap_weight"),
        (dict(kl_min_log_prob=0), "kl_min_log_prob"), (dict(kl_min_log_prob=float("-inf")), "kl_min_log_prob"),
        (dict(target_kl_band=0.9), "target_kl_band"), (dict(target_kl_band=float("nan")), "target_kl_band"),
        (dict(lr_scale_up=0.9), "lr_scale_up"), (dict(lr_scale_down=float("inf")), "lr_scale_down"),
        (dict(opponent_share=0.5), "opponents need"), (dict(opponents=[["a.pt", 1]]), "opponents need"),
        (dict(opponents=[["a.pt", 0]], opponent_share=0.5), "not all 0"),
        (dict(opponents=[["a.pt", 1]], opponent_share=1e-4), "no environment"),
    ):
        with pytest.raises(ValueError, match=message):
            PPOConfig.from_dict(changes)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_an_iteration_on_the_gpu(config, dtype):
    config = dataclasses.replace(config, **dict.fromkeys(OPTIONAL_INPUTS, True))
    ppo = tiny_ppo(num_envs=64, rollout_steps=16, minibatch_size=128, amp_dtype=dtype)
    device = torch.device("cuda")
    learner = Learner(config, ppo, device)
    rollout = Rollout(config, ppo, device, seed=0)
    try:
        metrics = [learner.iterate(rollout) for _ in range(3)][-1]
    finally:
        rollout.close()
    assert all(np.isfinite(v) for v in metrics.values())
    assert all(p.isfinite().all() for p in learner.model.parameters())


@pytest.mark.gpu(compile=True)
@pytest.mark.parametrize("value_targets", ["gae", "final"])
def test_compiled_updates_are_the_plain_ones(config, value_targets):
    """From one rollout, the same weights up to rounding, under the same names."""
    config = dataclasses.replace(config, **dict.fromkeys(OPTIONAL_INPUTS, True))
    device = torch.device("cuda")
    ppo = tiny_ppo(num_envs=64, rollout_steps=16, minibatch_size=128, value_targets=value_targets)
    torch.manual_seed(0)
    learners = [Learner(config, dataclasses.replace(ppo, compile=compiled), device) for compiled in (False, True)]
    plain, compiled = learners
    compiled.start_from(plain.model.state_dict(), config)
    start = parameters_to_vector(plain.model.parameters()).detach()
    rollout = Rollout(config, ppo, device, seed=0)
    try:
        rollout.collect(plain.model)
    finally:
        rollout.close()
    for learner in learners:
        torch.manual_seed(1)
        learner.update(rollout)
    assert isinstance(compiled.optimizers[0], BatchedMuon) and not isinstance(plain.optimizers[0], BatchedMuon)
    assert compiled.state_dict()["model"].keys() == plain.state_dict()["model"].keys()
    a, b = (parameters_to_vector(learner.model.parameters()).detach() for learner in learners)
    assert (a - start).norm() > 0 and (b - a).norm() < 0.05 * (a - start).norm()
