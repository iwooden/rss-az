"""The feature-group ablation of a 1889 checkpoint, on games of an untrained one-layer network."""

import numpy as np
import pytest
import torch

from g1889.token_data import fill_inputs_batch, get_input_size
from interp import ablation
from interp import g1889 as game
from interp.measure import MEASURES, Group, Positions, draw_donors, hide, measure, summarize, weighted_mean
from interp.report import make_cells
from nn import create_model
from tests.ppo.conftest import tiny_config
from train.checkpoint import save_checkpoint
from train.ppo.learner import forward
from train.ppo.match import Player

OPTIONS = dict(dividend_record=True, track_offers=True, planning_inputs=True, lay_distances=True, skip_repeats=True)


@pytest.fixture(scope="module")
def player():
    config = tiny_config(**OPTIONS)
    torch.manual_seed(0)
    return Player("tiny", create_model(config=config).eval(), config)


@pytest.fixture(scope="module")
def samples(player):
    return {players: game.play(player, games=4, players=players, temperature=1, seed=players, workers=2, size=300, per_cell=10,
                               amp_dtype=None) for players in (3, 5)}


@pytest.fixture(scope="module")
def positions(player, samples) -> Positions:
    return game.positions_of(samples[3], player.config)


@pytest.fixture(scope="module")
def groups(player):
    return game.fine_groups(player.config)


@pytest.mark.parametrize("max_players", [3, 4, 5])
def test_every_slot_is_in_one_group_or_left_out(max_players):
    config = tiny_config(**OPTIONS, num_players=max_players, min_players=0, max_players=0)
    fine = game.fine_groups(config)
    size = len(game.row_of(max_players))
    for k in range(len(game.KINDS)):
        slots = [group.slots[k] for group in fine] + [game.left_out(max_players)[k], game.zero_slots(max_players)[k]]
        np.testing.assert_array_equal(np.sort(np.concatenate(slots)), np.arange(size))


def test_slots_in_no_group_never_differ(player, samples):
    """Between the positions compared, and in the choice table between the rows with a legal choice."""
    row_of = game.row_of(5)
    left_out, zero = game.left_out(5), game.zero_slots(5)
    for sample in samples.values():
        positions = game.positions_of(sample, player.config)
        for k in np.unique(positions.kind):
            at = positions.kind == k
            inputs, rows = positions.inputs[at], np.pad(positions.rows[at], ((0, 0), (1, 0)), constant_values=True)
            assert not inputs[:, zero[k]].any(), game.KINDS[k]
            for slot in left_out[k]:
                values = inputs[rows[:, row_of[slot]], slot]
                assert len(np.unique(values)) <= 1, (game.KINDS[k], slot)


def test_options_fill_only_the_groups_that_need_them(samples):
    every = {name: True for name in OPTIONS}
    fine = {group.name: group for group in game.fine_groups(tiny_config(**every))}
    sample, row_of = samples[3], game.row_of(5)
    for option, needs in (("track_offers", ()), ("planning_inputs", ()), ("lay_distances", ("planning_inputs",))):
        filled = [np.zeros((len(sample.rows), len(row_of)), np.float32) for _ in range(2)]
        for on, buffer in enumerate(filled):
            read = dict.fromkeys((*needs, option)[:len(needs) + on], True)
            size = get_input_size(5, layout_version=3, lay_distances="lay_distances" in read)
            out = np.zeros((len(buffer), size), np.float32)
            fill_inputs_batch(list(sample.rows.copy()), out, 5, layout_version=3, **read)
            buffer[:, :size] = out
        for k in np.unique(sample.kind):
            at = sample.kind == k
            tagged = np.concatenate([g.slots[k] for g in fine.values() if g.tag == option])
            assert not filled[0][at][:, tagged].any()
            others = fine["What a lay or token adds to the runs"], fine["What a lay opens up"], fine["Token effects by owner"]
            allowed = np.concatenate([tagged, *(g.slots[k] for g in others)])
            changed = np.flatnonzero((filled[0][at] != filled[1][at]).any(0))
            assert np.isin(changed, allowed).all(), (option, game.KINDS[k])
        without = {name: name != option and (name != "lay_distances" or option != "planning_inputs") for name in every}
        assert option in game.unread_groups(tiny_config(**without))


def test_a_swap_takes_allowed_donors(positions):
    rng = np.random.default_rng(0)
    donors = draw_donors(positions, rng, min_donors=5)
    own = np.arange(len(positions))[:, None]
    swapped = donors != own
    source = np.broadcast_to(own, donors.shape)[swapped]
    assert swapped[:, 0].mean() > 0.9
    for column in (positions.kind, positions.seats.sum(1)):
        np.testing.assert_array_equal(column[donors[swapped]], column[source])
    assert (positions.game[donors[swapped]] != positions.game[source]).all()
    # A choice row's donor offers the choice too; a row without a legal choice stays.
    position, row = np.nonzero(swapped[:, 1:])
    assert positions.rows[position, row].all() and positions.rows[donors[position, row + 1], row].all()
    # The quarter's own donors, where there are enough; else the whole game's.
    for i in range(len(positions)):
        near = ((positions.kind == positions.kind[i]) & (positions.quarter == positions.quarter[i])
                & (positions.game != positions.game[i])).sum()
        if near >= 5:
            assert positions.quarter[donors[i, 0]] == positions.quarter[i]
        elif not swapped[i, 0]:
            assert not ((positions.kind == positions.kind[i]) & (positions.game != positions.game[i])).any()


@pytest.mark.parametrize("mode", ["swapped", "zeroed"])
def test_hiding_changes_only_the_groups_slots(positions, groups, mode):
    row_of, inputs = game.row_of(5), torch.from_numpy(positions.inputs)
    donors = draw_donors(positions, np.random.default_rng(1), 5) if mode == "swapped" else None
    for group in [*groups, *game.families(groups)]:
        hidden = hide(inputs, positions.kind, group, row_of, donors).numpy()
        for k in np.unique(positions.kind):
            at, slots = np.flatnonzero(positions.kind == k), group.slots[k]
            rest = np.setdiff1d(np.arange(len(row_of)), slots)
            np.testing.assert_array_equal(hidden[np.ix_(at, rest)], positions.inputs[np.ix_(at, rest)])
            wanted = 0 if donors is None else positions.inputs[donors[at[:, None], row_of[slots]], slots]
            assert (hidden[np.ix_(at, slots)] == wanted).all()
    np.testing.assert_array_equal(inputs, positions.inputs)


def test_the_weights_give_the_true_frequencies():
    rng = np.random.default_rng(0)
    kind, quarter = rng.choice(4, 5000, p=[0.7, 0.25, 0.04, 0.01]), rng.integers(1, 5, 5000)
    chosen, weight = game.draw_sample(kind, quarter, 400, 30, rng)
    assert len(np.unique(chosen)) == len(chosen) and weight.sum() == pytest.approx(5000)
    for k in range(4):
        for q in range(1, 5):
            cell, drawn = (kind == k) & (quarter == q), (kind[chosen] == k) & (quarter[chosen] == q)
            assert weight[drawn].sum() == pytest.approx(cell.sum())
            assert drawn.sum() >= min(30, cell.sum())


def _measure(player, positions, groups):
    return measure(lambda x, legal: forward(player.model, x, legal, None), positions, groups, game.row_of(5), draws=2, min_donors=5,
                   batch_size=64, seed=0, device=torch.device("cpu"))


def test_hiding_nothing_measures_zero(player, positions):
    nothing = Group("nothing", "", tuple(np.zeros(0, int) for _ in game.KINDS))
    constant = Group("the slots in no group that are the same everywhere", "", tuple(
        slots[game.row_of(5)[slots] == 0] for slots in game.left_out(5)))
    outcome = _measure(player, positions, [nothing, constant])
    assert not outcome.values[:, 0].any() and not outcome.altered[:, 0].any()
    assert not outcome.values[0, 1].any() and not outcome.altered[0, 1].any()  # swapped with their like
    cell = summarize(outcome, positions, np.ones(len(positions), bool))
    assert cell is not None and np.isnan(cell.mean[:, 0]).all()


def test_measures_are_those_of_the_two_outputs(player, positions, groups):
    group = next(g for g in groups if g.name == "Company treasuries")
    outcome = _measure(player, positions, [group])
    inputs, legal = torch.from_numpy(positions.inputs), torch.from_numpy(positions.legal)
    hidden = hide(inputs, positions.kind, group, game.row_of(5), None)
    with torch.inference_mode():
        (a, v), (b, w) = (forward(player.model, x, legal, None) for x in (inputs, hidden))
    p, q = a.double().softmax(-1).numpy(), b.double().softmax(-1).numpy()
    seats = positions.seats / positions.seats.sum(1, keepdims=True)
    ratio = np.divide(p, q, out=np.ones_like(p), where=positions.legal)
    want = {
        "changed": np.maximum(p - q, 0).sum(1), "kl": (p * np.log(ratio)).sum(1), "value": ((w - v).numpy() ** 2 * seats).sum(1),
        "error": (((w.numpy() - positions.results) ** 2 - (v.numpy() - positions.results) ** 2) * seats).sum(1),
    }
    for m, name in enumerate(MEASURES):
        np.testing.assert_allclose(outcome.values[1, 0, m], want[name], atol=2e-5, err_msg=name)


def test_a_standard_error_counts_games():
    rng = np.random.default_rng(0)
    values, weight, games = rng.random(40), np.ones(40), np.arange(40)
    mean, error = weighted_mean(values[None], weight, games)
    assert mean[0] == pytest.approx(values.mean()) and error[0] == pytest.approx(values.std(ddof=1) / 40 ** 0.5)
    # Four copies of a position in the same game say no more than one.
    again, same = weighted_mean(np.repeat(values, 4)[None], np.repeat(weight, 4), np.repeat(games, 4))
    assert again[0] == pytest.approx(mean[0]) and same[0] == pytest.approx(error[0])


def test_cells_cover_the_decisions(player, positions, groups):
    cells = make_cells(_measure(player, positions, groups[:1]), positions, game.KINDS)
    assert not any(name.isdigit() for name in cells), "JavaScript would move such a key to the front"
    phases = [name for name in cells if name in game.PHASES]
    assert sum(cells[name].share for name in phases) == pytest.approx(1)
    assert sum(cells[f"all.{q}"].share for q in (1, 2, 3, 4)) == pytest.approx(1 - cells["auction"].share)
    assert "auction.1" not in cells


def test_a_report_from_a_checkpoint(tmp_path, player):
    path = tmp_path / "run" / "tiny.pt"
    save_checkpoint(path, 1, player.model, {}, player.config, {}, {})
    small = ["--device", "cpu", "--draws", "1", "--min-donors", "2", "--workers", "1"]
    saved = str(tmp_path / "positions.npz")
    ablation.main([str(path), "--games", "3", "--players", "3", "--size", "40", "--per-cell", "1", "--save-positions", saved,
                   "--output", str(tmp_path / "a"), *small])
    page, text = (tmp_path / "a.html").read_text(), (tmp_path / "a.md").read_text()
    assert "{{" not in page and "Build distance and cost" in page and "| Shares held |" in text
    ablation.main([str(path), "--positions", saved, "--output", str(tmp_path / "b"), *small])
    assert (tmp_path / "b.md").read_text() == text and (tmp_path / "b.html").read_text() == page


def test_other_networks_are_refused(tmp_path):
    config = tiny_config(model_path="nn/transformer-1889-v1.py")
    with pytest.raises(ValueError, match="input layout 2; the feature groups are for"):
        game.check_layout(config, "old.pt")


def test_a_network_without_an_option_has_no_group_for_it():
    config = tiny_config()
    names = [group.name for group in game.fine_groups(config)]
    assert "Build distance" not in names and "Token effects by owner" in names
    assert all(set(group.members) <= set(names) for group in game.families(game.fine_groups(config)))
