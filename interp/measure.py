"""Hide groups of a network's inputs, and measure how far its outputs move.

Nothing here knows a game: an input is a flat vector, some slots of which are a
table with a row for each choice, and the caller says which slots form a group
at each kind of decision.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

MODES = ("swapped", "zeroed")
MEASURES = ("changed", "kl", "value", "error")
# Policy logits of the legal choices (illegal ones at about -1e9), and every seat's value.
Forward = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class Kind:
    """A kind of decision: a column of the report."""

    name: str
    phase: str
    about: str


@dataclass(frozen=True)
class Group:
    name: str
    about: str
    slots: tuple[np.ndarray, ...]  # what it hides of the input vector, by kind of decision
    tag: str = ""  # the option a network needs to read it
    members: tuple[str, ...] = ()  # of a family: its groups

    @property
    def size(self) -> int:
        """The most slots it hides at a decision."""
        return max(len(slots) for slots in self.slots)


def family(name: str, about: str, members: Sequence[Group]) -> Group:
    """The group that hides all of ``members``."""
    slots = tuple(np.unique(np.concatenate(by_kind)) for by_kind in zip(*(group.slots for group in members), strict=True))
    return Group(name, about, slots, members=tuple(group.name for group in members))


@dataclass(frozen=True)
class Positions:
    inputs: np.ndarray  # (N, slots), float16
    legal: np.ndarray  # (N, choices), bool
    rows: np.ndarray  # (N, table rows), bool: the rows of the choice table that hold a legal choice
    kind: np.ndarray  # (N,), an index into the kinds of decision
    quarter: np.ndarray  # (N,), of the game, 1-4; 0 before the count starts
    game: np.ndarray  # (N,)
    weight: np.ndarray  # (N,), the decisions that each stands for
    results: np.ndarray  # (N, seats), how the game ended for each
    seats: np.ndarray  # (N, seats), bool: the seats in play

    def __len__(self) -> int:
        return len(self.kind)


def draw_donors(positions: Positions, rng: np.random.Generator, min_donors: int) -> np.ndarray:
    """``(N, 1 + table rows)``: the position whose values a hidden slot takes, first for the slots off the
    choice table, then for each of its rows.

    Donors are positions of other games with the same kind of decision and as many players. Each
    position has them in a random order: those of its quarter of the game first, if
    there are ``min_donors``, and then the others. A row takes the first donor that
    has a legal choice in it too, so that the rows come from one position where they
    can, and none becomes empty. A row that no donor has, or without a legal
    choice, keeps its own values (the donor is the position itself).
    """
    donors = np.repeat(np.arange(len(positions))[:, None], 1 + positions.rows.shape[1], axis=1)
    players = positions.seats.sum(1)
    for kind in np.unique(positions.kind):
        at = np.flatnonzero(positions.kind == kind)
        game, count, quarter = positions.game[at], players[at], positions.quarter[at]
        allowed = (game[:, None] != game) & (count[:, None] == count)
        near = allowed & (quarter[:, None] == quarter)
        near &= near.sum(1, keepdims=True) >= min_donors
        order = rng.random(allowed.shape, np.float32) + ~near
        order[~allowed] = np.inf
        has = np.concatenate([np.ones((len(at), 1), bool), positions.rows[at]], axis=1)
        for row in np.flatnonzero(has.any(0)):
            wanting = np.flatnonzero(has[:, row])
            offers = np.where(has[:, row], order[wanting], np.inf)
            first = offers.argmin(1)
            found = np.isfinite(offers[np.arange(len(wanting)), first])
            donors[at[wanting[found]], row] = at[first[found]]
    return donors


def hide(
    inputs: torch.Tensor, kind: np.ndarray, group: Group, row_of: np.ndarray, donors: np.ndarray | None,
) -> torch.Tensor:
    """``inputs`` with ``group`` hidden: zeroed, or swapped with ``draw_donors``' positions.
    ``row_of`` gives each slot's column of ``donors``: 0 off the choice table, else 1 + its row."""
    hidden, device = inputs.clone(), inputs.device
    for k in np.unique(kind):
        at, slots = np.flatnonzero(kind == k), group.slots[k]
        if not len(slots):
            continue
        where = torch.from_numpy(at).to(device)[:, None], torch.from_numpy(slots).to(device)
        if donors is None:
            hidden[where] = 0
        else:
            hidden[where] = inputs[torch.from_numpy(donors[at[:, None], row_of[slots]]).to(device), where[1]]
    return hidden


@dataclass(frozen=True)
class Outcome:
    values: np.ndarray  # (MODES, groups, MEASURES, N)
    altered: np.ndarray  # (MODES, groups, N), bool: hiding the group changed an input
    rows_kept: float  # of the rows with a legal choice, those that no donor had


def measure(
    forward: Forward, positions: Positions, groups: Sequence[Group], row_of: np.ndarray, *,
    draws: int, min_donors: int, batch_size: int, seed: int, device: torch.device,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> Outcome:
    """Every measure at every position with each group hidden: by MEASURES, the share of the policy that moves
    to other choices, KL(full || hidden), the mean over seats of the squared change of the value,
    and the rise of its squared error against the game's result. Swapped, the mean of ``draws``."""
    rng = np.random.default_rng(seed)
    donors: list[np.ndarray] = [draw_donors(positions, rng, min_donors) for _ in range(draws)]
    own = np.arange(len(positions))[:, None]
    rows_kept = np.mean([(d[:, 1:] == own)[positions.rows].mean() for d in donors]) if positions.rows.any() else 0.0
    inputs = torch.from_numpy(positions.inputs).to(device)
    legal = torch.from_numpy(positions.legal).to(device)
    results = torch.from_numpy(positions.results).to(device, torch.float32)
    seats = torch.from_numpy(positions.seats).to(device, torch.float32)
    seats /= seats.sum(1, keepdim=True)
    values = torch.zeros(len(MODES), len(groups), len(MEASURES), len(positions), device=device)
    altered = torch.zeros(len(MODES), len(groups), len(positions), dtype=torch.bool, device=device)
    with torch.inference_mode():
        full = [forward(inputs[i:i + batch_size], legal[i:i + batch_size]) for i in range(0, len(inputs), batch_size)]
        log_policy = torch.cat([logits for logits, _ in full]).log_softmax(-1)
        policy, value = log_policy.exp(), torch.cat([value for _, value in full])
        error = ((value - results).square() * seats).sum(1)
        for g, group in enumerate(groups):
            for mode, sources in enumerate((donors, [None])):
                for source in sources:
                    hidden = hide(inputs, positions.kind, group, row_of, source)
                    changes = (hidden != inputs).any(1)
                    altered[mode, g] |= changes
                    # Where nothing changed, neither do the outputs.
                    for at in changes.nonzero().squeeze(1).split(batch_size):
                        logits, moved = forward(hidden[at], legal[at])
                        log_hidden = logits.log_softmax(-1)
                        values[mode, g, :, at] += torch.stack([
                            (policy[at] - log_hidden.exp()).abs().sum(1) / 2,
                            (policy[at] * (log_policy[at] - log_hidden)).sum(1),
                            ((moved - value[at]).square() * seats[at]).sum(1),
                            ((moved - results[at]).square() * seats[at]).sum(1) - error[at],
                        ]) / len(sources)
            progress(g + 1, len(groups))
    return Outcome(values.cpu().numpy(), altered.cpu().numpy(), float(rows_kept))


def weighted_mean(values: np.ndarray, weight: np.ndarray, game: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean over the last axis, and its standard error with each game's positions as one draw
    (NaN for a single game)."""
    total = weight.sum()
    mean = values @ weight / total
    _, index = np.unique(game, return_inverse=True)
    games = int(index.max()) + 1
    by_game = np.zeros((*mean.shape, games))
    np.add.at(np.moveaxis(by_game, -1, 0), index, np.moveaxis((values - mean[..., None]) * weight, -1, 0))
    return mean, np.sqrt((by_game ** 2).sum(-1) * (games / (games - 1) if games > 1 else math.nan)) / total


@dataclass(frozen=True)
class Cell:
    """The numbers of one selection of positions, for every group."""

    positions: int
    games: int
    share: float  # of all decisions, those that it stands for
    mean: np.ndarray  # (MODES, groups, MEASURES), the value as a root mean square; NaN where there was nothing to hide
    error: np.ndarray  # its standard error


def summarize(outcome: Outcome, positions: Positions, chosen: np.ndarray) -> Cell | None:
    """The cell of the ``chosen`` positions (bool), or None if there are none."""
    if not chosen.any():
        return None
    weight, game = positions.weight[chosen].astype(float), positions.game[chosen]
    mean, error = weighted_mean(outcome.values[..., chosen].astype(float), weight, game)
    v = MEASURES.index("value")
    root = np.sqrt(mean[..., v])
    error[..., v] = np.divide(error[..., v], 2 * root, out=np.zeros_like(root), where=root > 0)
    mean[..., v] = root
    nothing = ~outcome.altered[..., chosen].any(-1)
    mean[nothing] = error[nothing] = math.nan
    return Cell(int(chosen.sum()), len(np.unique(game)), float(weight.sum() / positions.weight.sum()), mean, error)
