"""Transformer v2 for Shikoku 1889 AlphaZero training (1889/v2-design.md §4-6).

Input layout 3 (token-data-1889.md, "Layout 3"): one packed float vector a
state, cut by ``g1889.token_data.get_input_parts`` into row parts, pair blocks,
and the choice table. Every offset, shape, and trunk row below comes from that
export and the engine's static tables (``get_tile_table``, ``get_choice_slots``,
``get_named_rows``); the slot numbers this module reads by meaning (slot 0, the
``is_selected`` slots, the decision phase, the tile slots, build distance's)
follow the contract's tables, as v1's raw slots follow layout 2's.

- **Rows:** GLOBAL, 7 CORP, 7 PRIVATE, 25 CENTER, and the players, 40 +
  capacity. Each type has its own projection over its own slots and its slice
  of every pair block it is in: a CORP row gets its players', privates', and
  centers' values, a CENTER row its corps' and the other centers', a PLAYER
  row its corps' and privates'. A slice over players is turned to start at the
  actor (PLAYER 2-6), five seats wide whatever the capacity. A CENTER row's
  tile code and rotation look its tile block up, through the tile projection
  the choice table's tiles share. Identity and type embeddings are v1's.
- **Attention bias:** per layer, zero but for each pair block's rectangles,
  filled both ways by the block's channels times that layer's per-head
  weights, a weight set per direction; one product does every block and layer.
  CENTER x CENTER is symmetric and its two directions are one rectangle, so it
  has one set. Build distance's channels enter the bias as a one-hot of the
  distance their closeness gives (0, 1, 2, 3, 4-5), all zero for no closeness.
- **The choice head** (v2-design §5.4) scores choice row k of the decision
  from ``h_k = slot_embed[u_k] + W[phase] f_k + named_proj(row[ptr_k]) +
  tile_proj(tile_k) + hex_embed[hex_k]`` and the final rows of GLOBAL, the
  actor, the decision corp, and the subject, each choice alone. Its scores
  land on the phase's unified slots.
- **Optional inputs.** The dividend record (CORP 76-77, PLAYER 20-21) is read
  only with ``dividend_record``, the lays on offer (CORP 78-81, and the track
  phases' slots 37-45) with ``track_offers``, and with ``planning_inputs``
  build distance and its price, a D trade-in, what a corp's next purchase
  takes, how far its share price can still fall, and a token's effects by
  owner. Without its option a network has no weights for an input, but for the
  places first reserved for build distance, which it ignores. ``skip_repeats``
  leaves out what repeats another input or is always zero. A network can start
  from one with fewer options and plays as that one did until it trains
  (``weights_from``, ``python -m train.ppo --init``).
- **The lays' distances** (``lay_distances``) are a part after all the others,
  which only an input for a network with the option has: how much closer each
  choice brings the decision corp to each center. The choice head adds the final
  rows of those centers to ``h_k``, each weighted by what the new distance is worth
  less what the old one is, a learned number for each distance. A network without
  the option reads the vector up to there.

The trunk's block, the value head, zero-sum values, initialization, and the
optimizer routing are v1's. The file stands alone, as v1's does beside v0's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

import g1889.constants as K
import g1889.data.tables as D
from g1889.token_data import (
    ChoiceTable3,
    NamedRow3,
    get_choice_slots,
    get_input_parts,
    get_input_size,
    get_named_rows,
    get_num_trunk_rows,
    get_tile_table,
)
from games.g1889 import POLICY_LAYOUT
from nn.model_contract import OPTIONAL_INPUTS, ModelInputSpec

if TYPE_CHECKING:
    from train.config import TrainingConfig

INPUT_LAYOUT_VERSION = 3

_PLAYER = "PLAYER"
_CHOICES = "CHOICES"
_GELU_APPROX = "tanh"

# Slot meanings (token-data-1889.md, "Layout 3"). Slot 0 of every row is the
# key mask; GLOBAL 1-19 are the decision phase, one-hot, as in layout 2.
_KEY_MASK = 0
_GLOBAL_PHASE = 1
_CORP_DECISION = 1
_PRIVATE_TOPMOST = 2
_PLAYER_ACTOR = 1
_PLAYER_SEATS = slice(2, 7)  # seats after the actor, one-hot; slot 2 is the actor's own
_NUM_SEATS = _PLAYER_SEATS.stop - _PLAYER_SEATS.start
_CENTER_TILE, _CENTER_ROTATION = 2, 3  # integers, looked up in the tile table
# The subject (v2-design §5.4's s): PRIVATE 1, CORP 2, CORP 3, or CENTER 1,
# set at disjoint decisions.
_SUBJECT = {"PRIVATE": (1,), "CORP": (2, 3), "CENTER": (1,)}

# Build distance's places from before it was filled: a row's slots, and pair
# blocks' last channels, its closeness (6 - d)/6 (Point 5).
_BUILD_DISTANCE = {"CORP": range(70, 76)}
_BUILD_DISTANCE_CHANNELS = {"CORP_CENTER": 3, "CENTER_CENTER": 0}
# The rest of ``planning_inputs``: what a route costs to build; each corp's D
# trade-in, next purchase, and room to fall on the market; and by phase the
# choices' effects on the build distances, DIVIDEND's trade-in, and TOKEN's
# effects by owner.
_BUILD_PRICE = "BUILD_PRICE"
_PLANNING_SLOTS = {"CORP": range(82, 90)}
_PLANNING_PHASE_SLOTS = {
    int(K.DPHASE_TRACK): range(26, 30),
    int(K.DPHASE_TILE): range(28, 37),
    int(K.DPHASE_ER_BONUS): range(28, 37),
    int(K.DPHASE_TOKEN): range(5, 18),
    int(K.DPHASE_DIVIDEND): range(7, 8),
}
# ``lay_distances``: the part with a row a choice and a column a center, the change
# of its closeness to the decision corp, CORP x CENTER 3.
_LAY_DISTANCES = "LAY_DISTANCES"
# The dividend record's slots: dividends withheld and paid, by the corp and as president.
_DIVIDEND_RECORD = {"CORP": range(76, 78), "PLAYER": range(20, 22)}
# The slots of the lays on offer: each corp's, and the track phases' last ones.
_TRACK_OFFERS = {"CORP": range(78, 82)}
_TRACK_OFFER_PHASE_SLOTS = range(37, 46)

# Repeated slots (token-data-1889.md, "Repeated slots"), which ``skip_repeats``
# leaves out: {slot: {slot it repeats: factor}}, a sum over several, and those
# that are always zero. In the choice table by phase, where slots count from the
# shared block's S0, so slot i of the phase block is _BLOCK + i.
_Repeats = dict[int, dict[int, float]]
_REPEATS: dict[str, _Repeats] = {
    "GLOBAL": {93: {92: 1.0}, 95: {24: 1.0}, 102: {26: 1.0}, 103: {23: 1.0}, 108: {28: 1.0}, 109: {27: 1.0},
               110: {24: 1.0}, 117: {25: 1.0}, 124: {26: 1.0}, 127: {101: 1.0}, 131: {27: 1.0}},
    _PLAYER: {_PLAYER_ACTOR: {_PLAYER_SEATS.start: 1.0}},
}
_ALWAYS_ZERO = {"GLOBAL": (91, 96, 115, 116, 122, 123, 125, 126, 129, 130), "CENTER": (6, 7)}
_BLOCK = 7
_CHOICE_REPEATS: dict[int, _Repeats] = {
    int(K.DPHASE_BID): {6: {_BLOCK: 0.1}},
    int(K.DPHASE_STOCK): {6: {0: -1.0}},
    int(K.DPHASE_PAR): {0: {_BLOCK: -0.2}, 6: {_BLOCK: 0.2}, _BLOCK + 2: {_BLOCK: 1.0}},
    int(K.DPHASE_BUY_PRIVATE_PRE): {_BLOCK + 1: {_BLOCK + 2: 0.5}},
    int(K.DPHASE_BUY_PRIVATE_POST): {_BLOCK + 1: {_BLOCK + 2: 0.5}},
    int(K.DPHASE_PRIVATE_PRICE): {1: {_BLOCK: -0.1}, 6: {_BLOCK: 0.1}, _BLOCK + 1: {_BLOCK + 2: 0.5}},
    int(K.DPHASE_TRACK): {_BLOCK + 7: {_BLOCK + 6: 1.0}},
    int(K.DPHASE_TILE): {1: {6: -1.0}},
    int(K.DPHASE_TOKEN): {1: {6: -1.0}},
    int(K.DPHASE_SELECT_TRAIN): {_BLOCK + 6: {6: 1.0}},
    int(K.DPHASE_TRAIN_PRICE): {1: {6: -1.0}, _BLOCK + 6: {6: 1.0}, _BLOCK + 7: {4: 1.0}},
}
# With the lays on offer: a hex's best numbers over its lays, which its best lay's
# own (TRACK 41, 42, 44, 45) nearly always equal.
_OFFER_REPEATS: dict[int, _Repeats] = {
    int(K.DPHASE_TRACK): {_BLOCK + old: {_BLOCK + new: 1.0} for old, new in ((18, 41), (19, 42), (21, 44), (22, 45))},
}
# With planning_inputs: what all the other corps lose by a token, the rivals and
# the actor's own; and what a token never does to the build distances.
_PLANNING_REPEATS: dict[int, _Repeats] = {
    int(K.DPHASE_TOKEN): {_BLOCK + 0: {_BLOCK + 14: 1.0, _BLOCK + 16: 1.0},
                          _BLOCK + 2: {_BLOCK + 15: 1.0, _BLOCK + 17: 1.0}},
}
_CHOICE_ZERO = {int(K.DPHASE_TOKEN): (_BLOCK + 9, _BLOCK + 10, _BLOCK + 12)}
# Each decision phase's slots of the phase block; past them it is zero.
_BLOCK_WIDTHS = {
    int(phase): width for width, phases in (
        (4, (K.DPHASE_AUCTION, K.DPHASE_BID, K.DPHASE_SELL_AMOUNT, K.DPHASE_EMERGENCY_SELL_AMOUNT)),
        (9, (K.DPHASE_STOCK,)), (3, (K.DPHASE_PAR,)), (46, (K.DPHASE_TRACK,)), (18, (K.DPHASE_TOKEN,)),
        (5, (K.DPHASE_BUY_PRIVATE_PRE, K.DPHASE_BUY_PRIVATE_POST, K.DPHASE_PRIVATE_PRICE)),
        (41, (K.DPHASE_TILE, K.DPHASE_ER_BONUS)), (8, (K.DPHASE_DIVIDEND,)), (0, (K.DPHASE_DISCARD, K.DPHASE_PORT)),
        (16, (K.DPHASE_BUY_TRAIN, K.DPHASE_SELECT_TRAIN, K.DPHASE_TRAIN_PRICE)),
    ) for phase in phases
}
_TRACK_UNUSED = range(_BLOCK + 30, _BLOCK + 37)
# S4 and S5, a corp's Δ route max, are filled at these decisions only.
_ROUTE_PHASES = tuple(int(p) for p in (K.DPHASE_TILE, K.DPHASE_ER_BONUS, K.DPHASE_TOKEN, K.DPHASE_DISCARD,
                                       K.DPHASE_SELECT_TRAIN, K.DPHASE_TRAIN_PRICE, K.DPHASE_PORT))
_CLOSENESS_LAYS = 6  # closeness is (6 - d)/6 for a distance of d <= 5 lays
_DISTANCE_BUCKETS = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 5))  # (nearest, farthest) lays


def _round_up_to_multiple(value: int, multiple: int) -> int:
    """Round positive integer ``value`` up to the next ``multiple`` boundary."""
    return ((value + multiple - 1) // multiple) * multiple


def _match(tensor: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Move small buffers/raw slices to the current runtime dtype and device."""
    return tensor.to(device=ref.device, dtype=ref.dtype)


def choice_repeats(phase: int, *, track_offers: bool, planning_inputs: bool) -> _Repeats:
    """The repeated slots at ``phase`` of a network with these inputs."""
    return (_CHOICE_REPEATS.get(phase, {}) | (_OFFER_REPEATS.get(phase, {}) if track_offers else {})
            | (_PLANNING_REPEATS.get(phase, {}) if planning_inputs else {}))


def choice_slots_read(phase: int, *, track_offers: bool, planning_inputs: bool) -> list[int]:
    """The choice table's slots, from S0, that ``skip_repeats`` reads at ``phase``."""
    skipped = {*choice_repeats(phase, track_offers=track_offers, planning_inputs=planning_inputs),
               *_CHOICE_ZERO.get(phase, ())}
    if phase == K.DPHASE_TRACK:
        skipped |= set(_TRACK_UNUSED)
    if phase not in _ROUTE_PHASES:
        skipped |= {4, 5}
    if not planning_inputs:
        skipped |= {_BLOCK + s for s in _PLANNING_PHASE_SLOTS.get(phase, ())}
    width = min(_BLOCK_WIDTHS[phase], _BLOCK_WIDTHS[int(K.DPHASE_TRACK)] if track_offers else _TRACK_OFFER_PHASE_SLOTS[0])
    return [slot for slot in range(_BLOCK + width) if slot not in skipped]


def distance_buckets(closeness: torch.Tensor) -> torch.Tensor:
    """``(..., 5)``: the one-hot of the distance a closeness gives, by
    ``_DISTANCE_BUCKETS``; all zero for a closeness of 0 (none within 5 lays,
    or not filled yet)."""
    lays = _CLOSENESS_LAYS * (1 - closeness)
    buckets = torch.stack([(lays > near - 0.5) & (lays < far + 0.5) for near, far in _DISTANCE_BUCKETS], dim=-1)
    return (buckets & (closeness > 0).unsqueeze(-1)).to(closeness.dtype)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# TransformerConfig's options that change which inputs a network reads.
INPUT_OPTIONS = ("dividend_record", *OPTIONAL_INPUTS, "skip_repeats")


@dataclass(frozen=True)
class TransformerConfig:
    """All dimensions parameterized. Defaults are 3-player with d_model=256."""

    # Model player-row capacity. In mixed training this is effective
    # max_players; each state still encodes its actual player count.
    num_players: int = 3  # 3-5 supported
    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 15
    ff_mult: float = 3.0  # FFN inner dimension is rounded up to a multiple of 64.
    # Subtract the mean over real players from the tanh values, so each row
    # sums to zero like the terminal targets.
    zero_sum_values: bool = False
    # Read the dividend record. Off by default so existing checkpoints load
    # with strict=True.
    dividend_record: bool = False
    # Read the lays on offer, which the inputs hold only if asked for
    # (ModelInputSpec.track_offers).
    track_offers: bool = False
    # Read what helps to plan ahead, the same way (ModelInputSpec.planning_inputs).
    planning_inputs: bool = False
    # Read how much closer each lay brings the corp to each center, which lengthens
    # the vector (ModelInputSpec.lay_distances). Needs planning_inputs.
    lay_distances: bool = False
    # Leave out the slots that repeat another or are always zero.
    skip_repeats: bool = False
    # Training-only auxiliary head predicting normalized zero-sum net-worth
    # margins from player tokens. Off by default so existing checkpoints load
    # with strict=True.
    aux_nw_head: bool = False

    layout_version: int = field(default=INPUT_LAYOUT_VERSION, init=False)
    _input_size: int = field(init=False, repr=False)
    _num_trunk_rows: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        assert isinstance(self.zero_sum_values, bool), (
            f"zero_sum_values must be bool, got {self.zero_sum_values!r}"
        )
        for option in INPUT_OPTIONS:
            assert isinstance(getattr(self, option), bool), f"{option} must be bool, got {getattr(self, option)!r}"
        assert self.planning_inputs or not self.lay_distances, "lay_distances needs planning_inputs"
        assert isinstance(self.aux_nw_head, bool), (
            f"aux_nw_head must be bool, got {self.aux_nw_head!r}"
        )
        assert 3 <= self.num_players <= 5, f"num_players must be 3-5, got {self.num_players}"
        assert self.d_model > 0, f"d_model must be positive, got {self.d_model}"
        assert self.num_heads > 0, f"num_heads must be positive, got {self.num_heads}"
        assert self.num_layers > 0, f"num_layers must be positive, got {self.num_layers}"
        assert self.ff_mult > 0, f"ff_mult must be positive, got {self.ff_mult}"
        assert self.d_model % self.num_heads == 0, (
            f"d_model {self.d_model} must be divisible by num_heads {self.num_heads}"
        )
        object.__setattr__(self, "_input_size", packed_input_size(self.num_players, lay_distances=self.lay_distances))
        object.__setattr__(
            self, "_num_trunk_rows", int(get_num_trunk_rows(self.num_players, layout_version=INPUT_LAYOUT_VERSION)),
        )

    @property
    def input_size(self) -> int:
        """The packed vector's length at this capacity."""
        return self._input_size

    @property
    def num_trunk_rows(self) -> int:
        """The trunk's rows: 40 + capacity."""
        return self._num_trunk_rows


def packed_input_size(max_players: int, *, lay_distances: bool = False) -> int:
    """The packed vector's length at capacity ``max_players``: what
    ``nn.get_model_input_spec`` reports as the spec's ``input_size``."""
    return int(get_input_size(max_players, layout_version=INPUT_LAYOUT_VERSION, lay_distances=lay_distances))


# ---------------------------------------------------------------------------
# The layout, from the engine's exports
# ---------------------------------------------------------------------------

class _Part(NamedTuple):
    offset: int
    shape: tuple[int, ...]

    @property
    def size(self) -> int:
        return math.prod(self.shape)


class _PairSlice(NamedTuple):
    """A row type's slice of a pair block: the block, the block axis the
    row is on, and the other axis's row type."""

    block: str
    axis: int
    other: str


class _BiasSpec(NamedTuple):
    """A pair block's rectangles and their columns of ``relation_bias_mult``:
    queries of the first type and keys of the second (``forward``), and the
    other way (``reverse``, None for a block of one type)."""

    block: str
    first: tuple[int, int]
    second: tuple[int, int]
    forward: slice
    reverse: slice | None


@dataclass(frozen=True)
class _Layout:
    parts: dict[str, _Part]
    row_types: tuple[str, ...]  # in trunk order
    rows: dict[str, tuple[int, int]]  # each row type's (first trunk row, count)
    pairs: dict[str, tuple[str, str]]  # each pair block's two row types
    num_trunk_rows: int


def _layout(max_players: int, lay_distances: bool = False) -> _Layout:
    """The parts at capacity ``max_players``, and the structure they imply:
    row parts have one trunk range, pair blocks two, the parts with a row a
    choice none."""
    exported = get_input_parts(max_players, layout_version=INPUT_LAYOUT_VERSION, lay_distances=lay_distances)
    parts = {p.name: _Part(int(p.offset), tuple(int(n) for n in p.shape)) for p in exported}
    rows = {p.name: (int(p.rows[0][0]), int(p.rows[0][1])) for p in exported if len(p.rows) == 1}
    by_range = {first_count: name for name, first_count in rows.items()}
    pairs = {
        p.name: (by_range[int(p.rows[0][0]), int(p.rows[0][1])], by_range[int(p.rows[1][0]), int(p.rows[1][1])])
        for p in exported if len(p.rows) == 2
    }
    row_types = tuple(sorted(rows, key=lambda name: rows[name][0]))
    num_trunk_rows = int(get_num_trunk_rows(max_players, layout_version=INPUT_LAYOUT_VERSION))

    offset = 0
    for p in exported:  # the parts chain
        assert p.offset == offset, f"part {p.name} at {p.offset}, expected {offset}"
        offset += math.prod(p.shape)
        assert len(p.rows) in (0, 1, 2), f"part {p.name} has {len(p.rows)} trunk ranges"
        for (_, count), extent in zip(p.rows, p.shape, strict=False):
            assert count == extent, f"part {p.name}: {count} trunk rows for an axis of {extent}"
    assert offset == packed_input_size(max_players, lay_distances=lay_distances), "parts do not fill the input"
    first = 0
    for name in row_types:  # the row types tile the trunk
        assert rows[name][0] == first, f"row type {name} starts at {rows[name][0]}, expected {first}"
        assert len(parts[name].shape) == 2, f"row part {name} has shape {parts[name].shape}"
        first += rows[name][1]
    assert first == num_trunk_rows, f"row types cover {first} of {num_trunk_rows} trunk rows"
    for name in pairs:
        assert len(parts[name].shape) == 3, f"pair block {name} has shape {parts[name].shape}"
    by_choice = [_CHOICES] + [_LAY_DISTANCES] * lay_distances
    assert [p.name for p in exported if not p.rows] == by_choice, f"the parts off the trunk are {by_choice}"
    assert parts[_CHOICES].shape == (int(ChoiceTable3.CHOICE3_ROWS), int(ChoiceTable3.CHOICE3_WIDTH))
    if lay_distances:
        assert exported[-1].name == _LAY_DISTANCES, "the networks without it read up to it"
        assert parts[_LAY_DISTANCES].shape == (int(ChoiceTable3.CHOICE3_ROWS), rows["CENTER"][1])
    assert int(ChoiceTable3.CHOICE3_PHASE) + int(ChoiceTable3.CHOICE3_PHASE_WIDTH) == int(ChoiceTable3.CHOICE3_WIDTH)
    for block, channel in _BUILD_DISTANCE_CHANNELS.items():
        assert channel == parts[block].shape[-1] - 1, f"build distance is {block}'s last channel"
    for row_type in _DIVIDEND_RECORD:  # the optional slots end the row
        optional = [s for slots in (_BUILD_DISTANCE, _DIVIDEND_RECORD, _TRACK_OFFERS, _PLANNING_SLOTS)
                    for s in slots.get(row_type, ())]
        width = parts[row_type].shape[-1]
        assert optional == list(range(width - len(optional), width)), f"{row_type}'s optional slots: {optional}"
    assert pairs[_BUILD_PRICE] == pairs["CORP_CENTER"] and parts[_BUILD_PRICE].shape[-1] == 1
    assert _TRACK_OFFER_PHASE_SLOTS.stop == int(ChoiceTable3.CHOICE3_PHASE_WIDTH), "the lays on offer end the phase block"
    assert rows[_PLAYER][0] + rows[_PLAYER][1] == num_trunk_rows, "players come last"
    assert _NUM_SEATS >= 5, "a seat slot for every player at capacity 5"
    return _Layout(parts, row_types, rows, pairs, num_trunk_rows)


# ---------------------------------------------------------------------------
# What a network reads
# ---------------------------------------------------------------------------

class _Reads(NamedTuple):
    """The inputs that a network of some options has weights for."""

    slots: dict[str, list[int]]  # each row type's own slots that enter its projection
    channels: dict[str, int]  # how many of each pair block's channels, the first ones
    choices: list[list[int]]  # each decision phase's slots of the choice table, from S0


class _Column(NamedTuple):
    """What one input column of a weight takes."""

    place: tuple[str | int, ...]
    planning: bool  # only planning_inputs fills it


def _reads(layout: _Layout, cfg: TransformerConfig | TrainingConfig) -> _Reads:
    """Not slot 0, the key mask, nor CENTER's tile slots, which are looked up,
    nor what ``cfg``'s options leave out. Build distance's old places are left
    out only with ``skip_repeats``: the other networks without
    ``planning_inputs`` were made with them, and ignore them."""
    build_distance = cfg.planning_inputs or not cfg.skip_repeats
    unread = [group for group, read in (
        (_DIVIDEND_RECORD, cfg.dividend_record), (_TRACK_OFFERS, cfg.track_offers),
        (_PLANNING_SLOTS, cfg.planning_inputs), (_BUILD_DISTANCE, build_distance),
        (_REPEATS, not cfg.skip_repeats), (_ALWAYS_ZERO, not cfg.skip_repeats),
    ) if not read]
    slots = {
        name: [s for s in range(1, layout.parts[name].shape[1])
               if not (name == "CENTER" and s in (_CENTER_TILE, _CENTER_ROTATION))
               and not any(s in left_out.get(name, ()) for left_out in unread)]
        for name in layout.row_types
    }
    channels = {block: layout.parts[block].shape[-1] for block in layout.pairs}
    if not build_distance:
        channels |= _BUILD_DISTANCE_CHANNELS  # each block's last
    if not cfg.planning_inputs:
        channels[_BUILD_PRICE] = 0
    width = _BLOCK + (_TRACK_OFFER_PHASE_SLOTS.stop if cfg.track_offers else _TRACK_OFFER_PHASE_SLOTS.start)
    choices = [
        choice_slots_read(p, track_offers=cfg.track_offers, planning_inputs=cfg.planning_inputs)
        if cfg.skip_repeats else list(range(width)) for p in range(len(POLICY_LAYOUT.phase_sizes))
    ]
    return _Reads(slots, channels, choices)


def _row_pairs(layout: _Layout, reads: _Reads, name: str) -> list[_PairSlice]:
    """The row type's slices of the pair blocks read, in part order. A block of
    one type is one slice: its row's, which by symmetry is its column's."""
    return [
        _PairSlice(block, axis, other) for block, (a, b) in layout.pairs.items() if reads.channels[block]
        for axis, (own, other) in enumerate(((a, b), (b, a))[:1 if a == b else 2]) if own == name
    ]


def _bias_channels_of(reads: _Reads, block: str) -> int:
    """The block's bias inputs: its channels, build distance's as buckets."""
    has_distance = _BUILD_DISTANCE_CHANNELS.get(block, reads.channels[block]) < reads.channels[block]
    return reads.channels[block] + (len(_DISTANCE_BUCKETS) - 1 if has_distance else 0)


def _columns(layout: _Layout, reads: _Reads) -> dict[str, list[_Column]]:
    """The input columns of each weight that reads the packed vector, by the
    weight's name, in order. ``choice_phase_weight``'s are its rows, all phases
    in turn."""
    first_planning = _BUILD_DISTANCE_CHANNELS | {_BUILD_PRICE: 0}
    columns = {}
    for name in layout.row_types:
        planning = {*_BUILD_DISTANCE.get(name, ()), *_PLANNING_SLOTS.get(name, ())}
        columns[f"row_proj.{name}.weight"] = [_Column((name, s), s in planning) for s in reads.slots[name]] + [
            _Column((block, axis, row, c), c >= first_planning.get(block, c + 1))
            for block, axis, other in _row_pairs(layout, reads, name)
            for row in range(_NUM_SEATS if other == _PLAYER else layout.rows[other][1])
            for c in range(reads.channels[block])
        ]
    columns["relation_bias_mult"] = [
        _Column((block, direction, c), c >= first_planning.get(block, c + 1))
        for block, (a, b) in layout.pairs.items() for direction in range(1 if a == b else 2)
        for c in range(_bias_channels_of(reads, block))
    ]
    columns["choice_phase_weight"] = [
        _Column((phase, s), s - _BLOCK in _PLANNING_PHASE_SLOTS.get(phase, ()))
        for phase, slots in enumerate(reads.choices) for s in slots
    ]
    return columns


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Pre-RMSNorm block: RMSNorm -> MHSA -> residual, RMSNorm -> SwiGLU FFN -> residual.

    v1's block: the caller finishes the SDPA mask, pair-block bias and hidden
    keys together.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0, (
            f"d_model {d_model} must be divisible by num_heads {num_heads}"
        )
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_norm = nn.RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn_norm = nn.RMSNorm(d_model)
        self.ffn_gate = nn.Linear(d_model, d_ff, bias=False)
        self.ffn_up = nn.Linear(d_model, d_ff, bias=False)
        self.ffn_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, sdpa_mask: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        B, N, width = h.shape
        qkv = self.qkv_proj(h).reshape(B, N, 3, self.num_heads, self.head_dim)
        # (3, B, heads, N, head_dim) so unbind(0) yields three
        # (B, heads, N, head_dim) tensors, packed as Inductor's SDPA expects.
        q, k, v = qkv.permute(2, 0, 3, 1, 4).contiguous().unbind(0)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
        # (B, heads, N, head_dim) -> (B, N, d)
        attn_out = attn_out.transpose(1, 2).reshape(B, N, width)
        x = x + self.out_proj(attn_out)
        h = self.ffn_norm(x)
        h = self.ffn_down(F.silu(self.ffn_gate(h)) * self.ffn_up(h))
        return x + h


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class G1889TransformerNet(nn.Module):
    """Transformer with one choice head over the choice table and per-player values."""

    _type_ids: torch.Tensor
    _bias_cells: torch.Tensor
    _tile_table: torch.Tensor
    _choice_slot_index: torch.Tensor
    _choice_slot_valid: torch.Tensor
    _choice_read: torch.Tensor
    _named_static: torch.Tensor
    _named_static_index: torch.Tensor
    _named_static_valid: torch.Tensor
    _named_topmost: torch.Tensor
    _slot_phase: torch.Tensor
    _slot_row: torch.Tensor
    _kept_inputs: torch.Tensor
    _kept_choices: torch.Tensor

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        layout = _layout(cfg.num_players, cfg.lay_distances)
        # An input that serves networks with lay_distances too is this long.
        self._longest_input = packed_input_size(cfg.num_players, lay_distances=True)
        self._layout = layout
        parts = layout.parts

        # --- Each row type's features: its own slots, then its pair slices ---
        self._reads = reads = _reads(layout, cfg)
        self._own_slots = reads.slots
        # Contiguous slice views matching _own_slots without fancy-indexing copies.
        self._own_slices: dict[str, tuple[slice, ...]] = {}
        for name, slots in self._own_slots.items():
            runs: list[slice] = []
            start = prev = slots[0]
            for s in slots[1:]:
                if s != prev + 1:
                    runs.append(slice(start, prev + 1))
                    start = s
                prev = s
            runs.append(slice(start, prev + 1))
            self._own_slices[name] = tuple(runs)
        self._row_pairs = {name: _row_pairs(layout, reads, name) for name in layout.row_types}
        self._columns = _columns(layout, reads)
        widths = {name: len(self._columns[f"row_proj.{name}.weight"]) for name in layout.row_types}
        self._feature_widths = widths
        # Without planning_inputs, its places are ignored whether filled or not:
        # those that the rows and pair blocks hold here, W's in the choice head.
        self._ignores_planning = not cfg.planning_inputs and not cfg.skip_repeats
        if self._ignores_planning:
            kept = torch.ones(1, cfg.input_size)
            for name, slots in _BUILD_DISTANCE.items():
                self._parts_of(kept)[name][..., slots.start:slots.stop] = 0
            for name, channel in _BUILD_DISTANCE_CHANNELS.items():
                self._parts_of(kept)[name][..., channel] = 0
            self.register_buffer("_kept_inputs", kept, persistent=False)

        # --- Input projections, identities, and types (v1's) ---
        tile_table = torch.from_numpy(get_tile_table())
        self._num_tile_codes, self._num_rotations, tile_width = tile_table.shape
        self.register_buffer("_tile_table", tile_table.flatten(0, 1).clone(), persistent=False)
        self.tile_proj = nn.Linear(tile_width, d, bias=False)
        self.row_proj = nn.ModuleDict({name: nn.Linear(widths[name], d) for name in layout.row_types})
        # Row order supplies identity without extra input data. GLOBAL has one
        # row; players' rows are in seat order and carry the seat.
        self.row_id_embed = nn.ModuleDict({
            name: nn.Embedding(layout.rows[name][1], d) for name in layout.row_types
            if name != _PLAYER and layout.rows[name][1] > 1
        })
        self.type_embeds = nn.Embedding(len(layout.row_types), d)
        self.register_buffer(
            "_type_ids",
            torch.repeat_interleave(
                torch.arange(len(layout.row_types)), torch.tensor([layout.rows[n][1] for n in layout.row_types]),
            ),
            persistent=False,
        )

        # --- Pair-block bias: a weight set per block and direction ---
        specs, column = [], 0
        for block, (a, b) in layout.pairs.items():
            channels = _bias_channels_of(reads, block)
            if not channels:
                continue
            forward = slice(column, column + channels)
            column += channels
            reverse = None
            if a != b:
                reverse = slice(column, column + channels)
                column += channels
            specs.append(_BiasSpec(block, layout.rows[a], layout.rows[b], forward, reverse))
        self._bias_specs = specs
        self.relation_bias_mult = nn.Parameter(torch.zeros(cfg.num_layers, cfg.num_heads, column))
        # Per weight column and (query, key) cell: the input it multiplies there,
        # an index into the blocks' channels laid end to end, or the 0 after them.
        num_rows, first = layout.num_trunk_rows, 0
        cells = torch.full((column, num_rows, num_rows), -1)
        for block, (a0, an), (b0, bn), forward, reverse in specs:
            inputs = first + torch.arange(an * bn * (forward.stop - forward.start)).view(an, bn, -1)
            first += inputs.numel()
            cells[forward, a0:a0 + an, b0:b0 + bn] = inputs.permute(2, 0, 1)
            if reverse is not None:
                cells[reverse, b0:b0 + bn, a0:a0 + an] = inputs.permute(2, 1, 0)
        self.register_buffer("_bias_cells", cells.where(cells >= 0, first).flatten(), persistent=False)

        # --- Transformer trunk ---
        d_ff = _round_up_to_multiple(math.ceil(cfg.ff_mult * d), 64)
        self.blocks = nn.ModuleList([TransformerBlock(d, cfg.num_heads, d_ff) for _ in range(cfg.num_layers)])
        self.final_norm = nn.RMSNorm(d)

        # --- The choice head (v2-design §5.4) ---
        choice_slots = torch.from_numpy(get_choice_slots()).long()  # (phases, rows)
        named_rows = torch.from_numpy(get_named_rows()).long()  # (unified slots,)
        self._num_phases, num_rows = choice_slots.shape
        shared = int(ChoiceTable3.CHOICE3_SHARED)
        assert int(ChoiceTable3.CHOICE3_PHASE) - shared == _BLOCK
        self._num_features = _BLOCK + (_TRACK_OFFER_PHASE_SLOTS.stop if cfg.track_offers
                                       else _TRACK_OFFER_PHASE_SLOTS.start)
        self._features = slice(shared, shared + self._num_features)
        self._validate_policy_layout(choice_slots, named_rows, num_rows)
        valid = choice_slots >= 0
        self.register_buffer("_choice_slot_index", choice_slots.clamp_min(0), persistent=False)
        self.register_buffer("_choice_slot_valid", valid.float().unsqueeze(-1), persistent=False)
        # Per (phase, row): the named trunk row as a one-hot, and AUCTION's
        # buy, whose row the topmost selector picks in the forward.
        named = torch.where(valid, named_rows[self._choice_slot_index], int(NamedRow3.NAMED3_NONE))
        self.register_buffer(
            "_named_static",
            F.one_hot(named.clamp_min(0), layout.num_trunk_rows).float() * (named >= 0).float().unsqueeze(-1),
            persistent=False,
        )
        self.register_buffer("_named_static_index", named.clamp_min(0), persistent=False)
        self.register_buffer("_named_static_valid", (named >= 0).float().unsqueeze(-1), persistent=False)
        self.register_buffer("_named_topmost", (named == int(NamedRow3.NAMED3_TOPMOST)).float(), persistent=False)
        # Each unified slot's phase and choice row, for laying the scores out.
        phase_of, row_of = valid.nonzero(as_tuple=True)
        order = choice_slots[phase_of, row_of].argsort()
        self.register_buffer("_slot_phase", phase_of[order].clone(), persistent=False)
        self.register_buffer("_slot_row", row_of[order].clone(), persistent=False)

        self.slot_embed = nn.Embedding(POLICY_LAYOUT.unified_dim, d)
        # W[phase]: the first layer over the shared and phase blocks. With
        # skip_repeats, only its rows for the slots read, of all phases in turn.
        read = [p * self._num_features + s for p, slots in enumerate(reads.choices) for s in slots]
        self.register_buffer("_choice_read", torch.tensor(read), persistent=False)
        if self._ignores_planning:
            kept = torch.tensor([float(not column.planning) for column in self._columns["choice_phase_weight"]])
            self.register_buffer("_kept_choices", kept.view(self._num_phases, -1, 1), persistent=False)
        self.choice_phase_weight = nn.Parameter(
            torch.empty(1, len(read), d) if cfg.skip_repeats else torch.empty(self._num_phases, self._num_features, d)
        )
        self.named_proj = nn.Linear(d, d)
        self.hex_embed = nn.Embedding(int(D.NUM_HEXES) + 1, d, padding_idx=0)  # code 0: no hex
        # The MLP over [g, a, c, s, h_k]: one GELU hidden layer of the trunk's width.
        self.choice_hidden = nn.Linear(5 * d, d)
        self.choice_out = nn.Linear(d, 1)
        # What it is worth to a corp to be 0-5 lays from a center, or farther, by
        # which lay_distances weights the centers' rows in h_k.
        if cfg.lay_distances:
            self.distance_worth = nn.Embedding(_CLOSENESS_LAYS + 1, 1)
            self.lay_center_proj = nn.Linear(d, d, bias=False)

        # --- Value head: v1's, applied per player row ---
        self.value_head = nn.Sequential(
            nn.Linear(d, d), nn.GELU(approximate=_GELU_APPROX),
            nn.Linear(d, 1),
            nn.Tanh(),
        )
        # Training-only auxiliary net-worth margin head. Only executed when
        # ``compute_aux_nw`` is True (Trainer enables it; inference/eval_server
        # leaves it False for zero FLOPs and zero graph breaks).
        self.compute_aux_nw: bool = False
        self._last_aux_nw: torch.Tensor | None = None
        if cfg.aux_nw_head:
            self.aux_nw_head: nn.Sequential | None = nn.Sequential(
                nn.Linear(d, d), nn.GELU(approximate=_GELU_APPROX),
                nn.Linear(d, 1, bias=False),
            )
        else:
            self.aux_nw_head = None

        self._init_weights()

    def _validate_policy_layout(self, choice_slots: torch.Tensor, named_rows: torch.Tensor, num_rows: int) -> None:
        """Choice row k of phase p is unified slot ``offsets[p] + k``, every
        slot is one row's, and no slot names a player row."""
        sizes = list(POLICY_LAYOUT.phase_sizes)
        assert self._num_phases == len(sizes), f"{self._num_phases} choice-slot phases for {len(sizes)}"
        assert num_rows == int(ChoiceTable3.CHOICE3_ROWS) >= max(sizes), f"{num_rows} choice rows"
        for phase, size in enumerate(sizes):
            expected = [POLICY_LAYOUT.offsets[phase] + k for k in range(size)] + [-1] * (num_rows - size)
            assert choice_slots[phase].tolist() == expected, (
                f"choice slots of phase {phase} do not match the policy blocks of PHASE_ACTION_SIZES {sizes}"
            )
        assert len(named_rows) == POLICY_LAYOUT.unified_dim, f"{len(named_rows)} named rows"
        players = self._layout.rows[_PLAYER][0]
        assert all(r in (int(NamedRow3.NAMED3_NONE), int(NamedRow3.NAMED3_TOPMOST)) or 0 <= r < players
                   for r in named_rows.tolist()), "a named row past the fixed rows"

    # ------------------------------------------------------------------
    # The packed input
    # ------------------------------------------------------------------

    def _parts(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each part of ``(B, input_size)`` rows, as ``(B, *shape)``, without
        what this network ignores."""
        return self._parts_of(raw * _match(self._kept_inputs, raw) if self._ignores_planning else raw)

    def _parts_of(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each part, as a view."""
        return {
            name: raw[:, part.offset:part.offset + part.size].unflatten(1, part.shape)
            for name, part in self._layout.parts.items()
        }

    def _row_features(
        self,
        parts: dict[str, torch.Tensor],
        *,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """``(B, rows, width)`` features per row type: its own slots, then its
        pair slices in part order, each flattened [other row][channel]. A
        slice over players is in seats after the actor."""
        seats = parts[_PLAYER][..., _PLAYER_SEATS]  # (B, P, seats): player p is seat s after the actor
        if dtype is not None and seats.dtype != dtype:
            seats = seats.to(dtype)
        features = {}
        for name in self._layout.row_types:
            row = parts[name]
            pieces = [
                row[..., sl] if dtype is None or row.dtype == dtype else row[..., sl].to(dtype)
                for sl in self._own_slices[name]
            ]
            for block, axis, other in self._row_pairs[name]:
                values = parts[block][..., :self._reads.channels[block]]
                if axis == 1:
                    values = values.transpose(1, 2)
                if dtype is not None and values.dtype != dtype:
                    values = values.to(dtype)
                if other == _PLAYER:
                    values = torch.einsum("bopc,bps->bosc", values, seats)
                pieces.append(values.flatten(2))
            features[name] = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
        return features

    def _tiles(
        self,
        code: torch.Tensor,
        rotation: torch.Tensor,
        *,
        tile_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The projected tile block of each (tile code, rotation); zero for code 0."""
        index = (
            code.round().long().clamp(0, self._num_tile_codes - 1) * self._num_rotations
            + rotation.round().long().clamp(0, self._num_rotations - 1)
        )
        table = self.tile_proj(self._tile_table) if tile_embeds is None else tile_embeds
        return F.embedding(index, table)

    def _embed_rows(
        self,
        parts: dict[str, torch.Tensor],
        *,
        tile_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``(B, T, d)``: the trunk's rows, projected, with identity and type
        embeddings. Hidden rows project to their biases and embeddings; they
        are masked as keys, and no legal choice reads them."""
        resolved_tiles: torch.Tensor = self.tile_proj(self._tile_table) if tile_embeds is None else tile_embeds
        features = self._row_features(parts, dtype=resolved_tiles.dtype)
        rows = []
        for name in self._layout.row_types:
            row = self.row_proj[name](features[name])
            if name in self.row_id_embed:
                row = row + _match(cast(nn.Embedding, self.row_id_embed[name]).weight, row)
            if name == "CENTER":
                center = parts[name]
                row = row + _match(
                    self._tiles(center[..., _CENTER_TILE], center[..., _CENTER_ROTATION], tile_embeds=resolved_tiles),
                    row,
                )
            rows.append(row)
        tokens = torch.cat(rows, dim=1)
        return tokens + _match(self.type_embeds(self._type_ids), tokens)

    def _hidden_keys(self, parts: dict[str, torch.Tensor]) -> torch.Tensor:
        """``(B, 1, 1, T)``: the keys slot 0 hides."""
        visible = torch.cat([parts[name][..., _KEY_MASK] for name in self._layout.row_types], dim=1)
        return (visible <= 0.5)[:, None, None, :]

    def _selector(self, parts: dict[str, torch.Tensor], picks: dict[str, tuple[int, ...]]) -> torch.Tensor:
        """``(B, T)``: the sum of ``picks``' ``is_selected`` slots, each on its
        type's trunk rows."""
        columns = []
        for name in self._layout.row_types:
            rows = parts[name]
            column = torch.zeros_like(rows[..., _KEY_MASK])
            for slot in picks.get(name, ()):
                column = column + rows[..., slot]
            columns.append(column)
        return torch.cat(columns, dim=1)

    # ------------------------------------------------------------------
    # Pair-block bias
    # ------------------------------------------------------------------

    def _bias_channels(
        self,
        parts: dict[str, torch.Tensor],
        *,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """``(B, rows, rows, channels)`` bias inputs of each pair block read, once
        for all layers: its channels, with build distance's as distance buckets."""
        channels = {}
        for block, *_ in self._bias_specs:
            count = self._reads.channels[block]
            values = parts[block][..., :count]
            bd = _BUILD_DISTANCE_CHANNELS.get(block, count)
            if bd < count:
                buckets = distance_buckets(values[..., bd])
                # _layout asserts build distance is the block's last channel.
                values = buckets if bd == 0 else torch.cat([values[..., :bd], buckets], dim=-1)
            channels[block] = values if dtype is None or values.dtype == dtype else values.to(dtype)
        return channels

    def _attention_biases(
        self,
        channels: dict[str, torch.Tensor],
        hidden_keys: torch.Tensor,
        ref: torch.Tensor,
    ) -> torch.Tensor:
        """All layers' finished SDPA masks, ``(B, L, H, T, T)``: zero but each
        pair block's rectangles, both ways, where the two of CORP x CENTER add
        up, and the hidden keys. One product:
        every layer's and head's weights times each weight's channel laid out
        over the cells it applies to, 0 elsewhere."""
        L, H, columns = self.relation_bias_mult.shape
        B, T = ref.shape[0], self._layout.num_trunk_rows
        flat = torch.cat([_match(channels[block], ref).flatten(1) for block, *_ in self._bias_specs]
                         + [ref.new_zeros(B, 1)], dim=1)
        cells = flat.index_select(1, self._bias_cells).view(B, columns, T * T)
        weights = _match(self.relation_bias_mult, ref).flatten(0, 1).expand(B, -1, -1)
        biases = torch.bmm(weights, cells).view(B, L, H, T, T)
        return biases.masked_fill(hidden_keys.unsqueeze(1), torch.finfo(biases.dtype).min)

    def _encode(
        self,
        raw: torch.Tensor,
        *,
        parts: dict[str, torch.Tensor] | None = None,
        tile_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The trunk: projections, the pair-biased blocks, and the final norm."""
        if parts is None:
            parts = self._parts(raw)
        tokens = self._embed_rows(parts, tile_embeds=tile_embeds)
        hidden_keys = self._hidden_keys(parts)
        channels = self._bias_channels(parts, dtype=tokens.dtype)
        biases = self._attention_biases(channels, hidden_keys, tokens)
        for layer_idx, block in enumerate(self.blocks):
            tokens = block(tokens, biases[:, layer_idx])
        return self.final_norm(tokens)

    # ------------------------------------------------------------------
    # The choice head
    # ------------------------------------------------------------------

    def _named_selector(self, parts: dict[str, torch.Tensor], phase: torch.Tensor) -> torch.Tensor:
        """``(B, rows, T)``: each choice row's named trunk row as a one-hot,
        zero for none; AUCTION's buy takes the topmost selector's row."""
        topmost = self._selector(parts, {"PRIVATE": (_PRIVATE_TOPMOST,)})
        phase_max, phase_idx = phase.max(dim=1)
        scale = _match(phase_max, self._named_static)
        return (
            self._named_static[phase_idx]
            + self._named_topmost[phase_idx].unsqueeze(-1) * topmost.unsqueeze(1)
        ) * scale[:, None, None]

    def _lay_term(self, tokens: torch.Tensor, parts: dict[str, torch.Tensor]) -> torch.Tensor:
        """``(B, rows, d)``: the projected CENTER rows, each weighted by what the
        choice does to its distance from the decision corp, the worth of the new
        one less that of the old. Zero for a choice that moves no center."""
        corp = parts["CORP"][..., _CORP_DECISION, None]  # (B, corps, 1), one-hot
        now = (parts["CORP_CENTER"][..., _BUILD_DISTANCE_CHANNELS["CORP_CENTER"]] * corp).sum(1, keepdim=True)
        closeness = torch.cat([now, now + parts[_LAY_DISTANCES]], dim=1)  # (B, 1 + rows, centers)
        lays = (_CLOSENESS_LAYS * (1 - closeness)).round().long().clamp(0, _CLOSENESS_LAYS)
        worth = _match(self.distance_worth.weight.T, tokens).expand(len(lays), -1).gather(1, lays.flatten(1)).view_as(lays)
        first, count = self._layout.rows["CENTER"]
        return torch.bmm(worth[:, 1:] - worth[:, :1], self.lay_center_proj(tokens[:, first:first + count]))

    def _choice_logits(
        self,
        tokens: torch.Tensor,
        raw: torch.Tensor,
        *,
        parts: dict[str, torch.Tensor] | None = None,
        tile_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``(B, unified_dim)`` fp32 logits, before the legal mask.

        Every row of the choice table is scored alone, whatever the phase; a
        slot of another phase than the state's gets 0, and the legal mask
        removes it.
        """
        if parts is None:
            parts = self._parts(raw)
        phase = parts["GLOBAL"][:, 0, _GLOBAL_PHASE:_GLOBAL_PHASE + self._num_phases]  # (B, phases), one-hot
        phase_max, phase_idx = phase.max(dim=1)  # (B,) in {0, 1}, (B,) in [0, phases - 1]
        phase_scale = _match(phase_max, tokens)[:, None, None]  # (B, 1, 1): 0 on padded/zero rows
        choices = parts[_CHOICES]

        # Context: [GLOBAL, actor, decision corp, subject], gathered in one batched matmul.
        B, T = tokens.shape[0], self._layout.num_trunk_rows
        selectors = tokens.new_zeros(B, 3, T)
        p0, pn = self._layout.rows[_PLAYER]
        selectors[:, 0, p0:p0 + pn] = _match(parts[_PLAYER][..., _PLAYER_ACTOR], tokens)
        c0, cn = self._layout.rows["CORP"]
        selectors[:, 1, c0:c0 + cn] = _match(parts["CORP"][..., _CORP_DECISION], tokens)
        for name, slots in _SUBJECT.items():
            r0, rn = self._layout.rows[name]
            sel = parts[name][..., slots[0]]
            for s in slots[1:]:
                sel = sel + parts[name][..., s]
            selectors[:, 2, r0:r0 + rn] = _match(sel, tokens)
        picked = torch.bmm(selectors, tokens)  # (B, 3, d)
        context = torch.cat([tokens[:, self._layout.rows["GLOBAL"][0]], picked.flatten(1)], dim=-1)

        # Phase-indexed choice terms (all masked by phase_scale so padded zero rows stay 0).
        slot_term = (
            F.embedding(self._choice_slot_index[phase_idx], _match(self.slot_embed.weight, tokens))
            * _match(self._choice_slot_valid[phase_idx], tokens)
        )
        weight = self.choice_phase_weight
        if self.cfg.skip_repeats:
            size = self._num_phases * self._num_features
            weight = weight.new_zeros(size, weight.shape[2]).index_copy(0, self._choice_read, weight[0])
            weight = weight.unflatten(0, (self._num_phases, self._num_features))
        elif self._ignores_planning:
            weight = weight * _match(self._kept_choices, weight)
        weight = F.embedding(phase_idx, _match(weight.flatten(1), tokens)).unflatten(1, (self._num_features, -1))
        feat_term = torch.bmm(_match(choices[..., self._features], tokens), weight)

        named_tokens = self.named_proj(tokens)
        named_idx = self._named_static_index[phase_idx]  # (B, rows)
        static_named = (
            named_tokens.gather(1, named_idx.unsqueeze(-1).expand(-1, -1, named_tokens.shape[-1]))
            * _match(self._named_static_valid[phase_idx], tokens)
        )
        pr0, prn = self._layout.rows["PRIVATE"]
        topmost_vec = torch.bmm(
            _match(parts["PRIVATE"][..., _PRIVATE_TOPMOST], tokens).unsqueeze(1),
            named_tokens[:, pr0:pr0 + prn],
        )
        named = static_named + topmost_vec * _match(self._named_topmost[phase_idx], tokens).unsqueeze(-1)

        h = (
            (slot_term + feat_term + named) * phase_scale
            + _match(
                self._tiles(
                    choices[..., int(ChoiceTable3.CHOICE3_TILE)],
                    choices[..., int(ChoiceTable3.CHOICE3_ROTATION)],
                    tile_embeds=tile_embeds,
                ),
                tokens,
            )
            + F.embedding(
                choices[..., int(ChoiceTable3.CHOICE3_HEX)].round().long()
                .clamp(0, self.hex_embed.num_embeddings - 1),
                _match(self.hex_embed.weight, tokens),
                padding_idx=0,
            )
        )
        if self.cfg.lay_distances:
            h = h + self._lay_term(tokens, parts)
        # The MLP's first layer on [context, h_k], the context's part once a state.
        split = context.shape[-1]
        hidden = (
            F.linear(context, self.choice_hidden.weight[:, :split], self.choice_hidden.bias).unsqueeze(1)
            + F.linear(h, self.choice_hidden.weight[:, split:])
        )
        scores = self.choice_out(F.gelu(hidden, approximate=_GELU_APPROX)).squeeze(-1)  # (B, rows)
        on_phase = _match(phase, scores).index_select(1, self._slot_phase)
        return (scores.index_select(1, self._slot_row) * on_phase).float()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, inputs: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the transformer.

        Args:
            inputs: ``(batch, cfg.input_size)`` packed layout-3 vectors, fp16 or
                fp32. They are read as fp32, which holds fp16 exactly; under
                autocast the projections and trunk run in the autocast dtype.
                At a table with networks that have ``lay_distances``, one that
                does not is given their longer vectors, and reads its own part.
            legal_mask: ``(batch, unified_dim)`` bool tensor. ``True`` marks a
                slot legal; illegal slots are masked to ``-1e9``. Only a
                caller's scratch row, whose output it drops, may be all false.

        Returns:
            policy_logits: ``(batch, unified_dim)`` fp32 logits with illegal
                slots set to ``-1e9``.
            values: ``(batch, cfg.num_players)`` per-player expected outcomes
                in canonical order, in ``[-1, 1]``. With ``cfg.zero_sum_values``,
                the mean over real players is subtracted after tanh, so each
                row sums to zero and padded slots are zero. In mixed-count
                training this is padded to the model capacity; callers mask or
                slice slots beyond the state's actual player count.
        """
        assert inputs.is_floating_point(), f"inputs must be floating-point; got {inputs.dtype}"
        assert legal_mask.dtype == torch.bool, (
            f"legal_mask must be bool (uint8 would make ~legal_mask a bitwise "
            f"complement, not logical NOT); got {legal_mask.dtype}"
        )
        if torch.compiler.is_compiling():
            # Eval marks each input batch dimension independently with
            # mark_unbacked. Establish their equality and non-emptiness before
            # Python shape checks and Inductor uniform-value folding; otherwise
            # Dynamo/Inductor cannot decide u0 == u1 or Eq(K * u0, 0).
            torch._check(inputs.shape[0] >= 1)
            torch._check(legal_mask.shape[0] == inputs.shape[0])
        assert inputs.dim() == 2 and inputs.shape[1] in (self.cfg.input_size, self._longest_input), (
            f"inputs shape must be (batch, {self.cfg.input_size}); got {tuple(inputs.shape)}"
        )
        assert tuple(legal_mask.shape) == (inputs.shape[0], POLICY_LAYOUT.unified_dim), (
            f"legal_mask shape must be (batch, {POLICY_LAYOUT.unified_dim}); got {tuple(legal_mask.shape)}"
        )
        raw = inputs[:, :self.cfg.input_size].float()
        parts = self._parts(raw)
        tile_embeds = self.tile_proj(self._tile_table)
        tokens = self._encode(raw, parts=parts, tile_embeds=tile_embeds)

        # Cast to fp32 before the sentinel: under autocast the logits are in
        # the autocast dtype (bf16/fp16), but downstream softmax / log_softmax
        # wants stable fp32 ``-1e9`` sentinels.
        policy_logits = self._choice_logits(
            tokens, raw, parts=parts, tile_embeds=tile_embeds,
        ).masked_fill(~legal_mask, -1e9)

        first, count = self._layout.rows[_PLAYER]
        player_tokens = tokens[:, first:first + count]
        values = self.value_head(player_tokens).squeeze(-1)
        if self.cfg.zero_sum_values:
            # Padded player rows are all-zero, including the key mask.
            present = (parts[_PLAYER][..., _KEY_MASK] > 0.5).to(values.dtype)
            count_present = present.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = (values * present).sum(dim=1, keepdim=True) / count_present
            values = (values - mean) * present
        if self.aux_nw_head is not None and self.compute_aux_nw:
            aux_nw = self.aux_nw_head(player_tokens).squeeze(-1).float()
            aux_present = (parts[_PLAYER][..., _KEY_MASK] > 0.5).to(aux_nw.dtype)
            aux_count = aux_present.sum(dim=1, keepdim=True).clamp_min(1.0)
            aux_mean = (aux_nw * aux_present).sum(dim=1, keepdim=True) / aux_count
            self._last_aux_nw = (aux_nw - aux_mean) * aux_present
        return policy_logits, values

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def pass_action_logit_abs(
        self,
        policy_logits: torch.Tensor,
        legal_mask: torch.Tensor,
        phase_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Per-phase mean ``|pass logit|`` and mean ``|action logit|`` over
        legal slots, a TB diagnostic for logit-scale drift.

        Returns a ``(2 * len(phases_with_pass_slot),)`` tensor packed as
        ``[pass_abs_p0, action_abs_p0, pass_abs_p1, action_abs_p1, ...]``.
        Phases with no rows in the batch (or all-illegal pass slots) return 0
        for both stats: the caller filters by per-phase row counts.
        """
        abs_logits = policy_logits.detach().abs()
        stats: list[torch.Tensor] = []
        for phase in POLICY_LAYOUT.phases_with_pass_slot:
            pass_slot = POLICY_LAYOUT.offsets[phase]
            action_start = pass_slot + 1
            action_stop = POLICY_LAYOUT.offsets[phase + 1]

            rows = (phase_ids == phase)
            pass_legal = legal_mask[:, pass_slot] & rows
            action_legal = legal_mask[:, action_start:action_stop] & rows.unsqueeze(1)

            pass_count = pass_legal.sum().clamp_min(1).to(abs_logits.dtype)
            action_count = action_legal.sum().clamp_min(1).to(abs_logits.dtype)

            pass_sum = (abs_logits[:, pass_slot] * pass_legal.to(abs_logits.dtype)).sum()
            action_sum = (
                abs_logits[:, action_start:action_stop]
                * action_legal.to(abs_logits.dtype)
            ).sum()

            stats.append(pass_sum / pass_count)
            stats.append(action_sum / action_count)
        return torch.stack(stats)

    # ------------------------------------------------------------------
    # Optimizer routing
    # ------------------------------------------------------------------

    def input_output_layers(self) -> list[nn.Module]:
        """Input projections and final head Linears.

        Muon targets hidden-layer matrices, so the trainer keeps these on
        AdamW. ``named_proj`` and ``lay_center_proj``, which read the trunk's
        final rows, and the heads' hidden layers stay Muon-eligible. ``choice_phase_weight`` (W)
        reads raw choice features; it is 3-D, with ``skip_repeats`` too, which the
        trainer keeps on AdamW with decay whatever this list holds.
        """
        layers: list[nn.Module] = [
            *self.row_proj.values(), self.tile_proj,
            self.choice_out, self.value_head[2],
        ]
        if self.aux_nw_head is not None:
            layers.append(self.aux_nw_head[2])
        return layers

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """GPT/LLaMA-style trunc-normal initialization, as v1, with zeros for
        what only ``planning_inputs`` fills."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)
        nn.init.trunc_normal_(self.choice_phase_weight, std=0.02)
        # Pair-block attention starts behavior-preserving; training can learn
        # positive or negative head/layer-specific biases from zero.
        nn.init.zeros_(self.relation_bias_mult)
        if self.aux_nw_head is not None:
            nn.init.trunc_normal_(cast(nn.Linear, self.aux_nw_head[2]).weight, std=0.01)
        with torch.no_grad():
            for name, columns in self._columns.items():
                weight = self.get_parameter(name)
                # By input column, a view: W's are its rows.
                weight = weight.flatten(0, 1) if name == "choice_phase_weight" else weight.movedim(-1, 0)
                weight[[i for i, column in enumerate(columns) if column.planning]] = 0
            self.hex_embed.weight[0] = 0  # code 0: no hex
        if self.cfg.lay_distances:
            # No part in the scores at first, but the projection learns from the first
            # step: the worth of a distance starts as its closeness.
            nn.init.zeros_(self.lay_center_proj.weight)
            with torch.no_grad():
                self.distance_worth.weight[:, 0] = 1 - torch.arange(_CLOSENESS_LAYS + 1) / _CLOSENESS_LAYS

    @torch.no_grad()
    def weights_from(self, weights: dict[str, torch.Tensor], cfg: TransformerConfig | TrainingConfig,
                     ) -> dict[str, torch.Tensor]:
        """The weights of a network of ``cfg``'s options for this one, which has
        them too, so that it plays the same until it trains: zero for what only
        this one reads, and a repeated slot's, if only this one leaves it out,
        added to those of the slots it repeats."""
        for option in INPUT_OPTIONS:
            assert getattr(self.cfg, option) or not getattr(cfg, option), f"this network needs {option} too"
        weights = dict(weights)
        for name, theirs in _columns(self._layout, _reads(self._layout, cfg)).items():
            of_choices = name == "choice_phase_weight"
            old = weights[name].flatten(0, 1) if of_choices else weights[name].movedim(-1, 0)
            assert len(old) == len(theirs), f"{name} has {len(old)} input columns, expected {len(theirs)}"
            index = {column.place: i for i, column in enumerate(self._columns[name])}
            new = old.new_zeros(len(index), *old.shape[1:])
            for (place, planning), weight in zip(theirs, old, strict=True):
                if planning and not cfg.planning_inputs:
                    continue  # ignored
                for to, factor in ({place: 1.0} if place in index else self._repeated(place)).items():
                    new[index[to]] += factor * weight
            weights[name] = new.view_as(self.choice_phase_weight) if of_choices else new.movedim(0, -1).contiguous()
        if self.cfg.lay_distances and not cfg.lay_distances:
            weights |= {"distance_worth.weight": self.distance_worth.weight,
                        "lay_center_proj.weight": torch.zeros_like(self.lay_center_proj.weight)}
        return weights

    @torch.no_grad()
    def optional_inputs_filled(self, inputs: torch.Tensor) -> dict[str, tuple[int, int]]:
        """Of each option's inputs that this network reads, how many are nonzero
        somewhere in these rows, and how many there are. A slot counts once for all
        its row type's rows, a pair block's channel once, a choice slot at each
        phase that has it, over that phase's decisions, and a center of the lays'
        distances once."""
        parts = self._parts_of(inputs)
        phase = parts["GLOBAL"][:, 0, _GLOBAL_PHASE:_GLOBAL_PHASE + self._num_phases].argmax(1)
        # Without skip_repeats it has places of planning_inputs without the option.
        cfg = replace(self.cfg, skip_repeats=True, lay_distances=False)
        reads, filled = _reads(self._layout, cfg), {}
        for option in ("dividend_record", "track_offers", "planning_inputs"):
            if not getattr(cfg, option):
                continue
            without = _reads(self._layout, replace(cfg, **{option: False}))
            values = [parts[name][..., s] for name, slots in reads.slots.items() for s in slots
                      if s not in without.slots[name]]
            values += [parts[block][..., c] for block, count in reads.channels.items()
                       for c in range(without.channels[block], count)]
            for p, slots in enumerate(reads.choices):
                if added := sorted(set(slots) - set(without.choices[p])):
                    choices = parts[_CHOICES][phase == p][..., self._features]
                    values += [choices[..., s] for s in added]
            filled[option] = sum(bool(v.any()) for v in values), len(values)
        if self.cfg.lay_distances:
            centers = parts[_LAY_DISTANCES].flatten(0, 1).any(0)
            filled["lay_distances"] = int(centers.sum()), len(centers)
        return filled

    def _repeated(self, place: tuple[str | int, ...]) -> dict[tuple[str | int, ...], float]:
        """The places that a slot this network leaves out repeats, and their
        factors; none for one that is always zero."""
        group, slot = place
        if isinstance(group, str):
            repeats = _REPEATS.get(group, {})
        else:
            repeats = choice_repeats(group, track_offers=self.cfg.track_offers, planning_inputs=self.cfg.planning_inputs)
        return {(group, other): factor for other, factor in repeats.get(cast(int, slot), {}).items()}


def build_model(config: TrainingConfig, spec: ModelInputSpec) -> G1889TransformerNet:
    """The loader's entry point: the model of ``config``'s sizes for ``spec``."""
    assert spec.game == "1889", f"nn/transformer-1889-v2.py runs game 1889, not {spec.game!r}"
    assert spec.layout_version == INPUT_LAYOUT_VERSION, f"layout {spec.layout_version}, not {INPUT_LAYOUT_VERSION}"
    assert spec.input_size == packed_input_size(spec.num_players, lay_distances=spec.lay_distances), (
        f"input_size {spec.input_size} for {spec.num_players} players"
    )
    assert spec.num_tokens == 0 and spec.token_dim == 0, (
        f"a packed input has no token rows; got {spec.num_tokens} x {spec.token_dim}"
    )
    assert spec.policy_dim == POLICY_LAYOUT.unified_dim, f"policy_dim {spec.policy_dim}"
    assert spec.value_dim == spec.num_players, f"value_dim {spec.value_dim} for {spec.num_players} players"
    return G1889TransformerNet(TransformerConfig(
        num_players=spec.num_players,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        ff_mult=config.ff_mult,
        zero_sum_values=config.zero_sum_values,
        dividend_record=config.dividend_record,
        track_offers=config.track_offers,
        planning_inputs=config.planning_inputs,
        lay_distances=config.lay_distances,
        skip_repeats=config.skip_repeats,
        aux_nw_head=bool(getattr(config, "aux_nw_loss_weight", 0.0) > 0.0),
    ))
