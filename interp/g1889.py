"""Shikoku 1889 (input layout 3): the feature groups, and the positions they are tested on.

The slots are token-data-1889.md's, "Layout 3". At every kind of decision each slot of the
input is in one of GROUPS, or in LEFT_OUT with the reason why it is in none.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

import g1889.constants as K
from g1889.state import get_global_fields, get_layout
from g1889.token_data import ChoiceTable3, InputPart, get_input_parts, get_input_size
from games import get_game
from games.g1889 import POLICY_LAYOUT
from interp.measure import Group, Kind, Positions, family
from mcts.evaluator import compute_terminal_values
from nn import get_model_input_spec
from train.config import TrainingConfig
from train.ppo.learner import forward
from train.ppo.match import Player
from train.ppo.vec_env import VecEnv

LAYOUT_VERSION = 3
PHASES = ("auction", "stock", "operating")
_ROUNDS = {K.ROUND_AUCTION: "auction", K.ROUND_STOCK: "stock", K.ROUND_OPERATING: "operating"}

# The kinds of decision by key, in the order of a turn: DecisionPhase, and the report's column.
_KINDS = {
    "AUCTION": (K.DPHASE_AUCTION, Kind(
        "Auction turn", "auction", "buy the top private company, choose one to bid on, or pass")),
    "BID": (K.DPHASE_BID, Kind("Bid", "auction", "how much to bid, or whether to stay in a closed auction")),
    "STOCK": (K.DPHASE_STOCK, Kind(
        "Stock turn", "stock", "buy a share, start a company, choose shares to sell, or pass")),
    "PAR": (K.DPHASE_PAR, Kind("Par price", "stock", "the par price of a new company")),
    "SELL": (K.DPHASE_SELL_AMOUNT, Kind("Shares to sell", "stock", "how many shares of the company to sell")),
    "PORT_SR": (K.DPHASE_PORT, Kind("Port (stock)", "stock", "Mitsubishi Ferry's port tile, laid in a stock round")),
    "PRIVATE_PRE": (K.DPHASE_BUY_PRIVATE_PRE, Kind(
        "Buy private, before lay", "operating", "buy a private company before the track lay")),
    "PRIVATE_POST": (K.DPHASE_BUY_PRIVATE_POST, Kind(
        "Buy private, after trains", "operating", "buy a private company after the trains")),
    "PRIVATE_PRICE": (K.DPHASE_PRIVATE_PRICE, Kind(
        "Private's price", "operating", "what the company pays for a private company")),
    "ER": (K.DPHASE_ER_BONUS, Kind("Ehime's free lay", "operating", "Ehime Railway's free tile at Ohzu (C4)")),
    "PORT_OR": (K.DPHASE_PORT, Kind(
        "Port (operating)", "operating", "Mitsubishi Ferry's port tile, laid in an operating round")),
    "TRACK": (K.DPHASE_TRACK, Kind("Where to lay", "operating", "the hex of the track lay, or none")),
    "TILE": (K.DPHASE_TILE, Kind("Which tile", "operating", "the tile and its rotation on the chosen hex")),
    "TOKEN": (K.DPHASE_TOKEN, Kind("Token", "operating", "where to place a token, or none")),
    "DIVIDEND": (K.DPHASE_DIVIDEND, Kind("Dividend", "operating", "pay the revenue out or withhold it")),
    "DISCARD": (K.DPHASE_DISCARD, Kind("Discard a train", "operating", "which train to give up over the limit")),
    "BUY_TRAIN": (K.DPHASE_BUY_TRAIN, Kind(
        "Buy a train", "operating", "from the depot, the pool, or another company, or none")),
    "SELECT_TRAIN": (K.DPHASE_SELECT_TRAIN, Kind(
        "Which train", "operating", "the type of train, or a trade-in for a D")),
    "TRAIN_PRICE": (K.DPHASE_TRAIN_PRICE, Kind(
        "Train's price", "operating", "what to pay another company for its train")),
    "EMERGENCY": (K.DPHASE_EMERGENCY_SELL_AMOUNT, Kind(
        "Emergency sale", "operating", "how many shares the president sells to pay for a train")),
}
KINDS = tuple(kind for _, kind in _KINDS.values())
_KEYS = {key: k for k, key in enumerate(_KINDS)}
_PHASE_OF = tuple(int(phase) for phase, _ in _KINDS.values())
_KIND_OF = {(phase, kind.phase): k for k, (phase, kind) in enumerate(zip(_PHASE_OF, KINDS))}


class _Fine(NamedTuple):
    """A group's slots by row type or pair block (a pair block's channels), and by kind of decision:
    there "3-6" are slots of the phase block, S0-S6 the shared block, "hex" and "tile" the integer
    columns, "lays" LAY_DISTANCES' rows, and G133 GLOBAL's slot, whose meaning goes by the decision."""

    name: str
    about: str
    slots: dict[str, str]
    option: str = ""  # the option of the training config without which a network doesn't read it


_GROUPS = (
    # Players
    _Fine("Player cash",
          "Each player's cash, what a bid would leave of it, and whether it floats a company alone.",
          dict(PLAYER="8 15 18", AUCTION="3", BID="3 G133", PAR="G133")),
    _Fine("Player net worth",
          "Each player's cash, shares, and private companies together.",
          dict(PLAYER="9 19")),
    _Fine("Player income",
          "What an operating round would pay each player if every company ran its best routes and paid out.",
          dict(PLAYER="17")),
    _Fine("Certificates and the limit",
          "Each player's certificates against the limit, and how a choice changes the actor's.",
          dict(PLAYER="10") | dict.fromkeys(
              ("AUCTION", "BID", "STOCK", "SELL", "PRIVATE_PRE", "PRIVATE_POST", "PRIVATE_PRICE", "DIVIDEND",
               "BUY_TRAIN", "EMERGENCY"), "S3")),
    _Fine("Shares held",
          "How many shares of each company each player has.",
          dict(PLAYER_CORP="0")),
    _Fine("Presidencies",
          "Who is president of which company, and whether a choice changes that for the actor.",
          dict(PLAYER="12", PLAYER_CORP="1", STOCK="4", SELL="2")),
    _Fine("Whose turn it is",
          "Which player decides, and the others' seats after them. The network lines the players up by it, so hiding "
          "it mixes up all that it knows of them.",
          dict(PLAYER="1-6")),
    _Fine("Priority, passes, and trades this round",
          "Who has priority and who has passed, and which companies' shares were sold or bought this stock round, by "
          "whom.",
          dict(PLAYER="7 11", CORP="45-48 65", PLAYER_CORP="2")),
    # Shares and companies
    _Fine("Share prices",
          "Each company's par price, share price, and place and zone on the market.",
          dict(CORP="7-14 67")),
    _Fine("Next share price",
          "Where a company's price goes after a payout, after withholding, and at the end of a stock round sold out.",
          dict(CORP="51-53", DIVIDEND="S2")),
    _Fine("Room to fall on the market",
          "How many spaces are below each company on the market: how many sold shares still lower its price.",
          dict(CORP="89"), "planning_inputs"),
    _Fine("Shares in the IPO and the pool",
          "How many shares of each company are left there, and whether it is sold out.",
          dict(CORP="15 17 18")),
    _Fine("Floating a company",
          "Which companies are parred, floated, and have their home token; how many shares are still to be bought, at "
          "what cost, and whether the president's or the actor's cash covers it.",
          dict(CORP="4-6 61-64", STOCK="S1 5 6", PAR="1", PRIVATE_PRE="S1", PRIVATE_POST="S1")),
    _Fine("Price and effect of each share deal",
          "What a share costs, how many could be sold and what for, and the price after the sale.",
          dict(STOCK="S0 S6 7 8", SELL="S0 S2 1", EMERGENCY="S0 S2 1")),
    _Fine("Company treasuries",
          "Each company's cash, what it lacks for the next train, and what a choice leaves of it.",
          dict(CORP="16 60 68", DIVIDEND="2", TRAIN_PRICE="G133", PRIVATE_PRICE="G133 4", PRIVATE_PRE="4",
               PRIVATE_POST="4")),
    _Fine("What the dividend pays",
          "The revenue of the run, and what the payout gives the president, the other players, and the company.",
          dict(DIVIDEND="G134 S0 S1 0 1 3-6")),
    _Fine("Dividend record",
          "How often each company has paid out and withheld, and each player as president.",
          dict(CORP="76 77", PLAYER="20 21"), "dividend_record"),
    # Trains
    _Fine("Trains owned and room for more",
          "Each company's trains by type, those that survive the next rust, and the train limit.",
          dict(CORP="21-27 54-57", GLOBAL="48 49")),
    _Fine("Trains on sale",
          "The trains left in the depot, those in the pool, and the cheapest on sale.",
          dict(GLOBAL="90 92 93 97-100 104-107 111-114 118-121 128")),
    _Fine("Game phase and rust",
          "The game phase, which trains have rusted, which rust next, and which purchase starts the next phase.",
          dict(GLOBAL="23-28 94 95 101-103 108-110 117 124 127 131")),
    _Fine("Price of each train",
          "What the train or the trade-in costs, by choice.",
          dict(BUY_TRAIN="6", SELECT_TRAIN="S0 S1 S6 6", TRAIN_PRICE="G132 S0 S1 S6 6")),
    _Fine("What each train brings",
          "The type of train of each choice, what it adds to the buyer's run and takes from the seller's, and the "
          "trains that it rusts.",
          dict(BUY_TRAIN="0-5 7-11", SELECT_TRAIN="S4 S5 7-11", TRAIN_PRICE="S4 S5 0-5 7 11", DISCARD="S4 S5")),
    _Fine("Forced train purchases",
          "Which company must buy a train or is in an emergency, what its president must add or raise, and what an "
          "emergency sale brings.",
          dict(CORP="31 32 66", PLAYER="14", BUY_TRAIN="S0 S2 12-15", SELECT_TRAIN="12", EMERGENCY="3")),
    _Fine("Next train and the D trade-in",
          "For each company's next purchase: the operating rounds of saving up, and of running it until it has earned "
          "its price; and what trading a train in for a D would cost and add.",
          dict(CORP="82-88", DIVIDEND="7"), "planning_inputs"),
    # Runs
    _Fine("Runs now",
          "What each company's trains last earned, and could earn now.",
          dict(CORP="28-30 69")),
    _Fine("Runs with the next train and after the next rust",
          "What each company could earn with one more train, and once the next trains have rusted.",
          dict(CORP="58 59")),
    _Fine("What a lay or token adds to the runs",
          "By choice: how much more the company could earn, now and with the next train.",
          dict(TRACK="18 19 23 41 42", TILE="S4 S5 25", ER="S4 S5 25", TOKEN="S4 S5", PORT_OR="S4 S5")),
    # The map
    _Fine("Track and revenue on the map",
          "The tile in each city and town, its open ends, and what it pays; for a lay, the tile there now.",
          dict(CENTER="2-5 13-18", TRACK="tile 0-5")),
    _Fine("Tiles left and possible upgrades",
          "The tiles left in the supply, and how many could go on each hex.",
          dict(GLOBAL="50-89", CENTER="19 20", TRACK="6 7 16", TILE="21", ER="21")),
    _Fine("Cost of a lay",
          "What terrain costs to build on, by city and by choice.",
          dict(CENTER="11", TRACK="17", TILE="S1 S6")),
    _Fine("Tokens",
          "Where each company has tokens, which slots are open, and how many tokens it has left at what price.",
          dict(CORP="19 20", CENTER="8-10", CORP_CENTER="0", TRACK="15", TOKEN="4")),
    _Fine("Cities each company reaches",
          "Which cities and towns each company's track reaches, which its best routes run through, and their number "
          "and revenue.",
          dict(CORP="41-44", CORP_CENTER="1 2", TRACK="8-14")),
    _Fine("What a lay opens up",
          "By choice: the hexes, cities, and revenue that the company would newly reach, and other companies.",
          dict(TRACK="20-22 24 25 43-45", TILE="22-24 26 27", ER="22-24 26 27")),
    _Fine("The tile itself",
          "By choice: the tile, its rotation and new paths, and the hex it goes on.",
          dict(TILE="hex tile 0-20", ER="tile 0-20")),
    _Fine("Track offers",
          "Each company's best lay on the whole map and its cost, and what a lay adds to the other companies' runs.",
          dict(CORP="78-81", TRACK="37-40", TILE="37-40", ER="37-40"), "track_offers"),
    _Fine("Build distance",
          "How many lays each company is from each city, and the cities from each other.",
          dict(CORP="70-75", CORP_CENTER="3", CENTER_CENTER="0"), "planning_inputs"),
    _Fine("Build cost",
          "What those lays would cost the company, for each city.",
          dict(BUILD_PRICE="0"), "planning_inputs"),
    _Fine("What a lay or token does to build distances",
          "By choice: the cities it brings closer or puts farther, for the company and for the others.",
          dict(TRACK="26-29", TILE="28-36", ER="28-36", TOKEN="5-8 11 13"), "planning_inputs"),
    _Fine("Which cities a lay brings closer",
          "By choice: how many lays nearer to the company, or farther from it, each city and town would be.",
          dict(TRACK="lays", TILE="lays", ER="lays"), "lay_distances"),
    _Fine("Token effects by owner",
          "By choice: what the token would take from other companies' runs, and how much of it from rivals' and from "
          "the actor's own (the split is a planning input).",
          dict(TOKEN="0-3 14-17")),
    # Private companies
    _Fine("Who owns the private companies",
          "The owner of each, whether it has closed, and which hex it still blocks.",
          dict(PRIVATE="0 3-5 13 14", CORP="49", PLAYER="13", CENTER="12", PLAYER_PRIVATE="0", CORP_PRIVATE="0")),
    _Fine("Prices and revenue of private companies",
          "Face value, revenue, and price of each, and what a purchase pays.",
          dict(PRIVATE="6-8", GLOBAL="40", AUCTION="S0 S6 0", BID="G132", PRIVATE_PRE="0 3", PRIVATE_POST="0 3",
               PRIVATE_PRICE="G132 S0 S1 S6 0-3")),
    _Fine("Bids in the auction",
          "The bids on each private company, by player, the minimum bid, and the amounts on offer.",
          dict(PRIVATE="9-12", PLAYER_PRIVATE="1", PLAYER="16", GLOBAL="39", AUCTION="1 2", BID="S0 S6 0-2")),
    # The game
    _Fine("Bank and the end of the game",
          "The bank's cash, and in how many operating rounds it breaks.",
          dict(GLOBAL="34 35 47")),
    _Fine("Round and operating order",
          "The first stock round or not, the operating round's place in its set, and the order of the companies in it.",
          dict(GLOBAL="29-33 44-46", CORP="33-40")),
    _Fine("What is being decided on",
          "The marks on the company that decides, the seller or the company sold, the private company, and the hex. "
          "The network looks their rows up by them.",
          dict(CORP="1-3 50", PRIVATE="1 2", CENTER="1", GLOBAL="41-43")),
)

_FAMILIES = (
    ("Players' money", "Cash, net worth, and income.", ("Player cash", "Player net worth", "Player income")),
    ("Shares and control", "Who holds, runs, and could float what.", (
        "Certificates and the limit", "Shares held", "Presidencies", "Priority, passes, and trades this round",
        "Shares in the IPO and the pool", "Floating a company")),
    ("Share prices, all", "Prices, where they go, and what a share deal does to them.", (
        "Share prices", "Next share price", "Room to fall on the market", "Price and effect of each share deal")),
    ("Treasuries and dividends", "Company cash, the dividend decided on, and past ones.", (
        "Company treasuries", "What the dividend pays", "Dividend record")),
    ("Trains, all", "Trains owned and on sale, rust, and every train purchase.", (
        "Trains owned and room for more", "Trains on sale", "Game phase and rust", "Price of each train", "What each train brings",
        "Forced train purchases", "Next train and the D trade-in")),
    ("Runs, all", "What the companies earn, will earn, and could earn after a lay or token.", (
        "Runs now", "Runs with the next train and after the next rust", "What a lay or token adds to the runs")),
    ("The map", "The map as it is.", (
        "Track and revenue on the map", "Tiles left and possible upgrades", "Cost of a lay", "Tokens", "Cities each company reaches")),
    ("What a lay or token does", "Every effect shown of a lay, a tile, or a token.", (
        "What a lay or token adds to the runs", "What a lay opens up", "The tile itself", "Track offers",
        "What a lay or token does to build distances", "Which cities a lay brings closer", "Token effects by owner")),
    ("Build distance and cost", "How far and how dear the cities are, and what a choice changes about it.", (
        "Build distance", "Build cost", "What a lay or token does to build distances", "Which cities a lay brings closer")),
    ("Private companies and the auction", "Owners, prices, and bids.", (
        "Who owns the private companies", "Prices and revenue of private companies", "Bids in the auction")),
    ("Turn, round, and the end of the game", "Who decides, on what, and when.", (
        "Whose turn it is", "Bank and the end of the game", "Round and operating order", "What is being decided on")),
    ("All planning inputs", "What the option planning_inputs adds, with the losses to a token that its "
                            "split repeats.", (
        "Room to fall on the market", "Next train and the D trade-in", "Build distance", "Build cost",
        "What a lay or token does to build distances", "Token effects by owner")),
)

# What no group hides, in _Fine's notation. The choice table's slots named in neither are zero at that decision.
LEFT_OUT = {
    "the same in all the positions compared: the kind of decision, the round, the number of players, and the marks of "
    "rows in use":
        dict(GLOBAL="0-22 36-38", CORP="0", CENTER="0", PLAYER="0"),
    "always zero in 1889": dict(GLOBAL="91 96 115 116 122 123 125 126 129 130", CENTER="6 7", TOKEN="9 10 12"),
    "fixed by the choice, whatever the position: its kind, hex, par price, number of shares, or type of train, a "
    "token's price, and a private company's face value":
        dict(STOCK="0-3", PAR="S0 S3 S6 0 2", SELL="0", EMERGENCY="0", SELECT_TRAIN="0-5", TRACK="hex", TOKEN="hex S1 S6", ER="hex",
             PORT_SR="hex tile", PORT_OR="hex tile", PRIVATE_PRE="1 2", PRIVATE_POST="1 2"),
}
_BY_DECISION = (132, 133, 134)  # GLOBAL's slots that only some decisions fill


def _parts(max_players: int) -> dict[str, InputPart]:
    """The parts of the longest vector, with LAY_DISTANCES: a network without that option reads up to there."""
    return {part.name: part for part in get_input_parts(max_players, layout_version=LAYOUT_VERSION, lay_distances=True)}


def _by_choice(max_players: int) -> list[np.ndarray]:
    """The slots of the parts with a row a choice, by row."""
    parts = _parts(max_players)
    return [np.arange(np.prod(part.shape)).reshape(part.shape) + part.offset
            for part in (parts["CHOICES"], parts["LAY_DISTANCES"])]


def _numbers(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def _columns(token: str) -> list[int]:
    """The choice table's columns that a token of _Fine's notation names."""
    if token in ("hex", "tile"):
        table = ChoiceTable3
        return [int(c) for c in ((table.CHOICE3_HEX,) if token == "hex" else (table.CHOICE3_TILE, table.CHOICE3_ROTATION))]
    if token[0] == "S":
        return [int(ChoiceTable3.CHOICE3_SHARED) + int(token[1:])]
    return [int(ChoiceTable3.CHOICE3_PHASE) + i for i in _numbers(token)]


def slots_of(spec: dict[str, str], max_players: int) -> tuple[np.ndarray, ...]:
    """The slots of the packed vector that ``spec`` names, by kind of decision."""
    parts, (table, lays) = _parts(max_players), _by_choice(max_players)
    everywhere, by_kind = [], [[] for _ in KINDS]
    for place, text in spec.items():
        if place in _KEYS:
            k = _KEYS[place]
            rows = slice(POLICY_LAYOUT.phase_sizes[_PHASE_OF[k]])
            for token in text.split():
                by_kind[k].append([int(token[1:])] if token[0] == "G" else lays[rows].ravel() if token == "lays"
                                  else table[rows][:, _columns(token)].ravel())
        else:
            part = parts[place]
            cells = np.arange(np.prod(part.shape)).reshape(-1, part.shape[-1]) + part.offset
            everywhere += [cells[:, _numbers(token)].ravel() for token in text.split()]
    return tuple(np.sort(np.concatenate([np.zeros(0, int), *everywhere, *slots])) for slots in by_kind)


def left_out(max_players: int) -> tuple[np.ndarray, ...]:
    """The slots of LEFT_OUT, by kind of decision."""
    named = [slots_of(spec, max_players) for spec in LEFT_OUT.values()]
    return tuple(np.sort(np.concatenate(by_kind)) for by_kind in zip(*named, strict=True))


def zero_slots(max_players: int) -> tuple[np.ndarray, ...]:
    """By kind of decision, the slots that are zero there: those of the parts by choice, and of GLOBAL's
    _BY_DECISION, that nothing above names. Raises if another slot is missing, or one is named twice."""
    size = len(row_of(max_players))
    may_be = np.isin(np.arange(size), _BY_DECISION) | (row_of(max_players) > 0)
    named = np.zeros((len(KINDS), size), int)
    for slots in (*(slots_of(group.slots, max_players) for group in _GROUPS), left_out(max_players)):
        for k, by_kind in enumerate(slots):
            np.add.at(named[k], by_kind, 1)
    if named.max() > 1 or (named[:, ~may_be] == 0).any():
        raise ValueError(f"slots in two groups: {np.flatnonzero((named > 1).any(0))}, in none: "
                         f"{np.flatnonzero((named == 0).any(0) & ~may_be)}")
    return tuple(np.flatnonzero(row == 0) for row in named)


def fine_groups(config: TrainingConfig) -> list[Group]:
    """The groups that a network of ``config`` reads."""
    return [Group(g.name, g.about, slots_of(g.slots, config.effective_max_players), tag=g.option)
            for g in _GROUPS if not g.option or getattr(config, g.option)]


def unread_groups(config: TrainingConfig) -> dict[str, list[str]]:
    """The groups that ``fine_groups`` leaves out, by the option that the network was trained without."""
    unread: dict[str, list[str]] = {}
    for g in _GROUPS:
        if g.option and not getattr(config, g.option):
            unread.setdefault(g.option, []).append(g.name)
    return unread


def families(groups: list[Group]) -> list[Group]:
    """The families of two or more of ``groups``."""
    by_name = {group.name: group for group in groups}
    members = [(name, about, [by_name[m] for m in names if m in by_name]) for name, about, names in _FAMILIES]
    return [family(name, about, kept) for name, about, kept in members if len(kept) > 1]


def row_of(max_players: int) -> np.ndarray:
    """For ``interp.measure.hide``: 0 for each slot off the parts by choice, else 1 + its row there."""
    rows = np.zeros(get_input_size(max_players, layout_version=LAYOUT_VERSION, lay_distances=True), int)
    for slots in _by_choice(max_players):
        rows[slots] = 1 + np.arange(len(slots))[:, None]
    return rows


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    """Decisions of whole games, drawn by ``draw_sample``: what ``--save-positions`` keeps."""

    rows: np.ndarray  # (N, state size), int16
    kind: np.ndarray  # (N,), an index into KINDS
    quarter: np.ndarray  # (N,), 1-4 of the decisions after the auction, 0 in it
    game: np.ndarray  # (N,)
    weight: np.ndarray  # (N,), the decisions that each stands for
    scores: np.ndarray  # (games, players), final net worths
    source: np.ndarray  # how the games were played, in words

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **vars(self))

    @staticmethod
    def load(path: Path) -> Sample:
        with np.load(path) as file:
            return Sample(**file)


def check_layout(config: TrainingConfig, name: str) -> None:
    version = get_model_input_spec(config).layout_version
    if config.game != "1889" or version != LAYOUT_VERSION:
        raise ValueError(f"{name} is a network for game {config.game!r}, input layout {version}; the feature groups are for "
                         f"game '1889', input layout {LAYOUT_VERSION}")


def draw_sample(
    kind: np.ndarray, quarter: np.ndarray, size: int, per_cell: int, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """The decisions chosen, in order, and what each stands for. Every kind of decision in every quarter gives its share of
    ``size``, but at least ``per_cell``, or all that it has."""
    chosen, weight = [], []
    for k, q in np.unique(np.stack([kind, quarter]), axis=1).T:
        cell = np.flatnonzero((kind == k) & (quarter == q))
        n = min(len(cell), max(per_cell, round(size * len(cell) / len(kind))))
        chosen.append(rng.choice(cell, n, replace=False))
        weight.append(np.full(n, len(cell) / n))
    order = np.argsort(np.concatenate(chosen))
    return np.concatenate(chosen)[order], np.concatenate(weight)[order]


def play(
    player: Player, *, games: int, players: int, temperature: float, seed: int, workers: int, size: int, per_cell: int,
    amp_dtype: torch.dtype | None,
) -> Sample:
    """Games of the network against itself from the opening, under its own rules, and a sample of their decisions."""
    config, device = player.config, next(player.model.parameters()).device
    counts = config.iter_player_counts()
    if players not in counts:
        raise ValueError(f"{player.name} was not trained for {players} players, but for {', '.join(map(str, counts))}")
    env = VecEnv(config, num_envs=games, num_workers=min(workers, games), groups=1, seed=seed,
                 player_count_weights=[float(n == players) for n in counts])
    generator = torch.Generator(device).manual_seed(seed)
    unfinished, scores = np.ones(games, bool), np.zeros((games, players), int)
    rows, phase, game, several = [], [], [], []
    with env, torch.inference_mode():
        env.wait(0)
        while True:
            over = np.flatnonzero(env.done.astype(bool) & unfinished)
            scores[over] = env.net_worths[over, :players]
            unfinished[over] = False
            at = np.flatnonzero(unfinished)
            if not len(at):
                break
            rows.append(env.states[at])
            phase.append(env.phase[at])
            game.append(at)
            several.append(env.legal[at].sum(1) > 1)
            legal = torch.from_numpy(env.legal[at]).to(device).bool()
            logits, _ = forward(player.model, torch.from_numpy(env.inputs[at]).to(device), legal, amp_dtype)
            # A finished game's environment plays on, by its first legal move.
            env.actions[:] = env.legal.argmax(1)
            policy = (logits / temperature).softmax(-1)
            env.actions[at] = torch.multinomial(policy, 1, generator=generator).squeeze(1).cpu().numpy()
            env.send(0)
            env.wait(0)
    states, phases, games_of = np.concatenate(rows), np.concatenate(phase), np.concatenate(game)
    rounds = states[:, get_layout(config.effective_max_players).global_offset + get_global_fields().round]
    kind = np.array([_KIND_OF[p, _ROUNDS[r]] for p, r in zip(phases.tolist(), rounds.tolist())])
    after = rounds != K.ROUND_AUCTION
    quarter = np.zeros(len(states), int)
    for g in range(games):
        mine = np.flatnonzero(after & (games_of == g))  # in the order played
        quarter[mine] = 1 + 4 * np.arange(len(mine)) // len(mine)
    choice = np.flatnonzero(np.concatenate(several))
    chosen, weight = draw_sample(kind[choice], quarter[choice], size, per_cell, np.random.default_rng(seed))
    at = choice[chosen]
    source = (f"{games} {players}-player games of {player.name} against itself at temperature {temperature:g}, seed {seed}, "
              f"{len(states) / games:.0f} decisions a game")
    return Sample(states[at], kind[at], quarter[at], games_of[at], weight, scores, np.array(source))


def positions_of(sample: Sample, config: TrainingConfig) -> Positions:
    """The sample as a network of ``config`` sees it: its inputs, and the choices it has under its own rules.
    A decision that leaves it one choice is dropped."""
    game, capacity, spec = get_game(config), config.effective_max_players, get_model_input_spec(config)
    players = sample.scores.shape[1]
    if sample.rows.shape[1] != game.state_size(capacity):
        raise ValueError(f"the positions are not of states for {capacity} players at most, as this network's are")
    root, ids = game.new_game(players, capacity, 0), np.zeros(game.policy.max_action_size, np.uint16)
    rows = list(sample.rows.copy())
    legal = np.zeros((len(rows), game.policy.unified_dim), bool)
    table = np.zeros((len(rows), int(ChoiceTable3.CHOICE3_ROWS)), bool)
    for i, row in enumerate(rows):
        choices = ids[:game.enumerate_policy_actions(game.scratch_state(root, row), ids)].astype(int)
        legal[i, POLICY_LAYOUT.offsets[_PHASE_OF[sample.kind[i]]] + choices] = True
        table[i, choices] = True
    inputs = np.zeros((len(rows), spec.input_size), np.float32)
    assert game.fill_inputs_batch is not None
    game.fill_inputs_batch(rows, inputs, capacity, **spec.fill_options)
    results = np.zeros((len(sample.scores), capacity), np.float32)
    for g, scores in enumerate(sample.scores.tolist()):
        results[g, :players] = compute_terminal_values(
            scores, players, config.terminal_blend, config.terminal_rank_tau, config.terminal_margin_scale)
    seats = np.tile(np.arange(capacity) < players, (len(rows), 1))
    keep = legal.sum(1) > 1
    return Positions(
        inputs.astype(np.float16)[keep], legal[keep], table[keep], sample.kind[keep], sample.quarter[keep], sample.game[keep],
        sample.weight[keep], results[sample.game[keep]], seats[keep])
