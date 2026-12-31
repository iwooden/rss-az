"""Write an ablation's numbers as one HTML page and one markdown file.

Both show the same cells, summed up here: a phase's or a kind of decision's
positions, over the whole game or in one quarter of it. The page only picks among them, so the
two can't disagree, and a standard error counts a game once in whatever cell.
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from interp.measure import MEASURES, MODES, Cell, Group, Kind, Outcome, Positions, summarize

TEMPLATE = Path(__file__).with_name("page.html")
QUARTERS = (1, 2, 3, 4)
ALL = "all"
UNIT = 1e-5  # of the page's packed numbers
_FORMATS = {"changed": (100, 1), "kl": (1000, 0), "value": (1000, 0), "error": (1000, 1)}  # the markdown's scale and digits


@dataclass(frozen=True)
class Report:
    title: str
    notes: list[str]  # how it was made, a line each
    kinds: Sequence[Kind]
    groups: Sequence[Group]  # and families, which have members
    cells: dict[str, Cell]  # by "scope" or "scope.quarter", a scope being ALL, a phase, or kind_key(k)
    dim_positions: int  # cells of fewer positions or games are dimmed
    dim_games: int


def kind_key(k: int) -> str:
    return f"kind{k}"  # not a bare number, which JavaScript would sort before the other keys


def make_cells(outcome: Outcome, positions: Positions, kinds: Sequence[Kind]) -> dict[str, Cell]:
    phase = np.array([kind.phase for kind in kinds])[positions.kind]
    scopes = {ALL: np.ones(len(positions), bool)}
    scopes |= {name: phase == name for name in dict.fromkeys(kind.phase for kind in kinds)}
    scopes |= {kind_key(k): positions.kind == k for k in range(len(kinds))}
    masks = {name: scope for name, scope in scopes.items()}
    masks |= {f"{name}.{q}": scope & (positions.quarter == q) for name, scope in scopes.items() for q in QUARTERS}
    cells = {name: summarize(outcome, positions, mask) for name, mask in masks.items()}
    return {name: cell for name, cell in cells.items() if cell is not None}


def _packed(values: np.ndarray, unit: float) -> str:
    """Whole units, comma separated; empty for NaN."""
    return ",".join("" if math.isnan(v) else str(round(v / unit)) for v in values.tolist())


def write_html(report: Report, path: Path) -> None:
    mean = np.stack([cell.mean for cell in report.cells.values()], axis=-1)  # (MODES, groups, MEASURES, cells)
    error = np.stack([cell.error for cell in report.cells.values()], axis=-1)

    def packed(numbers: np.ndarray, n: int) -> dict[str, dict[str, str]]:
        return {mode: {m: _packed(numbers[i, n, j], UNIT) for j, m in enumerate(MEASURES)} for i, mode in enumerate(MODES)}

    data = {
        "unit": UNIT,
        "kinds": [vars(kind) for kind in report.kinds],
        "cells": {name: [cell.positions, cell.games, float(f"{cell.share:.3g}")] for name, cell in report.cells.items()},
        "dim": [report.dim_positions, report.dim_games],
        "groups": [{"name": g.name, "about": g.about, "size": g.size, "tag": g.tag.replace("_", " "), "members": g.members,
                    "mean": packed(mean, n), "error": packed(error, n)} for n, g in enumerate(report.groups)],
    }
    page = TEMPLATE.read_text()
    for mark, text in {
        "{{title}}": html.escape(report.title),
        "{{notes}}": "\n".join(f"<li>{html.escape(note)}</li>" for note in report.notes),
        "{{data}}": json.dumps(data, separators=(",", ":")).replace("</", "<\\/"),
    }.items():
        page = page.replace(mark, text)
    path.write_text(page)


@dataclass(frozen=True)
class _Column:
    """A markdown table's column: one number of each group."""

    name: str
    cell: str
    measure: str
    mode: str = "swapped"
    error: bool = False  # its standard error


def _table(report: Report, chosen: Sequence[int], columns: Sequence[_Column]) -> list[str]:
    """A row for each of the ``chosen`` groups, the largest number of the first column first."""
    def numbers(n: int, column: _Column) -> float:
        cell = report.cells[column.cell]
        return (cell.error if column.error else cell.mean)[MODES.index(column.mode), n, MEASURES.index(column.measure)]

    # A group that changes nothing (NaN) comes last.
    order = sorted(chosen, key=lambda n: -np.nan_to_num(numbers(n, columns[0]), nan=-math.inf))
    lines = ["| Group | " + " | ".join(column.name for column in columns) + " |", "|---" * (1 + len(columns)) + "|"]
    for n in order:
        texts = []
        for column in columns:
            value, (scale, digits) = numbers(n, column), _FORMATS[column.measure]
            texts.append("" if math.isnan(value) else f"{value * scale:.{digits}f}")
        lines.append(f"| {report.groups[n].name} | " + " | ".join(texts) + " |")
    return lines


def _count(cell: Cell, report: Report) -> str:
    few = cell.positions < report.dim_positions or cell.games < report.dim_games
    return f"{cell.positions}/{cell.games}{'*' if few else ''}"


def write_markdown(report: Report, path: Path) -> None:
    phases = dict.fromkeys(kind.phase for kind in report.kinds)
    by_phase = {phase.capitalize(): phase for phase in phases if phase in report.cells}
    by_phase |= {f"Q{q}": f"{ALL}.{q}" for q in QUARTERS if f"{ALL}.{q}" in report.cells}
    by_kind = {kind.name: kind_key(k) for k, kind in enumerate(report.kinds) if kind_key(k) in report.cells}
    rows = {"families": [n for n, g in enumerate(report.groups) if g.members],
            "fine groups": [n for n, g in enumerate(report.groups) if not g.members]}
    lines = [f"# {report.title}", "", *(f"- {note}" for note in report.notes), "",
             "Numbers are for a group swapped, unless *Zeroed*. ± is the total's standard error, over games. Q1-Q4 are "
             "the quarters of the decisions after the auction. Blank: hiding the group changes no input there. A "
             "changed choice is not a lost point, and reliance is not value: `interp/__init__.py` says how to read the "
             "numbers, `interp/g1889.py` what each group holds.", "",
             "Positions/games behind each column (* too few to trust): " + ", ".join(
                 f"{name} {_count(report.cells[cell], report)}"
                 for name, cell in ({"Total": ALL} | by_phase | by_kind).items()) + ".", "",
             "Families: " + "; ".join(f"**{g.name}** = {', '.join(g.members)}" for g in report.groups if g.members) + "."]
    for title, measure in (("Policy: % of choices that change", "changed"),
                           ("Predicted results: root mean square shift, in thousandths (first and last place are about "
                            "2000 apart)", "value")):
        total = [_Column("Total", ALL, measure), _Column("±", ALL, measure, error=True),
                 _Column("Zeroed", ALL, measure, "zeroed")]
        if measure == "changed":
            total.append(_Column("KL, millinats", ALL, "kl"))
        for columns, names in ((total, by_phase), (total[:1], by_kind)):
            for which, chosen in rows.items():
                lines += ["", f"## {title}; {which}, by {'phase and quarter' if names is by_phase else 'decision'}", "",
                          *_table(report, chosen, [
                              *columns, *(_Column(name, cell, measure) for name, cell in names.items())])]
    path.write_text("\n".join(lines) + "\n")
