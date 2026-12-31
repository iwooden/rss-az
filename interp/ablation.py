"""Feature-group ablation of a 1889 checkpoint: ``python -m interp.ablation CHECKPOINT``.

Writes ``interp/reports/<run>_<checkpoint>.html`` and ``.md``. ``interp/__init__.py`` says
how to read them. To compare checkpoints on the same positions, save those of
one with ``--save-positions FILE`` and give the others ``--positions FILE``: each sees them through its own
inputs, and chooses among the moves of its own rules.

The defaults take a minute on the local GPU, but half an hour on 8 CPU threads: there,
``--games 16 --size 400 --per-cell 8 --draws 2`` takes a minute and a half.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from interp import g1889 as game
from interp.measure import measure
from interp.report import Report, make_cells, write_html, write_markdown
from train.ppo.learner import forward
from train.ppo.match import load_player

REPORTS = Path(__file__).parent / "reports"
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": None}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, help="the two files' path without suffix (default: "
                                                    "interp/reports/<run>_<checkpoint>)")
    parser.add_argument("--seed", type=int, default=0)
    positions = parser.add_argument_group("positions")
    positions.add_argument("--positions", type=Path, metavar="FILE", help="use these instead of playing games")
    positions.add_argument("--save-positions", type=Path, metavar="FILE", help="keep the positions (.npz)")
    positions.add_argument("--games", type=int, default=192, help="games the network plays against itself")
    positions.add_argument("--players", type=int, default=4, choices=(3, 4, 5))
    positions.add_argument("--temperature", type=float, default=1.0, help="of its play; the measures are at 1")
    positions.add_argument("--size", type=int, default=4000, help="positions to draw from the games, by how often each "
                                                                  "decision occurs")
    positions.add_argument("--per-cell", type=int, default=100, help="at least so many of each kind of decision in "
                                                                     "each quarter, if there are")
    ablation = parser.add_argument_group("ablation")
    ablation.add_argument("--draws", type=int, default=4, help="donors for each position, averaged")
    ablation.add_argument("--min-donors", type=int, default=20,
                          help="with fewer donors in a position's quarter, take them from the whole game")
    ablation.add_argument("--dim-positions", type=int, default=50, help="dim the cells of fewer positions")
    ablation.add_argument("--dim-games", type=int, default=20, help="dim the cells of fewer games")
    machine = parser.add_argument_group("machine")
    machine.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    machine.add_argument("--dtype", choices=DTYPES, help="of the network (default: float16 on a GPU, float32 on the "
                                                         "CPU; its rounding alone moves 0.03%% of the choices, and "
                                                         "bfloat16's 0.3%%)")
    machine.add_argument("--batch-size", type=int, help="default: 512 on a GPU, 64 on the CPU")
    machine.add_argument("--workers", type=int, default=8, help="processes that play the games")
    args = parser.parse_args(argv)

    start = time.perf_counter()

    def log(text: str) -> None:
        print(f"{time.perf_counter() - start:6.1f} s  {text}", file=sys.stderr, flush=True)

    device = torch.device(args.device)
    on_gpu = device.type != "cpu"
    dtype = DTYPES[args.dtype or ("float16" if on_gpu else "float32")]
    player = load_player(args.checkpoint, device)
    try:
        game.check_layout(player.config, str(args.checkpoint))
    except ValueError as error:
        parser.error(str(error))
    config = player.config
    if args.positions:
        sample = game.Sample.load(args.positions)
    else:
        sample = game.play(
            player, games=args.games, players=args.players, temperature=args.temperature, seed=args.seed, workers=args.workers,
            size=args.size, per_cell=args.per_cell,
            amp_dtype=dtype if on_gpu else torch.bfloat16)  # rounding is no matter in play, and twice as fast so on a CPU
    if args.save_positions:
        sample.save(args.save_positions)
    positions = game.positions_of(sample, config)
    log(f"{len(positions)} positions")

    fine = game.fine_groups(config)
    groups = [*game.families(fine), *fine]

    def progress(done: int, total: int) -> None:
        if done % 10 == 0 or done == total:
            log(f"{done} of {total} groups")

    capacity = config.effective_max_players
    outcome = measure(
        lambda inputs, legal: forward(player.model, inputs, legal, dtype), positions, groups, game.row_of(capacity),
        draws=args.draws, min_donors=args.min_donors, batch_size=args.batch_size or (512 if on_gpu else 64), seed=args.seed,
        device=device, progress=progress)

    name = f"{args.checkpoint.resolve().parent.name}_{args.checkpoint.stem}"
    notes = [
        f"{len(positions)} positions from {sample.source}. Each kind of decision in each quarter gave its share of "
        "them, or more where it is rare, and counts by how often it occurs. Decisions with a single choice are not "
        "measured.",
        f"Swapped: the mean of {args.draws} donors a position, from another game, with the same decision, player "
        f"count, and quarter; from the whole game where a quarter has fewer than {args.min_donors}. "
        f"{outcome.rows_kept:.1%} of the choices had no donor that offers the same choice, and kept their values.",
        "The critic doesn't read what is shown about each choice, so a group of nothing else leaves the predicted "
        "results as they are.",
        *(f"Trained without {option}, so left out: {', '.join(names)}." for option, names in game.unread_groups(config).items()),
        *(f"In no group, {reason}: {max(map(len, game.slots_of(spec, capacity)))} slots of the "
          f"{positions.inputs.shape[1]}, at the most." for reason, spec in game.LEFT_OUT.items()),
        f"Pale cells have fewer than {args.dim_positions} positions, or positions from fewer than {args.dim_games} games.",
    ]
    report = Report(f"Feature groups of {name}", notes, game.KINDS, groups, make_cells(outcome, positions, game.KINDS),
                    args.dim_positions, args.dim_games)
    output = args.output or REPORTS / name
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, write in ((".html", write_html), (".md", write_markdown)):
        path = output.with_name(output.name + suffix)
        write(report, path)
        log(f"wrote {path}")


if __name__ == "__main__":
    main()
