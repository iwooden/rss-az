# Root conftest.py — ensures the repo root is on sys.path so pytest
# can import the in-place Cython extensions (core, entities, phases, etc.).

import math
import os
from pathlib import Path

import pytest

# One math thread a process, before anything imports numpy or torch: the tests'
# models are too small to gain from more, and parallel workers would contend.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

_SUBMODULE = Path(__file__).parent / "submodules" / "18xx" / "lib"
# Node id prefixes of the tests that read the 18xx.games submodule, through Ruby,
# or the gitignored replay fixtures it makes: a cloud box has neither.
_NEEDS_18XX = (
    "tests/g1889/games/",
    "tests/g1889/live/",
    "tests/g1889/replay/",
    "tests/g1889/test_data_vs_ruby.py",
    "tests/g1889/test_action_slots.py::test_ruby_keeps_private_0_first_while_it_is_unsold",
    "tests/games_18xx/test_replay_harness.py::test_replay_regression",
    "tests/test_18xx_analyze_replay.py::test_analyze_replay_outputs",
    "tests/test_18xx_auto_actions.py::test_attach_expected_auto_actions_matches_18xx_fixture",
    "tests/test_18xx_game_feed.py::test_bus_replay_matches_18xx_server_fields",
    "tests/test_18xx_live_composer.py::test_planned_acq_pass_into_closing_accepts_any_18xx_closing_actor",
    "tests/test_18xx_live_composer.py::test_planned_issue_pass_expects_18xx_to_wait_on_unparable_ipo",
    "tests/test_18xx_live_composer.py::test_bot_posts_explicit_18xx_pass_for_unparable_ipo",
)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("gpu tests")
    group.addoption("--gpu", action="store_true", help="run only the tests marked gpu, in one process")
    group.addoption(
        "--rocm-compile", action="store_true",
        help="with --gpu, run the torch.compile tests on ROCm too; they always run on NVIDIA",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--gpu"):
        if config.getoption("numprocesses", None):
            raise pytest.UsageError("--gpu runs in one process: leave out -n")
        return
    # Hide the GPU from this process, its xdist workers, and what the tests spawn.
    # Under WSL, starting ROCm costs a process two busy cores for as long as it
    # lives, even with no visible device; the second setting keeps it from starting.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"


def _deal_slow_tests_first(items: list[pytest.Item], workers: int) -> None:
    """Start each worker on its share of the slow tests, so that none starts late
    and holds up the end: xdist's worksteal first splits the list evenly, in order."""
    if workers == 1:
        return
    slow = [item for item in items if item.get_closest_marker("slow")]
    quick = [item for item in items if not item.get_closest_marker("slow")]
    share = math.ceil(len(quick) / workers)
    items[:] = [
        item for worker in range(workers)
        for item in (*slow[worker::workers], *quick[worker * share:(worker + 1) * share])
    ]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not _SUBMODULE.is_dir():
        needs_18xx = pytest.mark.skip(reason="needs submodules/18xx or its replay fixtures")
        for item in items:
            if item.nodeid.startswith(_NEEDS_18XX):
                item.add_marker(needs_18xx)

    gpu_tests = [item for item in items if item.get_closest_marker("gpu")]
    if not config.getoption("--gpu"):
        for item in gpu_tests:
            item.add_marker(pytest.mark.skip(reason="needs a GPU: run pytest --gpu"))
        _deal_slow_tests_first(items, int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")))
        return

    import torch
    if not torch.cuda.is_available():
        raise pytest.UsageError("--gpu: torch finds no GPU (an agent's sandbox may hide it)")
    config.hook.pytest_deselected(items=[item for item in items if item not in gpu_tests])
    items[:] = gpu_tests
    if getattr(torch.version, "hip", None) is not None and not config.getoption("--rocm-compile"):
        for item in items:
            marker = item.get_closest_marker("gpu")
            if marker is not None and marker.kwargs.get("compile"):
                item.add_marker(pytest.mark.skip(reason="torch.compile on ROCm: add --rocm-compile"))
