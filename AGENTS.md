# AGENTS.md

## Direction

- The repo holds two games on one training pipeline: Rolling Stock Stars (RSS)
  and, since `az-1889` was merged into `main` on 2026-12-30, Shikoku 1889, a
  standard 18xx game with its own engine in `g1889/`. 1889's docs, including the
  rules spec and model blueprint, live in [`1889/`](1889/). Its runs up to v2
  trained by search (`python -m train`); v3 trains by PPO self-play without it
  (`python -m train.ppo`, [`1889/v3-design.md`](1889/v3-design.md)).
- The RSS work develops and trains a successor to
  `nn/transformer-v2.py` (`nn/transformer-v3.py`, currently trained with
  `train_configs/v3-09-20-26.json`). A v2 checkpoint performed well against
  top-level human players over summer 2026; use it as the baseline for
  incorporating lessons from those games.
- **V2 behavior is locked.** Existing `nn/transformer-v2.py` checkpoints must
  continue to load and produce the same policy and value outputs for the same
  game states. With `v3_behavior=False`, legality, the token features and
  relation planes supplied to v2, and v2 outputs stay identical; the raw
  `GameState` layout may change underneath. New v3 features must not affect v2.
  `tests/test_v2_parity.py` enforces this and must pass without regenerating
  its fixture; regenerate it only for a v2 behavior change the user approved.
  Its random games reach every decision phase but not every situation, so when
  a change targets a specific situation, also compare v2 outputs there before
  and after.
- Outside the locked v2 baseline, backward compatibility is not a requirement:
  old model APIs, checkpoints, and configs may break. Update active consumers
  together when contracts change.
- Current engine support is 2-6 players; model/search/training support is 3-5,
  including mixed-player transformer training.

## Game and implementation authority

- **Rolling Stock Stars is not Rolling Stock or an 18xx game.** Read
  `RULES.md` when changing game behavior or the meaning of model features.
  The 18xx.games integration is a replay/live-play interface, not a rules source.
- `RULES.md` defines intended game behavior. Code and targeted tests establish
  current implementation behavior; investigate discrepancies.
- `README.md` provides navigation and launch commands. Consult `VECTORS.md`
  and the token spec for the model being changed (`token-data.md` for v2,
  `token-data-v3.md` for v3) as needed, checking their claims against current
  code. `train/PIPELINE.md` lists where search, self-play targets, and training
  depart from textbook AlphaZero, and `train/ppo/` from textbook PPO; read it
  before changing or diagnosing them.
  Read files relevant to the task; these references are not a mandatory tour.

## Boundaries worth preserving

These describe the current pipeline. Intentional redesigns should update the
affected producers, consumers, tests, and documentation together.

- `GameState` stores raw integers in a contiguous `int16` array; normalization
  belongs in model input extraction.
- Use entity/phase APIs for semantic mutations: they maintain dirty caches,
  ownership, and location consistency. Reuse or extend existing entity APIs.
  Raw writes belong in owning low-level modules or tightly scoped test setup;
  avoid importing layout structs into phases just to bypass handles.
- Query layout helpers and exported constants for dimensions and action sizes
  (e.g. `get_layout`, `TokenDataSize`, `MAX_ACTION_SIZE`,
  `nn.policy_layout.build_action_lut`).
- Legality belongs in `core/actions.pyx`; the driver checks it before dispatch.
  Phase handlers assume legal actions. Engine/MCTS use sparse phase-local
  actions; NN/eval/trainer boundaries use dense unified masks and targets.
- Engine guards (input checks, invariants, unreachable branches) are `assert`
  statements, not `if`/`raise`: `setup.py --release` strips them
  (`CYTHON_WITHOUT_ASSERTIONS`). Release callers must pass valid input, or
  behavior is undefined. An unreachable branch is `assert False, "..."`
  followed by a harmless return for release builds (see `_auto_chain` in
  `core/driver.pyx`). Legality is not a guard: `STATUS_INVALID` for an illegal
  action stays in every build. Setup-time validation of user input, such as an
  unsupported layout version, may still raise.
- Transformer inputs come from `core/token_data.pyx` and `core/relations.pyx`
  (RSS), and `g1889/token_data.pyx` and `g1889/relations.pyx` (1889). A
  token layout's forward calls require relations, in the format
  `Game.relation_format_of(layout_version)` gives. RSS (`"dense"`) sends dense
  planes from the trainer and `NNEvaluator` and the sparse relation records
  that eval-server IPC passes straight through. 1889's token layouts 1 and 2
  (`"flat"`) send flat `(N, 5)` records from all three, flattened on the CPU:
  by `flatten_relation_records` in the trainer and `NNEvaluator`, and by
  `mcts_core.gather_flat_relations` in the eval server, as it gathers a batch
  out of shared memory. 1889's layout 3 (v2) is packed (`Game.packed_layouts`,
  format `"none"`): one vector a state from `Game.fill_inputs`, no relations,
  and a forward of `(inputs, legal_mask)`.
- Transformer values and replay/self-play/evaluator values use canonical
  player order. Preserve player identity across the pipeline.
- When changing model/input/output contracts, follow the active path through
  `nn/__init__.py`, `nn/model_contract.py`, `mcts/evaluator.py`,
  `train/eval_server.py`, replay/trainer code, and `train/analyze_game.py`.

## Remote machines

- **Set `num_workers` for the machine a run is on.** The 12 or 14 in 1889's PPO
  configs is no limit of the code: 14 suits the dev box, and 12 the first cloud
  box, whose container had a quota of 12.75 cores. On a remote machine, raise it
  to at least the number of logical processors, or to the container's quota if
  that is lower (`/sys/fs/cgroup/cpu.max`, quota and period).
- Count processors with `nproc --all` or `os.cpu_count()`. Plain `nproc` obeys
  `OMP_NUM_THREADS`, so it says 8 where a script has set that to 8.
- Don't reject an input for its CPU cost on timings from a few workers. On a cloud
  box with 48 processors, stepping the games of one PPO iteration took 0.8 s with
  12 workers and 0.7 s with 24 to 64; with build distance among the inputs, 1.8 s
  with 12, 1.2 s with 24 and 1.0 s with 36 to 64
  ([`1889/v3-design.md`](1889/v3-design.md), Section 4.1).

## Development loop

- Run from the repo root with `.venv/bin/python` and `.venv/bin/pytest`.
  `pyright` is a system command, not a virtualenv binary. Run from the repo
  root, it reports zero errors; keep it that way.
- Some agent sandboxes, including Codex's default, block GPU access. Request
  escalation for CUDA tests and other GPU workloads; a sandboxed CUDA
  availability check does not establish that the host lacks CUDA.
- Build missing or stale Cython extensions before imports/tests:
  `.venv/bin/python setup.py build_ext --inplace`.
- Changes to `.pxd`, Cython signatures, or layouts require a clean rebuild:
  `.venv/bin/python setup.py clean_build`. It removes generated files only
  from the extension packages and `build/`.
- Run focused tests for affected behavior using
  `.venv/bin/pytest <relevant paths> -q`; include downstream integration checks
  when changing pipeline contracts. Documentation-only changes need no build.
- Then run the quick suite, `.venv/bin/pytest -q -n 16 -m "not slow"` (30 s
  locally). The full suite, `.venv/bin/pytest -q -n 16` (1.5 minutes), runs once
  for a piece of work, in the main session: subagents run their focused tests and
  the quick suite. Two parallel runs at once slow each other down.
- Tests marked `gpu` are skipped, with the GPU hidden, unless you pass `--gpu`,
  which runs only them: `.venv/bin/pytest -q --gpu` (45 s; one process, so no
  `-n`). Run it after changing a model, the trainer, `NNEvaluator`, or the eval
  server. Its `torch.compile` tests run on NVIDIA; on local ROCm they are skipped
  unless you add `--rocm-compile`, as they mostly test ROCm there.
- Mark a new test `slow` if it takes over about 5 s, and `gpu` if it needs one.
  Tests that play games or search should build a tiny model (`d_model=32`, one
  layer): the default is a full-size network.
- Judge tests against intended behavior; legacy compatibility expectations may
  need updating. Report unrelated failures without expanding the task to fix
  them. Prefer invariant and end-to-end checks over tests that mirror code.
- Put temporary investigation scripts in gitignored `scratchpad/`. When needed,
  set `PYTHONPATH` to the current checkout root, not a fixed absolute path.
