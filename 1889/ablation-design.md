# Shikoku 1889 Feature Ablation Design

**Status, 2026-11-16: designed, not built.** The v2 run is stopped and its
cloud box is gone. Its last replay buffer, its logs through epoch 57, and
checkpoints 15, 20, 25, 30, 35, 50 and 57 are on the dev box.

A **feature ablation** replaces one group of a trained model's inputs with the
same group from another game state and measures how far the policy and value
move, and how much worse they fit the search's targets. Run over every group
and every decision phase, it shows which inputs a checkpoint uses. It is the
first step of v3's input review: find what to cut, and learn what kind of
feature the model picks up.

## 1. What it answers

- **It answers:** which inputs this checkpoint uses, in the states it sees,
  by decision phase.
- **It does not answer what to add.** A missing feature has no slot to ablate.
- **"Unused" is weak evidence where the model has learned little.** The
  auction's value error was at an untrained network's level until about epoch
  20 and is still 0.32 at epoch 57. Opening games buy no 6s or Ds, so anything
  about late trains and phases is exercised only in games started from human
  positions. A group that looks unused there may be unlearned, not useless.
- **A group can look unused because another carries the same information.**
  Section 3's merged and part-level groups are there to catch that.
- **Nothing is cut on this evidence alone.** A removal candidate is confirmed
  by retraining without it on the offline harness (v2-design.md §9), as the
  HEX rows were (v2-design.md §2.4).

## 2. The rows file

A fixed sample of replay rows, extracted once from the v2 run's last replay
buffer. It serves every later ablation, including v3's.

- **Source:** `scratchpad/1889-v2-buffer`, the buffer as the run stopped: 2.5
  million rows from 4,932 games, about 507 rows a game, from epochs 48 to 58.
  The buffer's columns are `.npy` files; the script memory-maps them and
  reads only the chosen rows. It is the only copy, and `scratchpad/` is where
  temporary files go, so it should not be cleared.
- **Epoch numbers** here are the run's, as in checkpoint names and the logs.
  The buffer's epoch record counts from 0, so its epoch 57 is the run's 58.
- **Rows the tested checkpoint has not trained on.** The script takes rows
  only from epochs after a given one (`--after-epoch`), using the buffer's
  epoch record. The checkpoint tested is that epoch's or an earlier one.
  Checkpoint 50 has not seen epochs 51 to 58: 3,887 games, 1.97 million rows.
  Checkpoint 57 was saved when the run was stopped 387 games into epoch 58,
  so those games (192,000 rows) are all it has not seen.
- **Sample:** 1,000 rows for each of the 19 decision phases, drawn at random
  with at most 2 rows a game for a phase, so they come from at least 500
  games. Where a phase has fewer, the cap rises to 5 and then is dropped, and
  the file records the count it got. Rows of games from the opening and of
  games started from a human position are both taken; the flag is kept.
- **Contents:** every replay column of each sampled row (state, phase, player
  count, legal mask, policy target, value target, priority, game id, flags,
  final net worths), plus the row's epoch. Metadata: the state size, player
  capacity, unified action size, the engine options, the source run and its
  git commit, the seed.
- **The SR1 table** (Section 6): the first STOCK row of every opening game in
  the range, with the same columns.
- **Size:** about 20,000 rows at 2.9 KB, under 60 MB before compression.
- **Where:** `checkpoints/ablation/1889-rows.npz`, which is gitignored.
- **Validity.** Rows hold raw engine state, so any input layout can be
  extracted from them, v3's included. A change to the engine's state layout
  invalidates the file; the loader refuses a file of another state size, as
  the start positions' loader does.
- **A partial copy.** The script fails if a column's length differs from the
  size `metadata.json` records.

## 3. Groups

A group is a set of input slots ablated together. The groups for layout 3
come from `token-data-1889.md`'s layout 3 tables, which
`tests/g1889/test_token_data_doc_layout3.py` already pins against the code.

- **Fine groups,** one per table line: a row type's slot range with one
  description (CORP 16 "cash", CORP 21-26 "trains by type"), a pair block's
  channel, a shared-block column, a phase block's slot range for its phase.
- **Merged groups,** where a table line repeats per index: GLOBAL's seven
  slots per train type are a group per type and a group per slot kind.
- **Part-level groups:** each row type whole, each pair block whole, the
  shared block, each phase block.
- **Structural slots are their own class:** slot 0 (visibility), the
  `is_selected` slots, and the integer codes (tile, rotation, hex). The model
  routes on them, so a large effect is expected and says little. They are
  reported separately and never mixed into another group.
- **Not inputs, so out of scope:** learned embeddings (slot, hex, and row
  identities) and the tile table.
- Build-distance slots are all zero until v2-design.md §10's step 6. They
  stay in as the negative control (Section 5).

The group table is data in the tool, keyed by part name and slot, so a new
layout adds a table and nothing else.

## 4. The ablation

For a state and a group, the group's values are replaced with a **donor's**:
another sampled row of the same decision phase and player count, from a
different game.

- **Rows and pair blocks** take the donor's values at the same position: the
  same corp's slot, the same player-by-corp cell. A whole group moves from one
  donor, so its values stay consistent with each other.
- **Seats** are matched relative to the actor, not by canonical id, so "the
  actor's cash" is replaced by another actor's cash.
- **Choice-table groups** cannot take a donor's row k, since the donor's legal
  actions differ. Each legal row instead draws from the pool of that group's
  values over the sample's legal rows of the same phase and action slot, or of
  the same phase where a slot has fewer than 20.
- **Two donor seeds.** The difference between the two runs' results is the
  noise floor.
- **Shuffled, not zeroed.** Zero is often a value the model never sees for a
  slot, so zeroing measures surprise as well as use.
- The legal mask, the targets, and everything outside the group are untouched.
  The ablation edits the extracted input vector, not the engine state.

## 5. Measures and controls

For each group and decision phase, over that phase's rows:

| Measure | Meaning |
|---|---|
| Policy shift | mean KL from the intact policy to the ablated one |
| Top-1 change | share of rows whose first choice changes |
| Value shift | mean absolute change over real players |
| Policy loss rise | change in cross-entropy against the stored target |
| Value loss rise | change in squared error against the stored target |

- The shifts say the model reads the group. The loss rises say reading it
  helps. A group with a large shift and no loss rise is used and not useful.
- Intervals are bootstrapped over games.
- Results are also split by game from the opening or from a position.

**Controls, run before anything is read:**

1. **Identity:** a state as its own donor changes nothing, exactly.
2. **Negative:** the build-distance slots change nothing, exactly.
3. **Positive:** TRACK's best-over-tiles outcomes and TILE's route gains
   should move the TRACK and TILE policies more than any other group. If they
   do not, the harness or the reading of v2's track play is wrong.

## 6. The auction outcome check

A separate question the same extraction answers: does paying more in the
auction cost a player the game, in these games?

- From the SR1 table, each player's premium is their starting cash, less
  their cash as SR1 opens, less the face value of the privates they hold.
- Reported by player count: the spread of premium within a game, and the
  relation between a player's premium relative to their table and their final
  placement.
- If premiums within a game are alike, or placement does not depend on them,
  the outcome carries little signal against overpaying and no input feature
  will supply it.

## 7. Running it

- **Extraction** runs on the dev box: one process, memory maps, a few
  minutes.
- **The ablation** takes a checkpoint and the rows file and writes a report
  and a JSON of every measure. It is about 150 groups by 20,000 rows by two
  seeds, some 6 million forwards: an estimated hour or two uncompiled on the
  dev box, to be measured.
- **Checkpoints to run:** the ones the rows were held out from, and epoch 15,
  to see what use arrived with training. v1 can be run on the same rows with
  a layout 2 group table, if a comparison is wanted.
- **On the dev box** the first run checks 64 rows against the CPU, since the
  local GPU has corrupted large fp32 batches for 1889's older layouts.

## 8. Sub-steps

1. The extraction script and the rows file's loader, with a test on a small
   saved buffer.
2. The group table for layout 3, built from the doc's tables, with a test that
   the fine groups cover every non-structural slot once.
3. The donor draw and the ablation, with Section 5's identity and negative
   controls as tests.
4. The measures and the report.
5. The auction outcome check.

## 9. Decisions

**Open:**

- **Where the tools live.** Proposed: `train/ablation_rows.py` and
  `train/ablation.py`, since v3 will reuse them, not `scratchpad/`.
- **Which checkpoint the rows are held out from.** Proposed: draw half of
  each phase's rows from epoch 58 and half from epochs 51 to 57. Checkpoint 57
  is the main subject; its shifts use every row and its loss rises use the
  epoch-58 half. Checkpoint 50 is held out from all of them. Epoch 58 alone
  has too few games for 1,000 rows a phase at 2 a game.
- **Whether to include v1** (a layout 2 group table is extra work).
