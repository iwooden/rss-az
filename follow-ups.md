# Follow-ups

Improvements noticed while working on the 1889 v3 experiments, 2026-12-21. None of these is fixed yet.
"Confirmed" means a script reproduced it; "read" means seen in the code only. The scripts and longer notes are in
`scratchpad/v3_experiments/{human,starts,audit,vecenv}/IDEAS.md`, which is gitignored. Points already in
`claude-dec-review.md` or `gemini-review.md` are left out.

## Possible bugs, most important first

1. **A resume ignores a changed `learning_rate`, `value_head_lr_scale` or `weight_decay`** (`train/trainer.py:1107`, confirmed).
   The checkpoint's values win, though `main.py` prints "Config override". Halving the rate at epoch 57 gave 0.000933, not 0.000466.
   Adding v2b's `value_head_lr_scale` to a v2 resume also drops the optimizer state (with a warning), and the value head's rate then never decays.
   Fix before continuing any run with new rates, or load only the weights. Small.
2. **Live play can post a move twice** (`utils_18xx/api_client.py:85`). If the reply to a POST is lost, the same action is sent again
   without an id, and the check for changes ignores the bot's own moves, so a second "pass" could count as its next decision.
   The double send is confirmed against a fake server; what 18xx.games does with it is read only. Small: before a retry, look for the bot's own new action.
   1889's live play avoids it: it sends once and looks in the feed (`1889/live-play.md`, Section 2). RSS still retries.
3. **After three failed posts the bot sits idle** until someone acts or pokes it (`utils_18xx/live.py:3598`, read). Small, together with 2.
   RSS only: 1889 tries again after looking in the feed, and lists the turn at `/attention` if that keeps failing.
4. **A replay-buffer save cut short loads as mismatched rows** (`train/replay_buffer.py:620`, confirmed). Once the ring is full, all saves
   have the same shapes, so `load` cannot tell; all 100 test rows paired a state with another game's value target.
   Checkpoints are not written atomically either (`train/checkpoint.py:61`, read). Small: write to a temporary name, then rename.
5. **A dead self-play worker goes unnoticed for 20 minutes** (`train/eval_server.py:1636`, confirmed with a short timeout). The run then
   crashes and loses that epoch and up to four unsaved ones. Small: check the workers' exit codes in the same loop.
6. **`g1889/data/human_starts.npz` holds stale route values** in 1,714 of 45,355 rows, nearly all `route_with_next` and nearly all in the
   4-train phase (confirmed). The stored value is too high, by up to ¥120, so buying the first 5 looks better than it is until something marks
   the routes stale (57 and 73 plies in the two games traced). Commit 4d93388b (12-09) changed how the value is computed; the file dates from
   11-10, and the loader hashes only the row layout. v2 itself trained before that commit, on consistent values. The v1 and v2 configs,
   `cloud/profile_1889.py` and some tests still name the file; `human_starts_v2b.npz` is clean. Small: rebuild it, and mark route caches stale on load.

## Search and self-play

7. **Sampling lets rare one-way moves through** (confirmed). In SR1 v2's search gives DR's exchange a median of 1% per offer, but it is
   offered 5.4 times a game and cannot be undone, so it happens in 54% of games (17% of human games by OR1). A minimum visit share for sampled moves would stop it. Small.
8. **Much of the search goes to settled decisions.** The target has at least 95% on one move in 39% of rows, and at least 99% in 23%
   (confirmed). Stopping once the leader cannot be overtaken would free simulations; how much time it saves is a guess. Be careful with dividends. Medium.
9. **Tournaments start a new search for every move** (`train/tournament.py:230`, read), even when the same player moves again. Changing it would make old and new reports incomparable. Medium.
10. **RSS search can see the hidden company deck** (confirmed). The state holds the true order of undrawn companies, so self-play's searches
    know every coming draw, while the network's inputs do not. Policy targets then answer to draws the network cannot see. Whether that costs
    strength is unknown, and `train/PIPELINE.md` does not mention it. Live play has `--determinization-count`, off by default. 1889 has no hidden information. Medium.
11. **Small searches play unlikely moves.** A new root's first batch of 8 leaves visits 8 different moves whatever their priors: with an RSS
    checkpoint at 16 simulations, 6.8% of decisions play a move with a prior under 1%, against 0.4% at 50 simulations and 0.06% at 200. This touches the
    80-simulation fast searches in `1889-v2b.json`, which choose most moves played. Measured on 27 positions. Small to medium.
12. **`saved_values_buf` in `mcts/search.py` is redundant** (read). Small.

## Efficiency

13. **The fp32 to fp16 cast of model inputs uses a slow numpy loop** (`train/eval_server.py:1831` and `:1900`, confirmed): 8.6 µs a state
    against 0.2 µs with torch's `copy_`, bit-identical on 6,400 states, where extraction itself is about 20 µs. RSS uses the same line. Small, and the best value here.
14. **TRACK slots 24-25 cost 18.6 of a TRACK row's 64.2 µs** (`g1889/token_data.pyx:2514-2531`) and are misleading on 17-20% of the best lays. Drop or replace them in v3. Small.
15. **The choice table is 42% of every packed 1889 input and 1% nonzero.** Sending only the phase's rows would cut copies; the gain is a guess. Medium.
16. **`_pad_value_targets` loops over rows in Python** on every add (`train/replay_buffer.py`, read). Small.

17. **`check_nonfinite` costs 9 µs a simulation on top of 19** (`mcts/search.py`, one measurement) and is on by default; `1889-v2b.json` turns it off,
    `1889-v2.json` does not. One check of each batch in the eval server could replace it (an idea, not tested). Small.

## Dead code

18. No callers: `_presidency` (`g1889/token_data.pyx:1992`), `run_sr_end_py` (`g1889/phases/stock.pyx:177`), `Graph.walks_new_track`
    (`g1889/entities/graph.pyx:280`), `TrainingExample` (`train/replay_buffer.py:42`), `entity_to_player_index` (`utils_18xx/action_parser.py:167`),
    `values_at_epochs` (`train/tb_reader.py:72`). Only profile scripts outside git may use `_set_profile3` (`g1889/token_data.pyx:1697`).
19. Only tests call `get_action_probabilities` (`mcts/search.py:864`), though its docstring says self-play samples from it.
20. `self_play_worker` still accepts 3-field tasks that nothing sends (`train/self_play.py:853`); `policy_entropy_mean` and
    `top1_visit_fraction` are logged twice (`train/self_play.py:85`); `pending_phase` in `mcts/node.py:36` is read only by an error message.
21. Unused imports: `player_shares` in `g1889/actions.pyx`; `ACTION_BUY_IPO` and `TRACK_PASS` in `g1889/token_data.pyx`.

## Stale docs

22. `train/config.py:263-267` says start rows are drawn uniformly. A source game is drawn first, then a row in it, which matters when mixing start files.
23. `token-data-1889.md:1280-1296` and `:1340-1342`: the extraction costs predate the recent speedups (174.5 µs a TRACK row; now 64.2).
24. Docstrings in `mcts/mcts_core.pyx` (`expand_node_sparse`, `scatter_results`, `gather_states`) and `run_search` (`mcts/search.py:363`) describe older formats.

## Precision on the local GPU

25. On the 9070 XT, fp16 autocast is accurate and 5-7 times faster than fp32 for the 1889 v2 model, while fp32 at batches of 1,024 or more
    gives wrong values (off by up to 0.74; exact at 256). Local jobs that use fp32 should move to fp16 or keep batches small.

## Before porting the v3 inputs

26. The layout 4 prototype (worktree `rss-az-cython2_v3exp`) leaves the hex rows out only through the test hook `_set_profile3(256)`, and its
    vector keeps their 810 columns as zeros. A port should drop both the rows and the columns.

## The PPO trainer (`train/ppo/`)

27. It runs the model uncompiled. `torch.compile` should help on the cloud's NVIDIA card, where its two batch shapes (a rollout group and a
    minibatch) never change, but it is unreliable on local ROCm, so it needs a cloud instance to add and test.
28. A resume starts every game anew. Saving the games in progress (3.7 MB of rows, plus each game's auction statistics) would avoid the few
    iterations after it that see too many early decisions.
29. (Checked 2026-12-22 on a 5090.) fp16 is right for the 4.4M and 13.7M networks: values within 0.003 of fp32 on the CPU, 300 repeats identical.
    bf16 is about 10 times coarser (values off by up to 0.03), so the config's fp16 is the better choice there too.

## Tests on the cloud box (torch 2.15, CUDA 13.2, 2026-12-22)

30. The three GPU tests `test_eval_server_round_trip_gives_nn_evaluator_s_outputs[cuda-bucketed-40]` (`tests/g1889/test_packed_transport.py`,
    `test_pipeline_v1.py`, `test_relation_transport.py`) fail: the compiled server's probabilities differ from the evaluator's by up to 0.002,
    with a tolerance of 2e-5. Find out which of the two is off, and whether compilation is why, before the next search run. PPO uses neither.
31. `tests/g1889/test_model_v1.py::test_with_the_trunk_fixed_each_slot_moves_the_logits_listed_for_it_only[initial]` fails there on the CPU and
    not here: changing CANDIDATE slot 105 moves no logit. Not explained; only the retired v1 network is involved.
32. `test_human_positions_are_the_same_and_play_out` and `test_the_game_log_plays_a_v2_checkpoint_and_ruby_replays_it` fail, and should skip,
    without the scraped games or Ruby.
33. In a container, PyTorch starts a thread for every core of the host, whatever the CPU quota, and the threads choke each other. Set
    `OMP_NUM_THREADS` there (`cloud/setup.sh` should, and should not take pytest's `-n` from `nproc`).
