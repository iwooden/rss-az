# Non-standard AlphaZero choices

Where search, self-play, and training depart from textbook AlphaZero. Defaults
are from `train/config.py`. Active runs are `train_configs/bigger-multi.json`
(v2) and `train_configs/v3-09-20-26.json` (v3). Tuned values change, so check
the config. Self-play policy diagnostics are in `train/POLICY_METRICS.md`.

Search, the evaluators, the eval server, replay, the trainer, `play_game`, and
tournaments reach the game only through its `games.Game` adapter, which each
process builds with `get_game(config)`. Dimensions come from the adapter and its
`policy` layout (`unified_dim`, `max_action_size`, `build_action_lut()`).
Notes below name RSS's implementations where they matter
([`1889/pipeline-refactor.md`](../1889/pipeline-refactor.md)).

## Search (`mcts/search.py`, `mcts/mcts_core.pyx`, `mcts/node.py`)

- **Per-player values, no rotation.** Each model's `value_head` applies tanh
  to every player token. Output is padded to `effective_max_players`, and
  evaluators slice it to the actual count. PUCT reads
  `value_sums[a, active_player_id]` using canonical ids
  (`_select_child_impl`). Player tokens stay in canonical order, with no
  negamax sign flip. With v3 `zero_sum_values`, the value head subtracts the
  mean over real players after tanh, so values sum to zero and may exceed ±1.
- **A tree edge is one multi-choice decision.** `game.apply_action` (RSS:
  `DRIVER.apply_action`'s `_auto_chain`) runs automated phases and
  single-legal-action decisions.
  Consecutive nodes can have any active player.
- **Plain PUCT, parent-value FPU (with optional KataGo reduction).** U is
  `c_puct * P * sqrt(N_parent) / (1 + N)` with no `c_base` term. `N_parent` is
  `node.visit_count`, which counts the node's own evaluation. Unvisited edges
  hold the node's own NN value (`expand_node_sparse`). The first real backup
  replaces that value instead of adding to it (`_backup_node`). With
  `fpu_reduction > 0` (interior nodes, depth > 0) or `fpu_reduction_root > 0`
  (root, depth == 0) — both default 0 — unvisited edges instead use
  `parent_q - fpu_reduction * sqrt(visited_prior_sum)`, where `parent_q` is the
  live mean `node.value_sum[active_player] / node.visit_count` and
  `visited_prior_sum` is the sum of priors of children with `visit_counts > 0`
  clamped to `[0, 1]`. Locked unvisited edges (`-inf`) are never overwritten.
  Both fields flow through `to_mcts_config()`, so tournaments, live play, and
  analysis search with the checkpoint's FPU settings.
- **Leaf-locked batching.** `run_search` queues up to `search_batch_size`
  leaves per evaluator call. Each queued leaf's parent-edge Q becomes `-inf`.
  `propagate_lock` locks an ancestor edge once all its child edges are locked.
  Separate in-flight counts are incremented along the path at selection and
  transferred to completed visits at backup: Q divides by completed visits
  alone (no distortion on positive or negative Q), while U and forced-playout
  thresholds use `N + in_flight` for pure visit-count repulsion. A batch ends
  early if all root edges are locked or a pending leaf is re-selected. Terminal
  leaves back up without an NN call.
- **Subtree reuse, lazy catch-up, optional real-sim floor.** `prepare_reuse_root`
  compacts `StatePool` in place to the chosen child's subtree.
  `_reset_root_for_reuse` zeroes only the new root's edge counts, so fresh
  Dirichlet noise matters; deeper nodes keep their stats. When PUCT picks an
  edge below its child's old visit count (`DESCEND_VIRTUAL_BACKUP`),
  `virtual_backup` adds the child's mean value once. Each such backup uses one
  of `num_simulations`. Reused searches therefore make fewer NN calls, and
  targets include replayed visits. With `min_real_sims_fraction > 0` (in
  `[0, 1]`, default 0), `run_search` continues until both `sim >= num_simulations`
  and genuine new leaf evaluations (non-virtual-backup sims, terminal or NN)
  reach `ceil(min_real_sims_fraction * num_simulations)`, preventing deep
  reused subtrees from starving new search. `StatePool` dynamically doubles
  row capacity if chained reuse outgrows its initial allocation.
- **Dynamic Dirichlet alpha.** By default (`dirichlet_dynamic`), alpha is
  `dirichlet_alpha_numerator / num_legal` (10/n). `dirichlet_alpha` applies
  only when dynamic mode is off. Every root gets noise, reused roots included.
- **Optional forced playouts.** With `forced_playouts_k > 0` (default 0;
  KataGo uses 2), self-play roots select any already-visited child (`N(c) > 0`)
  with fewer than `sqrt(k * P * N)` visits first, using the noised priors and
  the root's `visit_count` as N (Wu 2019 §3.1). Unvisited children enter
  organically via PUCT; locked edges are never forced. Only `play_game` sets
  `MCTSConfig.forced_playouts_k`; tournament, live play and analysis leave
  it at 0.
- **ACQ price cap.** `max_acq_price_actions > 0` (v3 config: 8) keeps only the
  lowest and highest halves of legal `ACQ_SELECT_PRICE` offsets. It is a
  runtime flag on `GameState`, outside the `int16` row: self-play states get it
  from the config, and search inherits it from the root, as it does every
  runtime flag: `StatePool` keeps the root state, and `game.scratch_state`
  builds expansion states that carry its flags.
  `enumerate_policy_actions` applies it, so root and leaf priors are a softmax
  over the capped set; it covers search, sampling, replay masks, and targets.
  Middle prices stay engine-legal but are never played or trained. Tournament
  seats and live play search under their checkpoint's cap; the live server's
  `--max-acq-price-actions` overrides it.

## Self-play targets (`train/self_play.py` `play_game`)

- **Separate action and target temperatures.** Actions sample visits under
  `temp_*`. Replay policy targets use `policy_target_temp_*`
  (`scale_visit_counts_by_temperature`). Each schedule holds its initial value
  through move `start`, then reaches its final value linearly at `end`. Moves
  count every searched decision in the game. Both default to 1.0 -> 0.5 over
  moves 60-120, so targets are sharpened and play never becomes greedy. If
  scalar start and end are both 0, per-player-count `*_anneal_starts/_ends`
  lists apply. Both active configs use those lists.
- **Optional action windows by game length.** With `temp_anneal_start_pcts`
  and `temp_anneal_end_pcts` (shares 0-1, one per player count; default
  unset), the action temperature's window is those shares of the last finished
  epoch's mean game length at that player count: 30% and 60% of 500 moves
  anneal over moves 150-300. The main loop turns them into move numbers each
  epoch and sends them in `EpochConfig`; `schedule/temp_anneal_*` logs them.
  Lengths count only games played from the opening, and a player count with
  none in an epoch keeps its last length. A count with no length yet, as every
  count in a run's first epoch, falls back to the config's static
  `temp_anneal_starts`/`ends` (or scalar `temp_anneal_start`/`end`) window as
  a bootstrap schedule; set the static window entries to `(0, 0)` to disable
  the fallback and play at `temp_initial` throughout. The target temperature
  keeps its own static move numbers.
- **Optional starts from supplied positions.** With `start_positions_path` and
  `human_start_fraction` f > 0 (or per-player-count `human_start_fractions`,
  aligned with `min_players..max_players`; default 0, 1889 only), the main
  process loads the game's start-position file once
  (`Game.load_start_positions`), which refuses one built for another state
  layout, player capacity, or set of engine options. Each epoch,
  `build_epoch_start_schedule` starts f of each player count's games, to the
  nearest game, from a position: the last of every 1/f of that count's games,
  so they are spread through the epoch. When the file supplies `source_game`
  ids with multiple source games for a player count, each draw selects a source
  game uniformly first and then a position uniformly within that game
  (eliminating length bias toward longer games); otherwise positions are drawn
  uniformly with replacement from that count's rows. A count with none plays
  from the opening. The draw is seeded by `seed`, the epoch, and
  the player count, apart from the run's generator, so game seeds are the same
  with starts or without. The worker's task carries the row and its decision
  index in its source game. `play_game` plays from a copy of the row
  (`start_row`) under the config's engine options, and both temperature
  schedules and the policy metrics' stages read that index plus the decisions
  played (`start_move`), so the game anneals as one from the opening would
  there. Its first `start_explore_moves` (20) decisions sample actions at
  `temp_initial` whatever the schedule says, so games from one position part
  ways; targets keep their schedule. `total_moves` and the per-move means
  count only the decisions played. A started game's rows carry replay's flag
  bit 0 and are trained on like any others. Its stats go to
  `self_play_started` and `self_play_started_<n>p`, with `games` and
  `start_move_mean`, and stay out of `self_play_aggregate`, `self_play_<n>p`,
  and the lengths behind the temperature windows; the console counts every
  game together.
- **A0GB value targets.** `get_greedy_leaf_value` follows max-visit children
  to a terminal node or to a node whose best child has 0 visits. That node's
  `value_sum / visit_count` is its single NN value or its terminal reward.
- **Policy-target pruning.** `policy_target_visits` (`mcts/search.py`)
  chooses the visits that targets are built from, per
  `policy_target_pruning`. `none` uses raw visits. Otherwise the most-visited
  child keeps all its visits, and every other child loses visits while its
  PUCT, with Q held fixed, stays below the best child's unpruned PUCT; a child
  left with one visit drops to zero. `forced` is KataGo's version: noised
  priors, removal capped at the child's forced allotment. `raw_prior` uses
  the unnoised prior with no cap, so it also strips visits that root noise or
  since-revised Q estimates earned. Forced playouts require one of these.
  A0GB uses unpruned visits (whose argmax child at the root is unchanged by
  pruning).
- **Action sampling.** A full search's move is sampled from its visits pruned
  as `forced`, whatever the targets' mode: forced playouts' visits are never
  what gets a move played, while visits that `raw_prior` strips from the
  targets alone still count, so root noise keeps varying the games. Without
  forced playouts these are the raw visits.
- **Optional playout cap randomization.** With `playout_cap_full_prob` p < 1
  (default 1.0; Wu 2019 §3.1), each self-play decision draws a full (recorded)
  search with probability p and otherwise a fast (unrecorded) search with
  `min(playout_cap_fast_sims, full_sims)` simulations when
  `playout_cap_fast_sims > 0`, or
  `max(1, round(full_sims * playout_cap_fast_ratio))` (default ratio 0.2).
  Fast searches turn off root Dirichlet noise, forced playouts, and
  `min_real_sims_fraction`, skip policy-target pruning, `policy_metrics`, and
  replay-example recording, and sample actions from raw visits under the same
  move-indexed temperature schedule; subtree reuse stays active across both
  full and fast moves. `GameRecord.total_moves` (and `_OpeningGameLengths` /
  `game_length_mean`) counts every played decision, while
  `GameRecord.num_examples` (and replay / `replay_ratio` / `min_buffer_size` /
  target entropy & top-1 denominators) counts recorded full-search rows;
  `self_play_*/full_search_fraction` logs their ratio. At the default
  `playout_cap_full_prob = 1.0`, the coin flip is skipped completely (zero
  extra RNG draws, bit-identical to runs without the feature). Analysis and
  logging tools (`g1889_selfplay_log.strict_config`,
  `g1889_deviation.continuation_config`, `train/strategy_data.py`) force
  `playout_cap_full_prob = 1.0`.
- **Outcome/A0GB blend and optional TD($\lambda$) trajectory targets.**
  `compute_epoch_config` gives `value_blend_alpha = 0` before zero-indexed
  epoch `value_blend_start_epoch` (10), rising linearly to `value_blend_final`
  (default 1) at `value_blend_end_epoch` (200). Targets are
  `alpha * A0GB + (1 - alpha) * outcome_target`, frozen per replay row.
  Without an `EpochConfig`, they are pure A0GB. The v2 config ramps over epochs
  100-300; the v3 config over 10-200. When `td_lambda < 1.0` (ramped linearly
  from `td_lambda_initial` to `td_lambda_final` over
  `td_lambda_start_epoch..td_lambda_end_epoch`, both defaulting to `1.0` and
  logged as `schedule/td_lambda` when non-default), `outcome_target` at step
  `t` is the backward TD($\lambda$) return with $\gamma = 1.0$ (zero time
  discounting): `G[T - 1] = terminal_values` and
  `G[t] = (1 - lam) * V_root(s_{t+1}) + lam * G[t + 1]`, where `V_root(s_k) =
  root.value_sum / root.visit_count` is recorded on every searched decision
  (both full and fast moves under playout cap randomization). Weights sum to
  `1.0` at every step, preserving zero-sum targets, and `td_lambda = 1.0`
  recovers exact `terminal_values`.
- **Blended terminal reward.** `compute_terminal_values` (`mcts/evaluator.py`)
  returns `terminal_blend * rank + (1 - terminal_blend) * margin`, default
  0.75. Rank spaces +1..-1 evenly with averaged ties. Margin is
  `n/(n-1) * (nw - mean) / max_nw`. In-tree terminal nodes use the same reward.
  Evaluators default to 0.5, so pass `config.terminal_blend`.
- **Optional soft rank and calibrated margin.** With `terminal_rank_tau` > 0
  (default 0; 1889-v1's config sets 0.05), the rank term is each player's mean
  over opponents of `tanh((nw - opponent_nw) / (tau * mean_nw))`. It equals the
  hard rank once every gap is several `tau` wide and keeps its tie values, but
  a near-tie no longer swings the target by a whole place. With
  `terminal_margin_scale` > 0 (default 0), the margin term replaces the legacy
  `n/(n-1) * (nw - mean) / max_nw` with `tanh((nw - mean) / (scale * mean))`,
  zero-centered and rescaled only if `max(|m|) > 1` so it stays strictly in
  `[-1, 1]`. Both are for games whose final net worths bunch, as 1889's do
  ([`1889/v1-review.md`](../1889/v1-review.md) §3). Evaluators default to 0, so
  pass `config.terminal_rank_tau` and `config.terminal_margin_scale` beside the
  blend.
- **Epoch schedules.** `c_puct` anneals linearly from 3.5 to 2.5 over
  `c_puct_anneal_epochs` (20). Paths without an `EpochConfig` use
  `c_puct_final`. If all four `mcts_sims_*`/`mcts_ramp_*` fields are set, the
  simulation count also ramps; both active configs set them.

## Replay and training (`train/replay_buffer.py`, `train/trainer.py`, `train/main.py`)

- **Mixed player counts, one model.** `num_players: 0` with `min_players` and
  `max_players` (3-5 in both active configs) pads states, tokens, and values to
  `effective_max_players`. `build_epoch_player_count_schedule` splits games
  evenly by count, giving the remainder to the lowest. Value MSE ignores padded
  player slots.
- **Replay stores raw state.** Rows hold compact int16 state, dense masks and
  targets, and padded values. Tokens and relation inputs, or a packed layout's
  vectors, are rebuilt with the current extractors when sampled, so extractor
  changes also affect old rows, and a buffer trains a model of any layout.
- **Rows know their game.** Each row carries its game's serial id, flags, and
  final net worths in canonical order (-1 past the game's players). One
  `add_stacked` call is one game and takes the buffer's next id, so ids never
  decrease in write order. Flag bit 0 marks a game started from a supplied
  position (`play_game`'s `start_row`). Rows saved before these columns load as
  unknown: id -1, flags 0, net worths -1.
- **Optional epoch window.** The main loop calls `begin_epoch` and the buffer
  records each epoch's first game id. With `buffer_epochs` N > 0, sampling
  draws only from the rows of the newest N epochs that still hold rows: the
  ring's newest run of rows. The `min_buffer_size` check and
  `buffer/priority_*` see that window too. `buffer_capacity` is then only the
  memory cap; a window that outgrows it loses its oldest rows, with a warning
  once an epoch. Rows older than the record, as in a buffer saved without it,
  count as one epoch. With N = 0 (default), sampling is over the whole buffer.
- **Optional prioritized replay.** Each row stores KL(policy target ||
  unnoised prior) from self-play (`kl_to_prior`). With
  `replay_priority_fraction` f > 0, `round(f * batch_size)` rows per batch
  are drawn with replacement in proportion to `KL ** replay_priority_exponent`
  and the rest uniformly; rows saved without a priority count as average. The
  policy gradient uses the batch as drawn. Value loss and all reported
  training metrics weight rows by `uniform / mixture` probability, so they
  estimate uniform values; `policy_kl_sampled` is the unweighted KL actually
  trained on. `buffer/priority_*` scalars track the sampling skew. With
  f = 0 (default), sampling is uniform without replacement.
- **Synchronous generations.** Each epoch plays `games_per_epoch` games with
  frozen weights, trains, then syncs eval servers. Training waits for
  `min_buffer_size`, then runs `training_steps_per_epoch * len(buffer) /
  buffer_capacity` steps (`_scaled_training_steps`). Early epochs therefore
  train only briefly. With `buffer_epochs`, the fraction is instead the
  window's epochs over `buffer_epochs`.
- **Optional steps from a replay ratio.** With `replay_ratio` r > 0 (default
  0; it needs `buffer_epochs`), `training_steps_per_epoch` is unused. An epoch
  trains `r * its rows / batch_size` steps, times the same window fraction
  (`_epoch_training_steps`), so a row is drawn about r times over the
  `buffer_epochs` epochs it is sampled from, in the first epochs as later. The
  epoch's rows are those of its games still in the buffer, with any a graceful
  shutdown left it before a resume.
- **LR schedule in steps, or in epochs.** Warmup plus cosine decay to `lr_min` spans
  `lr_decay_end_epoch * training_steps_per_epoch` optimizer steps. Because of
  step scaling, `lr_min` arrives after that epoch. With `replay_ratio`, steps
  vary by epoch and the schedule reads progress in epochs instead: the epoch's
  index plus the share of its steps done (`Trainer.begin_epoch`). It is the
  same curve, the step schedule's value had every epoch the current one's
  steps, so the two agree at constant steps. `lr_min` then arrives at
  `lr_decay_end_epoch`, and an epoch that trains nothing still counts. The
  capacity probe and `cloud/profile_1889.py` train without epochs, so they
  set `replay_ratio` to 0 and keep the step schedule.
- **Optimizer and loss.** The default `"muon"` puts 2-D hidden-layer weights
  on `torch.optim.Muon` (`match_rms_adamw`) and other parameters on an
  auxiliary AdamW. Layers listed by the model's `input_output_layers()`
  (raw-feature input projections and final head Linears) stay on AdamW with
  decay; policy-head hidden layers remain on Muon. Both active configs use `"adamw"`. Weight decay skips Embedding,
  LayerNorm, and RMSNorm modules; `bias`; `*embeds`; `relation_bias_mult`;
  `relation_gains`; and `phase_mod.weight`. With `value_head_lr_scale != 1.0`
  (default 1.0), `value_head` parameters split into their own param group(s) at
  `learning_rate * value_head_lr_scale` (preserving decay/no-decay and
  Muon/aux-AdamW splits), scaled proportionally by `LambdaLR`. Policy
  cross-entropy uses masked logits and sharpened targets, and value loss is
  masked MSE. With `aux_nw_loss_weight > 0` (default 0.0), 1889-v2 builds a
  training-only `aux_nw_head` predicting normalized zero-sum net-worth margins
  directly from replay's `net_worths` (`train/aux_nw_loss`,
  `epoch/aux_nw_loss_avg`, `heldout/aux_nw_mse`); inference keeps
  `compute_aux_nw = False` and `forward(inputs, legal_mask)` always returns the
  2-tuple `(policy_logits, values)`. The multi-process trainer runs fp32
  without compilation.
- **Gradient norm.** `epoch/grad_norm_avg` and `_max` are the total norm
  before `grad_clip`, and `epoch/grad_clipped_share` the share of steps clipped.
- **Optional held-out loss.** With `heldout_rows` n > 0 (default 0; 1889-v1's
  design sets 32,768), each epoch, once self-play has added its games and
  before it trains, n of its rows (all, if fewer) are drawn uniformly without
  replacement: rows no step has trained on. The graceful shutdown's training
  draws them too; an epoch it leaves untrained draws them when replayed. The
  draw is seeded by `seed` and the epoch, apart from the run's generator, so
  training and games are the same with it or without. `Trainer.score_batches`
  scores the rows with the current weights by the training loss's own input
  path and functions, in eval mode under `no_grad`, with no update and no
  importance weights; the capacity probe scores its held-out rows the same
  way. `heldout/value_mse` and `heldout/policy_kl` (cross-entropy minus target
  entropy) cover the sample. The `_opening` suffix covers games played from
  the opening, `_q1` to `_q4` their rows by quarter of the game (a row's place
  among its game's rows in the buffer), and `_<phase>` by decision phase, also
  opening games only; `_started` covers games started from a position.
  `heldout/rows` and `heldout/rows_started` count rows, and
  `heldout/value_mse_over_training` divides by the epoch's mean training value
  loss.

## Inference IPC (`train/eval_server.py`)

- **Wire format.** Workers write fp16 tokens, uint8 legal masks over the
  policy's `unified_dim` slots, and uint8 relation records
  (`game.max_relation_edges`, 4). Each record is
  `(relation_id, query, key, value)`. A packed layout's workers write one fp16
  vector a state (`ModelInputSpec.input_size`) and the mask, and no records.
  Workers set a lock-free bitmap bit. The server masks and softmaxes on GPU
  and returns dense fp32 priors plus canonical values. Workers gather legal
  slots through the policy's `build_action_lut()` and run no torch ops on the
  hot path. `SharedEvalBuffers` carries the policy layout to the server, never
  the `Game`: each process builds its own.
- **Three relation formats, per layout.** `Game.relation_format_of(layout)`
  sets what replay, the trainer, `NNEvaluator`, the eval server, and the
  compile warmups send: a token layout's `Game.relation_format`, or `"none"`
  for one of the game's `packed_layouts`. For RSS (`"dense"`), model `forward`
  accepts dense planes (trainer, `NNEvaluator`) or sparse records (eval
  server). It scatters sparse records straight into the per-head attention
  bias; the server never builds dense planes. V2 reads its original 10 binary
  relations, while v3 reads all relations and scales edges by value. For 1889's
  token layouts 1 and 2 (`"flat"`; v0 and v1), all of them send flat `(N, 5)`
  int16 records: the caller flattens the padded wire records on the CPU
  (`flatten_relation_records`). The eval server flattens them as it gathers
  them, straight from shared memory into its pinned flat buffer
  (`mcts_core.gather_flat_relations`, in the gather stage), and reads each
  state's records only up to its first value-0 record: the extraction writes
  real records, all valued above 0, then a zero tail, so it gives the same
  rows without reading or copying the padding. N is a dynamic dimension in
  both batch-shape modes. A dynamic launch ships its real records; a bucketed
  one rounds them up with value-0 rows to B × K, K a power of two from 256 to
  4,096, the small set of shapes CUDA graphs need. 1889's v0 and v1 also
  accept dense planes, for tests. Keep each model's formats in parity. 1889's
  layout 3 (`"none"`; v2) is packed: `forward(inputs, legal_mask)`, with the
  pair facts that were relations inside the vector (token-data-1889.md,
  "Layout 3"). The server gathers each state's vector and mask and nothing
  else: no flatten, no filler, and a bucketed launch's shape is its batch
  alone, B a power of two, its padding rows zero. Its extraction releases the
  GIL, as the token layouts' does, except to fill the choices of the few
  decisions that still go through the driver (token-data-1889.md, "Layout 3").
- **Precision and weights.** Eval servers keep autocast (`eval_dtype`) open
  with `cache_enabled=False`, because same-device servers share trainer
  parameters through CUDA IPC. Without autocast (no `eval_dtype`, or a CPU
  server) the server upcasts a token model's fp16 wire to fp32 on the device.
  A packed model casts its input to fp32 itself, so its device buffer stays
  fp16 in every mode, and its warmup traces fp16 inputs. After training,
  same-device CUDA servers synchronize on the trainer's CUDA stream (observing
  in-place optimizer updates via CUDA IPC), while cross-device and CPU
  replicas reload a CPU snapshot (`_sync_eval_servers`). `bucketed`
  mode pads launches to powers of 2.
- **Launch and stage tags.** `eval_server/` gives each epoch's real and
  launched (padded) rows, launches by launched size, and the serve loop's time
  by stage (`profile_stats.STAGES`); GPU work it doesn't wait on is uncounted.

## Tournaments (`train/tournament.py`)

- **Moves.** Each decision is a fresh search (seats are different models, so
  no subtree reuse) with the checkpoint's root noise, which
  `--no-dirichlet-noise` turns off, and plays the most-visited action.
  `--sample-moves N` samples a game's first N decisions in proportion to
  visits instead, as self-play's `start_explore_moves` does for started games,
  so near-deterministic models play distinct games.
- **Seats.** Seat 0 is the player who acts first (1889's seed picks it). A
  1889 schedule is seat-balanced in rounds. RSS keeps its original schedule,
  which is not: with fewer models than seats, the first models always take
  the extra seats.
- **Rules.** Each checkpoint searches with its own model's input spec and
  terminal value settings, and under the engine rules it was trained with. RSS
  checkpoints may differ in any of them (`games/rss_tournament.py`), 1889 ones
  only in `auction_no_self_raise`, `auction_no_stalling`, `auction_minimum_bids`,
  `auction_pass_limit`, `train_price_keep_one`, and `no_voluntary_bankruptcy` (`games/g1889_tournament.py`): the game drops a move
  only if every checkpoint was trained without it, and no search expects a move
  its own checkpoint can't make.

## Operations (`train/main.py`)

- **Shutdown.** `q` + Enter (TTY only) drains in-flight games into replay,
  waiting up to 120 s for them (`_drain_workers`); a game still in play then
  is dropped.
  If the epoch quota and `min_buffer_size` are met, it trains first. It then
  saves a checkpoint and replay. Ctrl-C exits without saving; workers ignore
  SIGINT.
- **Resume.** Config is the checkpoint's, overridden by `--config` JSON, then
  CLI flags; RNG state is restored. An override that changes the game is an
  error. Replay loads from the single, overwritten
  `<checkpoint_dir>/replay_buffer/`, even when resuming an older checkpoint.
  A buffer saved at another capacity keeps its newest rows that fit, in order,
  priorities and game columns included. The epoch record is saved with the
  buffer: resuming into a partly played epoch adds its new games to that
  epoch, and any other resume begins a new one. Another game's buffer, or a player-range or shape mismatch,
  skips it with only a warning. Checkpoints and buffers without a game are
  RSS's. A changed `training_steps_per_epoch` moves the LR schedule's span from
  the restored step: the scheduler keeps its step, and this run's lambda. With
  `replay_ratio` the rate depends only on the epoch and the share of its steps
  done, so a resume continues it exactly, and turning `replay_ratio` on at a
  resume moves the rate to that epoch's. The checkpoint stores the game
  lengths `temp_anneal_*_pcts` read, as of its epoch, so a resumed epoch, or
  one replayed after a shutdown, plays in the windows it would have. A
  replayed epoch's own lengths, which set the next epoch's windows, and its
  `self_play_*` scalars cover the games played after the resume alone. A
  checkpoint saved without them falls back to static `temp_anneal` windows (or
  plays at `temp_initial` when those windows are `(0, 0)`). An
  epoch's start positions follow from `seed`, the epoch, and the file, not
  from the restored RNG state, so a resumed epoch draws the starts it would
  have. An epoch replayed after a shutdown draws them again for the same
  games, under new game seeds, beside any of its games the shutdown left in
  the buffer.
- **Model selection.** `model_path` selects the implementation; every config
  that builds a model names one (no default). A module that defines
  `build_model(config, spec)` builds its own model for any game; any other is
  an RSS transformer. Every module declares `INPUT_LAYOUT_VERSION`, which sets
  token width for every consumer (`get_model_input_spec`). A module whose
  input is packed also defines `packed_input_size(max_players)`, which must be
  its game's layout's (`input_spec_for`), or the spec refuses it.
  `phase_conditioning`, `d_proj`, and `price_slot_fourier_bands` are v2-only,
  `relation_input_mixing` is v3-only, and `zero_sum_values` is v3's and 1889's.
  Engine flags `v3_behavior` and `acq_same_president` are independent of the model (see `README.md`).

## PPO (`train/ppo/`)

`python -m train.ppo` trains 1889 without search or replay. Its settings are the
`"ppo"` section of the config (`PPOConfig`); the evidence for them is in
[`1889/v3-design.md`](../1889/v3-design.md). Where it departs from textbook PPO:

- **Every seat learns.** All players in all games play the current weights,
  sampling from the raw policy at temperature 1. The exceptions are the seats of
  other networks and those with a drawn personality.
- **Opponents** (`opponents`, `train/ppo/opponents.py`). In `opponent_share` of the
  environments one seat a game, drawn at random, learns, and `opponents` play the others.
  With `opponent_draw: "game"` one of them, drawn by weight, has all these seats. With
  `"seat"` each seat draws its own, and the path `"self"` stands for the network being
  trained, which learns there too; in a share `opponent_alike` of these games the first draw
  has all the other seats, as with `"game"`. An entry is (checkpoint path, weight), or (path, weight,
  personality) or (path, weight, personality, chance) for a network that always plays under
  that rule, such as a specialist trained by `own_personality`. The checkpoints play at a
  temperature from `opponent_temperature`, drawn with each opponent: one a game with `"game"`,
  one a seat with `"seat"`. They move under their own training's limits as well as the run's
  (`games/g1889_tournament.py`, `SEAT_OPTIONS`). Their decisions don't train the policy or
  count in the KL; the critic learns from all. In the games that seat a checkpoint,
  `games/result_against_opponents` is the learning seats' mean result, 0 being even, and
  `games/opponent_<k>_result` that of the k-th checkpoint's, in the order of `opponents`
  without `"self"`. The other game statistics leave out these games, and only these.
- **Seats are drawn in the workers** as a game starts (`train/ppo/vec_env.py`,
  `_Worker.seat`), so rules and limits hold from its first decision. Each environment
  draws them from a random stream of its own, which changes no start.
- **Personalities** (`personalities`, `games/g1889_personalities.py`). Networks that
  meet only copies of themselves lose strength against others. So each seat but one,
  drawn at random, has a personality with the chance `personality_share`: in the games
  without `opponents`, and with `opponent_draw: "seat"` in the others too, where the one
  is the seat that learns and an opponent's own personality comes first. The network at
  the seat, usually the current one, plays it, but at some decisions a rule, not told to
  the networks, takes legal moves away, and the network chooses among the rest. An entry
  is (name, weight) or (name, weight, chance); the chance that the rule acts is drawn
  once for each company in each stock or operating round, or as noted:
  - `floater` (1, drawn once a game): in the auction, makes no bid that could leave it
    less than the ¥325 to float a company alone, counting those it leads; then starts a
    company drawn at random and buys its shares until it floats. From then on it has no
    personality. The engine can still make it buy a private (`auction_pass_payout_cap`).
  - `loyal` (1): makes no sale in a stock round that costs it a presidency.
  - `payer` (1): pays out every dividend it can.
  - `withholder` (0.25): withholds it.
  - `dumper` (0.5): once a sale can leave another player president of its company,
    sells all it may.
  - `connector` (1): lays only track that brings Kouchi nearer, in lays, to the nearest
    of Saijou, Niihama, Ikeda, Kotohira, and Tokushima not yet joined to it, where a
    company of its can, and withholds while it could but for the ¥80.
  - `tweaker` (1, drawn once a game): values each private at what it has gone for lately
    plus an offset, drawn for each private and game in steps of ¥5 up to `tweaker_spread`
    either way. It bids and buys no higher, and while it can get a private with an offset
    above 0 for its value, without leading there, it neither passes nor drops out. With
    `auction_pass_limit` the engine can still make it buy the topmost.
  - `gobbler` (1, drawn once a game): collects privates. While it can get one for at most
    1 + `gobbler_premium` times its face value, without leading there, it does, at the least
    bid: one that another player leads if there is one, else as its network prefers.
    Otherwise it passes or drops out.
  - `second` (1): at every decision, with p1 and p2 its network's two highest
    probabilities, plays the second likeliest move with the chance (this one) × p2 / p1, if
    p2 is at least `second_floor`, and else samples as usual. The rule needs the network's
    output, so it is not in the workers but where moves are drawn
    (`learner.second_choices`, for matches too, with `VecEnv.second_chances`).

  The tweaker and the gobbler are only in games that start in the auction, and have no
  personality after it; in other games the seats drawn for them have none. "Lately" is the
  average price over the last `private_price_iterations` iterations, in auctions from the
  opening with as many players, of what the network being trained won at seats without a
  personality, so that tweakers don't follow each other. Where there is none, it is that of
  `private_prices`, by default the face value: in the games that a run starts with, in a run
  with an `own_personality`, and in a `VecEnv` outside of a run. Checkpoints keep these sales
  for a resumed run. `games/price_<private>` is an iteration's average, over all numbers of
  players, in every run.

  None of such a seat's decisions train the policy or count in the KL or in
  `games/withhold_probability`, but for a floater's, tweaker's, or gobbler's once its part is over. The critic
  learns from all of them. By personality in `personalities`, `games/<name>_result` is the
  seats' mean result, `_others_result` that of the seats without any in the same games, and
  `_acts` how often a game the rule acted. The other game statistics include these games.
- **A run with a personality of its own** (`own_personality`: (name) or (name, chance))
  trains a specialist: every seat that its network plays, in all games, has this
  personality, and its decisions train the policy, on the moves that the rule leaves. One
  left without a choice trains only the critic. It takes the place of `personalities`, whose
  metrics it has under its name. It can't be `second`, whose moves are not drawn from the
  policy that would learn from them. The run's matches (`eval_opponents`) play without the rule.
- **A run with a goal of its own** (`own_goal`: "first" or "not last") trains a specialist
  with another attitude to risk. The rank part of its results, `terminal_blend` of them,
  counts one place alone: +1 for the first and -1/(n - 1) for each of the others, or -1 for
  the last and +1/(n - 1). `terminal_rank_tau` softens it as it does the rank. The rest
  still follows net worth, so it plays on where its goal is decided. The statistics of its
  games are in these results; its matches count every place.
- **Advantages.** The critic predicts every player's terminal value. GAE runs
  over all decisions, whoever makes them, once for each player, without a
  discount; the policy trains on the actor's own. Advantages are normalized over
  the iteration's decisions that had a choice, and only those train the policy.
- **Row sampling.** An iteration trains once, on about `keep_fraction` of its
  decisions. A row's chance is proportional to the length of its policy gradient
  on the logits, |advantage| times that of log pi, between `keep_floor` and 1,
  and its loss is weighted by 1 / chance, so the expected gradient is all rows'.
  With `value_targets: "final"` the critic has rows of its own, so decisions that
  can't train the policy, such as the opponents' and personalities', have no chance.
- **Learning rate.** No schedule: a warmup, then a factor that is multiplied by
  `lr_scale_up` after an iteration whose KL ended below `target_kl` / `target_kl_band`
  and divided by `lr_scale_down` above `target_kl` × `target_kl_band`, within
  `lr_scale_range`. `1889-v3.json` lets it only lower the rate: at up to 3 times,
  one of three runs from random weights got stuck. The KL is measured in the pass's
  last quarter, over moves whose log-probability was above `kl_min_log_prob`.
- **Averaged weights.** Checkpoints' `model_state_dict` and the matches use a
  moving average over iterations. The trained weights are in `trainer_state`.
- **Losses.** The value loss is the mean squared error on the GAE targets, over
  the players in the game, unclipped. With `value_targets: "final"` it is on the
  games' results instead: `final_share` of the decisions wait in GPU memory until
  their games end, and only they train the critic. `final_from` has the run's first
  iterations use the GAE targets, as final results slow a start from random weights.
  The entropy bonus is constant. `withhold_floor` adds a loss on each dividend
  whose chance of withholding is below it: withholding loses on average, so the
  policy otherwise drops it, and the cases where it pays go with it.
  `certainty_cap` does the same for every legal move: a loss on each whose chance
  is below an equal share of 1 in `certainty_cap` (with four moves and a cap of
  100, 1 in 300), which, unlike the entropy bonus, doesn't fade as the chance goes to zero.
  Each loss is ln(floor / chance), times `withhold_floor_weight` or `certainty_cap_weight`.
- **Blocked moves** (`block_move_chance`, `block_company_chance`), so that the network also
  tries, and trains on, what it has all but ruled out. With the first's chance, a decision
  of a seat that learns has its likeliest move blocked. With the second's, a stock round has
  a company, drawn from those not started yet, that nobody may start in it. A seat that
  learns still sees the move as legal; if it draws it, it draws again from the rest. Such a
  forced move (`Rollout.forced`) trains as if the blocked one were illegal: the policy's choice
  among the rest, by its chance among them. It doesn't make the rest as a whole likelier or
  less likely against the blocked move. Trained by its chance among all moves, it did the
  latter: forced moves are mostly worse, and come far more often than the policy plays them,
  so the policy's entropy on the same positions fell by 15% in 60 iterations. What a forced
  move led to doesn't count for the decisions before it: their GAE ends at the critic's value
  of the position it was made in. The critic skips the forced decisions themselves, but the final
  results it learns from (`value_targets`) include what they led to. The other seats just
  lose the closed company's start, unless it is their only move. `ppo/forced_share` is the
  forced moves' share of the decisions that train the policy, `ppo/forced_better` how often
  one's advantage is above 0, and `ppo/forced_advantage` its mean, in units of the result.
- **The pull** (`anchor`, `anchor_weight`). A checkpoint, such as one that imitates people,
  can draw the policy towards its own: the loss has `anchor_weight` times the KL from the
  policy to the anchor's, over the same decisions as the entropy bonus. The anchor's
  log-probabilities count as at least `anchor_min_log_prob`, so that no move costs without
  limit. `ppo/anchor_kl` is that KL, before the weight.
- **Overflow.** With fp16, a step whose gradient is not finite is skipped for
  both optimizers (`ppo/skipped_steps`).
- **Games run on** from one iteration to the next: a rollout stops them anywhere,
  and bootstraps from the critic. A resume starts new games, so its first few
  iterations see more early decisions than usual. It restores weights, optimizers,
  and counts, but not the RNG state.
- **Start positions** only have to offer a move under the run's engine options,
  which may differ from those their file was made under. The random ones are
  `utils_18xx/g1889_random_starts.py`'s.
- **Matches** (`train/ppo/match.py`) play two seats against two at 4 players with
  no search at temperature 0.5. Each side keeps to the moves it was trained with.
  Every position is played with all six seatings, so leads cancel out.
  `--a-seats 1` seats one model alone among three of the other.
  The human positions come from 17 of the 33 four-player human games, which training starts no games from
  (`split_games` in `utils_18xx/g1889_start_positions.py`).
- **Speed.** On NVIDIA (`compile`) the networks run through `torch.compile`,
  each at one batch size: an opponent's rows are filled up to a fixed number, by its
  share of the seats, and any beyond it make another batch. Muon's steps are batched by
  matrix shape. Both give the plain code's results up to rounding, and checkpoints are the
  same. ROCm runs the plain code. Networks of one architecture and batch size share their
  compiled code; past `recompile_limit` such pairs (`train/gpu/nvidia.py`), the
  rest run uncompiled.
- **Watchdog.** Startup, an iteration, an evaluation, or an exit longer than
  `stall_minutes` prints every thread's traceback and exits with status 1.
- **Checkpoints** are numbered by epoch. A run refuses to start, or to resume an
  older checkpoint, beside later ones, which `--resume latest` would prefer.
  Settings such as the weight decay are the config's, not the checkpoint's.

### Copying a network (`train/ppo/distill.py`)

`python -m train.ppo.distill` trains a network of random weights, the student, to
answer as a strong one does, the teacher. A PPO run with other inputs or another
size can then start from it by `--init`, under the same config. `--help` lists the
options.

- **Games** are the config's: its rules, starts, `opponents`, and personalities. The teacher plays
  the learning seats at temperature 1. From `--student-from` on, the student plays
  them in every second rollout, so that it is also taught in the positions its own
  mistakes lead to. Games run on from rollout to rollout, so from then on both play
  parts of every game. Every decision trains, once, the opponents' too; where a
  personality limits the moves, on the teacher's preference among those left.
- **Targets.** The KL from the teacher's policy to the student's, over the decisions
  with a choice, plus `value_loss_weight` times the squared error to the teacher's
  values. They are the teacher's own but in one place: with `certainty_cap`, its
  policy is first raised to the cap's floors, and the moves above them pay for it, the
  favorite nearly all. Otherwise the student would copy moves the teacher has all but
  ruled out.
- **A teacher trained under other options** still judges the moves of the student's
  games, some of which it may never have been offered, and by its own training's
  reward. The start prints where the two differ.
- **Optional inputs.** The run stops if a group of them that either network reads
  (`dividend_record`, `track_offers`, `planning_inputs`, `lay_distances`) is zero in
  the whole first rollout, and else prints how many of its slots are filled.
- **Learning rate and end.** The rate is held while the KL on decisions not yet
  trained on keeps falling, then cut a few times, and then the run ends (`Rate`).
- **Reports.** Each iteration first measures the student on some of the new rollout's
  decisions, before it trains on them, under `distill/teacher_games/` or
  `distill/student_games/` by who played the rollout.
- **Checkpoints** hold averaged weights, as PPO's do, and are numbered by iteration.
  The matches against the teacher are the trainer's evaluation.
