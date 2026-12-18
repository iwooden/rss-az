# Gemini Clean-Room Codebase Review (`az-1889`)

This document tracks findings from a 4-pass clean-room ML/RL review of the codebase, focusing on **Shikoku 1889 training strength and compute efficiency**, benchmarked against the proven **Rolling Stock Stars v3** setup ([`train_configs/v3-10-01-26.json`](train_configs/v3-10-01-26.json)).

* **Clean-room status:** Passes 1–3 are conducted strictly from code, configs, and runtime data without reading [`1889/`](1889/) design/review docs, to avoid anchoring bias. Pass 4 cross-checks findings against empirical logs/checkpoints and compares conclusions with the existing `1889/` docs.
* **Legend:**
  * `[BUG]` — Concrete mathematical or implementation defect.
  * `[RL]` — Algorithmic / hyperparameter / training-signal issue.
  * `[PERF]` — Compute / throughput / memory bottleneck.
  * Scope: **Both** (affects RSS v3 and 1889) vs. **1889** (specific to 1889 configs, game structure, or code).

---

## Pass 1: Shared AlphaZero Pipeline (`mcts/`, `train/`, `games/`)

### Baseline Calibration: Proven RSS v3 (`v3-10-01-26.json`) vs. `1889-v1/v2.json`

Mature RSS games settle around **400 / 500 / 600 decisions** for 3 / 4 / 5 players (~250k–300k rows/epoch for 500 games) — very close to 1889's ~500–570 decisions/game (~250k rows/epoch). RSS v3 succeeded with `muon`, `zero_sum_values: true`, `buffer_capacity: 750k` (~3 epochs / ~1,500 games), `~1.0x` replay ratio, `replay_priority_fraction: 0.5`, `forced_playouts_k: 2.0`, `policy_target_pruning: "raw_prior"`, `temp_final: 0.5`, and `mcts_sims_start: 800`.

This cleanly separates:
1. **Direct deltas in `1889-v1/v2.json` vs. proven RSS v3:**
   * `value_blend_final`: `0.7` (RSS v3) → **`0.3`** (1889 v1/v2)
   * `value_loss_weight`: `1.0` (RSS v3) → **`0.25`** (1889 v1/v2)
   * Temperature anneal window: `15%–33%` of mature game (`[60..120]`–`[100..200]` in RSS v3) → **`30%–60%`** (`temp_anneal_*_pcts`) + 100% `T = 1.0` on Epoch 0
   * `human_start_fraction = 0.25` + `start_explore_moves = 20` (1889 only)
   * `terminal_rank_tau = 0.05` (1889 v1/v2) vs. `0.0` (RSS v3)
2. **Universal pipeline bugs/inefficiencies** that RSS v3 succeeded *despite*, but which hit 1889 harder due to its deterministic opening, irreversible early capital decisions, consecutive same-player operating plies (4–20 plies), tight final net-worth clustering, and sudden mid-game bankruptcies.

---

### Tier 1 — High-Impact ML/RL Bugs & Findings

- [x] **P1-1 `[BUG]` `[Both]` Asymmetric in-flight visit increments create a "virtual WIN" on negative-Q branches**
  * **Where:** [`mcts/search.py:681`](mcts/search.py#L681), [`mcts/mcts_core.pyx:168-174`](mcts/mcts_core.pyx#L168-L174)
  * **Issue:** `_increment_visits` increments `visit_counts` along all ancestor edges at selection time while leaving ancestor `value_sums` untouched (only the bottom leaf edge `path[-1]` is locked to `-inf`). While this reduces the exploration term $U \propto 1/(1 + N + k)$ as intended, it also evaluates $Q_{\text{in-flight}} = W / (N + k) = Q_{\text{true}} \cdot \frac{N}{N + k}$. For $Q_{\text{true}} < 0$ (~50%+ of all player-states in a zero-sum 3–5p game), dividing by $N + k$ pushes $Q$ **upward toward 0** (e.g., $Q = -0.60, N = 1 \to -0.30$ with 1 in-flight leaf), attracting subsequent batch leaves *into* losing branches instead of repelling them.
  * **Recommended fix:** Track `in_flight` counts separately (or apply symmetric virtual loss):
    1. *Pure visit-count repulsion (matches current intent cleanly):* compute $Q = W / N_{\text{completed}}$ (zero Q distortion for both positive and negative Q) while using $N_{\text{completed}} + N_{\text{in\_flight}}$ only in the PUCT exploration denominator (and parent $\sqrt{N}$).
    2. *Standard symmetric virtual loss (stronger diversification at high $N$):* subtract a small fixed `v_loss` (e.g., `0.5` or `1.0`) from `value_sums[a, :]` on selection and add it back on backup.

- [x] **P1-2 `[BUG]` `[Both, worse in 1889]` `forced_playouts_k = 2.0` forces unvisited (`vc == 0`) actions + action sampling uses unpruned counts**
  * **Where:** [`mcts/mcts_core.pyx:179-186`](mcts/mcts_core.pyx#L179-L186), [`train/self_play.py:457-486`](train/self_play.py#L457-L486)
  * **Issue:** Unlike KataGo (which only forces actions with $N(c) \ge 1$), `vc * vc < forced_scale * priors[i]` does not exclude `vc == 0`. Because Dirichlet noise makes every legal prior $> 0$, **100% of legal actions** are forced to receive visits (~10–30% of root budget on wide phases like `TRACK`/`STOCK`). Worse, `self_play.py:486` samples played moves from **unpruned** `root.visit_counts`. In `1889-v1/v2`, `T = 1.0` stays active through **30% of the game** (2× longer than RSS v3's ~15%) — covering the entire deterministic Auction, SR1, OR1, and SR2 — directly playing forced-playout garbage moves on irreversible opening decisions.
  * **Recommended fix:** Add `and vc > 0` to the forced-playout condition (matching KataGo), and either sample actions from pruned `target_counts` or shorten the `T = 1.0` window (and consider lowering `temp_final` below `0.5` for 1889).

- [x] **P1-3 `[BUG]` `[1889]` Epoch 0 runs 100% of every game at `T = 1.0`** *(fixed `_active_temp_anneal_window` to fall back to static `temp_anneal_starts`/`ends` when configured, opting out via `(0, 0)`)*
  * **Where:** [`train/config.py:850-858`](train/config.py#L850-L858), [`train/self_play.py:134-140`](train/self_play.py#L134-L140)
  * **Issue:** When `temp_anneal_*_pcts` are configured, `game_lengths` is `{}` on epoch 0, so `temp_anneal_windows({})` returns `{}` (not `None`), bypassing fallback to `temp_anneal_starts`/`ends` and playing all ~650–850 moves at `T = 1.0`.
  * **Recommended fix:** Fall back to `config.temp_anneal_window(num_players)` whenever `num_players not in windows`.

- [x] **P1-4 `[RL]` `[1889]` `value_loss_weight = 0.25` does NOT slow `value_head` overfitting — it starves the shared trunk 4×** *(added `value_head_lr_scale` for Muon & AdamW plus opt-in training-only auxiliary dense net-worth margin head `aux_nw_loss_weight` using existing `replay_buffer.net_worths`)*
  * **Where:** [`train/trainer.py:290-320, 617-636`](train/trainer.py#L617-L636), [`train_configs/1889-v2.json:83`](train_configs/1889-v2.json#L83)
  * **Issue:** `value_head[0]` is on Muon (spectral-norm scale-invariant) and `value_head[2]` is on AdamW (adaptive scale-invariant). Multiplying `value_loss` by `0.25` cancels out completely inside `value_head` (same step size, same overfitting rate), while shrinking value gradients into the shared trunk by 4× (on top of `1/n_players` averaging in `trainer.py:621-625`).
  * **Recommended fix:** Restore `value_loss_weight` (or regularize `value_head` via lower head LR / higher weight decay / better value targets rather than a loss scalar that cancels in the head).

- [x] **P1-5 `[RL]` `[1889]` Heavy outcome anchoring (`value_blend_final = 0.3`) + high endgame noise (`temp_final = 0.5`) with no TD($\lambda$)** *(added backward TD($\lambda$) trajectory returns with $\gamma = 1.0$ integrating full + fast playout cap moves; annealed via `td_lambda_*`, default `1.0` = bit-exact)*
  * **Where:** [`train/self_play.py:477, 570-580`](train/self_play.py#L570-L580), [`train_configs/1889-v2.json:38, 80`](train_configs/1889-v2.json#L80)
  * **Issue:** RSS v3 ramps A0GB blend to `0.7` (RSS v2 to `1.0`), whereas `1889-v1/v2` caps it at `0.3` — leaving 70–100% of every value target as raw terminal outcome across ~550 plies of noisy (`T = 1.0 -> 0.5`, unpruned) trajectories, with no intermediate bootstrapping (e.g. TD($\lambda$)) between the ~5-ply A0GB leaf and the end of the game.
  * **Recommended fix:** Reduce late-game sampling noise (pruned counts / lower `temp_final`), and evaluate TD($\lambda$) or higher A0GB blending once value accuracy improves.

- [x] **P1-6 `[RL]` `[Both]` Uncapped `"raw_prior"` policy target pruning suppresses legitimate search discoveries** *(regression-tested in Unit B1; enabled KataGo `"forced"` pruning in `1889-v2b.json`)*
  * **Where:** [`mcts/search.py:894-984`](mcts/search.py#L894-L984)
  * **Issue:** `"raw_prior"` mode calls `prune_root_visits(..., max_removed=None)` against unnoised `raw_priors`. If MCTS discovers a strong runner-up move that the NN initially gave low prior (e.g. `raw_prior = 0.01`, `200` visits, `Q` just below best), ~196 of those 200 real visits are deleted (or zeroed out), creating confirmation bias unless the alternative overtakes #1.
  * **Recommended fix:** Switch to KataGo's `"forced"` pruning (`max_removed = sqrt(k * P_noised * N)`), which removes only forced-playout excess while preserving genuine search discoveries.

- [x] **P1-7 `[RL]` `[Both, worse in 1889]` Search depth starvation: unreduced frozen FPU + `virtual_backup` consuming `num_sims`** *(added KataGo-style `fpu_reduction` / `fpu_reduction_root`, `min_real_sims_fraction` real-simulation floor on reused roots, and dynamic `StatePool` growth; all default `0.0`)*
  * **Where:** [`mcts/mcts_core.pyx:796-801`](mcts/mcts_core.pyx#L796-L801), [`mcts/search.py:600, 1084-1088`](mcts/search.py#L600)
  * **Issue:** (a) Unvisited actions initialize to static `V_NN(parent)` (`fpu_reduction = 0`), spraying visits across wide 1889 phases (`TRACK`, `STOCK`) whenever $Q$ dips below $V_{\text{NN}}$ and compounding max-bias across 4–20 consecutive same-player plies. (b) On reused roots, every `DESCEND_VIRTUAL_BACKUP` counts against `num_sims` (`search.py:600`); after a dominant narrow phase (`DIVIDEND`), forced playouts + virtual backups can consume the entire next move's budget with **zero** new real simulations descending the PV.
  * **Recommended fix:** Add KataGo-style FPU reduction (`fpu_reduction ~ 0.15–0.25` scaled by $\sqrt{\sum_{\text{visited}} P}$, relative to live parent Q), and guarantee a minimum number of real (non-virtual) simulations on reused roots (or don't charge virtual backups to `num_sims`).

- [x] **P1-8 `[RL]` `[1889]` `human_starts.npz` severe 5p reuse, move-0 contamination & destructive `start_explore_moves = 20`** *(added `--min-index`/`--skip-auction` to start-position builder, source-game-balanced sampling using `source_game`, and per-player-count `human_start_fractions`; `start_explore_moves` + rebuilt `.npz` go in Unit B6)*
  * **Where:** [`games/g1889_starts.py`](games/g1889_starts.py), [`utils_18xx/g1889_start_positions.py:204-216`](utils_18xx/g1889_start_positions.py#L204-L216), [`train/self_play.py:363, 482-485`](train/self_play.py#L482-L485)
  * **Issue:** (a) 5p has only **7 source games** (3,330 rows) supplying ~42 started games/epoch (~6× reuse per source game *per epoch*). (b) 87 rows have `decision_index == 0` (move 0 of the auction, mislabeled as `FLAG_FROM_POSITION`). (c) `start_explore_moves = 20` forces `T = 1.0` on unpruned counts for 20 moves even when dropped into late-game Phase 6/D positions with only 51–80 decisions left.
  * **Recommended fix:** Filter out early auction/move-0 rows, weight sampling per source game (not per row) and expand 5p human games if available, and reduce `start_explore_moves` (or scale temperature with remaining game phase).

- [x] **P1-9 `[RL]` `[Both]` Stale KL priorities oversample older epochs & starve low-KL rows** *(lowered `replay_priority_fraction` to `0.25` and paired with 25% playout cap + `replay_ratio = 2.0` in `1889-v2b.json`)*
  * **Where:** [`train/replay_buffer.py:431-514`](train/replay_buffer.py#L431-L514), [`train/trainer.py:599-625`](train/trainer.py#L599-L625)
  * **Issue:** Priorities (`KL(target || prior)`) are never updated after self-play, so older epochs (whose KL was higher under weaker weights) get systematically oversampled by the prioritized half of every batch. At `replay_ratio = 1.1` + `f = 0.5`, low-KL rows (`DIVIDEND`, `PAR`, confident states) average `0.55` draws (~58% never sampled once).
  * **Recommended fix:** Test lower `replay_priority_fraction` (e.g., `0.0–0.25`), decay priority by age, or pair with playout cap randomization so the same compute yields more games and higher replay ratio on recorded rows.

- [x] **P1-10 `[RL]` `[1889]` Terminal value margin compression & early-bankruptcy target artifacts** *(added spread-calibrated `terminal_margin_scale` in `compute_terminal_values` plumbed through evaluators/self-play/tournaments; paired with Unit B1 `no_voluntary_bankruptcy`)*
  * **Where:** [`mcts/evaluator.py:117-203`](mcts/evaluator.py#L117-L203), [`g1889/phases/buy_train.pyx:108-128`](g1889/phases/buy_train.pyx#L108-L128)
  * **Issue:** Because 1889 final net worths cluster tightly ($\text{spread}/\overline{\text{NW}} \approx 0.39$ vs RSS's `1.15–1.53`), the 25% margin term contributes only $\pm 0.05$, while `soft_rank(tau=0.05)` still saturates near $\pm 0.93\text{–}0.98$ on normal games yet collapses to $\tau \cdot \overline{\text{NW}} \approx ¥15\text{–}¥22$ on early random-play bankruptcies (40–60% of early games).
  * **Recommended fix:** Consider normalizing margin by a game-calibrated spread (or increasing `tau`), and explicitly scoring a bankrupt player at the bottom rather than on residual unsellable shares.

- [ ] **P1-11 `[BUG]` `[1889-v0/v1 historical]` Muon zero-gradient full-LR coasting on rare phase heads**
  * **Where:** [`train/trainer.py:290-306`](train/trainer.py#L290-L306), `nn/transformer-1889-v1.py:978-992`
  * **Issue:** In `v0`/`v1`, 17 separate phase-head hidden Linears were routed to `torch.optim.Muon`. On batches missing a rare phase, PyTorch Muon's Newton-Schulz normalization divides out the $0.95^t$ momentum decay, firing ~200+ consecutive full-LR steps after a single rare-phase row. Mostly resolved in `1889-v2`'s unified `choice_hidden` (though `choice_phase_weight` still takes full decoupled weight decay on empty slices every step).

---

### Tier 2 — High-Impact Compute & Throughput Wins

- [x] **P1-12 `[PERF]` `[Both, huge for 1889]` Add KataGo playout cap randomization + early-epoch sim warmup** *(implemented `playout_cap_full_prob` [default `1.0` = bit-exact], `playout_cap_fast_ratio`, `playout_cap_fast_sims`, `full_search_fraction` telemetry, and full-search overrides in analysis/log tools; early-epoch sim warmup goes in Unit B6 config)*
  * **Where:** [`train/self_play.py:445`](train/self_play.py#L445), [`train_configs/1889-v2.json:87-90`](train_configs/1889-v2.json#L87-L90)
  * **Issue:** Starting at 800 sims on Epoch 0 (vs `v3-09-20-26`'s `100 -> 800`) and running full 800–1600 sims on every micro-decision burns 3–5× more GPU inference than needed while packing ~570 correlated rows per game into the buffer.
  * **Recommended fix:** Implement playout cap randomization (e.g., 75% fast ~150-sim searches excluded from policy training, 25% full 800–1600-sim searches recorded) + `100–200 -> 800+` epoch warmup. Simultaneously gives **~3× faster games/hour** and **~4× more distinct games** in the same buffer row count.

- [x] **P1-13 `[PERF]` `[Both]` Blocking mid-step GPU sync on `if torch.isnan(total_loss):`**
  * **Where:** [`train/trainer.py:724`](train/trainer.py#L724)
  * **Issue:** Evaluates a CUDA scalar in Python *between forward and backward*, forcing a full `cudaStreamSynchronize` on every single training step before `backward()` launches (contradicting the comment at line 698).
  * **Recommended fix:** Check finiteness via the post-step `all_scalars` sync (or skip when not debugging).

- [x] **P1-14 `[PERF]` `[Both]` Eval-server batching & 128-worker `Condition.notify_all()` contention** *(retained sub-min-batch tail fragments with cumulative partial timeout, replaced shared `done_cond` with per-worker `mp.Event`s + `result_gen`)*
  * **Where:** [`train/eval_server.py:969-972, 1250-1263`](train/eval_server.py#L1250-L1263)
  * **Issue:** `eval_min_batch_size = 8` equals `search_batch_size = 8`, so a single worker triggers a GPU launch immediately; `_partition_request_groups` also flushes tiny tail fragments (`264 -> 256 + 8`) instead of leaving them in `_accum`. Every launch calls `done_cond.notify_all()`, waking ~96 irrelevant sleeping workers per batch.
  * **Recommended fix:** Raise `eval_min_batch_size` (e.g. 64–128 with a short timeout), keep tail fragments below `min_batch_size` in `_accum`, and shard wakeup conditions/events (e.g. per-worker or 4–8 buckets).

- [x] **P1-15 `[PERF]` `[1889]` `ReplayBuffer.save()` writes 7.44 GB (~70% dead rows) every 5 epochs** *(sized `buffer_capacity = 1,200,000` to match `buffer_epochs = 6` at 25% playout cap in `1889-v2b.json`)*
  * **Where:** [`train/replay_buffer.py:627-628`](train/replay_buffer.py#L627-L628), [`train_configs/1889-v2.json:23-24`](train_configs/1889-v2.json#L23-L24)
  * **Issue:** `buffer_capacity = 2,500,000` allocates 7.44 GB, yet `buffer_epochs = 3` only ever samples ~700k rows (~2.1 GB). Every 5 epochs, `save()` blocks training to write all 7.44 GB to disk.
  * **Recommended fix:** Size `buffer_capacity` to match `buffer_epochs` (or persist only the active epoch window unless full archive is desired).

- [ ] **P1-16 `[PERF]` `[Both]` Default `check_nonfinite_mcts = True` + uncompiled FP32 training + single-threaded packed extraction**
  * **Where:** [`mcts/search.py:569-788`](mcts/search.py#L569-L788), [`train/main.py:1265-1269`](train/main.py#L1265-L1269), [`train/trainer.py:428-441, 595`](train/trainer.py#L428-L441)
  * **Issue:** `check_nonfinite_mcts` runs ~2,600+ NumPy `isfinite()` checks per 800-sim search; training runs pure FP32 uncompiled even on NVIDIA GPUs; packed layout 3 extracts `256` training states/step and `32,768` held-out states/epoch single-threaded with no prefetching; `500` games / `128` workers (`3.91`/worker) interleaves short started games instead of LPT scheduling (longest first).

---

### Tier 3 — Smaller Bugs & Telemetry Drift

- [x] **P1-17 `[BUG]` `[Both]` `stats.record_idle()` omits `_idle_wait()` sleep time**
  * **Where:** [`train/eval_server.py:1268-1272, 1307-1311`](train/eval_server.py#L1268-L1272)
  * **Issue:** `record_idle` is called *before* `_idle_wait()`, so `profile/server_idle_pct` always reports ~0% (whereas `eval_server/idle_share` is accurate).

- [x] **P1-18 `[BUG]` `[Both]` NVIDIA compile config omits `"shape_padding": False`**
  * **Where:** [`train/gpu/nvidia.py:110-118, 132-141`](train/gpu/nvidia.py#L132-L141)
  * **Issue:** Docstring states `shape_padding` is disabled to avoid `pad_mm` recompiles, but `options` omits it.

- [x] **P1-19 `[BUG]` `[1889]` `policy/stage/*` TensorBoard buckets use stale fixed move windows**
  * **Where:** [`train/self_play.py:403, 470-474`](train/self_play.py#L403-L474)
  * **Issue:** Buckets against unused `policy_target_temp` move windows `[100..200]` instead of active `temp_anneal_*_pcts` (`0.3–0.6`).

- [x] **P1-20 `[PERF]` `[Both]` Redundant CPU weight snapshot sync for same-device CUDA-IPC eval servers**
  * **Where:** [`train/main.py:1741-1743`](train/main.py#L1741-L1743)
  * **Issue:** Unconditionally serializes weights through CPU numpy + pickle + `load_state_dict` even for same-device servers that already share CUDA IPC parameter storage.

---

## Pass 2: 1889 Model Architecture, Layout 3 Inputs & Action Space vs. RSS v3

### Structural Summary: `nn/transformer-1889-v2.py` vs. Proven RSS v3 (`nn/transformer-v3.py`)

Packed-vector unpacking, part offsets, canonical player-ID equivariance, actor-relative seat rotation, padded-player/hidden-private masking, and `token-data-1889.md` slot parity are **clean and bug-free**. The 15-layer core trunk (`d=256, H=4, d_ff=768, Pre-RMSNorm, SwiGLU`) matches RSS v3 and cuts attention sequence length from `80 → 45` (`3.16×` cheaper attention than 1889-v1).

However, Pass 2 surfaced **major map/value blindness, a severe choice-head bottleneck, ~25% action-space ply bloat, several concrete extraction/legality bugs, and a ~2× CPU extraction speedup**.

---

### Tier 1 — High-Impact Representation, Architecture & Action-Space Findings

- [ ] **P2-1 `[RL]` `[1889]` Plain-hex `DPHASE_TILE` trunk & value blindness + total plain-hex map blindness**
  * **Where:** [`g1889/token_data.pyx:1605-1695`](g1889/token_data.pyx#L1605-L1695), [`nn/transformer-1889-v2.py:372-401, 551-575`](nn/transformer-1889-v2.py#L551-L575)
  * **Issue:** (a) 27 of 52 hexes (26 of 45 `TRACK_HEXES` = 58%) are plain hexes absent from the 45-row trunk. All build-distance channels are currently **100% zeros** (`CENTER_CENTER` 625 + `CORP_CENTER` ch3 175 + `CORP` 70–75 42 = **842 dead zero floats**, `15/33` bias columns), and all 10 static map-topology planes from v1 (hex adjacency, corp home, private blocker) were dropped — leaving the 25 `CENTER` tokens with literally zero pairwise attention bias. (b) Worse, during `DPHASE_TILE` on **any of the 26 plain hexes**, nothing in the 45 trunk rows or pair blocks reads `turn_pending_hex` (`CE3_SELECTED` covers only the 25 RCs). **All 26 plain hexes produce a bit-for-bit identical trunk input in `DPHASE_TILE`**, so `value_head` returns the **exact same value for all 26 plain hexes at 1-ply MCTS depth**, `_SUBJECT` is zero, and `TILE` choice rows omit dangling-exit/neighbor context.
  * **Recommended fix:** (a) Implement build distance and restore static map-topology biases (`CENTER↔CENTER` distance/adjacency, `CORP↔CENTER` home, `PRIVATE↔CENTER` blocker); (b) expose `turn_pending_hex` (e.g., a 46th `PENDING_HEX` trunk token carrying its current tile, terrain, and 6-neighbor summary) so both the trunk and value head see plain-hex track choices at 1-ply depth.

- [ ] **P2-2 `[RL]` `[1889]` 19-phase 256-unit choice-head bottleneck + broken `TILE` equivariance + overloaded `tile_proj`**
  * **Where:** [`nn/transformer-1889-v2.py:432-444, 518, 615-643`](nn/transformer-1889-v2.py#L615-L643)
  * **Issue:** (a) All 19 heterogeneous phases (228 actions) share ONE `1280 → 256 → 1` MLP (`328K` params, `256` GELU units vs. RSS v3's `3.17M` / `4,096` units across 16 heads and 1889-v1's `5.51M` / `4,608` units across 18 heads), with **zero cross-choice comparison** (`PASS` cannot see competing choices' gains) and heavy gradient interference from `STOCK` (42.6% of rows) onto rare phases (`PAR` 1.3%, `TRAIN_PRICE`/`PRIVATE_PRICE` 0.9%, `SELECT_TRAIN` 0.5%). (b) `slot_embed[u_k]` assigns distinct embeddings to dynamic candidate indices `k = 0..14` in `TILE` / `ER_BONUS`, breaking permutation equivariance as supply depletes. (c) `tile_proj` is overloaded across 3 incompatible spaces (layer-0 `CENTER` input, post-`final_norm` `TRACK` current tile, post-`final_norm` `TILE` proposed tile). (d) `h_k` has no `RMSNorm` despite a `256×` init variance spread (`named_proj` `std ≈ 0.32` vs. `slot_embed`/`hex_embed` `0.02`). (e) 3D `choice_phase_weight` (`62.7%` dead zero padding) gets `adam_decay` (`wd=0.01`) on empty slices while `slot_embed`/`hex_embed` get `wd=0.0`.
  * **Recommended fix:** Widen/deepen or phase-group the choice MLP (or add per-phase readout + cross-choice max/mean pooling so `PASS` sees best alternative), add `RMSNorm(h_k)`, decouple choice `tile_proj` from trunk `tile_proj`, and drop `slot_embed` on dynamic candidate phases (`TILE`, `ER_BONUS`).

- [ ] **P2-3 `[RL]` `[PERF]` `[1889]` ~25% of all game plies (~140+ plies/game) are trivial split/confirmation overhead**
  * **Where:** [`g1889/actions.pyx:549-602, 751-774, 882-888, 1250-1303`](g1889/actions.pyx#L549-L602), [`g1889/phases/stock.pyx:110-128`](g1889/phases/stock.pyx#L110-L128)
  * **Issue:** Measured across all 87 human games (mean `575.6` plies/game; `61.3%` same-player transitions vs. RSS's `19–26%`; `4.15` plies per corp operating turn):
    * **66.8 plies/game (12.1% of entire game!)**: post-buy `STOCK` `"DONE"` passes (`95.8%` of `6,064` post-buy `STOCK` decisions immediately click `PASS`; only `2.0%` sell after buying!). Plus `7.7` plies/game from DR/MF-only empty turns.
    * **18.2 plies/game (3.6%)**: corp-only `BUY_TRAIN` immediate passes (`88.9%` click `PASS`).
    * **15.6 plies/game (3.4%)**: `BUY_PRIVATE_PRE`/`POST` immediate `DONE` passes (`88.7%` / `70.1%`).
    * **39.8 plies/game (6.9%)**: `TRACK → TILE` 2-ply split (which also forces lossy phantom previews in `TRACK` and double noise/temperature corruption across split steps).
  * **Recommended fix:** Evaluate collapsing/gating post-buy `STOCK` `"DONE"` (biggest single win: >12% instant ply reduction + better SR replay balance), and investigate collapsing or pairing low-branching splits / applying playout cap randomization aggressively on pass-dominated hubs.

- [ ] **P2-4 `[RL]` `[1889]` Broken `TRAIN_PRICE`, `PRIVATE_PRICE`, and `BID` price grids (non-monotonic, slot-teleporting, missing exact targets)**
  * **Where:** [`g1889/actions.pyx:397-426, 1029-1071, 1306-1345`](g1889/actions.pyx#L1029-L1071)
  * **Issue:**
    * `TRAIN_PRICE` `[1, list, ceil(cash/3), ceil(2*cash/3), cash]` is **non-monotonic** (`1, 300, 134, 267, 400`), **teleports "pay all cash" from slot 4 → slot 1** when `cash == list_price` (due to earlier-wins dedup), creates useless ¥34/¥134 scraps, and omits exact `next_train - seller_cash` and `cash - keep` transfers.
    * `PRIVATE_PRICE` `[0.5x, 1x, 1.5x, min(2x, cash)]` has the same slot teleporting and cannot leave exact train/tile/token reserves.
    * `BID` (`+0..+75` in 16 ¥5 steps) has the **highest branching factor in 1889 (mean 16.34)** yet **truncates legal cash on 99.7% (662/664)** of human `BID` decisions (shortfall up to ¥310).
  * **Recommended fix:** Redesign `TRAIN_PRICE`/`PRIVATE_PRICE` with semantic target-aligned, ¥5/¥10-rounded, monotonically ordered slots (keeping `min` and `max` pinned to fixed endpoints); replace `BID`'s 16 linear ¥5 steps with ~9–10 non-uniform steps spanning up to `available`.

- [x] **P2-5 `[BUG]` `[1889]` Over-limit (crowded) fleet route overstatement on phase-advancing train buys**
  * **Where:** [`g1889/routes/solver.pyx:782-796`](g1889/routes/solver.pyx#L782-L796), [`g1889/token_data.pyx:1015-1018, 2241-2244, 2365-2371`](g1889/token_data.pyx#L2365-L2371)
  * **Issue:** When buying a train pushes Phase 3→4 (limit 4→3) or 4→5 (limit 3→2) and causes a forced discard, `route_max_after_purchase` and `_fill_select3` solve routes with the illegal over-limit fleet (4 trains in Phase 4 or 3 trains in Phase 5), inflating `CORP 59`, `S4`, `S5`, and `TN_GAIN` by up to +¥100–¥250 on phase-pushing decisions.
  * **Recommended fix:** When post-purchase `held > new_limit`, solve over the best legal subset of size `new_limit` (dropping the weakest train).

- [ ] **P2-6 `[BUG]` `[RL]` `[1889]` `TRACK` independent `min(others)` creates phantom "free lunch" rival-help illusions**
  * **Where:** [`g1889/token_data.pyx:2150-2168`](g1889/token_data.pyx#L2150-L2168)
  * **Issue:** `TRACK` aggregates candidates with independent component-wise `max(route)` and `min(others)`. Measured across 878 multi-candidate `TILE` states: whenever any candidate helps a rival, **`min(others)` collapses to `0` in 70.7% (130/184) of cases**, and in **45.7% (84/184)** the best-route candidate actually helps a rival while `TRACK` reports `TK_ROUTE = max` with `TK_OTHERS = 0`.
  * **Recommended fix:** Drop `TK_OTHERS`/`TK_OTHER_CENTERS` from `TRACK` (saving `6.2 µs/leaf` = 14.2% of ALL extraction CPU!), or pair `others` with the argmax-route candidate instead of independent `min`.

- [ ] **P2-7 `[RL]` `[1889]` High-leverage missing 1889 strategic features in Layout 3**
  * **Where:** [`g1889/token_data.pyx:1605-2380`](g1889/token_data.pyx#L1605-L2380)
  * **Missing signals:**
    1. **Player emergency liquidity** (cash + emergency-sellable shares — cf. RSS v3 `liquidity`) to evaluate train-rush bankruptcy traps (`EBUY_PRES_SWAP = false`, `bankrupt: immediate`).
    2. **`DIVIDEND` "this payout breaks the bank" boolean** (`bank_broken(a) and not bank_broken(state)` — 1 instruction!).
    3. **Own-corp vs. opponent-corp split** in `TOKEN` (`TO_LOST..TO_NEXT_LARGEST`) and `TRACK`/`TILE` `others` — blocking your own 2nd corp currently looks identical to crippling an opponent.
    4. **`BUY_TRAIN` preview bias**: `_fill_buy_preview3` only shows the max-route-gain train, hiding 6-trains, D trade-ins, and cheap ¥1 rust-fodder corp transfers; corp-to-corp transfers also lack seller train-shortfall / trainless-risk indicators.
    5. **`PORT` at SR (`c == -1`) has ALL ZERO float features** (`token_data.pyx:2029-2035`).
    6. **`STOCK` gaps**: no "sells out corp (+1 bump)" flag, no "drops into yellow/orange" flag, `STOCK_SELL` previews only max block `sale_limit`, and `PA_FLOAT` ignores certificate limit.
    7. **Unclipped linear scale outliers (`4.0–12.0` vs `[0,1]`)**: safe in fp16 (no overflow), but `CORP 43/28/29/58/59`, `PLAYER 9` (up to `11.0` vs RSS v3's `NET_WORTH_DIVISOR`), `PLAYER_PRIVATE[..., 1]` (`bid/100` entering attention bias linearly alongside `0/1` channels!), and `DIVIDEND` 10× mismatch (`S0/1000` vs `DI_RIVALS/100`) are poorly conditioned.

- [ ] **P2-8 `[RL]` `[Both]` Zero-sum `Tanh`-before-mean-subtraction allows saturation drift**
  * **Where:** [`nn/transformer-1889-v2.py:447-451, 694-702`](nn/transformer-1889-v2.py#L694-L702)
  * **Issue:** `value_head[2].bias` has `wd=0.0`, and subtracting the mean *after* `Tanh` leaves the common mode free to drift toward `±1` saturation (expanding output range to `±1.6` at 5p).
  * **Recommended fix:** Set `bias=False` on `value_head[2]` or center pre-tanh logits (in addition to post-tanh zero-sum if desired).

---

### Tier 2 — High-Impact CPU Extraction & GPU Forward Compute Wins

- [x] **P2-9 `[PERF]` `[1889]` Cut Layout 3 CPU extraction ~2× (`43.7 µs → ~18–22 µs/leaf`) and release the GIL** *(bit-exact `0.000e+00` parity across L1/L2/L3 and all 19 phases; `1.64×–1.84×` faster single-threaded on top of `P3-7` = `~2.2×–2.6×` combined, and `3.31×` 4-thread GIL-released scaling = `5.73×` vs baseline 4t)*
  * **Where:** [`g1889/token_data.pyx:966-1018, 1596-1715, 1923, 2128-2168, 2250-2275`](g1889/token_data.pyx#L1596-L1715), [`g1889/routes/solver.pyx:139-148, 619-623`](g1889/routes/solver.pyx#L139-L148)
  * **Concrete wins:**
    1. **`TRACK` candidate loop (`41%–54%` of ALL extraction CPU):** Drop `TK_OTHERS` (`-6.2 µs/leaf`), guard `map_center_bounds` (`40.9%` fewer 7-corp BFS calls), hoist `map_touch_mask` once per TRACK/TOKEN leaf (`90%+` fewer `_search_track` calls), skip `solve_routes_via` on provable dead-end plain lays, reuse `_Solver` heap workspace, and pass already-computed `_Reach` structs instead of recomputing.
    2. **Eliminate `_fill_parts3` "fill Layout 2, discard half" tax (`20.6 µs/leaf` = 47% of extraction):** Write direct `nogil` fills for `CENTER` (skipping `1,875` wasted tile-block floats/state), `CORP`, `PLAYER`, and `GLOBAL`'s 2 price scalars (`-6–8 µs/leaf`).
    3. **Use `enumerate_policy_actions` in `_fill_choices3:1923`** so `apply_alone` + route solves aren't wasted on rival corps' trains and rival privates masked out by `legal_mask`.
    4. **Add missing `route_hex` guard in `_token_losses3:2265`** (also fixes code-vs-`token-data-1889.md:1384` discrepancy) and skip `apply_alone` on guaranteed-zero pass/done rows.
    5. **Release the GIL** across `_fill_parts3`, `_fill_track3`, `_fill_lays3`, `_train_price_routes3`, `_token_losses3` (~80%+ of extraction is already `nogil` once module-global `_SCRATCH3` is replaced with per-batch scratch states).

- [x] **P2-10 `[PERF]` `[1889]` Four zero-behavior-change GPU forward speedups in `nn/transformer-1889-v2.py`** *(verified `0.000e+00` fp32/bf16 parity against ep 57 checkpoint; `1.28–1.50×` eager eval, `1.58×` eager train fwd+bwd, `1.13–1.24×` compiled eval, 0 graph breaks)*
  * **Where:** [`nn/transformer-1889-v2.py:518, 551-575, 596, 624-630`](nn/transformer-1889-v2.py#L551-L575)
  * **Concrete wins:**
    1. Cast `_bias_channels` from `fp32 → bf16` **once** instead of **15×** inside `_attention_bias` (`:571`).
    2. Compute `tile_proj(self._tile_table)` `(558, 76)@(76, 256)` **once** per forward instead of twice (`:518, :630`).
    3. Replace 19× redundant dense `phase_t @ choice_phase_weight.flatten(1)` (`11.5 MB` intermediate at `B=256`) with `argmax` + `index_select` (`:596, :624, :627`).
    4. Skip all-zero `CENTER_CENTER` & BD bucket einsums until build distance is populated (`:551-575`).

---

### Tier 3 — Smaller Correctness Bugs & Hygiene

- [x] **P2-11 `[BUG]` `[1889]` `BUY_PRIVATE_POST` `DR` policy-filter leak**
  * **Where:** [`g1889/actions.pyx:1296-1303, 1428-1429`](g1889/actions.pyx#L1296-L1303)
  * **Issue:** `_enumerate_buy_private_post` exposes `DR` whenever *any* engine-legal private is buyable, before `_filter_private_buys` strips opponent privates — so `DR` availability spuriously depends on whether an opponent owns a cheap private.

- [x] **P2-12 `[BUG]` `[1889]` Latent `IndexError` in `_SCRATCH3 = [None] * 6` for 6p-capacity states + 1-action `BID` `_forced_action` edge case** *(fixed `_SCRATCH3` size to `MAX_PLAYERS + 1`; verified `wide_amount_range` is spec-mandated for Ruby replay off-grid bids and unreachable in pure self-play)*
  * **Where:** [`g1889/token_data.pyx:1572-1583`](g1889/token_data.pyx#L1572-L1583), [`g1889/driver.pyx:68`](g1889/driver.pyx#L68), [`g1889/token_data.pyx:2011-2013`](g1889/token_data.pyx#L2011-L2013)
  * **Issue:** `_SCRATCH3` crashes if passed a state with `state.max_players == 6`; `_forced_action` leaves a 1-policy-action `BID` node unforced on off-grid human cash (burning a full MCTS search on a 1-action node); `S5 == S4` tautologically on `DISCARD`.

---

## Pass 3: 1889 Engine, Rules Correctness, Route Solver & Pipeline Integration

### Overall Verdict

The core 1889 engine ([`g1889/phases/`](g1889/phases/), [`g1889/entities/`](g1889/entities/), [`g1889/state.pyx`](g1889/state.pyx), [`g1889/driver.pyx`](g1889/driver.pyx), [`g1889/routes/solver.pyx`](g1889/routes/solver.pyx), [`g1889/data/generate.py`](g1889/data/generate.py)) is **mathematically sound and remarkably clean**: zero branch-and-bound over-pruning bugs, zero multi-train legality bugs, zero cache-invalidation gaps, and zero MCTS runtime-flag leaks. Silent rules corruption can be ruled out as a root cause of 1889's training plateau.

However, Pass 3 uncovered **1 C undefined-behavior bug in the route solver, several high-impact evaluation/probe methodology bugs, a Ruby-parity voluntary-bankruptcy exploit, a 3-line production dirty-cache fix in `self_play.py`, and a 2.5×–4× CPU speedup on Phase 6/D route solving**.

---

### Tier 1 — Correctness, UB & Evaluation Integrity Findings

- [x] **P3-1 `[BUG]` `[1889]` C Undefined Behavior: out-of-bounds & uninitialized stack read of `later.picks[k + 1]` in route solver**
  * **Where:** [`g1889/routes/solver.pyx:379-384, 446-447, 482-484`](g1889/routes/solver.pyx#L446-L447) (verified in `solver.c:6562`)
  * **Issue:** `later.picks[k + 1]` is evaluated unconditionally before checking `<= next_after` on `int picks[4]`. When a corp owns 4 trains (`k = 3`), `_visit` reads `later->picks[4]` **out of bounds** on every non-root node visited by the 4th train; when `k == num_trains - 1`, it reads **uninitialized stack memory**. Currently masked only because `next_after == -1` makes `0 <= garbage <= -1` false, which is unsafe under `-O3` + LTO (`setup.py --release`).
  * **Recommended fix:** Short-circuit on `next_after >= 0` first (`not (next_after >= 0 and 0 <= later.picks[k + 1] <= next_after)`).

- [x] **P3-2 `[BUG]` `[RL]` `[1889]` Train/holdout trajectory leakage in `capacity_probe.py` (via `human_starts.npz`) + broken TensorBoard cross-check**
  * **Where:** [`train/capacity_probe.py:66, 155-210, 614-640, 663-673`](train/capacity_probe.py#L155-L210)
  * **Issue:** (a) Unlike `train/main.py` (which separates `heldout/*_opening` vs `*_started`), `capacity_probe.py` lumps `FLAG_FROM_POSITION` rows into `holdout["all"]` and `decide_verdict`. Because `human_starts.npz` has only **7 5p games** (~42 started 5p games/epoch), each 5p human game appears ~250× in train and ~84× in holdout from identical or adjacent states, biasing capacity verdicts toward larger models that memorize those trajectories. (b) `SAMPLES_TAG = "self_play_aggregate/total_examples"` excludes `self_play_started/*`, so `agrees_with_tensorboard` is **always `False`** on v1/v2 runs. (c) Also: 2-seed unfloored `within_gap` instability, warm-start step-0 LR glitch on `replay_ratio == 0`, unguarded `holdout_rows == 0` division, and omitted fields in `signature`.
  * **Recommended fix:** Exclude `FLAG_FROM_POSITION` rows from primary verdict metrics (report `opening` and `started` separately) and fix `SAMPLES_TAG` to include started rows.

- [x] **P3-3 `[BUG]` `[1889]` `g1889_deviation.py:find_positions` silently merges human-started games on v1/v2 buffers**
  * **Where:** [`utils_18xx/g1889_deviation.py:140-194, 310-365, 515-564`](utils_18xx/g1889_deviation.py#L140-L194)
  * **Issue:** Splits buffer games solely via `game.game_start_rows` (matching auction openings) instead of `game_ids.npy`, merging every human-started game into the preceding opening game's slice (corrupting `decisions_left` and breaking "at most one position per game"). Also `readout()` uses `forced_playouts_k = 0, eps = 0` while `continue_game()` uses `k = 2.0, eps = 0.15, T = 0.5`; `paired()` doesn't deduplicate `results.jsonl` and scores ties as `1.0`.
  * **Recommended fix:** Use `game_ids.npy` when present to split games cleanly.

- [x] **P3-4 `[RL]` `[1889]` Voluntary / engineered bankruptcy exploit (matches Ruby 18xx.games, contradicts rulebook §8.9.2)** *(blocked both Case A forced-bankrupt and Case B partial-sale exploits via `no_voluntary_bankruptcy` policy flag; added `auction_no_self_raise` sole-bid mask; Ruby replay untouched)*
  * **Where:** [`g1889/actions.pyx:939-968`](g1889/actions.pyx#L939-L968), [`g1889/phases/buy_train.pyx:98-129`](g1889/phases/buy_train.pyx#L98-L129)
  * **Issue:** Verified live: during emergency train buying, selling **1 share** of a multi-share corp sets `ebuy_sold_mask` (`MUST_SELL_IN_BLOCKS`), locking its remaining shares out of BOTH `can_go_bankrupt` and `_bankrupt`'s forced liquidation. A president ahead on net worth can voluntarily end the game immediately while shielding remaining shares from liquidation! *(Matches Ruby 18xx.games `step/train.rb` + `step/bankrupt.rb`; same Ruby parity quirk allows bypassing SR `>60%` mandatory sell-down via a 1-share sale in `g1889/actions.pyx:549-569`.)*
  * **Recommended fix:** Keep as-is only if strict 18xx.games bug-for-bug parity is required; otherwise consider disallowing partial emergency sales that create artificial bankruptcy so MCTS doesn't exploit it in self-play.

- [x] **P3-5 `[BUG]` `[Both, worse in 1889]` Evaluation & tournament integrity traps in `train/tournament.py`**
  * **Where:** [`train/tournament.py:104-110, 232-262, 317-327, 408-436, 536-628, 786-825`](train/tournament.py#L232-L262)
  * **Issue:** (a) In deterministic 1889, running `--no-dirichlet-noise` with default `--sample-moves 0` replays **identical games** across rounds (invalidating reported SE without warning). (b) Defaults run **fp32 eager**, `search_batch_size = 1`, **per-checkpoint Dirichlet noise** (handicapping noisier checkpoints), and have no `--terminal-rank-tau` override. (c) `--workers K` keeps `K + 1` full model sets in VRAM (parent never frees its evaluators). (d) `Better` (`min(ranks)`) distorts multi-seat 2v2 comparisons (rely on `Pairwise scores`).

---

### Tier 2 — High-Impact CPU Throughput Wins (Measured on 2,000 Real Human States)

- [x] **P3-6 `[PERF]` `[1889]` Production dirty-cache replay tax in `train/self_play.py` (+17% Layout 3 / +33% Layout 2 training extraction cost) + misleading `profile_1889.py`**
  * **Where:** [`train/self_play.py:445-510`](train/self_play.py#L445-L510), [`cloud/profile_1889.py:234-253, 1218-1290`](cloud/profile_1889.py#L234-L253)
  * **Issue:** On every move after move 0 (`reuse_root is not None`), `play_game` stores `state._array.copy()` (which has **dirty caches** left by `apply_action`) instead of `state_pool.row(root.state_idx).copy()` (whose caches were already refreshed at leaf expansion). Because `Trainer.train_step` reads into temporary scratch, training recomputes graph + route + hypothetical caches on every sampled row (+17% Layout 3, +33% Layout 2). Meanwhile `profile_1889.py` pre-cleans caches AND uses sparse random boards (hiding that real Phase D Layout 3 extraction is **40.8 ms/batch = 159 µs/row**, **22× slower than Phase 2**); `profile_1889.py --smoke` also crashes on CUDA (`32 % 6 != 0`) and overrides `--config` `d_model`/`num_layers`.
  * **Recommended fix:** Store `state_pool.row(root.state_idx).copy()` in `self_play.py:510` when `reuse_root is not None` (3-line fix!).

- [x] **P3-7 `[PERF]` `[1889]` 2.5×–4× CPU speedup in `solver.pyx` & `hexmap.pyx` (Phase 6/D = 71.3% and `TRACK` = 78.2% of real-game `fill_inputs(L3)` time!)** *(exact `0.000e+00` parity across 1,500 human states; measured `1.34×` overall / `1.41×` TRACK / `1.47×` TRACK Phase D before Unit 9's `token_data.pyx` wins)*
  * **Where:** [`g1889/routes/solver.pyx:139-148, 480-498, 643-666, 710-742, 799-821`](g1889/routes/solver.pyx#L480-L498), [`g1889/entities/hexmap.pyx:115-202`](g1889/entities/hexmap.pyx#L115-L202), [`g1889/entities/graph.pyx:166-175`](g1889/entities/graph.pyx#L166-L175)
  * **Concrete measured wins (zero behavioral change):**
    1. **Clamp `later.value` & add `q.bound[k] <= best` check in `_solve:480-498`:** Currently when `q.bound[k+1] < best` (e.g. `floor=200, bound[1]=0`), `later.value` stays `200`, breaking branch-and-bound pruning across the entire train-0 forest!
    2. **Zero-`via` early exit in `solve_routes_via:733`:** 11%–38% of Phase 6/D `TRACK` candidates have zero segments through `via`, yet still build 1,200–6,100 `_Node` forests and run `_search_via`.
    3. **Fix `_search_via` identical-train symmetry (`f.repeats[k] = False` disables all symmetry breaking) + reuse `_Solver` heap buffers** (eliminates 400–1,000 `malloc`/`realloc`/`free` calls per `TRACK` leaf) + direct 1-train DFS without allocating 191 KB `_Node` forests.
    4. **Fix `routes_refresh_hypotheticals:799-821` waste:** Check `dirty >> corp & 1` *before* calling 4 helper functions; skip unfloated 0-token corps; skip `after_rust` solves when no train rusts and offboards don't change (Phases 2/3→4, 5→6, 6→D).
    5. **Optimize `hexmap.pyx` & `graph.pyx`:** Replace `% 312` / `// 6` / `% 6` in `_search_track` with power-of-2 bitmasking + bit shifts; scan 15 `TOKEN_HEXES` / 25 `RC_HEX` instead of 52 hexes; avoid double `_lay_scan` between `enumerate_legal_actions` and `_fill_track3`.

---

### Tier 3 — Minor Hygiene & Fragility Notes

- [ ] **P3-8 `[BUG]` `[1889]` Minor engine/tooling hygiene items**
  * **Where:** [`g1889/routes/solver.pyx:675-701`](g1889/routes/solver.pyx#L675-L701), [`g1889/phases/privates.pyx:73-81`](g1889/phases/privates.pyx#L73-L81), [`g1889/actions.pyx:1265-1282`](g1889/actions.pyx#L1265-L1282), [`utils_18xx/g1889_selfplay_log.py:192`](utils_18xx/g1889_selfplay_log.py#L192), [`utils_18xx/g1889_deviation.py:309`](utils_18xx/g1889_deviation.py#L309)
  * **Items:** (a) ~~`_solve_routes` writes `out.revenue = floor` with `num_routes = 0` if ever called with `out != NULL` and `floor > 0` (add `assert`)~~ *(fixed with P3-1)*; (b) replay-only `override_slot_legal` permits `MF` at non-Track OR steps and `apply_dr_out_of_turn` lacks `step != STEP_PORT` guard; (c) `g1889_selfplay_log.py` and `g1889_deviation.py` monkey-patch `train.self_play` with `unittest.mock.patch` (fragile; add an observer hook); (d) 3 engine flags and `_NUM_PLAYERS_OFFSET` are mirrored manually in 4 places (add `copy_flags_from` on `GameState`).

---

## Pass 4: Empirical Diagnosis & Reconciliation Against `1889/*.md`

### 4A. Empirical Diagnosis (`runs/`, `checkpoints/1889-v2/`, `scratchpad/1889-v2-buffer/`, `game-v2-*.json`)

The real training logs and read-only checkpoint/buffer probes reveal **why `1889-v2` hit a hard generalization wall at Epoch 20 and stayed completely flat for 37 epochs (ep 20 → 57)**:

1. **Epoch 20→57 Generalization Freeze + 4.2× Value Overfitting:**
   * `heldout/value_mse_opening`: `0.4077` (ep 1) → **`0.1373` (ep 20) → `0.1377` (ep 57)**; Q1 MSE froze at **`0.311 → 0.319`** (~78% of initial variance!).
   * `heldout/policy_kl_opening`: **`0.0859` (ep 20) → `0.0853` (ep 57)**.
   * Meanwhile `heldout/value_mse_started` kept falling (`0.1258 → 0.0896`), widening the opening-vs-started gap **4.2×** (`+0.0114 → +0.0481`) — confirming memorization of the 87 `human_starts.npz` trajectories (`P1-8`, `P3-2`).
   * `heldout/value_mse_over_training` = **`7.13×`** (ep 5) and **`3.39×`** (ep 57); verified directly on `ep 56` train `0.0320` vs `ep 57` unseen `0.1344` = **`4.20×`** (`P1-4`: `value_loss_weight = 0.25` failed to curb value overfitting).
   * At ep 57, `schedule/value_blend_alpha` is still only **`0.05`** — **95% pure terminal outcome** across ~577-ply games (`P1-5`).
2. **Passive ¥65-Par Phase-5 Stagnation:**
   * Opening games at ep 57: **80% pars at ¥65** (`par_price = 67.7`, `par_stranded_share = 0.61`, `corp_cash_float = ¥675`), `last_phase_5 = 0.95`, `last_phase_6 = 0.01`, **`last_phase_D = 0.00`** (`trains_bought_6 = 0.01`, `trains_bought_D = 0.00`), withholding = **2%** (`1%` in Phase 5), `sr2_shares_sold = 8.98`, `track_pass_share = 0.28`.
   * In `game-v2-050.json`: **7/7 corps parred at ¥65**, 57 payouts / 1 withhold, **P1 bids against himself on UTF (`¥155 → ¥160`)**, and `TRAIN_PRICE` (highest entropy of any major phase: `1.340 → 1.317`) emits uniform scrap prices (`¥5/¥9/¥12/¥13/¥29/¥57/¥85`).
3. **Direct Confirmation of Passes 1–3 Mechanisms:**
   * **69.1% of all MCTS sims are virtual backups** (`322,802` virtual vs `144,444` real leaves/game at ep 57 — only ~285 real leaves/move out of 927 sims!) (`P1-7`).
   * **`search_unvisited_fraction_mean = 0.000`** every epoch (`P1-2`); `"raw_prior"` pruning deletes **52.5%** of global search KL (`0.179 → 0.085`), **79%** on `BID`, **69%** on `TRACK`, **75%** on `PAR` (`P1-6`); `search_top1_changed_fraction` collapsed to `10.4%` (`0.7%` on `PAR`, `0.5%` on `DIV`, `6.5%` on `TRACK`).
   * **Plain-hex `DPHASE_TILE` blindness (`P2-1`):** `51.3%` of `TILE` rows are plain hexes; **0.00000000** max abs diff across all 2,671 trunk+pair floats and **0.00000000** 1-ply child value spread across plain hexes (vs `0.0185` on centers); `15/33` `relation_bias_mult` channels are exact `0.000`. Plain-hex `TILE` has **6.4× lower KL (`0.0109` vs `0.0703`)** because MCTS gets zero value signal and simply echoes the prior.
   * **`DPHASE_PORT` zero-feature bug (`P2-7 #5`):** **99.7% (`397/398`)** of ep 56 `PORT` rows occur in SR and **100.0% (`398/398`)** have all-zero choice features → worst KL of all 19 phases (**`1.0735`**, `39.2%` top-1), and `choice_phase_weight[PORT]` actually *shrank* (`3.62 → 3.44`) under AdamW WD.
   * **`ER_BONUS` & `TILE` equivariance break (`P2-2`):** `slot_embed` diverged to `3.88` on `ER_BONUS` (`KL = 0.452`, `44%` top-1) and `2.41` on `TILE`.
   * **Post-buy `STOCK` `"DONE"` (`P2-3`):** **`14.4%` of the entire self-play game** (`91.1%` top-1 `DONE`).
   * **Dirty caches in `states.npy` (`P3-6`):** **`90.1%` (`1,802/2,000`)** of stored ep 56 states have dirty caches.
   * **Self-play wall time & eval server (`P1-12`, `P1-14`, `P1-17`):** Self-play is **88.3%** of epoch wall time (`1,995s / 2,250s`); `39.7%` of GPU launches are sub-128 (`server_batch_avg = 81.1`), `padding_share = 12.7%`, `scatter = 15.7%` (`32.3%` non-forward server overhead); `profile/server_idle_pct = 0.0008%` vs real `eval_server/idle_share = 5.1%`.
4. **Empirical Downgrades / Calibrations (Where Data Refined Theory):**
   * **`P2-8` (zero-sum tanh saturation):** Confirmed in `1889-v0` (`bias = -0.256`, `10.2%` sat) and `RSS v3` (`bias = +0.084`, `6.5%` sat), but **not active in `1889-v2`** (`bias = -0.023`, `0.00%` sat). Low priority for v2.
   * **`P1-15` (72% dead buffer rows = 5.36 GB):** Confirmed (`701k / 2.5M`), though cloud NVMe save spike is only `+8.6s` every 5 epochs (disk/transfer tax, minor wall-time cost).
   * **`P2-2` (AdamW WD on rare `choice_phase_weight`):** Only shrank `PORT` (zero inputs); other rare phases grew normally.
   * **`P1-9` (stale KL epoch-age bias):** Real during ep 2→20 (`2.5×` KL drop), flat after ep 20 plateau; cross-phase priority skew is `198×` (`PORT 1.05` vs `DISCARD 0.005`).

---

### 4B. Clean-Room Reconciliation vs. `1889/*.md`

Breaking the clean-room seal across [`1889/v1-review.md`](1889/v1-review.md), [`1889/v1-design.md`](1889/v1-design.md), [`1889/v2-design.md`](1889/v2-design.md), [`1889/build-distance-design.md`](1889/build-distance-design.md), [`1889/ablation-design.md`](1889/ablation-design.md), [`1889/train-seat-design.md`](1889/train-seat-design.md), and [`1889/model-design.md`](1889/model-design.md):

#### Independent Convergence (8 Major Confirmations)
1. Core 1889 engine legality & cache invalidation are clean (`engine-design.md` §10/§13 — note §13 explicitly left `g1889/routes/` "Not yet reviewed", right where Pass 3 caught C UB `P3-1` and solver pruning bugs `P3-7`).
2. Value head memorizing by game (~1,500–1,800 games × ~560 rows) is the #1 pipeline bottleneck (`v1-review.md` §1.3, §3).
3. 1889 net-worth compression collapses RSS's 25% margin term to `±0.04–0.05` (`v1-review.md` §3).
4. `256 × 15 × 4H` trunk capacity is already validated (`model-design.md` §8.6: `3.03 ms` bf16 forward on 5090 for 45 rows); trunk does not perform multi-hop hex graph traversals (`v1-review.md` §1.5).
5. Value tanh saturation (`8–10%` in v0, `v1-review.md` §3), unclipped linear input outliers (`v1-review.md` §4), `eval_server` 31% overhead gap (`v1-review.md` §6), and `TRACK` extraction cost (`v2-design.md` §5.3).

#### Direct Disagreements & Challenged Prior Decisions
1. **Explaining `v2-design.md` §9's mysterious `+3.0%` policy / `+18%` train-KL regression:** `v2-design.md:769–799` measured full v2 failing offline parity against v1 (`TOKEN +10.2%`, `BUY_TRAIN +9.8%`, `SELL_AMOUNT +8.3%`, `DIVIDEND +5.6%`, `TILE +4.7%`, Value MSE `+5.8%–13.3%`, train KL `+18%`), even though `centers_lay` (45 rows in v1's model) was at `+0.3%` parity — and left the cause unknown. Our clean-room Pass 2 (`P2-1`, `P2-2`) pinpoints the exact causes: the **19-phase 256-unit shared `choice_hidden` bottleneck**, un-normed `h_k`, overloaded `tile_proj`, `slot_embed` breaking `TILE` permutation equivariance, and plain-hex `DPHASE_TILE` trunk blindness.
2. **`value_loss_weight = 0.25` (`P1-4` vs. `v1-design.md` §10):** Tier C credited `0.25` with slowing `value_head` memorization; in fact `0.25` cancels completely inside `value_head` (Muon + AdamW scale invariance) and only starved the *trunk* of value gradients by 4×.
3. **Playout cap randomization withdrawal (`P1-12` vs. `v1-design.md` §2.3):** Prior doc withdrew playout cap randomization assuming 70% subtree reuse meant no speedup — overlooking that (a) virtual backups count against `num_sims` (`69.1%` virtual!), starving real PV depth (`P1-7`), (b) fast searches also inherit visits and skip noise/forced playouts, and (c) recording 25% full searches puts **4× more distinct games (~6,000)** into the same 3-epoch buffer!
4. **Epoch 0 `T = 1.0` (`P1-3` vs. `v1-design.md` §2.5):** Was *intentional*, not accidental — **but** `train-seat-design.md:17–25` shows late trains collapse during **epochs 1–5** ("evidence on 6s and Ds from the opening dates from epochs 1–4"), so 100% `T = 1.0` random walks on Epoch 0 actively poison early value learning.
5. **`train-seat-design.md` vs. fixing MCTS/RL foundations first:** Reward-shaped train seats would run on top of `P1-1` (virtual-WIN), `P1-2` (`vc==0` forced playouts + unpruned sampling), `P1-6` (uncapped `raw_prior` pruning), `P1-7` (`69%` virtual backups), and repeat `P1-4` (`credit_loss_weight = 0.25`). Fixing MCTS/RL bugs + unbiased auxiliary value targets (`v1-review.md` C5) is cleaner and lower risk first.

#### Genuine Blind Spots (Completely Absent from All `1889/*.md`)
* **MCTS & Training (`Pass 1`):** `P1-1` (virtual-WIN on negative Q), `P1-2` (`forced_playouts_k` `vc == 0` bug + unpruned sampling), `P1-4` (Muon/AdamW scale-invariance cancellation), `P1-6` (uncapped `raw_prior` pruning deleting 52–79% of search KL), `P1-7` (unreduced FPU + 69% virtual-backup starvation), `P1-8` (87 move-0 rows in `human_starts.npz` + 6×/epoch 5p reuse), `P1-11` (Muon zero-grad coasting in v0/v1), `P1-13` (mid-step `isnan` GPU sync), `P1-14` (`eval_min_batch_size == 8` + 128-worker `notify_all()` explaining `v1-review.md`'s 31% server gap!), `P1-17`/`P1-18`/`P1-19`/`P1-20`.
* **Architecture, Features & Actions (`Pass 2`):** `P2-1` (plain-hex `DPHASE_TILE` 0.00000000 trunk/value blindness), `P2-2` (`slot_embed` breaking `TILE`/`ER_BONUS` equivariance, overloaded `tile_proj`, un-normed `h_k`), `P2-3` (`14.4%` self-play post-buy `STOCK` `"DONE"` passes), `P2-4` (`TRAIN_PRICE`/`PRIVATE_PRICE` non-monotonicity & slot teleporting + `BID` 99.7% truncation), `P2-5` (over-limit crowded-fleet route overstatement), `P2-6` (`TRACK` `min(others)` 70.7% collapse), `P2-7` (`PORT` 100% all-zero SR features, missing emergency liquidity, `DIVIDEND` bank-break flag, own-vs-opponent `TOKEN`/`TRACK` split), `P2-9`/`P2-10` (Layout 3 CPU & GPU perf wins), `P2-11`/`P2-12`.
* **Engine, Solver & Harnesses (`Pass 3`):** `P3-1` (C UB `later.picks[4]` in `solver.pyx`), `P3-2` (`capacity_probe.py` 7-game 5p trajectory leakage & broken `SAMPLES_TAG`), `P3-3` (`g1889_deviation.py` merging human-started games), `P3-4` (voluntary-bankruptcy self-play exploit), `P3-5` (`tournament.py` deterministic replay / SE trap & `K+1` VRAM leak), `P3-6` (`90.1%` dirty-cache replay rows in `self_play.py`), `P3-7` (`solver.pyx` unclamped `later.value` + 2.5–4× Phase 6/D CPU speedup).

---

## Prioritized Action Roadmap

### Stage A — High-Confidence Bugfixes & Free Speedups (Do First, Zero Risk)
1. **Correctness bugs:** `P3-1` (`solver.pyx` C UB `later.picks[k+1]`), `P1-1` (fix MCTS virtual-WIN on negative Q), `P1-2` (add `vc > 0` to forced playouts + sample from pruned visits), `P2-5` (crowded-fleet route cap), `P2-11` (`BUY_PRIVATE_POST` DR leak), `P2-12` (`_SCRATCH3` size 7), plus `P3-2` / `P3-3` / `P3-5` (evaluation harness fixes).
2. **Free compute wins:** `P3-6` (3-line clean-cache replay save in `self_play.py:510`), `P1-13` (remove mid-step `isnan` GPU sync), `P1-14` (`eval_min_batch_size` + sharded worker wakeups + tail-fragment retention), `P1-17`/`P1-18`/`P1-19`, `P2-10` (4 zero-behavior GPU forward fixes), `P3-7` + `P2-9` (solver pruning clamp, zero-`via` exit, `_Solver` reuse, `enumerate_policy_actions`, `route_hex` guard, drop `TK_OTHERS`).

### Stage B — Break the Epoch-20 Value & Economy Stall (Core RL / MCTS)
1. **Fix MCTS search quality & depth:** Switch `"raw_prior"` → `"forced"` pruning (`P1-6`), add KataGo FPU reduction + guarantee real sims on reused roots (`P1-7`), lower `temp_final` (`0.5 → 0.15–0.25`) and shorten `T = 1.0` window (`P1-2`/`P1-5`), fix Epoch 0 `T = 1.0` (`P1-3`), and mask self-raise on sole auction bid (`game-v2-050.json` & `train-seat-design.md:188`).
2. **4× game diversity + ~2–3× games/hr:** Implement **KataGo playout cap randomization** + early-epoch sim warmup (`P1-12`), plus **TD($\lambda$) / higher A0GB blending** & **unbiased auxiliary value targets** (net-worth share, corp final price + dividends, ORs left) instead of `value_loss_weight = 0.25` trunk starvation (`P1-4`, `P1-5`).
3. **Clean up `human_starts.npz`:** Drop move-0/early rows, cap 5p reuse, and cut `start_explore_moves` from `20 → 3–5` (`P1-8`).

### Stage C — 1889 v3 Representation, Tile-Laying & Action-Space Redesign (Offline-Testable on `scratchpad/1889-v2-buffer`!)
1. **Fix the map / tile-laying architecture (next deep-dive topic):**
   * Expose `turn_pending_hex` (46th trunk token) + enable `build-distance-design.md` + static map-topology priors (`P2-1`), and design a cleaner map/tile representation & action space (evaluating joint or better-structured tile lays, fixing `PORT` SR features `P2-7 #5`, removing `slot_embed` from `TILE`/`ER_BONUS`, adding `RMSNorm(h_k)` and decoupling `tile_proj`).
2. **De-bottleneck the choice head (`P2-2`):** Replace the single 256-unit shared MLP with a higher-capacity / phase-grouped / cross-choice-aware readout, validated offline on `scratchpad/1889-v2-buffer` to beat v1's policy & value parity decisively!
3. **Trim ~15–25% ply bloat & fix price grids (`P2-3`, `P2-4`, `P2-7`):** Gate/collapse post-buy `STOCK` `"DONE"` (`14.4%` of self-play!), redesign `TRAIN_PRICE`/`PRIVATE_PRICE`/`BID` grids, and add high-leverage missing features (player emergency liquidity, `DIVIDEND` bank-break flag, own-vs-opponent `TOKEN`/`TRACK` split).

