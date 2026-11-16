# Shikoku 1889 Train Seat Design

**Status, 2026-11-14: designed, not built.** Nothing here is in the engine, the
search, a model, or the pipeline. Section 8 lists what is still to be decided.

A **train seat** is one player in a self-play game whose search adds a bonus
for ending the game with a late train. The network learns a second per-player
output to supply that bonus, the **train credit**. The other players search as
they do now and are not told. The aim is to produce games in which one player
leaves the stalled economy, so that the win value learns what follows.

## 1. Why

Every 1889 run so far stops buying trains at the 5s. v2 at epoch 14, 4-player
games from the opening (`runs/1889-v2`; v1 is the same within noise):

| Epoch | 6s a game | Ds a game | Phase-5 withholding | Richest corp's cash at the 5s |
|---|---|---|---|---|
| 2 | 0.94 | 1.40 | 28% | ¥604 |
| 5 | 0.22 | 0.07 | 7% | ¥559 |
| 14 | 0.02 | 0.00 | 3% | ¥459 |

- **The models unlearned late trains while play was near-random.** The win
  value's evidence on 6s and Ds from the opening dates from epochs 1-4, when
  the buyers could not use them.
- **The stall is a treasury problem.** Pars average ¥69, so a corp floats with
  about ¥685 and pays out every dividend. It never holds the ¥630 for a 6 or
  the ¥800-1,100 for a D. Leaving the stall takes a higher par and several
  withheld dividends, which a search of 800-1,600 simulations does not find by
  accident.
- **The models do buy late trains when the money is there.** Games started
  from human positions (a quarter of each epoch, starting near move 275) still
  buy 0.71 6s and 0.36 Ds a game at epoch 14. Those games have not carried the
  habit back to the opening: their phase-5 withholding is 2%.
- **The hypothesis** is that never buying a late train is a local maximum: it
  holds while every player does it, and a player who builds a treasury and
  buys the D, which rusts every 4, would beat that table. Self-play has no way
  to test it, since no seat tries.

## 2. Train credit

A player's train credit is read from the game's final state: the best train
held by any corp the player presides over.

| Best train held | Credit |
|---|---|
| D | 1.0 |
| 6 | 0.5 |
| 5 | 0.25 |
| none of these | 0 |

- **Held at the end, not bought.** The final state shows who holds a train but
  not who bought it. Reading holdings needs no purchase history, so the
  search's terminal nodes and games started from a position compute it as they
  compute net worth. Under the run's `train_sale_same_president` rule a train
  only changes president when its corp does, and 5s, 6s and Ds never rust, so
  the two definitions differ only when a presidency changes hands.
- **Credit for a 5** is not in the original proposal. It gives the bonus a
  slope in opening games, where 1.8 fives a game are bought and almost no 6s.
  Section 8 lists it as open.
- **`Game.terminal_aux(state)`** returns the credits in canonical player
  order, or `None` for a game without one (RSS).

## 3. The model

- **A second head on the PLAYER rows,** `train_head`, the shape of
  `value_head` with a sigmoid. `cfg.train_credit_head` (default off) adds it.
- **Output.** With the head, the forward's second output is
  `(batch, 2 * num_players)`: the win values, then the credits, each in
  canonical order. `ModelInputSpec.value_dim` is `2 * num_players`. Zero-sum
  centring applies to the win block only.
- **Evaluators** slice both blocks to the game's player count and return
  `(2 * n,)`; `evaluate_terminal` appends `terminal_aux`. A model without the
  head returns `(n,)` as now.

## 4. Search

- **The tree keeps both blocks.** `value_sum` and `value_sums` widen to
  `2 * n` columns and back up all of them. The win columns stay unblended, so
  A0GB targets for both heads read straight from the tree.
- **The bonus is applied at selection.** `_select_child_impl` takes a
  per-player weight vector, zero by default. For the acting player `p` with
  weight `w[p] > 0`, Q is `win[p] + w[p] * credit[p]`. With `w[p] == 0` the
  credit column is not read: a locked edge holds `-inf` there, and
  `0 * -inf` is NaN. With all weights zero, selection is what it is today,
  which RSS and every old checkpoint rely on.
- **Only the train seat's own searches carry its weight.** When another player
  is at the root, every weight is zero, so that player models the train seat
  as a copy of itself. This keeps the role hidden in the search as well as in
  the inputs, and it matches live play, where the bot will model a human the
  same way.
- **No subtree reuse across a change of weights.** A reused tree's visits were
  spent under the other objective. When the weight vector differs from the
  previous search's, the search starts a fresh root. This costs NN calls in
  train-seat games only, mostly in stock rounds; measure it in the first epoch.
- Tournaments, live play and analysis pass no weights.

## 5. Self-play, replay and training

- **Schedule.** `bonus_game_fraction` (0.25) of each player count's games have
  one train seat, drawn uniformly, with weight drawn uniformly from
  `bonus_weights` ([0.25, 0.5, 1.0]). The draw is seeded apart from the run's
  generator, as the start schedule is, and is independent of it. At 4 players
  a place is worth about 0.5 of win value, so the three weights price a D at
  half a place, one place and two.
- **Start epoch.** `bonus_start_epoch`: train seats begin once every row in
  the buffer window carries a credit target (3 epochs after the head starts
  training, at `buffer_epochs` 3). Before that the head's output is noise.
- **Targets.** A new replay column `credit_targets`, `(rows, max_players)`,
  NaN where unknown (rows saved before it, and padded seats). Its value is the
  same blend the win value uses: `alpha * A0GB + (1 - alpha) * terminal_aux`.
  Every row of every game gets one, train seat or not.
- **Policy.** Replay flag bit 1 marks a row whose decision was searched with a
  weight. The policy loss leaves those rows out, since their targets answer a
  different objective. They are stored without a priority, so prioritized
  sampling draws them at the mean rate. About 6% of 4-player rows are
  affected.
- **Loss.** `credit_loss_weight` (0.25) times binary cross-entropy against the
  soft target, over real players of rows with a known target.
- **Win value.** Trained on every row as now. In train-seat games it learns
  what happens to everyone when one player goes for a late train, which is the
  point. It also averages the train seat's own outcomes into positions it
  cannot tell apart from a regular seat's, a bias of the size of the seat
  fraction.

## 6. How to judge it

Train-seat games log to `self_play_bonus_<n>p` and stay out of
`self_play_aggregate` and `self_play_<n>p`, so those series remain comparable
with the epochs before. The new group adds, by weight: the train seat's
credit, and its score against the other seats (the share it finished ahead of;
0.5 is even).

1. **The mechanism works** if train seats in opening games end with a 6 or D
   far more often than regular seats do. If they do not at any weight within
   about 10 epochs, the prior is holding the search back: Section 8's second
   policy head is the next step.
2. **The hypothesis is confirmed** if a train seat scores 0.5 or better. A
   score below 0.5 does not refute it, because the seat gives up win value for
   credit by construction.
3. **The outcome that matters** is in regular opening games: `trains_bought_6`
   and `_D`, `withhold_share_5`, `par_price` and `corp_cash_max_5s` moving
   toward the human baselines (model-design.md §6.6) without a train seat in
   the game.
4. **Strength.** A tournament against the checkpoint from before the change,
   with no weights, must not be lost.

If train seats reach late trains, score well under 0.5 at every weight, and
regular games do not move after about 20 epochs, the stall is not a local
maximum against this field. Set `bonus_game_fraction` to 0 and keep or drop
the head.

## 7. Sub-steps

1. `Game.terminal_aux` and 1889's train credit, with tests against played
   games.
2. The head, `value_dim`, the evaluators and the eval server's value width.
3. The search: wide sums, the selection weight, the fresh root. RSS search
   results unchanged with no weights.
4. The schedule, the replay column and flag, the loss, the stats, the config
   fields.
5. A script that adds the head to an existing checkpoint (weights, optimizer
   state, config), and a rerun of the cloud profile, since the output width
   changes the compiled graphs.

## 8. Decisions

**Open:**

- **Resume or start fresh.** Recommended: resume the v2 run from its latest
  checkpoint with the head added. The experiment is whether a trained, stalled
  model can be moved, and a fresh run spends 15 epochs getting back here.
- **Credit for a 5** (0.25), or the original 1 / 0.5 / 0.
- **`bonus_game_fraction`** 0.25 with one seat a game, against the original
  25% of seats. One seat a game tests a single deviating player and leaves
  three quarters of games untouched.
- **`bonus_weights`** [0.25, 0.5, 1.0], or one fixed weight. Three weights
  show in one run how large the bonus has to be; each then has a third of the
  games.
- **`credit_loss_weight`** 0.25.

**Deferred:**

- **A second policy head for the train seat.** The train seat's search starts
  from the win policy's prior, which rarely proposes withholding or a high
  par. A head trained on the flagged rows would give it its own prior and
  recover their policy data. Build it only if step 1 of Section 6 fails.
- **Masking a raise of one's own sole bid** in the auction. Separate from
  this design; held for the stock and auction review.
