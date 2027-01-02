# Shikoku 1889 v3 Design: train by policy gradient, not by search

Status: dated 2026-12-22, last results 2026-12-30; experiments continue. The first long run, a day at each of two sizes, met its marks (4.1). The user approved step 1 of Section 3, the trainer, which is built (`train/ppo/`); the later steps
are proposals. The experiments ran from `scratchpad/v3_experiments/` (gitignored) on the local 9070 XT.

**Measured** marks a result from those experiments, **Inferred** a reading of them, and **Pending** a run still going. Match results are 2v2 at 4 players on the raw policy unless noted: the mean terminal
value of side A's seats, from -1 to +1, where 0 is even and ± is one standard error.

## 1. Summary

1. **Replace AlphaZero self-play with PPO self-play.** Search was not improving v2's policy, so training on it had little
   to teach (2.1). PPO on one local GPU passed v2@57 within minutes and kept improving (2.2).
2. **Use a network about a third of v2's size for short runs:** d_model 192, 8 layers, 4.4M parameters (2.3, 2.13). Past about 5,000 iterations three times that size (d256, 15 layers) is stronger at equal games (section 4). After a day's training the two are nearly level, since the small one had started ahead (4.1).
3. **Train the critic on fresh games, and on their final results rather than GAE targets** (2.4, 2.13). It is the largest gain from one change so far, measured from trained
   networks. From random weights it hurts, so switch once play has settled (`value_targets`, `final_from`).
   Half the games start from varied positions; one early pair gained a little from it on human-like ones (2.8), a later one nothing (2.13).
4. **Take four cheap input groups; leave the hex rows out** (2.5).
5. **Shorten the game's decision list** by 15-20% with changes shown to lose nothing, or almost nothing (2.6).
6. **Judge runs by cross-play between checkpoints,** not by a score against v2, which saturates (2.2), and always from the opening as well as from SR1 (2.10).
7. **Do not reward a D-train economy** (2.7). Training against a separate network that plays one teaches how to beat it. It also makes value
   estimates on human games more accurate, mostly by making them less confident. At half the games it costs ordinary strength (2.9).
8. **Change the auction rule used in training.** The current pass cap lets self-play collapse into a bidding war that ruins one player; a small change
   prevents it at no cost in strength (2.10).
9. **Train on the third of the decisions that carry the policy gradient.** It doubles the games an hour and lost nothing (2.11).
10. **Once play has settled, keep withholding in play for a while** (2.7), **then seat the network alone in half the environments among a mix of networks that always pay dividends, that withhold and that lean on human play,** and average the weights over the end (2.13, 2.14).
    The first form had payers only. At half the games (`mnd`) it does best alone among payers but falls behind self-play at even tables; at a fifth (`mqc`) it gains less there and gives nothing up. The fifth held in three pairs of runs, one of them from random weights.
11. **Look-ahead by play-outs beats copies of the network by about 0.7 a game, but the same moves gain little or nothing against other networks** (2.14). Its verdicts, trained on, do not carry over to new positions either.
    So it is no stage of training. At play time it is as good as its model of the others: `scc` among three human-like networks gains 0.22 ± 0.06 a game with a near twin of them in its play-outs, and loses 0.17 ± 0.11 with itself there. In 48 whole games among three `cool2` it gained 0.15 ± 0.08, a tenth of what its play-outs promised. What it finds pays in the economy it plays in, not among networks of the other style.

12. **A day of training pays at both sizes, and neither levels off** (4.1): each doubling of a network's iterations still adds about 0.1 a game against networks it never met.
13. **The strongest networks are small ones distilled from the one-day run's, with the planning inputs and the certainty cap** (4.2), trained half as long again (4.3). They still improve, by less each time.
14. **Judge a change by its worst kinds of opponent, not by one average** (4.3). Opponents drawn seat by seat gain at mixed tables what they lose against three alike; no scenario tested breaks a network; more prediction targets leave the critic as it is.

## 2. Evidence

### 2.1 Why v0-v2 stalled: search stopped improving the policy

**Measured:** v2@57 with search against v2@57 without it.

| Simulations | From | Games | Value for the searching side |
|---|---|---|---|
| 800 (v2 trained at 800 to about 930) | the opening | 96 | -0.008 ± 0.035 |
| 64 (its first 8 visits go to 8 different moves, which can hurt small searches) | the opening | 96 | +0.069 ± 0.031 |
| 200 | human games, 2nd quarter | 192 | +0.011 ± 0.016 |
| 200 | human games, 3rd quarter | 192 | -0.001 ± 0.014 |
| 200 | human games, last quarter | 192 | -0.001 ± 0.007 |

- Both full-game rows pooled: +0.035 ± 0.023. A small gain is not excluded, a large one is.
- The match tool was checked: whole games match a plain `run_search` loop, and with uniform priors, v2's value head and 64
  simulations beat random play by +0.225 ± 0.050.
- The search targets are not worthless: a small model distilled from the replay buffer beats v2@57 by +0.130 ± 0.018. That
  could be averaging over epochs rather than search; it was not separated.
- **Search does help RSS.** The same test on RSS epoch 240 (`v3-09-20-26`), 200 simulations against its own raw policy, 96 games:
  +0.145 ± 0.027 with the hidden deck redrawn for each search, +0.092 ± 0.038 with the true deck, which RSS search can see. Playing the
  raw policy at half the temperature gives +0.028 ± 0.026, so little of it is sharper play. This is one RSS checkpoint.
- **Inferred:** a game has about 500 decisions, so one decision moves the expected result by far less than the value
  head's error, and a search cannot rank the moves. A policy gradient averages the same signal over thousands of games.

### 2.2 PPO

Self-play PPO: every seat plays the current policy; the critic predicts every player's terminal value; advantages are GAE
(λ 0.98) over all decisions; an average of the weights is what gets evaluated. 2,048 parallel games, 64 steps an iteration.

**Measured, run `p1`:** started from the distilled model (7 minutes of training on v2's buffer), then 40 minutes of PPO,
16,132 games. For scale, v2 took about 44 minutes an epoch, some 42 hours to epoch 57 (from checkpoint times).

| Checkpoint | Minutes | Games | v v2@57 | Top score |
|---|---|---|---|---|
| distilled start | 0 | 0 | +0.130 ± 0.018 | 62% |
| iteration 10 | 6 | 2,033 | +0.318 ± 0.015 | 84% |
| iteration 30 | 18 | 6,889 | +0.397 ± 0.011 | 90% |
| iteration 60 | 35 | 14,303 | +0.371 ± 0.016 | 86% |

- **The score against v2 saturates; strength does not.** The final checkpoint beats iteration 50 by +0.112 ± 0.020 and
  iteration 30 by +0.205 ± 0.017.
- **It holds with search.** Iteration 20 against v2, both at 64 simulations: +0.283 ± 0.026. Iteration 30 with no search
  against v2 at 200 simulations: +0.396 ± 0.021, top score 91%.
- **It is not only a counter to v2:** iteration 10 beats v0@58 by +0.274 ± 0.029.
- **It does not need v2's games.** `p1` started from a model distilled from them; run `s2` started from random weights (45 minutes,
  38,863 games, varied starts and some past opponents, higher learning rate). Its games never include v2, which only appears in evaluation.

  | `s2` at | Minutes | Games | v v2@57, opening |
  |---|---|---|---|
  | iteration 30 | 10 | 4,483 | -0.566 ± 0.003 |
  | iteration 45 | 15 | 9,371 | -0.254 ± 0.016 |
  | iteration 75 | 26 | 19,918 | -0.019 ± 0.021 |
  | the end (384 games) | 45 | 38,863 | +0.104 ± 0.016 |

  From human positions it scores +0.083 ± 0.016 (first quarter) and -0.002 ± 0.017 (second) against v2. The end beats iteration 90 by
  +0.198 ± 0.011, so it was still improving fast. For scale, v2@20 scores about -0.36 against v2@57. The speed comes mostly from cheaper
  games: v2 had played about 28,500 by epoch 57, at 800 or more evaluations a decision instead of one.
- **`1889-v3.json` itself learns from random weights, and faster than `s2`.** Run `fs`: 300 iterations, 106,000 games, 48 minutes with its matches.
  Against v2@57: +0.214 from the opening, +0.184 from SR1, +0.129 and +0.033 from quarters 1 and 2 (± 0.02). At iteration 20 it bought 1.4 Ds a
  game, playing nearly at random; from iteration 30 on, none.
- **Not every run from random weights gets that far.** A repeat on the 5090 (`fsc`) differs only in its human positions, some now held out, and its number of workers. It
  stayed at ¥65 pars with one 5 a game, scored +0.049, -0.099, +0.022 and +0.006 against v2, and loses to `fs` by 0.27 from SR1. The two look the
  same up to iteration 60; then `fs`'s learning rate fell to about 0.0006 and `fsc`'s stayed near 0.0013. With the ceiling on the rate lowered from 3 times
  `learning_rate` to 1, two seeds did as well or better (300 iterations, 2v2, ± 0.01):

  | Lower ceiling against | Opening | Start of SR1 | Human games, quarters 1 / 2 |
  |---|---|---|---|
  | the stuck run, same seed | +0.436 | +0.327 | +0.170 / +0.033 |
  | a second seed at the old ceiling, not stuck | +0.152 | +0.026 | +0.021 / +0.005 |

  So one of three runs got stuck at the old ceiling and neither of two at the new one: too few to call it cured, but it costs nothing.
  `1889-v3.json` has the new ceiling.
- **Every run from random weights first settles on ¥65 pars and about one 5 a game, and leaves that at its own time.** Of eight on the 5090, four left at about iterations
  150, 210, 240 (`fslr`) and 270, and four had not by 300: `fsc`, both runs on final results (2.13), and one with another network design. "Stuck" may only mean late.
  A match after 300 iterations therefore compares mostly who left first. To compare designs, let each copy a trained network, then train it on (as the size test did, 2.13).
- **A distilled start saves about an hour and a half, not strength.** At 45 minutes `s2` loses to `p1`'s and `l1`'s final checkpoints by
  -0.229 and -0.247 (± 0.014). After 88 more (`s2c`, 133 minutes in all) it is level with both from the opening, scores +0.370 ± 0.010 against v2
  and beats its own 45-minute checkpoint by +0.408 ± 0.011. From human positions it scores +0.182 ± 0.015 (first quarter) and +0.037 ± 0.017
  (second) against v2.
- **It holds in other settings,** iteration 50 against v2, 240 games each (even share of top scores in brackets):

  | Setting | Value | Top score |
  |---|---|---|
  | 3 players, one seat against two | +0.543 ± 0.023 | 74% (33%) |
  | 5 players, two against three | +0.243 ± 0.020 | 68% (40%) |
  | 4 players, one against three | +0.446 ± 0.027 | 56% (25%) |
  | 4 players, under v2's own engine flags | +0.394 ± 0.014 | 88% (50%) |
  | 4 players, near-greedy (temperature 0.1) | +0.468 ± 0.011 | 95% (50%) |

### 2.3 Size

**Measured** on the local GPU in fp16, training step only, while sharing the GPU, so trust the ratios more than the rates:

| Network | Parameters | Rows a second |
|---|---|---|
| d256, 15 layers (v2) | 13.7M | 4,100 |
| d192, 8 layers | 4.4M | 6,600 |
| d128, 6 layers | 1.6M | 10,700 |

The d192 network, trained for 7 minutes on v2's own search targets, beats v2@57 by +0.130 ± 0.018. So v2 was not short of
capacity. Under PPO a larger one does better at equal games once its last stage is long enough (2.14).

### 2.4 The value head

**Measured** on self-play games from v2's buffer, 655 of them held out from the small models below (value error, lower is better):

- **v2's value head memorized its games.** At the start of the first stock round its predictions correlate 0.46 with the
  outcome for games in its buffer and 0.11 for new ones. On the 281 games v2 never trained on, its error
  there is 0.38, worse than predicting zero (0.34).
- **The number of games matters most.** A 1.6M-parameter model trained on 500, 2,000 and 4,045 games reaches 0.166, 0.125 and 0.117.
  Thousands of rows from one game share one outcome, so more rows from the same games add little.
- **Value-head structure matters little.** Best error after 800 steps, seed 0: v2's head 0.117; value built from holdings
  0.115; an added net-worth target 0.121; dropout 0.117. A value head cut off from the trunk's gradient is much worse (0.177).
- **Bootstrapped targets help a little:** TD(λ) at 0.995 gives 0.115, mostly by slowing the memorizing.
- **On human games** (87 games, 49,238 positions) v2's error is 0.282, worse than a net-worth formula (0.256). The distilled
  model scores 0.237, `p1`'s final checkpoint 0.246, and `l1`'s 0.231. The distilled model and `l1` are clearly
  better than the formula (-0.018 and -0.024, both 95% intervals below zero); `p1`'s final is not. `l1` started games from these
  87 games' positions, though it never saw their results.

On-policy PPO sees each game once and then discards it, which removes the cause instead of treating it.

### 2.5 Inputs

A prototype layout 4 (local branch `v3-layout4-prototype`, tested against recomputed values) adds five groups. **Measured** offline:
d128, 6 layers, 1,000 steps, two seeds, error against v2's search targets on held-out games.

| Added to layout 3 | TRACK | TOKEN | TILE | All decisions | Value |
|---|---|---|---|---|---|
| Four cheap groups (own/opponent split, rivals' route gains, train finance, log scales) | -10.0% | -9.4% | -3.3% | -1.0% | +0.2% |
| The same plus 27 plain-hex rows | -12.3% | -12.0% | -5.3% | -0.3% | +1.4% |

- Both seeds agree on TRACK, TOKEN and TILE. The four groups were not separated from each other.
- **Layout 3 has since taken over part of them** (`track_offers`, December 28): what each lay does to the runs of the actor's other companies and of rivals'. Of the prototype's four groups that leaves, checked on 16,000 positions of `so_dayS256`'s own play (December 30):
  - *New information:* whose income a token takes. TOKEN 0-3 pool the actor's other companies with rivals'; of 400 token decisions 71 have a token that hurts another company, and in 38 of those it hurts one of the actor's own. The network can only infer it from who runs through the city.
  - *Worked out from what is there:* the train finances, log scales, the largest rival's gain from a lay, and own and rival reach.
  - *Missing from both:* the D trade-in (`v3-inputs`). At 48 of 411 dividends with Ds on sale the company is at its limit with a 4, 5 or 6 to trade in, and nothing shows what that would earn.
- **Built December 30, as one option: `planning_inputs`** ([`token-data-1889.md`](../token-data-1889.md), "The planning inputs"). A token's losses split into rivals' and the actor's own; the D trade-in; how many ORs of withholding a company's next train takes, and what it earns back;
  and build distance (2.13) with the price of each route, free on pure mountains for the company that owns Sumitomo. Also how many spaces lie below a company's spot in its market column: 24% of companies on the market have none, so sales can't lower their price, and 22% have more than five. Either final network converted to it plays the same until it trains. **Not tested in training,** and not to be judged by a short run: what build distance should help with, joining the parts of the map, is learned late (4.1).
- **Take the four cheap groups. Leave the hex rows out:** they add about 60% to the forward cost (on CPU) for 2 to 3 more points.
- The targets come from a search that never saw these inputs, so this understates or misstates their worth in play. **The groups
  were not tested in PPO.**

### 2.6 Action space

**Measured** on 655 self-play and 87 human games. v2 plays about 577 decisions a game.

| Change | Plies saved a game | What is lost |
|---|---|---|
| A stock buy ends the turn; add "buy c, then sell c" slots | 77 (13.4%) | 0.15% of turns differ, only in the "bank broken" flag; and "buy c, sell c, then sell d" in one turn, which v2's search picks 0.2 times a game |
| AUCTION opens at the minimum bid; drop the 16-point bid grid | 6 (1.0%) | jump bids, 0.9% of human bids |
| A corp buys a private at the maximum price | 5 (0.9%) | 4% of human prices |

The savings depend on who plays. For a PPO checkpoint (`long1`, iteration 60; 96 games) the first change cuts a game from 519 to 450 decisions
and all three cut it to 414 (-20%), because it bids longer auctions than v2. At the start of training the change costs nothing measurable:
+0.016 ± 0.018 for the first change alone against the same checkpoint without it, 256 games.

**Measured, `d7`:** all three changes, 75 minutes of PPO, otherwise as `c1`. It is level with `c1`; 384 games a cell:

| `d7` against | Opening | Start of SR1 | Quarter 1 | Quarter 2 |
|---|---|---|---|---|
| `c1` | -0.025 ± 0.014 | -0.023 ± 0.015 | +0.013 ± 0.016 | +0.018 ± 0.016 |
| `long1` iteration 60, the start of both | +0.045 ± 0.011 | +0.082 ± 0.015 | +0.067 ± 0.015 | +0.074 ± 0.016 |

So it loses nothing and gains nothing measurable in 75 minutes. The later starts are positions from human games. **Pending:** the inputs of 2.5
in PPO.

**`train_price_keep_one` (the user's idea; an option, off by default, for the next long run).** A corp that pays its whole treasury for a sister corp's train has ¥0, and then can't buy another corp's train when its own rusts: the president's money may not. In a game of `so_dayS256` that ended in a bankruptcy.
With the option the top price is the treasury less ¥1. Over 64 whole-treasury purchases with 64 play-outs each way, keeping ¥1 is worth -0.005 ± 0.007 to the mover and lowers their own bankruptcies from 1.1% to 0.8%: free on average, and it rules out a rare disaster. Whole treasuries pay for 46% of a game's 11.8 train purchases that have a price to choose.

### 2.7 The economy

v2 pars nearly everything at ¥65, almost never withholds, and rarely reaches the 6s (1.5% of self-play games against 92% of human
games). v0 and v1 drifted the same way ([`v2-design.md`](v2-design.md), 2.1).
The question is whether that is a trap that better training escapes, or what good self-play prefers.

**No 6-train at the end is no fault by itself** (the user, December 28). With all seven companies floated and two trains each, 14 slots, the 3s, 4s and 5s fill 12. If the presidents of the last two slots also run good 3s and 4s, they do well to leave the 6 unbought: nothing rusts. In 6 of the 53 finished human games where
the last 5 was sold no 6 followed, 5 of them with seven companies and exactly two free slots. Our networks do it in the same places. A 6 follows the last 5 this often (384 games each at 4 players, T 0.5):

| | `so_gp36` | `so_all` |
|---|---|---|
| One president holds all the free slots | 47% ± 6 | 35% ± 6 |
| Two do | 96% ± 1 | 89% ± 2 |
| Three or more | 100% | 99% ± 1 |
| The slots' presidents run fewer than two 3s and 4s on average | 97% ± 2 | 100% |
| More than three | 32% ± 9 | 54% ± 7 |

So the counts of 6s and Ds below describe an economy. They do not measure its strength; scores do.

- **High pars lose.** **Measured,** 384 games each, one side held to pars of ¥90 or more where legal: -0.181 ± 0.014 for a
  model trained under that rule (`f1`), -0.163 and -0.173 (± 0.015) for models that were not.
- **Forced into the human pattern, self-play leaves it.** `f1` was held to high pars for 14 minutes and bought 2.7 5s, 0.5 6s
  and 0.07 Ds a game. Four minutes after the rule was lifted it was back at ¥65 pars and no 6s or Ds, and it was weaker than
  `p1` at the same iteration.
- **Human results do not contradict this.** Within 87 human games, a player's first par price is unrelated to the final
  result (correlation +0.02, 95% interval -0.08 to +0.12). Withholding goes with *worse* results (-0.38), though poor
  companies withhold more, so that is not a cause.
- **Some runs move toward later trains by themselves, but not because they are stronger.** Self-play from the opening, 256 games each
  (for `p1` and `l1`, their training games at the end of the run):

  | Model | PPO so far | 5s a game | Average par | v v2@57 |
  |---|---|---|---|---|
  | v2@57 | none | 1.10 | ¥66 | |
  | the distilled start | none | 0.82 | ¥67 | +0.130 ± 0.018 |
  | `p1`, from the distilled start | 40 minutes | 2.30 | ¥71 | +0.37 |
  | `l1`, from the distilled start | 32 minutes | 2.60 | ¥72 | +0.39 |
  | `long1`, continuing `l1` | 51 minutes | 2.36 | ¥71 | |
  | `s2`, from random weights | 45 minutes | 0.70 | ¥65 | +0.104 ± 0.016 |
  | `s2c`, continuing `s2` | 133 minutes | 1.00 | ¥65 | +0.370 ± 0.010 |

  `s2c` is as strong as `p1` and `l1` from the opening (+0.032 ± 0.013 and +0.039 ± 0.016) with an economy that never moved. The distilled start
  did not buy late trains either, so its descendants learned to in PPO. **Inferred:** at this strength there is more than one stable way to
  play, and a run's start or settings decide which it finds. `s2c` also differs in learning rate, λ, entropy bonus and past opponents, so the
  start is not proven to be the cause. `long1`, which buys more, is a little stronger (+0.064 ± 0.017 over `s2c`).
- **A bonus for late trains does produce them.** `x1` is a separate network that played half the seats against a frozen `long1` for 35 minutes.
  Its reward was the result plus a bonus for the best train it held as president at the end (none -1, a 5 -1/3, a 6 +1/3, a D +1), weighted 1.5
  at first and 0.5 at the end. From the opening its seats came to end with a D 31% of the time, from 0.3%.
- **The D economy beat the model it trained against, not the best one.** 384 games a cell, ± 0.018 or less:

  | `x1` against | Opening | Human games, quarters 1 / 2 / 3 / 4 |
  |---|---|---|
  | `long1` (its training opponent) | +0.194 | not run / not run / -0.037 / -0.017 |
  | `c1` (`long1` after 75 more minutes of plain PPO) | -0.040 | -0.032 / -0.068 / -0.057 / -0.036 |
  | `l1` (weaker than `long1`) | +0.025 | |

- **It does not survive without the bonus.** `y1` continued `x1` in plain self-play. In 16 minutes it went from 2.4 Ds a game and ¥88 pars to 0.1
  and ¥74, while scoring -0.222, -0.158 and -0.076 (± 0.02) against `c1` at 10, 20 and 30 minutes.
- **Withholding is rejected, not forgotten.** In `w1`, the policy of `c1` was reset to withhold at 20% of its dividend decisions, with everything else
  kept (KL 0.0013 on other moves). Plain self-play cut that to 0.4% in two minutes and 0.02% in four.
- **But sometimes it pays, and no network can find out when.** 100 dividends from 100 self-play games of `cool`, each side played out 96 times: withholding costs 0.143 ± 0.020 on average and is
  worse by two standard errors in 81, but better in 5, by up to 0.35. `cool` gives it at most 0.007%, so training never sees it. A second sample of 40, where withholding buys a train at
  once: -0.106 ± 0.033 on average, clearly better in 4. In a game the user reviewed, KO spent its last yen in OR 4.1 and paid out ever after, so no token and no hex upgrade was
  affordable; withholding in OR 5.1 was better by 0.18, and led to 1.25 6s instead of none.
- **Kept in play, it is learned.** `wf47` trained `finlong` (at 2,880) for an hour with a loss that keeps the chance of withholding at 5% or more at every dividend
  (`withhold_floor`); `c47` is the same hour without. It came to withhold 13.5% of its dividends, as humans do (13%), and its games buy 1.7 6s and 1.4 Ds, against 0.3 and 0.1.
  It learned when: where it gives withholding over 50% (41 of 397 audited dividends), withholding is better by 0.127 ± 0.033; at the floor (331) it is worse by 0.090 ± 0.009.
  `wfree` trained it 40 minutes more with no floor: withholding fell to about 4%, still falling, but the strength stayed. At SR1, ± 0.02, quarters 1 and 2 much alike:

  | One seat or two of A | `wf47` v `c47` | `wfree` v `c47` | `wf47` v `cool2` |
  |---|---|---|---|
  | two A, two B | +0.165 | +0.113 | +0.115 |
  | one A, three B | -0.125 | -0.037 | -0.202 |
  | one B, three A (B's score) | -0.456 | -0.332 | -0.442 |

  Most of a table settles whether the late trains come, and the outsider pays. At even numbers the withholders win, though `cool2` had 720 more iterations.
  Alone among three `cool2`, `wfree` does as badly as `wf47` before the first operating round (-0.178 at SR1), better after it (-0.065 and -0.029 in quarters 1 and 2).
- **It repeats, from another network and with the committed trainer.** `wfl` and `wcl` are `cool2` and 480 more iterations at the usual learning rate, with `withhold_floor` 0.05 and without:

  | Match, ± 0.01-0.02 | opening | SR1 | quarters 1 / 2 / 3 |
  |---|---|---|---|
  | two `wfl`, two `wcl` | +0.215 | +0.160 | +0.151 / +0.095 / +0.045 |
  | one `wfl`, three `wcl` | -0.035 | -0.096 | -0.058 / -0.043 / +0.018 |
  | one `wcl`, three `wfl` | -0.362 | -0.374 | -0.327 / -0.242 / -0.107 |
  | two `wfl`, two `cool2` | +0.114 | +0.136 | +0.157 / +0.068 / +0.044 |

- **And a third time, from a network with nothing of v2 in it.** `wfl2` and `wcl2` are the same pair from `two_long` (2.13), with another seed:

  | Match, ± 0.01-0.02 | opening | SR1 | quarters 1 / 2 / 3 |
  |---|---|---|---|
  | two `wfl2`, two `wcl2` | +0.096 | +0.181 | +0.163 / +0.108 / +0.043 |
  | one `wfl2`, three `wcl2` | -0.091 | -0.048 | -0.100 / -0.040 / +0.015 |
  | one `wcl2`, three `wfl2` | -0.482 | -0.408 | -0.344 / -0.276 / -0.072 |

- **From random weights it does not help.** `wfr` is `two_gae` (2.13; 900 iterations, seed 42) with the floor from the start. It left the ¥65 phase only after 500 iterations, and ended behind `two_gae`: -0.137 from
  the opening, -0.056 at SR1, -0.034, -0.008 and -0.009 in quarters 1 to 3 (± 0.01). One run, and runs leave that phase at very different times (2.2), but nothing speaks for it. Switch the floor on once play has settled.
- **Then take the floor off if you like: the style lasts.** `wflc` is `wfl` and 240 small-step iterations with no floor: the strongest network yet, and its games still buy 1.7 6s and 1.3 Ds.
  `wfreeb`, 60 more minutes of `wfree`, held at 4-7% withholding: it settles there instead of dying out. A lone seat among `cool2` is still behind, most from the opening:

  | Match, ± 0.01-0.02 | opening | SR1 | quarters 1 / 2 / 3 |
  |---|---|---|---|
  | two `wflc`, two `wfl` | +0.087 | +0.077 | +0.066 / +0.046 / +0.016 |
  | two `wflc`, two `cool2` | +0.216 | +0.240 | +0.229 / +0.152 / +0.066 |
  | one `wflc`, three `cool2` | -0.247 | -0.059 | -0.049 / -0.051 / +0.025 |
  | one `cool2`, three `wflc` | -0.513 | -0.501 | -0.518 / -0.361 / -0.152 |

  Its gain over `wfl` is that of the small steps (2.13), not of lifting the floor. `wf2c` and `wf2f` are the same 240 small-step iterations from `wfl2` without and with it: two against two -0.040, +0.004,
  +0.013, +0.009 and -0.001, and one among three of the other +0.050 and +0.016 for `wf2c` and -0.107 and -0.049 for `wf2f` from the opening and SR1, hardly anything after. No clear difference.
- **It is no general cure.** `wfpb`, `wf47` with a floor on every par price (3%) and train purchase (2%) as well, lost to `wf47` (-0.140 from the opening, -0.095 at SR1): it left a little less value
  at those decisions, but played ¥100 pars and withheld less. The floor suits a move that has vanished, not one the policy already weighs.
- **Not yet known: what it is worth against strong humans.** Alone among three clones of human play `wf47` was a little worse than `c47` (0.717 against 0.736 at SR1), and `wfree`, rid of the forced
  withholds, level with it (0.742).
- **It is one case of a general fault: near-certain, and sometimes wrong.** Of 530 audited decisions of `finlong` with a first choice above 99.9%, the second choice was better by two standard
  errors in 11% (2% by chance). On average the sure choice is right (the second costs about 0.1).
- **Humans were far off then:** 92% of their games reach the 6s, and no run without the floor withholds.

- **A start from human play goes the same way.** `h1` began at a clone of the human games (2.12), which withholds 13% of its dividends, as humans do.
  Within 15 iterations that was 1.6%, soon none, and its games ended at 2.6 5s, 0.06 6s and 0.01 Ds with ¥71 pars.

**Inferred:** the ¥65-75 par, 5-train economy is where self-play settles from four directions: forced high pars (`f1`), a D bonus (`y1`),
restored withholding (`w1`) and human play as a whole (`h1`). That does not make it the better economy: whichever style holds the majority of a table
beats the outsider, and a critic trained on final results buys more late trains unasked (2.13). The first three change one habit at a time; `h1` changed all of them, though only as far as its
clone had learned them (0.3 Ds a game against most human games). All of it is models judging models. Do not reward an economy in the main network. A D player is useful as an *opponent*: `long1`
lost to one, and humans will play that way (2.9).

### 2.8 League and randomized starts

**Measured, run `l1`:** as `p1`, but half the games start from varied positions (human games, random stock rounds, random
mid-game economies) and in 30% of games half the seats are played by earlier snapshots. 32 minutes, 15,168 games. Matches
use 384 games. The first column gives the scale: how far v2 itself came between epochs 20 and 57.

| Start positions | v2@57 v v2@20 | `p1` v v2@57 | `l1` v v2@57 | `l1` v `p1` |
|---|---|---|---|---|
| The opening | +0.36 | +0.37 | +0.39 | +0.078 ± 0.015 |
| Human games, 1st quarter | +0.256 ± 0.015 | +0.124 ± 0.016 | +0.188 ± 0.015 | |
| Human games, 2nd quarter | +0.158 ± 0.016 | +0.030 ± 0.016 | +0.072 ± 0.016 | +0.072 ± 0.016 |

- **PPO's lead is much smaller on human-like positions.** It is strongest in the positions its own play reaches. This is the
  main reason not to judge v3 by games from the opening alone.
- **Varied starts are what helps, and only a little.** `l2` has the varied starts without the past opponents. All at iteration 30,
  384 games a cell:

  | Start positions | `l2` v `p1` | `l2` v `l1` |
  |---|---|---|
  | The opening | -0.006 ± 0.016 | -0.014 ± 0.015 |
  | Human games, 1st quarter | +0.016 ± 0.016 | -0.005 ± 0.016 |
  | Human games, 2nd quarter | +0.051 ± 0.016 | +0.021 ± 0.016 |

- **Past opponents show no benefit of their own.**
- **Plain self-play stops improving on human positions.** From iteration 30 to its end, `p1`'s lead over v2 went from +0.156 to +0.124
  (first quarter) and from +0.018 to +0.030 (second), while it beat its own iteration 30 by +0.205 from the opening. `l1` went from
  +0.181 to +0.188 and from +0.046 to +0.072.
- **Longer runs with varied starts do keep improving there.** `c1`, about two hours into `l1`'s line, scores +0.282 and +0.137 (± 0.015) against v2
  from the first and second quarters, where `l1` had +0.188 and +0.072. From the third and last quarters it has no lead worth the name
  (+0.039 ± 0.017 and +0.010 ± 0.017).

### 2.9 An opponent that goes for D-trains

The user's idea: humans will buy 6s and Ds, so v3 should meet players who do. A share of self-play seats aims for late trains, whatever the
main policy prefers.

- **Not in the main network.** `ch1` played both roles with one network, told by an input when it was the D player, in 15% of games. After 10
  minutes its normal play scored -0.166 ± 0.017 against its own start; the same run without D players (`c1`) scored +0.019 ± 0.013. Its D
  players reached a 6 in only 4-11% of seats.
- **A separate network does reach the Ds** (`x1`, 2.7), so it can play the part.
- **Training against it teaches how to beat it, and so far little else.** `m2` ran as `c1` did, 75 minutes from `long1`, but with `x1` in half the
  seats of 20% of its games. 384 games a cell, ± 0.017 or less:

  | Match | Opening | Human games, quarters 1 / 2 / 3 / 4 |
  |---|---|---|
  | `m2` v `x1` | +0.251 | +0.107 / +0.095 / +0.078 / +0.028 |
  | `c1` v `x1` | +0.105 | +0.069 / +0.073 / +0.059 / +0.028 |
  | `m2` v `c1` | -0.056 | +0.002 / +0.011 / -0.006 / -0.003 |
  | `m2` v v2@57 | +0.402 | +0.246 / +0.140 / +0.035 / +0.003 |
  | `c1` v v2@57 | +0.448 | +0.282 / +0.137 / +0.039 / +0.010 |

  The gain from the opening is large (+0.146). On human positions it averages +0.026 ± 0.014 over the first three quarters, close to noise.
  It costs about 0.05 against ordinary opponents from the opening. `c1` beats `x1` without ever having met it.
- **It lowers the value head's error on human games.** (That error mixes the critic's quality with how unlike the network's own games they are.) Value error on 49,238 positions of 87 human games, lower is better. `m2` and `c1` had
  the same start positions, seed and minutes:

  | Positions | `c1` | `m2` | Difference, 95% interval | v2@57 | Net-worth formula |
  |---|---|---|---|---|---|
  | All | 0.221 | 0.213 | -0.008 [-0.013, -0.004] | 0.282 | 0.256 |
  | 2nd quarter | 0.288 | 0.273 | -0.015 [-0.025, -0.006] | 0.367 | 0.296 |
  | 3rd quarter | 0.197 | 0.182 | -0.014 [-0.023, -0.007] | 0.241 | 0.257 |
  | Phase 5 | 0.214 | 0.192 | -0.022 [-0.033, -0.012] | 0.261 | 0.245 |
  | Phases 6 and D | 0.073 | 0.069 | -0.004 [-0.008, 0.000] | 0.085 | 0.158 |

  The first quarter does not change. The intervals cover the choice of human games, not the luck of a run.
- **The gain is larger than the difference between runs.** Three runs without the D player (`c1`, `d7`, `g1`) score 0.219-0.224, averaged over
  their checkpoints from iteration 60 on; `m2` scores 0.213, and is the best at each of those checkpoints. It is still one run with a D player.
- **A bigger dose costs ordinary strength.** `m3` met `x1` in 50% of its games and trained under the auction rule of 2.10; `g1` is the same run
  without `x1`. 384 games a cell, ± 0.017 or less:

  | Match | Opening | Start of SR1 | Human games, quarters 1 / 2 / 3 |
  |---|---|---|---|
  | `m3` v `g1` | +0.042 | -0.071 | -0.042 / +0.001 / -0.011 |
  | `m3` v `c1` | -0.070 | -0.053 | -0.023 / -0.011 / -0.005 |
  | `m3` v `x1` | +0.313 | +0.199 | +0.170 / +0.138 / +0.100 |
  | `m3` v v2@57 | +0.410 | +0.362 | +0.222 / +0.104 / +0.022 |

  Against its own start its score from the opening fell during the run, from +0.069 at iteration 30 to -0.028 at 210.
- **Most of the value gain is lower confidence.** On human games the PPO networks are too sure early on: the best scale for `g1`'s predictions is 0.46,
  0.70, 0.80 and 0.96 in the four quarters. With each network rescaled that way (fitted on other games, a sixth of the positions), most of
  the gain goes:

  | Network | Share of games with `x1` | Error | Rescaled | Rescaled, against `g1` |
  |---|---|---|---|---|
  | `g1` | 0 | 0.222 | 0.211 | |
  | `m2` | 20% | 0.212 | 0.206 | -0.004 [-0.007, -0.002] |
  | `m3` | 50% | 0.209 | 0.207 | -0.004 [-0.008, +0.001] |
  | `x1` | it is the D player | 0.205 | 0.205 | -0.006 [-0.015, +0.005] |

  Scaling every value alike rarely changes which move looks best, so only the small remainder should help play.
- **A clone of human play is too weak to train or test against.** The distilled model fine-tuned on the human games picks the human's move 71% of the
  time in games it never saw (PPO networks 57-60%, v2 57%). It loses to v2 by 0.40, and to every PPO network by about the same: 0.55 from the
  opening, 0.54 from SR1, and 0.49, 0.38 and 0.17 from the first three quarters. So it cannot tell strong networks apart. Its own games are closer to
  human ones: ¥76 pars, 10-14% of dividends withheld (humans 13%, PPO networks none), but only 0.3 Ds a game.
- **On the 44 games kept from that clone, the D player's gain in value error is gone:** rescaled, `s1` (2.11) 0.194, `m2` 0.194, `m3` 0.195.

### 2.10 The company auction

**Measured** in self-play from the opening at 4 players (16 games a network, temperature 0.5), and in 33 human 4-player games:

| | Most spent by one player, median | Auction decisions a game |
|---|---|---|
| Humans | ¥210 | |
| v2@57 | ¥198 | 34 |
| `s2c`, `l1`, `long1`, `m2` | ¥200-215 | 10-34 |
| `p1` | ¥288 | 128 |
| `c1` | ¥410 of the ¥420 each player has | 136 |

- **A bidding war.** In `c1`'s games all four seats raise Dôgo Railway (face ¥60; humans paid at most ¥85) by ¥5 at a time to about ¥330. One seat ends
  up paying, and its value is -0.9 before the first stock round.
- **Our own rule causes it.** Under `auction_pass_payout_cap` 1, once a round of passes has paid out, a player who can afford the topmost private
  may not pass. Raising some other bid is then the only way not to buy.
- **It is a habit, not good play.** At one decision in the war, playing out each option 96 times gave the raise -0.64 ± 0.05 and the best alternative
  -0.40 ± 0.03. The policy had the raise at 100% and the critic said -0.12.
- **It comes and goes.** `c1` had normal auctions until iteration 150 and the war from 180, when its score against its own start jumped from +0.059 to
  +0.179 from the opening but only from +0.063 to +0.092 from the start of SR1. **So matches from the opening mix strength with auction habits.** Judge
  runs from positions after the auction too.
- **Cash after the auction decides model games, not human ones.** From the same 33 human auctions, `c1` and `m2` playing on give a player +0.41 more
  value for each ¥100 of extra cash (95% interval 0.33 to 0.49); in the human games themselves it was -0.09 (-0.25 to +0.07).
- **Likely reason: in the models' 5-train economy an early company decides the game.** Average result of the players who preside over a floated company
  after the first stock round, and of the others, from the same 33 auctions:

  | Who plays on | Presidents | The others |
  |---|---|---|
  | the humans | +0.02 | -0.02 (± 0.07 each) |
  | `c1` | +0.28 | -0.30 |
  | `m2` | +0.27 | -0.28 |
  | `x1`, the D player | -0.06 | +0.06 |

  It is not that the models float companies alone: they float as many as humans in that round (2.0-2.3 against 2.2), with about as many owners each
  (1.6-2.5 against 2.1). They also sell their privates to companies as humans do (71-72% of them at 1.9-2.0 times face, humans 74% at 2.0).
- **The first stock round is otherwise much better than v2's.** v2 leaves 1.6 parred companies unfloated in it; humans 0.2, `c1` 0.25, `m2` 0.1.
- **A rule that fixes it, in training only:** no bid above twice the face value, which is the most a corp may pay for a private (humans went over it
  once in 87 games), and after the cap a player who can buy the topmost private buys it. `g1` ran as `c1` did, with this rule. Its auctions stayed
  normal for all 75 minutes: at the end 29 decisions, a median of ¥260 for the player who spends most, and -0.42 for the worst seat (`c1`: 136, ¥410
  and -0.90).
- **The rule costs no strength after the auction.** 384 games a cell, ± 0.016 or less:

  | `g1` against | Opening | Start of SR1 | Quarter 1 | Quarter 2 |
  |---|---|---|---|---|
  | `c1` | +0.075 | -0.016 | +0.012 | +0.004 |
  | `m2` | +0.009 | +0.040 | +0.008 | +0.014 |
  | `long1` iteration 60, the start of all three | +0.099 | +0.076 | +0.100 | +0.070 |
  | v2@57 | +0.478 | +0.356 | +0.285 | +0.130 |

  Its value error on human positions is the same as `c1`'s (0.222 against 0.221).

- **A second rule, `auction_minimum_bids` (the user's idea; an option, off by default, on for the long run):** no prices. A normal turn bids the minimum, on privates the player has no bid on; a closed auction offers the minimum raise or the drop.
  Humans hardly use what it removes: 7 second bids and 5 bids over the minimum in all 100 games on disk. Each player bids at most once on a private before its closed auction, so other bids cannot put off the capped purchase for long: at most
  4 such bids a player in random play, against 12 to 26 without the rule. It makes `auction_no_self_raise` redundant. Of `auction_no_stalling`, the limit of twice face then acts only in closed auctions, which otherwise stop only at the players' cash.
  A game with human players must run with it off, as for the other policy options; a bot still sees the position under its own rule.

- **The pass cap itself, not the stalling, forces bad purchases (December 30, the user's point).** Under a cap of 1, whoever is to act after the first round of income must buy the topmost private if they can,
  so the turn order can stick a player with UTF. `auction_no_stalling` closes the last way out. Without any cap nothing ends the auction, since the price only falls for the first private. **Measured,** `so_dayS256`'s auctions, 48 a cell at T 1,
  with minimum bids and without `auction_no_stalling`:

  | Rounds of income in a row allowed | Decisions, 4 players | Rounds of income | Decisions, 5 players | Rounds of income |
  |---|---|---|---|---|
  | 1, with `auction_no_stalling` (as trained) | 13 | 1 | 30 | 1 |
  | 3 | 24 | 3 | 48 | 3 |
  | 10 | 24 | 3 (at most 6) | 76 | 10 |
  | no cap | 24 | 3 (at most 6) | 356 | 65 (at most 114) |

  With 3 players no round of income came up. Random moves take 16 to 20 decisions under every cap, so untrained networks don't stretch the auction; the ones that have learned to pass do. **`auction_pass_limit` 3 takes over in `1889-v3.json`,** without
  `auction_no_stalling`. This network never trained with a pass at such a moment, so what it does there says how long auctions can get, not how well they go. Trained under it, a network plays about as well as before (4.2).

- **Scores that start at SR1 hide a bad auction (December 28).** The user saw it in one game of `so_gp36`: 13 of its 29 bids before the closed auctions raise the bidder's own high bid, and one player of four can float a company alone in SR1.
  `auction_no_self_raise` only bars raising a bid nobody else has bid against. **Measured,** each network's own auctions at 4 players, 96 to 192 each at T 0.5, beside 33 human ones:

  | | Bids before the closed auctions | On a private the bidder has bid on | Nobody can float alone (¥325) |
  |---|---|---|---|
  | `so_gp36` | 24.9 | 54% | 40% |
  | `so_L2` | 8.8 | 18% | 0% |
  | `payc` | 7.0 | 0% | 0% |
  | `so_all` | 5.1 | 0% | 0% |
  | `so_t36`, `so_tm`, `hum` | 4.0 to 4.2 | 0% | 0% |
  | `nC2`, 960 iterations, the rules above | 13.0 | 62% | 0% |
  | `nA2`, the same with `auction_minimum_bids` | 0 | | 0% |
  | Human games | 5.3 | 3% | 0% |

  `so_gp36` was called level with `so_all` on scores from SR1 and quarter 1, which cannot show this. Most comparisons of 2.14 and section 4 since December 23 rest on those two starts alone, so **what they say holds for play after the auction.**
  The opening was left out because its scores swing: two networks play nearly the same auction every time, so a table's games are close to one sample. The answer is to take errors over tables, not over games. From now on opening, SR1 and quarter 1 are reported side by side, and a network that loses from the opening is not called the stronger.
  **The bidding war is one among copies.** Alone among three `so_all`, `hum`, `payc` or `zac`, `so_gp36` bids 1 to 4 times a game, 16% or less of them on a private it already bid on, though it leaves with less cash than three `so_all` (¥245 against ¥324). From the opening it is not behind: against `so_all`
  +0.027 ± 0.026 at the nine tables, +0.030 ± 0.015 among the stand-ins, +0.052 ± 0.063 at 3 players and +0.073 ± 0.025 at 5.
  `nA2` shows the rule's other side: nobody bids at all, and everyone passes until the first private is free.
  **Trained from random weights the rule shows no benefit (December 28).** `nA2` minus `nC2`, one seat among seven kinds of opponents, errors over tables: -0.029 ± 0.023 from the opening and -0.022 ± 0.015 from SR1, where the rule cannot matter, so what is left for the auction is -0.007 ± 0.034. Both are weak
  (960 iterations, about -0.6 at most tables), so this says little about a strong network. `gqA` tests that: the settled recipe from the same trained start as `gq`, with the rule on.
  **Fixed before its result:** the user expects the rule to prove useful, so the long run trains with it unless `so_gqA36` is clearly worse than the mean of `so_gq36` and `so_gq2_36`: behind by more than twice the error over the 29 opening tables at 3 to 5 players. The rule cannot act after the auction, so 0.02 or more behind there is a question, not a verdict (the user): first look for a reason.
  Three to test: the luck of one run (a second seed; quarter 1 falling as much as SR1 points to it), its own auctions giving it fewer kinds of SR1 to practice from (the spread of cash and privates at SR1), and the test positions, which come from auctions under the old rule (score it from positions of its own).
  **Result: it stays in.** `so_gqA36` against the mean of the two runs under the old rule: +0.009 ± 0.015 from the opening over the 29 tables (the two differ by 0.002 ± 0.014 themselves), and after the auction, at 4, 3 and 5 players, +0.012, +0.020 and +0.002 from SR1 and +0.005, +0.014 and +0.005 from quarter 1. So no loss anywhere, and no established gain.
  Among copies it bids 5.2 times a game, and two or more players can float a company alone in 95% of its auctions, against 61% and 1% for the other two. It did not stop bidding, as the weak `nA2` did, nor learn to contest closed auctions (4 raises, 158 drops). `go1mid`, its start, was trained without the rule, so it can be switched on in the middle of a line.
  What the rule takes from a bidder is small. Unable to size a raise, it may find another at its own price and have to go ¥5 over or let go. Our strong networks never use what it removes except repeat bids: of 6,375 open bids among copies (`so_all`, `so_gq36`, `so_gq2_36`, `so_gqL36`, `so_gp36`, 128 auctions each) none was over the minimum.
  They hardly contest closed auctions either: 3 raises against 1,524 drops, so the highest standing bid nearly always wins, and all their competing is done in the open auction.
  A tie counts for the rule: it rules out raising one's own bids, which the recipe learns or not by the luck of the seed.
  **Networks trained under it cope with bids it never shows them (December 29).** One seat from the opening among three of `hum`, `payc`, `zhum` or `rlc` whose bidding is changed: every open bid 2 to 6 steps (¥10 to ¥30) over the minimum, or a raise in 3 of 4 closed auctions. Mean of the four tables:

  | | As they are | Overbidding | Contesting |
  |---|---|---|---|
  | `so_gqA36`, minimum bids | +0.391 | +0.459 | +0.435 |
  | `so_gq36`, `so_gq2_36`, without | +0.397, +0.368 | +0.446, +0.448 | +0.416, +0.368 |
  | `so_dayS33`, minimum bids for its last 1,980 iterations | +0.423 | +0.462 | +0.450 |
  | `so_gp63`, its start, without | +0.411 | +0.469 | +0.423 |
  | `so_dayL33`, as `so_dayS33` but the larger network | +0.446 | +0.443 | +0.412 |

  Under the rule the change is no worse than without it: +0.004 ± 0.021 and -0.019 ± 0.046 among overbidders, +0.035 ± 0.026 and +0.014 ± 0.014 among contesters. The lowest of the 48 scores among changed bidders is +0.23. Only `payc` gains by overbidding, about 0.13 on average against all six networks, with the rule or without; it still loses to each by a wide margin.
  Nor does size matter for it: the matched pair `so_gqL36` and `so_gqC36` (10,800 iterations each) change by +0.083 and -0.002 among overbidders, -0.017 and -0.034 among contesters, the larger one's gain ahead by +0.085 ± 0.034 and +0.017 ± 0.028.
  So no big bidder joins the training opponents. Not tested: one that picks its private with a purpose, or a single one among ordinary bidders.
- **The larger network does not play another style (December 29).** At the same decisions of 128 games among `hum` or `payc`, `so_gqL36` and `so_gqC36` differ on 12.1% of the probability at temperature 0.5 and in 12.8% of their first choices. Two small networks trained apart (`so_Ca`, `so_nCa`, 4,320 iterations) differ on 10.8% and in 11.4%,
  and most in the same phases: track 28% and 26% of first choices, shares 12% and 10%, trains 7% and 8%, dividends 3% each. In half of these differences both give their own move at least 80%.

- **The auction habit wanders during a run** (found by the December 28 review, extended since). Players who can float a company alone, in 48 to 64 auctions among copies:

  | Checkpoint | 5 | 10 | 15 | 20 | 25 | 30 | 35 | Their mean |
  |---|---|---|---|---|---|---|---|---|
  | `gp` | 3.0 | 1.8 | 2.5 | 0.4 | 1.8 | 1.0 | 2.9 | nobody in 40 to 52% |
  | `gq2` | 2.1 | 2.0 | 2.0 | | 1.8 | 2.2 | 2.7 | one in all |
  | `gqA`, minimum bids | 2.0 | 2.0 | 2.0 | 3.0 | 1.5 | 1.0 | 2.0 | two or more in 95 to 97% |

  Averaged weights play one of these, not always the last one's: `gp`'s checkpoint 20 alone has nobody able to float in 62% and 53% of its open bids on a private it had bid on, as the mean has. So the auction of `mix-1` was not made by the averaging, but averaging can settle on such a phase. No checkpoint of `gqA` left nobody able to float.
  **It costs nothing at tables of others.** From the opening, over the 29 tables, the mean minus the last checkpoint is +0.017 ± 0.010 (`gp`), -0.002 ± 0.015 (`gq`), +0.010 ± 0.012 (`gq2`) and -0.018 ± 0.012 (`gqA`): +0.002 together. So averaging neither helps nor hurts the auction; its gain comes after it.
- **Errors over opening tables are 10 to 30% too small as printed:** the same opponent at 3, 4 and 5 players gives related differences (correlation +0.27, the same review). They also leave out the luck of the run.

- **Opponents that practiced against the bot are no harder than ones that practiced among themselves** (December 28, minimum bids on). `humX` is `hum` after 720 more iterations at tables of three learning seats and one frozen `so_gqA36`; `humS` had the same iterations in self-play; both kept the pull towards the clone of human play.
  One of our networks alone among three of them, opening / SR1 / quarter 1 (± 0.015 after the auction):

  | | `hum` | `humS` | `humX` |
  |---|---|---|---|
  | `so_gqA36` (the one `humX` met) | +0.20 / +0.28 / +0.27 | +0.12 / +0.14 / +0.14 | +0.17 / +0.16 / +0.15 |
  | `so_gqL36` | +0.21 / +0.23 / +0.25 | +0.04 / +0.06 / +0.10 | -0.01 / +0.06 / +0.11 |
  | `so_q4` | +0.12 / +0.21 / +0.21 | +0.12 / +0.11 / +0.17 | +0.23 / +0.19 / +0.18 |

  So the bot has no weakness that `humX` found in 720 iterations, and half its lead over `hum` was `hum`'s lack of practice. Refreshing a human-leaning opponent takes only more self-play under the pull. The larger network leads the practiced ones by the least:
  0.08 to 0.10 behind `so_gqA36` at SR1 and 0.04 at quarter 1, against 0.06 and 0.02 among `hum`. It trained without the minimum-bid rule, which could explain a gap at the opening but not one after the auction.
  Both copies still play like people: they pick the human move at 64.8% (`humS`) and 63.5% (`humX`) of the human games' decisions, against 66.8% for `hum` and 54 to 56% for our networks. One run each.

- **Longer practice among opponents still gains** (December 28). `gp` went on from 36 to 63 epochs (3,840 iterations). The mean of its epochs 36 to 62 against that of 0 to 35, about 1,900 iterations earlier on average, opening / SR1 / quarter 1:
  +0.04 / +0.030 / +0.020 at the nine tables, +0.04 / +0.030 / +0.008 at the human-leaning ones, +0.04 / +0.019 / +0.012 at 3 players and +0.05 / +0.025 / +0.019 at 5 (after the auction ± about 0.006). `so_gp63` is our best small network, 0.02 ahead of `so_gqA36` on the nine after the auction. One run.
- **Knowing the table for certain is worth nothing after the auction against the human-leaning, and about 0.05 against payers.** `so_gqA36` trained 720 iterations more with nearly every game among three `hum`, or among three `payc`. At home, opening / SR1 / quarter 1: +0.08 / -0.02 / 0.00 and +0.11 / +0.06 / +0.04.
  Everywhere but among relatives of its own table each loses, up to 0.29. So failing to recognize human-leaning opponents is not what limits our networks among them after the auction, as far as 720 iterations can show.

- **A whole run from random weights repeats within about 0.01 after the auction.** `so_nCa` is the control (`so_Ca`, 4,320 iterations) again with another seed. Opening / SR1 / quarter 1: nine tables +0.02 ± 0.02 / -0.003 / +0.009, 3 players -0.06 ± 0.05 / +0.006 / +0.002, 5 players 0.00 ± 0.03 / +0.003 / -0.010;
  no group's mean differs by more than 0.02 after the auction. From the opening, groups differ by up to 0.06, within their errors. So the differences of 0.05 and more between our designs are not luck.

### 2.11 Training on a third of the decisions

Most decisions teach the policy nothing. **Measured** on 48,000 self-play decisions of `g1`: 65% have an entropy below 0.01, and the 5% with the largest
policy gradient (advantage times distance between the move and the policy) hold 97% of its square, the top 10% 99.6%. PPO spends three quarters of its
time training on all of them alike.

- **The change:** train on a third of the rows, each drawn with a chance in proportion to its policy gradient (at least 0.2) and weighted by one over that
  chance, so the average gradient is the same.
- **It keeps the policy gradient.** On 8,192 decisions the whole network's policy gradient is off by 3%, against 83% for a random third. The value
  gradient is off by 52%, against 45%, which the extra games have to make up for.
- **It doubles the games.** `s1` ran as `g1`, 75 minutes with the same seed: 9.4 seconds an iteration instead of 20, and 138,000 games instead of
  65,000. 384 games a cell, ± 0.016 or less:

  | `s1` against | Opening | Start of SR1 | Human games, quarters 1 / 2 |
  |---|---|---|---|
  | `g1` | +0.058 | +0.039 | +0.059 / +0.025 |
  | `c1` | -0.003 | +0.023 | +0.041 / +0.017 |
  | `m2` | +0.156 | +0.012 | +0.050 / +0.034 |
  | v2@57 | +0.399 | +0.370 | +0.301 / +0.153 |

  The value error on human games is about the same (0.217 against 0.222). The gain is small beside twice the games, so the number of games is not
  the only thing that limits these runs.
- **It repeats, in the new trainer.** `p75` is `s1`'s recipe with another seed, run by `train/ppo/`: 480 iterations and 142,000 games in 73 minutes.
  About 500 games a cell, ± 0.015 or less:

  | `p75` against | Opening | Start of SR1 | Human games, quarters 1 / 2 |
  |---|---|---|---|
  | `s1` | -0.009 | -0.001 | +0.016 / -0.001 |
  | `g1` | +0.022 | +0.042 | +0.035 / +0.008 |
  | v2@57 | +0.431 | +0.395 | +0.290 / +0.110 |

  Two seeds and two implementations end level. Over the four cells the gain on `g1` averages +0.045 for `s1` and +0.027 for `p75`, ± 0.008 each.
- **Minibatches four times as large, or half, are no better (December 29).** `gqB4` is `gqA` with minibatches of 4,096 at twice the learning rate, so 10 steps an iteration instead of 42, and without the decisions that train nothing.
  `so_gqB4` minus `so_gqA36`, opening / SR1 / quarter 1: -0.024 ± 0.017 / -0.012 / -0.004 at the nine tables, +0.044 ± 0.027 / -0.015 / -0.010 at 3 players and -0.014 ± 0.015 / -0.008 / -0.004 at 5. One pair, and all of it
  within the luck of a run. `gqBs`, minibatches of 512 at 0.7 times the rate, 84 steps an iteration: -0.034 ± 0.020 / 0.000 / -0.006, +0.010 ± 0.039 / -0.015 / -0.009 and -0.051 ± 0.022 / -0.013 / -0.016. Minibatches stay at 1,024.

### 2.12 Starting from human play

`h1` ran for 75 minutes with `s1`'s settings (2.11), but from the clone of 2.9 instead of `long1`, and with a penalty for moving away from the clone
(weight 0.1 × the KL divergence, falling to 0.01 by the end).

- **PPO made up for a much weaker start.** The clone loses to v2 by 0.40. At the end, 384 games a cell, ± 0.017 or less:

  | Match | Opening | Start of SR1 | Human games, quarters 1 / 2 / 3 |
  |---|---|---|---|
  | `h1` v `s1` | -0.047 | -0.056 | -0.016 / +0.002 / -0.018 |
  | `h1` v v2@57 | +0.455 | +0.371 | +0.265 / +0.113 / +0.037 |

- **It stays closer to human play, less so as it trains.** On the 44 games the clone never saw:

  | Network | Picks the human's move | Nats a human move | Value error, rescaled |
  |---|---|---|---|
  | `s1` | 57.5% | 2.86 | 0.194 |
  | the clone | 71.0% | 0.80 | 0.215 |
  | `h1`, iteration 60 | 66.4% | 1.40 | 0.198 |
  | `h1`, the end (355) | 62.5% | 2.23 | 0.195 |

- So it is a way to a network that expects human moves more, at a cost of about 0.05 from the opening and nothing measurable later. It does not improve
  the value head. One run. A penalty that does not fade: `hum` (2.14).

### 2.13 The critic's targets, size, inputs and lone seats (December 22 and 23)

Matches from here on seat every position all ways round: six seatings for 2v2, four for one seat alone against three of the other network.

- **GAE targets held the critic back early in the game.** `s1`'s value head was scored against 64 play-outs from each of 512 positions of its own games.
  Refit to other targets on 650,000 rows of 19,000 of its games, its error beyond luck, by quarter of the game (guessing 0 gives .168 / .225 / .258 / .277):

  | Critic | Quarters 1 / 2 / 3 / 4 |
  |---|---|
  | as trained | .071 / .026 / .030 / .007 |
  | refit to GAE targets | .046 / .021 / .027 / .006 |
  | refit to final results | .010 / .013 / .021 / .006 |

  So neither the inputs nor the size kept it from judging early positions.
- **Training on final results makes a stronger player.** An eighth of the decisions wait in memory for their game to end, and the critic learns only from
  those; the policy's advantages are still GAE. Same start, seed and games as each control, ± 0.01, one seat alone ± 0.016:

  | Match, 480 iterations each | Opening | Start of SR1 | Human games, quarters 1 / 2 / 3 |
  |---|---|---|---|
  | 5090, seed 12, v its control | -0.078 | +0.038 | +0.054 / +0.038 / +0.014 |
  | 9070 XT, seed 11, v its control | -0.026 | +0.044 | +0.084 / +0.043 / +0.017 |
  | seed 12, alone among three controls | -0.159 | -0.003 | +0.050 / +0.013 / +0.013 |
  | seed 11, alone among three controls | -0.404 | +0.012 | +0.062 / +0.015 / +0.017 |

  In self-play both buy 0.3-1.0 6s and 0.1-0.6 Ds a game, with no reward for it; the controls mostly stay below 0.2 and 0.1.
- **From random weights they make it weaker.** After 300 iterations with the lower learning-rate ceiling (2.2), final results against GAE targets: -0.247 from the opening, -0.140 from
  SR1, -0.146 and -0.036 in quarters 1 and 2. **Inferred:** while play changes fast and blunders decide games, results are stale and mostly luck. So
  `value_targets` is `"gae"` by default. But both runs on final results were still in the ¥65 phase (2.2), so they may only be later out of it.
- **Switching to them once play has settled works.** Both from the same 300 iterations on GAE targets (random weights, seed 42), then 600 more on final results or on GAE targets
  (about 75 minutes in all on the 5090): final results win by +0.089 from the opening, +0.045 from SR1, +0.052, +0.016 and +0.006 in quarters 1 to 3 (± 0.01). After those 900 iterations the
  run is level with `s1` after the auction (-0.003 from SR1, +0.027 and +0.035 in quarters 1 and 2) and 0.14 behind `finlong` at 1,440.
  `value_targets` `"final"` with `final_from` 300 does this in one run.
- **A run from random weights catches up with the networks that had a head start.** `two_long` is that run taken to 2,880 iterations (300 on GAE targets, 2,340 on final results, 240 of small steps; about
  4.5 hours on the 5090), with nothing taken from v2 or search. `finlong`, as long, began as a copy of `s1`, whose line goes back to v2's search. Two against two, ± 0.01:

  | `two_long` against | opening | SR1 | quarters 1 / 2 / 3 |
  |---|---|---|---|
  | `s1` | +0.179 | +0.198 | +0.155 / +0.115 / +0.059 |
  | `finlong` at 2,880 | -0.069 | -0.019 | -0.009 / -0.013 / +0.001 |
  | `cool` at 3,120 | +0.040 | -0.053 | -0.050 / -0.038 / -0.021 |
- **Long runs on them keep improving, then flatten.** `finlong` is seed 12's run continued to 2,880 iterations (775,000 games, 3.8 hours on the 5090); `zlong` is its control
  continued on GAE targets. Two against two, ± 0.01:

  | Match | Opening | Start of SR1 | Human games, quarters 1 / 2 / 3 |
  |---|---|---|---|
  | `finlong` at 1,440 v at 480 | +0.135 | +0.106 | +0.096 / +0.053 / +0.041 |
  | `zlong` at 1,440 v at 480 | +0.071 | +0.075 | +0.061 / +0.036 / +0.021 |
  | `finlong` v `zlong`, both at 1,440 | -0.061 | +0.065 | +0.068 / +0.048 / +0.023 |
  | `finlong` at 2,880 v at 1,440 | +0.070 | +0.067 | +0.035 / +0.027 / +0.018 |
  | `finlong` at 2,880 v at 2,160 | -0.003 | +0.021 | +0.021 / +0.011 / +0.004 |
  | `finlong` at 2,880 v `s1` | +0.267 | +0.213 | +0.195 / +0.125 / +0.069 |

  **Against strangers the second half gained more.** Alone among three of a network neither had met, averaged over three such networks, it went from +0.088 to +0.188 from SR1 and from
  +0.153 to +0.197 in quarter 1. The flattening is partly the learning rate (next point) and not the size (below).
- **End a long run with small steps.** From `finlong` at 2,880, 240 more iterations at `learning_rate` 0.00005 (`cool`) or, as before, at about 0.00024 (`warm`), 20 minutes each, ± 0.01:

  | Match | Opening | Start of SR1 | Human games, quarters 1 / 2 / 3 |
  |---|---|---|---|
  | `cool` v `warm` | +0.110 | +0.013 | +0.024 / +0.013 / +0.014 |
  | `cool` v its start | +0.157 | +0.029 | +0.034 / +0.025 / +0.021 |
  | `warm` v its start | +0.140 | +0.002 | +0.014 / +0.008 / -0.002 |

  The averaged weights alone did not do this. **It repeats:** the last 240 iterations of `two_long`, small steps, against the same 240 at the usual rate: +0.099, +0.041, +0.037, +0.017 and +0.021.
  480 more such iterations (`cool2`) still added a little: +0.009, +0.043, +0.024, +0.017 and +0.008 against `cool`.
- **Credit over a shorter range is as good or slightly better.** Against λ 0.98 on final results, 480 iterations, one seed: λ 0.95 +0.042 from the opening, -0.002 from SR1,
  +0.026 and +0.012 in quarters 1 and 2; λ 0.995 -0.030, -0.048, -0.053 and -0.014.
- **A larger network is no stronger for the same games, and weaker for the same time.** 13.7M parameters against 4.4M, same start and seed, two against two, ± 0.01:

  | Large against small | Opening | Start of SR1 | Human games, quarters 1 / 2 / 3 |
  |---|---|---|---|
  | GAE targets, 480 iterations each | +0.018 | +0.004 | +0.005 / -0.002 / -0.001 |
  | final results, 480 each | +0.103 | +0.040 | +0.012 / +0.005 / +0.004 |
  | final results, 1,440 each | +0.092 | -0.005 | +0.006 / +0.010 / +0.018 |
  | final results, 1,440 v 2,880: about 4 hours each | -0.108 | -0.081 | -0.032 / -0.023 / -0.005 |

  From 480 to 1,440 iterations it improves as the small one does (+0.100 from SR1, +0.098 in quarter 1), so nothing suggests that it pulls ahead later.
- **Practice against strangers makes no stronger player than plain self-play, but may steady the bidding.** In 30% of games one learning seat met three copies of an older network from a pool. Each run against a control
  given the same start and minutes of its own games:

  | Match | Opening | Start of SR1 | Human games, quarters 1 / 2 / 3 |
  |---|---|---|---|
  | `mix2` v `mixc`, 90 minutes | -0.039 | -0.062 | -0.054 / -0.030 / -0.009 |
  | `mix3` v `flc`, 60 minutes from `finlong` | -0.044 | -0.024 | -0.015 / -0.010 / -0.001 |
  | `mixa` v `flc`, strangers in the auction only | -0.032 | +0.006 | -0.007 / -0.027 / -0.004 |

  Alone among networks no run had met, they are level with their controls after the auction (within 0.05). `mix2` had looked much better than its start there; so did its control.
  From the opening, alone among nine such networks, `mix2` and `mix3` average +0.18 ± 0.08 above their controls, and `mixa` -0.05 ± 0.10. Later runs against stronger opponents of both styles did gain (2.14).
- **An opening score against one unfamiliar network says little.** Ten networks alone at the same nine tables: one score is mostly the table (standard deviation 0.21) and the pairing
  (0.21), and hardly the network (0.04). Five checkpoints of `finlong` range from -0.46 to +0.71 and all average +0.05 to +0.16. Even a mean over nine tables is only good to ± 0.07.
- **Varied games did not help.** With half the games drawn from a family (6 to 19 trains before the Ds, banks of ¥4,100 to ¥12,000), `famf` loses to its control `flc` by -0.132 from the
  opening, -0.043 from SR1, -0.027 and -0.010 in quarters 1 and 2, and buys the same trains in the normal game. **Inferred:** few 6s and Ds are what self-play settles on, not a lack of
  exposure to them.
- **Extra practice of the auction gains next to nothing.** An eighth of the environments playing only auctions (`drill`, 60 minutes from `finlong` at 2,880) against the same hour of plain play: +0.023 from the
  opening, +0.016 from SR1, +0.012 and +0.016 in quarters 1 and 2 (± 0.01), and level for a lone seat from the opening.
  Nor does it help against strangers: with a second seed, alone from the opening at nine tables of unfamiliar networks, the practice is worth -0.027 ± 0.063.
- **Nor did a larger entropy bonus in the auction** (`aent`, six times as large, against `flc`: within 0.012 everywhere). The auction's entropy rose, then fell back.
- **Two other readouts did not win from random weights,** but the test was poor. Against `fslr`, 300 iterations: a readout for each kind of decision (`hdlr`) -0.074 from the opening, -0.039 from SR1,
  -0.047 in quarter 1; the same with the choices compared (`hdclr`) -0.112, -0.133 and -0.099, still in the ¥65 phase (2.2).
- **The number of attention heads does not matter.** Each design first copied `s1`, then took `finc`'s 480 iterations, and met `finc` two against two: 3 heads of 64 -0.029 from the opening and -0.002 from SR1,
  6 of 32 -0.022 and +0.004. A readout for each kind of decision (`c_hd`, 7.8M parameters) gained +0.098, +0.108 and, in quarter 1, +0.114, but as it took to late trains near its end, and with the choices
  compared as well (`c_hdc`) there was no gain (-0.047, -0.004, +0.004). It was luck: from a copy of `wflc`, which buys late trains already, the same readout ended behind `st1` (2.14), -0.002, -0.089 and -0.084.
- **λ 0.95 may bid better than 0.98; varied starts still show little.** From `wflc`, 480 iterations each: λ 0.95 +0.191 from the opening and within 0.013 after it (an earlier pair: +0.042, and within 0.026);
  varied starts against none +0.014 from the opening, +0.011 from SR1 and at most +0.015 after.
- **A pull towards a slow average of itself did not help either** (`nsf`, 90 minutes, against `mixc`: -0.031, -0.026, -0.028, -0.013 and -0.007).
- **A network trained only to beat `fin2` found its auction, not its play.** After 45 minutes alone among three `fin2` it scores +0.405 from the opening, but -0.021 from SR1 and -0.034 in
  quarter 1. It is a short search for weaknesses, not proof that there are none.
- **Build distance and the D trade-in as inputs gain little.** Against the control +0.041 from SR1, +0.020 and +0.019 in quarters 1 and 2 (one seed), nothing measurable for
  a lone seat, at 1.75 times the time. Lays that achieve nothing stay at 21% in phase 5 (humans 6%). On branch `v3-inputs`; rebuilt on `main` since, in `planning_inputs` (2.5).
  That was one pair of 480 iterations, before the critic trained on final results, and with 12 workers; with more it costs far less (4.1), so it is worth testing again.
- **A lone outsider loses at the auction and at a table with another train economy.** From the opening nearly every network loses alone among three strangers
  (about -0.17 on average), so auction habits do not carry over. At tables of three networks trained with a bonus for good trains, `s1` scores -0.13 and -0.14 among `x1` (SR1,
  quarter 1) and -0.29 and -0.35 among `x2`; `x2` alone among three `s1` scores -0.16 and -0.14. Practice against a D player repairs it (`m2`, +0.08 among
  `x1`), and so do the final-result targets without any (seed 11, +0.24 and +0.22).

### 2.14 One network for different tables, and look-ahead (December 23)

The aim is one network that plays well whatever the others do: among payers, among withholders and among humans.

- **Reading the table is worth a lot, and it is mostly the stock rounds.** `spec` is `wfreeb` (2.7) after an hour in which every game was one learning seat among three `cool2`. Alone among `cool2` it scores +0.297 from the
  opening and +0.174 from SR1, where `wfreeb` has -0.174 and -0.079; among `drill`, a payer it never met, +0.146 and +0.099. Among three `wfreeb` it loses 0.315 and 0.235. It withholds *more* than `wfreeb` (21% of its dividends, not 16%).
  Swapping one kind of decision between the two, alone among `cool2` (± 0.02):

  | Who plays | opening | SR1 | quarter 1 |
  |---|---|---|---|
  | `wfreeb` | -0.166 | -0.100 | -0.083 |
  | `wfreeb`, stock rounds by `spec` | +0.103 | +0.105 | +0.054 |
  | `wfreeb`, auction by `spec` | -0.209 | -0.084 | -0.055 |
  | `spec` | +0.334 | +0.131 | +0.108 |
  | `spec`, stock rounds by `wfreeb` | -0.158 | -0.040 | -0.074 |
  | `spec`, auction by `wfreeb` | +0.198 | +0.150 | +0.053 |

  Track, trains, dividends and private sales move it by 0.07 or less.
- **Practice among other strong networks teaches it.** `mn` is `wflc` and 480 iterations in which half the environments seat it alone among three of `cool2`, `wfl2` (a withholder) or `s1` (`opponents`, `opponent_share`).
  `st1` is the same without them. `mnc` and `stc` are `mn` and `st1` after 240 small-step iterations more, each at the tables it had; `mnd` and `std` are `mnc` and `stc` after another 480.
  The lone seat's score at five tables from the opening / SR1 (± 0.02), only the last of which had been practised at:

  | Three of | `st1` | `mn` | `stc` | `mnc` | `std` | `mnd` |
  |---|---|---|---|---|---|---|
  | `wcl2`, payer | -0.185 / -0.076 | 0.000 / +0.119 | +0.102 / +0.053 | +0.054 / +0.160 | +0.185 / +0.104 | +0.143 / +0.223 |
  | `finlong`, payer | -0.043 / -0.018 | +0.136 / +0.156 | +0.103 / +0.099 | +0.212 / +0.187 | +0.204 / +0.061 | +0.307 / +0.236 |
  | `wf47`, withholder | -0.105 / +0.144 | +0.027 / +0.038 | +0.187 / +0.194 | +0.011 / +0.169 | +0.154 / +0.225 | +0.007 / +0.198 |
  | `cloneB`, human play | +0.717 / +0.705 | +0.763 / +0.731 | +0.704 / +0.685 | +0.744 / +0.709 | +0.696 / +0.685 | +0.744 / +0.707 |
  | `cool2`, payer | -0.057 / -0.077 | +0.131 / +0.081 | -0.004 / +0.024 | +0.227 / +0.128 | -0.071 / +0.064 | +0.339 / +0.182 |

  Part of `mnc`'s gain is the small steps, which help self-play as well. What the opponents add to it over `stc` is 0.09 to 0.17 among payers from SR1 to quarter 2, and 0.02 to 0.08 among `cloneB`.
  **It has a price.** Two against two, `mnc` loses to `stc` (-0.018, -0.082, -0.038, -0.021 and -0.006 from the opening, SR1 and quarters 1 to 3), and alone among `wf47` it is 0.18 behind from the opening.
  **At equal length the lead among payers holds, and so does the price:** `mnd` leads `std` by 0.14, 0.13 and 0.11 there, on average, from SR1 and quarters 1 and 2, and by 0.02 to 0.08 among `cloneB`; two against two it loses by 0.064, 0.051, 0.051 and 0.018
  from the opening, SR1 and quarters 1 and 2. `std` is the strongest network at even tables so far: against `wflc` +0.116, +0.075, +0.078, +0.045 and +0.019, and against `stc` +0.063, +0.041, +0.038, +0.032 and +0.002, so small steps still pay after 240.
  The payers here are close relatives of the opponents practised against; `cloneB` is the only stranger.
  Four earlier attempts gained nothing (2.13, and `mixw`): their opponents were weaker or of one style, the share 30% to 50%, the runs shorter; which of these mattered is unknown. It repeats. `mn2` against `st2`, the same pair with a second seed,
  gains 0.08 to 0.15 among payers from SR1, 0.09 to 0.12 in quarter 1 and 0.03 among `cloneB`, and gives up 0.027, 0.018 and 0.044 two against two; `raxc` (below) repeats it from another start.
  Over the three comparisons the gain among payers averages 0.16 from SR1 and 0.15 in quarter 1. Two seeds of one recipe differ by up to 0.27 at a single table from the opening, so one run's score at one table says little.
- **A fifth of the environments is a better share than half.** `mqc` is `mnc` with `opponent_share` 0.2 (one pair of runs, the same seed). Two against two it is level with `stc` (+0.020, -0.008, -0.009, +0.007 and -0.001) and ahead of `mnc`
  (+0.016, +0.020, +0.039, +0.014 and +0.015). Alone among the three tables of payers it gains over `stc`, on average, 0.05 from SR1, 0.10 in quarter 1 and 0.09 in quarter 2, where `mnc` gains 0.10, 0.15 and 0.12;
  among `wf47` it loses nothing (+0.230 from the opening, where `mnc` has +0.011). From the opening among payers it gains nothing over `stc` (-0.02), and `mnc` leads it there by up to 0.21.
- **The fifth holds with a second seed, before the small steps too.** `mq2` is `mn2` with `opponent_share` 0.2 (seed 17). Two against two it is ahead of `mn2` (+0.081, +0.024, +0.011 and +0.013 from the opening, SR1 and quarters 1 and 2, ± 0.01) and level with self-play,
  `st2` (+0.058, -0.012, -0.017 and -0.004). Alone among the three tables of payers it gains over `st2` as much as `mn2` does: 0.10 at SR1, 0.10 in quarter 1 and 0.05 in quarter 2; from the opening 0.03 (`mn2` 0.08). It leads `st2` among `cloneB` by 0.04 to 0.06 from SR1 to quarter 2, and gives up 0.05 or less among `wf47`.
- **At a table of three different networks the best networks score alike.** One seat with one each of `wf47`, `wcl2` and `cloneB` (all 24 seatings, ± 0.014), against the mean of the same seat's scores at three uniform tables of those networks:

  | Network | Opening | SR1 | Quarter 1 | Quarter 2 | Uniform tables' mean, same order |
  |---|---|---|---|---|---|
  | `stc` | +0.414 | +0.387 | +0.377 | +0.269 | +0.331, +0.311, +0.272, +0.188 |
  | `std` | +0.414 | +0.405 | +0.373 | +0.290 | +0.345, +0.338, +0.329, +0.214 |
  | `mqc` | +0.455 | +0.396 | +0.371 | +0.300 | +0.339, +0.317, +0.339, +0.249 |
  | `mnc` | +0.400 | +0.417 | +0.394 | +0.304 | +0.270, +0.346, +0.351, +0.252 |
  | `mnd` | +0.425 | +0.423 | +0.397 | +0.309 | +0.298, +0.376, +0.369, +0.279 |

  Practice at mixed tables is worth 0.01 to 0.04 here, where it is worth 0.10 and more among three payers of one kind. So the uniform tables overstate what it gives at a table of strangers.
  `cloneB` loses 0.7 to 0.77 a game there, which the other three share. Without such a weak seat it is the same: one seat with one each of `wflc` (a withholder), `payc` (a strong payer, below) and `wcl2`, ± 0.015:

  | | Opening | SR1 | Quarter 1 | Quarter 2 |
  |---|---|---|---|---|
  | `stc` | +0.320 | +0.293 | +0.232 | +0.142 |
  | `std` | +0.294 | +0.298 | +0.261 | +0.152 |
  | `mqc` | +0.286 | +0.274 | +0.221 | +0.163 |
  | `mnc` | +0.198 | +0.248 | +0.257 | +0.162 |
  | `mnd` | +0.302 | +0.290 | +0.288 | +0.178 |

  Practice among others gives at most 0.03 to 0.06 over self-play here, and only `mnd`, which had the most of it, shows that.
- **Which strong networks fill that fifth matters little.** `mqsc` is `mqc` with two opponents, a payer and a strong withholder trained apart from random weights (`cool2`, `rlc`), in place of three (`cool2`, `wfl2`, `s1`). From the opening, SR1 and quarters 1 and 2 (± 0.01 two against two, ± 0.017 alone):

  | | Opening | SR1 | Quarter 1 | Quarter 2 |
  |---|---|---|---|---|
  | `mqsc` v `mqc`, two against two | -0.008 | +0.007 | +0.003 | -0.011 |
  | Alone among payers, mean of three: `mqsc`, `mqc` | +0.122, +0.047 | +0.108, +0.108 | +0.129, +0.122 | +0.086, +0.106 |
  | Alone among `wf47`: `mqsc`, `mqc` | -0.023, +0.230 | +0.220, +0.174 | +0.186, +0.243 | +0.119, +0.161 |
  | Alone among `cloneB`: `mqsc`, `mqc` | +0.700, +0.722 | +0.675, +0.681 | +0.629, +0.640 | +0.433, +0.454 |

  On the mean of the three styles they are within 0.03 after the auction. The openings differ by 0.25 among `wf47`, which rests on one auction (below).
- **A stronger payer for that fifth can be trained apart in 720 iterations.** `payc` is `std` and 480 iterations of self-play with the chance to withhold held at 2% or less, then 240 small steps. From the opening, SR1 and quarters 1 and 2:

  | | Opening | SR1 | Quarter 1 | Quarter 2 |
  |---|---|---|---|---|
  | `payc` v `cool2`, two against two (± 0.01) | +0.134 | +0.041 | +0.022 | +0.016 |
  | `cool2` alone among three `payc` (± 0.017) | -0.122 | -0.102 | -0.076 | -0.044 |
  | `std` alone among `payc` | -0.061 | -0.038 | -0.010 | +0.008 |
  | `mqc` alone among `payc` | +0.088 | +0.029 | +0.011 | +0.064 |
  | `mnd` alone among `payc` | +0.076 | +0.072 | +0.103 | +0.081 |
  | `payc` alone among three `stc`, withholders | -0.490 | -0.480 | -0.448 | -0.290 |

  None of the three has met it, and the order among it is that among the other payers: practice among others in half the games, in a fifth, none. It is the payer to use in a long run, beside a strong withholder.
- **The ranking holds at 3 and 5 players, and a lone seat's style matters more the more others there are.** One seat of `stc` / `mqc` against the rest from the opening, quarter 1 and quarter 2 (± 0.02; human positions from the training file, of only 7 games at 5 players):

  | Against | 3 players | 4 players | 5 players |
  |---|---|---|---|
  | `cloneB`, `stc` | +0.780, +0.756, +0.602 | +0.712, +0.624, +0.455 | +0.561, +0.521, +0.326 |
  | `cloneB`, `mqc` | +0.768, +0.757, +0.624 | | +0.509, +0.535, +0.378 |
  | `v2`, `stc` | +0.680, +0.627, +0.545 | +0.543, +0.346, +0.219 | +0.294, +0.291, -0.001 |
  | `v2`, `mqc` | +0.605, +0.633, +0.605 | +0.559, +0.391, +0.321 | +0.296, +0.350, +0.046 |
  | `wcl2`, `stc` | +0.300, +0.268, +0.207 | +0.142, +0.038, +0.056 | +0.021, -0.044, -0.089 |
  | `wcl2`, `mqc` | +0.387, +0.244, +0.268 | +0.073, +0.138, +0.113 | +0.059, +0.003, -0.011 |

  The near-zero scores at 5 players are not weak play as such: `v2` alone among `stc` gets -0.78, -0.74 and -0.67 there, and -0.81 to -0.71 at 4. With more seats the others set the economy. `mqc` averages 0.02 to 0.04 above `stc` against these three and `wf47`, at 3 players and at 5.
- **A run's own earlier selves do not do the same.** From random weights (seed 43), the last 720 iterations with half the environments among three earlier networks of the same run (`ramc`) or in self-play (`rasc`): `ramc` loses two
  against two by 0.203 from the opening and 0.044 at SR1. Alone it gains 0.057 and 0.055 from SR1 at two of the three tables of payers, loses 0.018 at the third, and is worse among `wf47`. Those opponents were weaker than
  the learner and also its kin. Kinship is not the reason: networks of the same ages out of a second run, equally strong (`rabc`), do no better. But they were also taken in the middle of training, without small steps at the end,
  and the tables of payers are relatives of the next point's opponents, so a run's own *finished* earlier selves were still to be tested (next point). Mean gain over `rasc` at the three tables of payers, from SR1 / quarter 1:
  own earlier selves +0.03 / +0.05, a second run's +0.06 / +0.07, the strong networks of the next point +0.19 / +0.17.
- **Finished first, two earlier selves are nearly as good as strong networks trained apart.** `raoc` is `ramc` with `os1` and `os2` as the opponents: two earlier networks of the run, one from before the withholding floor and one from after it, each given 240 small steps of its own.
  Alone against `rasc` on the fresh games it gains 0.18 / 0.15 among `cool2` and 0.14 / 0.10 among `payc`, where `raxc`, with strong networks trained apart, gains 0.18 / 0.20 and 0.16 / 0.12. It pays for it among `hum` (-0.10 / -0.03) and two against two (-0.081, -0.044, -0.038 and -0.019 from the opening, SR1 and quarters 1 and 2).
  `os1` never wants to withhold: it is a payer, though a weak one, 0.28 behind `os2` at SR1. So a run can make its own payer. One run of each, but the gains are well above what a seed moves.
- **Nor do copies of the learner with random leanings.** In `lean` (`wflc`, one hour) half the games seat the learner among copies of its current self, half of those pushed towards or away from one to three kinds of move. Against the same hour of plain self-play:
  -0.131, -0.015 and -0.050 two against two from the opening, SR1 and quarter 1; alone among payers no gain beyond noise, and behind among `wf47`. The leaning copies scored about as well as the learner, so the tables may have differed too little.
- **Strong networks trained apart do it from random weights too.** `raxc` is `ramc` with `cool2`, `wfl2` and `s1` as the opponents. Against `rasc`, alone among the three tables of payers: +0.15 to +0.23 from SR1 and +0.15 to +0.18 in
  quarter 1, as `mn` gained over `st1`. The price is the same as well: the opening (-0.105 two against two, -0.198 alone among `wf47`); from SR1 on two against two it gives up 0.01 to 0.03. Among `cloneB` it gains nothing.
  `cool2` is one of these opponents and the other payers are its relatives, so it is open whether strength is enough or the opponents must resemble the table.
- **From random weights a fifth costs nothing either, and can start at iteration 300.** `easc` is `rasc` with `cool2`, `wfl2` and `s1` in a fifth of the environments from the end of the GAE stage on (the same seed and 2,160 iterations).
  Two against two against `rasc`: +0.019, +0.024, 0.000, -0.009 and +0.003 (± 0.01), where `raxc` lost 0.105 from the opening. Mean gain over `rasc` alone among the three tables of payers: +0.07 from the opening, +0.10 at SR1, +0.11 in quarter 1 and
  +0.06 in quarter 2 (`raxc`: +0.09, +0.19, +0.17 and +0.08), and among `wf47` +0.03, +0.09 and +0.04, where `raxc` lost. The share and the timing changed together, so what the early start adds is not separated.
  On the mean of payers, `wf47` and `cloneB`, a fifth and half score the same (`mqc` - `mnc` -0.024, -0.003 and -0.003 from SR1 and quarters 1 and 2; `mq2` - `mn2` +0.006, -0.002 and +0.009), so the fifth's advantage is the even table and the opening among withholders.
  One result goes the other way: against `wflc` from the opening it is further behind (-0.195) than `rasc` (-0.109); from SR1 on it is level or closer.
- **The recipe from random weights** (300 iterations on GAE targets, 660 on final results, 480 with the withholding floor, 480 more, 240 of small steps; 2 hours on a 5090) beats `two_long`, which had 2,880 iterations without the floor:
  `ramc` by 0.294 from the opening and 0.168 at SR1. `rasc` is 0.109 and 0.126 behind `wflc`, which had 4,320.
  **At 4,320 iterations it is as strong.** `rlc` (2,160 more before the small steps, all self-play) against `wflc`, two against two: 0.000, +0.007, +0.027, +0.021 and +0.015 from the opening, SR1 and quarters 1 to 3; and against `rasc`, half as long,
  +0.131, +0.158, +0.152, +0.088 and +0.033. So the recipe repeats in one piece from another seed, and at this length more training still pays against our own networks, but not among `cloneB`, the one that copies human play (-0.035, -0.022 and -0.003 from SR1 and quarters 1 and 2). Alone among payers it is as weak as other self-play networks (SR1 -0.010, -0.043 and -0.136).
- **A record of dividends adds nothing.** `mr` is `mn` with the counts of dividends withheld and paid by each company and player as inputs (`dividend_record`): two against two +0.016, +0.011 and +0.007, and alone no better on average
  after the auction. That fits the swaps above. A simple record of stock-round habits is untested.
- **Look-ahead finds about 0.7 a game against copies of the network.** One seat plays out the network's first three moves (about 100 play-outs a decision) and takes another when it is better by 1.5 standard errors. From SR1, everything to the end of the game:

  | The seat | The other three | Games | Its result | The network's own there |
  |---|---|---|---|---|
  | `cool2`, playing out with `cool2` | `cool2` | 17 | +0.658 | +0.03 |
  | `wflc`, playing out with `wflc` | `wflc` | 48 | +0.672 | -0.020 |

  **Correction (December 24):** the second row was first reported as a game among three `cool2`. A fault in the script had `wflc` in every seat, so nothing here shows a gain against others. It changes 12 moves a game: +0.40 of the gain is in the stock rounds, 0.09 in dividends and 0.08 in train purchases (track and tiles were not looked at: the audits found nothing there).
  A third of the changes are to moves the network gives a chance below 1 in 10,000, so PPO never tries them. The most common is to sell shares instead of passing (81 changes in 37 of 48 games, 0.085 each).
  In `mnc`'s own self-play (the first 2,038 of about 16,000 decisions) it changes 14% of the decisions drawn, for 0.158 each on 32 fresh play-outs a move: most in the auction (0.074 a decision), then train purchases (0.033) and
  stock rounds (0.022). Over a quarter of the changes are to a legal move drawn at random from those with a chance below 1%, and gain as much (0.146).
- **Trained on, the corrections do not carry over.** 768 games of `mnc` against itself, 16,290 decisions checked with 48 play-outs a move, every seventh game held out; the network is pulled to the better moves and held to its own play elsewhere.
  After 12 passes it gains 0.015 a decision on the games it trained on. On held-out decisions in positions it had not trained on it gains nothing (-0.0020 ± 0.0012), where look-ahead's own choice gains 0.022.
  More data hardly helps: -0.0029, -0.0024 and -0.0020 with a quarter, half and all of it. Nor does holding the rest of its play tighter (-0.0015, -0.0010).
  The rule set beforehand was to stop below a tenth of look-ahead's own gain with the training gain still climbing.
  The exception is the company auction, +0.067 on held-out games: 98% of its decisions fall in 78 positions that come back every game, so it can be learned by heart. Of the stock-round decisions 78% are in positions seen once.
- **Against other networks the same corrections gain little or nothing.** 600 of look-ahead's changes to `mnc`'s play in self-play games (150 in the auction), each move played out 32 times more, `mnc` in the mover's seat and others in the rest:

  | The other three | After the auction | Auction |
  |---|---|---|
  | `mnc` | +0.152 ± 0.009 | +0.205 ± 0.026 |
  | `mnc`, temperature 0.5 | +0.180 ± 0.010 | +0.210 ± 0.030 |
  | `stc`, its relative | +0.049 ± 0.010 | -0.041 ± 0.022 |
  | `cool2`, payer | -0.028 ± 0.010 | -0.100 ± 0.025 |
  | `s1` | -0.042 ± 0.010 | -0.084 ± 0.029 |
  | `cloneB`, human play | -0.021 ± 0.005 | -0.001 ± 0.003 |

  So most of what it finds is what pays in this economy: a change's true gain (the noise of the play-outs taken out) correlates 0.42 between tables of `mnc` and `stc`, 0 between `mnc` and `cool2`, and 0.40 to 0.59 among `cool2`, `s1` and `cloneB`.
  28% of the changes gain at the tables of `mnc`, `stc` and `cool2` alike, and those also gain among `s1` (+0.039 ± 0.016) and `cloneB` (+0.031 ± 0.008), which took no part in choosing them. Four fifths of the changes are to moves the network makes less than once in a hundred times.
  An earlier reading, that networks answer unfamiliar moves badly, does not hold: moves under 1% gain no more than likelier ones, and training from unfamiliar positions gained nothing (below).
  Matches agree. `lta`, trained on the auction's corrections alone, scores +0.132 ± 0.016 from the opening alone among three `mnc`, but among `stc`, `finlong`, `cool2` and `cloneB` it is no better than `mnc` on average (+0.028, -0.081, +0.101 and -0.001, ± 0.035).
  `ltl`, trained on all of them, is weaker everywhere: two against two against `mnc` -0.060, -0.118, -0.105 and -0.071 from the opening, SR1 and quarters 1 and 2.
  **Whole games show the same.** `mnc` looks ahead from SR1 among three real `cool2`, but plays out with itself in every seat (`look4`, 48 games): its result is +0.331, against +0.176 for its plain play from the same positions, a gain of +0.155 ± 0.082.
  By its own play-outs it should have been 1.58. So look-ahead with the wrong idea of the others helps a little at most there; among human-like players it may do harm (`look7s`, below).
- **Look-ahead that knows its opponents wins nearly every game.** `look4k` is `look4` with `cool2` instead of `mnc` in the other seats of its play-outs, from the same 48 positions:

  | `mnc` among three `cool2`, from SR1 | Result | Gain over plain play | Gain its play-outs promised |
  |---|---|---|---|
  | Plain play | +0.176 ± 0.021 | | |
  | Looks ahead, takes the others for itself (`look4`) | +0.331 ± 0.080 | +0.155 ± 0.082 | +1.58 |
  | Looks ahead, knows the others (`look4k`) | +0.814 ± 0.013 | +0.638 ± 0.024 | +0.633 ± 0.064 |

  47 of the 48 games end above +0.6, where 24 of `look4`'s do. The promise is kept, so nothing is lost but in the model of the opponents: knowing them is worth 0.48 ± 0.08 a game, several times what any change to the training recipe has given among payers.
  The network's moves are the same three candidates in both runs, and most of the gain is in stock rounds (+0.36), so it already proposes winning moves and picks among them wrongly for the table it is at.
  **Guessing them from their moves gets about half of that.** `look5o` weighs eight candidate networks by how likely each makes an opponent's moves so far, and draws the play-outs' opponents by those weights. `cool2` is not among them, but `finlong`, which it was trained from, is.
  On the first 24 of the same positions: +0.550 ± 0.084, where taking the others for itself gives +0.288 ± 0.109 and knowing them +0.801 ± 0.024. `finlong` has 72% of the weight by its 40th look-ahead decision of about 100 in a game, and 95% by its 80th.
  With `cool2` itself among the candidates, recognizing it costs nothing: +0.829 ± 0.007, first in all 24 games. It has 48% of the weight by the 10th look-ahead decision, 76% by the 20th and 94% by the 40th.
  **It needs a candidate of the same style, not a relative.** `look5x` has none of `cool2`'s relatives among its seven candidates (itself, `payc`, `wf47`, `stc`, `std`, `wflc`, `cloneB`): +0.623 ± 0.074 on 24 games from SR1, a gain of 0.446 ± 0.074 over plain play from there (`look5o` gained 0.381 ± 0.096).
  It settles on `payc`, the other network that never withholds: 18% of the weight by the 20th look-ahead decision, 62% by the 40th and 93% by the 80th. Its play-outs promised +0.78. With human-leaning networks in the play-outs, see below.
  **It gains among stand-ins that withhold as people do, too.** `look9` seats `scc` among three `whum`, 32 games from SR1, guessing among itself, `payc`, `rlc`, `hum` and `cloneB`, none of them from `whum`'s line: +0.720 ± 0.040 and first in 84% of the games, where plain play from the same positions gets +0.544, a gain of 0.177 ± 0.041 (95%: 0.09 to 0.25). No game ended below zero.
  The play-outs promised +0.20, so the promise is kept. The weight goes to the clone of the other half of the human games: 47% by the 10th look-ahead decision, 74% by the 40th, 90% by the 80th, the rest to `hum`. The limit of this test: `whum` leans on a clone too, so a clone predicts it better than it would a person.
  **A stronger network gains more among copies and no more among strangers (December 30).** Both tests have 32 games from SR1. Among three copies of itself, known exactly, `so_dayS256` (4.1) gains 0.793 ± 0.045 on plain play from the same positions (`look11`; earlier networks 0.63 ± 0.07 and 0.69 ± 0.05) and is first in 91%.
  Among three `humX`, which it never met, guessing among itself, `payc`, `rlc`, `zhum` and `cloneB`, it gains 0.178 ± 0.075 (promised 0.23 ± 0.05), scores +0.484 ± 0.078 and is first in 62% (`look12`). Stock rounds make the difference, 0.44 a game among copies and 0.09 here; trains (0.07) and dividends (0.03 and 0.06) pay about the same at both.
  After 80 decisions `zhum` has 73% of the weight.
  **The gain is larger at the harder table.** `look10` seats `so_go`, the mean of three late networks, among three `hum`, guessing among itself, `payc`, `rlc`, `zhum` and `cloneB`: +0.397 ± 0.070, first in 47% of 32 games, 0.26 ± 0.06 more than plain play
  from the same positions (promised +0.32). Most of it is trains (+0.12 a game) and stock (+0.08). The weight goes to `zhum`, which like `hum` leans on human play, so this guess is closer than one about people would be.
- **A strong network can play much more like people.** `hum` is `mnc` after an hour of self-play (235 iterations) with a penalty for leaving the clone of human play (2.12) that never fades (KL weight 0.05). On the 44 games neither it nor the clone saw,
  track and tiles left out:

  | Network | Picks the human's move | In stock rounds | Nats a human move | Gives the human's move under 1% |
  |---|---|---|---|---|
  | The clone | 75.2% | 73.8% | 0.67 | 0.7% |
  | `hum` | 69.5% | 64.5% | 1.54 | 15% |
  | `mnc` | 60.2% | 49.0% | 2.89 | 31% |
  | `std`, `mqc`, `wflc`, `payc`, `rlc`, `cool2` | 59 to 61% | 48 to 51% | 2.80 to 3.01 | 30 to 32% |

  The price is about 0.14, some of it for ending on large steps (`mnc` after 480 more of those, with no penalty, lost 0.084, 0.030 and 0.032 to `mnc`): two against two `mnc` beats it by 0.144, 0.148, 0.132, 0.092 and 0.034 from the opening, SR1 and quarters 1 to 3. It is still stronger than `cool2` (+0.111, +0.102, +0.060, +0.032, +0.035).
  So it is a strong opponent of an unfamiliar kind: `mnc` alone among three of it loses 0.202 from the opening and wins 0.086, 0.130, 0.112 and 0.074 after the auction.
  **It repeats from another network and other people.** `humB` started from `rlc` and leaned towards the clone of the other half of the games. On the games it never saw it picks the human's move in 69.6% (`mnc` and `rlc` 60.2%), loses to `mnc` by 0.149, 0.150 and 0.120, and is level with `hum` after the auction (+0.027, -0.012, +0.001).
  **But the two are twins, not two samples of people.** On `humB`'s own moves `hum` has the same first choice 88% of the time, at 0.36 nats a move, and gives 1.4% of them under 1%; for people's moves those are 69.5%, 1.54 and 15%, and for `humB`'s
  own parent `rlc` 78%, 1.21 and 12%. Both also float companies by a script, as all our networks do: one order of the first four in 77% and 71% of 48 games, where `cloneB` has 40 different ones in 48 and people 31 in 33.
  So a gain at a table of `humB` from knowing `hum` (look-ahead with `hum` in its play-outs, or practice against it) says nothing yet about people.
  Look-ahead there: `mnc` alone among three `humB`, 32 games from SR1, gets +0.511 ± 0.059 with `hum` in its play-outs and +0.357 ± 0.095 with itself there (paired difference 0.154 ± 0.097). Plain play from the same 32 positions gets +0.233, so the gains are 0.278 ± 0.056 and 0.124 ± 0.081.
  **With `scc` among three `shumB`, taking the others for itself gains nothing and probably costs** (`look7s`, 32 games): +0.314 ± 0.110 where plain play from the same positions gets +0.483, a loss of 0.169 ± 0.106 (95%: -0.38 to +0.03). Its own play-outs promised +1.42 a game.
  `scc` withholds at 17% of its dividends in its own games and human-like networks at 2%, so its play-outs are of another kind of game.
  **With `zhum` in the play-outs it gains** (`look7`, the same 32 games): +0.704 ± 0.058 and first in 84% of them, a gain of 0.221 ± 0.060 over plain play, and 0.390 ± 0.121 over taking the others for itself. Its play-outs promised +0.27, about what it got.
  `zhum` predicts `shumB`'s moves nearly as well as `shumB` does, which nothing we have does for people: a person's move costs it 0.82 nats, where the clone pays 0.67. Against three `cloneB`, whose moves `zhum` predicts exactly as well as people's (73.7% first choice, 0.82 nats, 3.7% under 1%), look-ahead neither gains nor costs: 0.000 ± 0.030 (`look8`, 32 games).
  That says little about its worth among people: plain `scc` already gets +0.817 there and is first in most games, and the play-outs promised only +0.09. It does show that a model this far off does no harm against weak players.
- **On 512 fresh games, practice among other networks is a trade, and more self-play a gain everywhere.** The games were played by the two clones of human play, `hum` and `humB`, a random one in each seat, all moves at temperature 1; no network has trained on them.
  One seat of each network at five tables, 512 positions from SR1 and as many from quarter 1. Differences on the same positions, with errors over positions (± 0.015 to 0.02 a table, ± 0.008 the mean); from SR1 / from quarter 1:

  | | Three `cool2` | Three `payc` | Three `hum` | Three `rlc` | `payc`, `rlc`, `hum` | Mean |
  |---|---|---|---|---|---|---|
  | Half the environments: `mnd` - `std` | +0.18 / +0.15 | +0.10 / +0.12 | -0.01 / -0.02 | -0.08 / -0.07 | -0.06 / -0.01 | +0.03 / +0.03 |
  | Half: `mnc` - `stc` | +0.18 / +0.14 | +0.11 / +0.10 | -0.04 / +0.01 | -0.08 / -0.09 | -0.06 / +0.01 | +0.02 / +0.04 |
  | A fifth: `mqc` - `stc` | +0.10 / +0.08 | +0.06 / +0.04 | -0.02 / 0.00 | -0.03 / -0.04 | -0.01 / +0.02 | +0.02 / +0.02 |
  | A fifth, from random weights: `easc` - `rasc` | +0.13 / +0.14 | +0.11 / +0.06 | -0.06 / +0.01 | +0.06 / +0.01 | +0.03 / +0.04 | +0.06 / +0.05 |
  | 480 more small-step iterations of self-play: `std` - `stc` | +0.05 / +0.03 | +0.04 / +0.03 | +0.04 / +0.06 | +0.06 / +0.03 | +0.05 / +0.03 | +0.05 / +0.03 |
  | Twice the iterations: `rlc` - `rasc` | +0.09 / +0.09 | +0.11 / +0.10 | +0.04 / +0.07 | | | |
  | 960 more small-step iterations at a fifth: `ssl` - `mqc` | +0.08 / +0.05 | +0.08 / +0.07 | +0.05 / +0.03 | +0.09 / +0.07 | +0.05 / +0.04 | +0.07 / +0.05 |
  | Half, own earlier selves, unfinished: `ramc` - `rasc` | +0.03 / +0.04 | +0.05 / +0.01 | -0.11 / -0.08 | -0.02 / -0.08 | -0.04 / -0.08 | -0.02 / -0.04 |
  | Half, own earlier selves, finished: `raoc` - `rasc` | +0.18 / +0.15 | +0.14 / +0.10 | -0.10 / -0.03 | -0.01 / -0.02 | 0.00 / -0.01 | +0.04 / +0.04 |
  | Half, strong networks trained apart: `raxc` - `rasc` | +0.18 / +0.20 | +0.16 / +0.12 | -0.02 / +0.02 | 0.00 / -0.01 | +0.01 / 0.00 | +0.06 / +0.06 |

  So the practice carries over to `payc`, a payer it never met, and is paid for among withholders. Two of its three opponents were payers. On the mean of the tables `mnd` leads (+0.11 / +0.12), then `std` (+0.09 / +0.09), `mqsc` and `mqc`;
  at the table of three different networks `std` does (+0.34 / +0.26). Training longer helps at every table, those of another line too.
  **The best network over the five tables is `ssl`** (+0.13 / +0.12), and it shows the trade can be avoided: it is level with `std` among `hum`, among `rlc` and at the mixed table, and 0.09 to 0.13 ahead of it among payers. It had 480 iterations more than `std`.
  Its rival with big steps first, `ssbc`, is level with it on average and 0.03 to 0.04 behind at the mixed table.
- **Doubling the run once more pays, and gives the strongest network.** `sc1` goes on from the network behind `rlc` for 4,320 iterations at the usual rate with a fifth of the environments among three `cool2` or three `stc`; `scc` is its end after 240 small steps (8,640 iterations from random weights),
  `scm` its middle after the same 240 (6,480). Two against two from the opening, SR1 and quarters 1 to 3 (± 0.01):

  | | Opening | SR1 | Quarter 1 | Quarter 2 | Quarter 3 |
  |---|---|---|---|---|---|
  | `scc` v `scm` (2,160 iterations more, else the same) | +0.062 | +0.064 | +0.031 | +0.028 | +0.018 |
  | `scc` v `rlc` (4,320 more, and the opponents) | +0.073 | +0.123 | +0.116 | +0.056 | +0.037 |
  | `scc` v `std` | -0.003 | +0.043 | +0.064 | +0.013 | +0.026 |
  | `scc` v `mqc` | +0.111 | +0.083 | +0.101 | +0.048 | +0.037 |

  Alone on the 512 fresh games it is the best at each of the five tables, from SR1 / quarter 1: `cool2` +0.20 / +0.20, `payc` +0.13 / +0.14, `hum` +0.17 / +0.18, `rlc` +0.11 / +0.11, `payc` + `rlc` + `hum` +0.36 / +0.28; on average 0.07 / 0.06 above `ssl` and 0.11 / 0.09 above `std` (± 0.008).
  `cool2` was a practice opponent and `rlc` is a near relative.
- **It holds among strangers.** `zac` and its payer `zapc` are a line of their own, from random weights with another seed, never an opponent or a parent of anything. Alone among three of each, from SR1 / quarter 1 on the 512 fresh games (± 0.013):

  | | Three `zac` | Three `zapc` | Mean |
  |---|---|---|---|
  | `scc` | +0.06 / +0.10 | +0.17 / +0.13 | +0.12 / +0.11 |
  | `ssl` | +0.06 / +0.05 | +0.06 / +0.04 | +0.06 / +0.04 |
  | `mnd` | -0.04 / -0.03 | +0.14 / +0.09 | +0.05 / +0.03 |
  | `scm` | +0.02 / +0.09 | +0.07 / +0.06 | +0.04 / +0.07 |
  | `std` | +0.02 / +0.06 | -0.02 / -0.03 | 0.00 / +0.01 |
  | `mqc` | -0.07 / -0.01 | +0.04 / 0.00 | -0.02 / 0.00 |
  | `stc` | -0.05 / 0.00 | -0.02 / -0.05 | -0.03 / -0.03 |
  | `rlc` | -0.03 / 0.00 | -0.16 / -0.16 | -0.09 / -0.08 |

  Length pays here as elsewhere: `scc` - `scm` +0.073 ± 0.012 / +0.040 ± 0.011 on the mean of the two, for 2,160 iterations; `scc` - `rlc` +0.21 / +0.19 for 4,320 and the opponents. So does the trade: half the environments among others (`mnd` - `std`) gains 0.16 / 0.12 among
  the payers and loses 0.06 / 0.09 among the withholders. `scc`, with one payer and one withholder as opponents, gains among both.
- **The recipe from random weights works a third time.** `zac` (seed 91, 4,320 iterations) is level with `wflc`: -0.020, 0.000, +0.018, +0.001 and +0.008.
- **A different opponent in every other seat made practice worse, in one run.** `msc` is `mqc` with every other seat drawing its own opponent: `cool2`, `wfl2`, `s1` or the learner itself. Two against two it is level with `mqc` after the auction (+0.005, -0.023, +0.002).
  Alone it is behind on the mean of nine tables of the fresh games, by 0.080 ± 0.006 from SR1 and 0.043 ± 0.005 from quarter 1, and behind plain self-play (`stc`) too, by 0.058 and 0.023; at the two tables of three different networks by 0.03 to 0.12 against either.
  Why is not known. Its tables were easy (the learner won by 0.17 to 0.24), but so were `wp`'s, which taught well (below). The gap to `mqc` is several times what the training seed alone moves (next entry).
- **A separate network for the values adds nothing.** `sv` starts as two copies of `stc`, one for the policy and one for the values, so neither has to serve both, and trains as `std` did. Against `std`: +0.024 from the opening, then +0.005, +0.005, -0.001 and +0.005. Twice the parameters for the same play.
- **What the training seed alone moves.** The errors above are over positions, not over runs. Three pairs trained alike but for the seed (`mq` / `mq2`, `st1` / `st2`, `mn` / `mn2`: 480 iterations from `wflc`), each network alone at six tables of the fresh games, SR1 / quarter 1:

  | Difference within a pair | SR1 | Quarter 1 | From the positions alone |
  |---|---|---|---|
  | One table, root mean square | 0.030 | 0.028 | 0.017 / 0.015 |
  | One table, largest of 18 | 0.075 | 0.079 | |
  | Mean of six tables, root mean square | 0.013 | 0.012 | 0.007 / 0.006 |

  Two against two the same pairs give, from the opening, SR1 and quarter 1: -0.080, -0.014, +0.008 (`mq` against `mq2`), -0.109, +0.012, +0.005 (`st1`, `st2`) and +0.043, -0.027, -0.010 (`mn`, `mn2`), ± 0.01 from the games alone. The root mean square is 0.082, 0.019 and 0.008.
  **So from the opening two single runs can differ by 0.1 or more by luck,** probably in the prices they settle on in the auction. Read a two against two gap from the opening under about 0.16 as nothing, and one from SR1 under about 0.04. This takes in many opening figures in this document that rest on one run: `pl`, `msc`, `raoc` and `lean` among them.
  So between two single runs, a gap under about 0.06 at one table, or about 0.03 on the mean of the tables, says nothing about the recipe. Three pairs make this a rough figure, and longer lines of runs may differ by more.
  By it `msc`'s loss from SR1 stands. `vf` against `std` (-0.021, -0.012) is no difference, and so is `mnd` against `std` on the mean of ten tables (+0.032, +0.026) or among `zhum` alone.
  What repeats over seeds still counts. With both seeds, practice among others gains among payers (`mn` - `st`, two pairs: +0.08 to +0.15 at `payc` and `zapc`) and loses among withholders (-0.04 to -0.11 at `rlc` and `zac`). Among `zhum`, counting `mq` - `st` as well, seven of eight figures are positive, +0.03 on average.
- **Practice pays against payers, strong or weak, and against nothing else tried.** Five runs that differ only in the opponent: `std` again (480 small steps of 5e-5 from `stc`, seed 18) with a fifth of the environments seating the learner alone among three copies of it. One seat alone on the fresh games, against `std`, from SR1 / quarter 1 (± 0.015 to 0.02 a table, ± 0.006 the mean):

  | A fifth of the environments among three | `cool2` | `payc` | `zapc` | `rlc` | `zac` | `hum` | `zhum` | Mean of nine |
  |---|---|---|---|---|---|---|---|---|
  | `payc`, a strong payer (`sp`) | +0.11 / +0.10 | +0.13 / +0.10 | +0.14 / +0.09 | -0.02 / 0.00 | +0.01 / -0.02 | +0.04 / +0.01 | +0.01 / +0.07 | +0.05 / +0.04 |
  | `os1`, a weak payer (`wp`) | +0.09 / +0.07 | +0.05 / +0.05 | +0.09 / +0.08 | 0.00 / +0.01 | +0.02 / -0.01 | -0.01 / 0.00 | +0.01 / +0.05 | +0.03 / +0.03 |
  | `zhum`, `payc` or `rlc` (`mzp`) | +0.09 / +0.05 | +0.05 / +0.04 | +0.07 / +0.07 | 0.00 / -0.01 | -0.01 / 0.00 | +0.01 / 0.00 | +0.05 / +0.05 | +0.03 / +0.03 |
  | `zhum`, human-like (`mz`) | +0.02 / +0.02 | +0.01 / 0.00 | +0.03 / +0.04 | -0.03 / +0.01 | 0.00 / -0.04 | 0.00 / -0.03 | +0.02 / +0.03 | +0.01 / 0.00 |
  | `scc`, a strong withholder (`hd`) | -0.06 / -0.06 | -0.04 / -0.04 | 0.00 / -0.03 | +0.02 / +0.04 | 0.00 / -0.01 | +0.01 / -0.04 | -0.01 / -0.02 | -0.02 / -0.02 |

  Payers' tables: `cool2`, `payc`, `zapc`; withholders': `rlc`, `zac`. The gain reaches payers never met (`zapc` for all of them, `cool2` too), and costs nothing among withholders, where half the environments cost 0.06 to 0.09 (`mnd`). Two against two all five are level with `std` after the auction.
  That a weak payer would teach what `scc` did not was predicted before `wp` ran. `os1`, an earlier network of another run (`raoc`), is so weak that the learner wins by 0.3 at those tables, so what teaches is the style and not the difficulty; a strong payer teaches somewhat more. Three `scc` were the hardest opponents, and taught nothing.
  **It repeats with a second seed** (`sp2`, `wp2` and `std2` instead of `sp`, `wp` and `std`), on the same fresh games. Learner minus plain self-play, from SR1 / quarter 1, by kind of table:

  | | three payers | two withholders | `zhum`, `hum` | mean of the seven |
  |---|---|---|---|---|
  | strong payer, first seed | +0.13 / +0.10 | -0.01 / -0.01 | +0.03 / +0.04 | +0.06 / +0.05 |
  | strong payer, second seed | +0.17 / +0.14 | -0.05 / -0.05 | 0.00 / +0.06 | +0.06 / +0.06 |
  | weak payer, first seed | +0.08 / +0.07 | +0.01 / 0.00 | 0.00 / +0.02 | +0.04 / +0.04 |
  | weak payer, second seed | +0.09 / +0.08 | -0.01 / -0.03 | -0.03 / +0.02 | +0.03 / +0.03 |

  Both seeds put the strong payer ahead of the weak one, and `zapc` and `cool2`, which neither met in practice, gain as much as `payc`. The strong payer may cost a little among withholders (-0.03 on both seeds, two tables). Two against two, all are level with self-play, as before.
  A run can make a payer of its own: a network from before the withholding floor, given 240 small steps. One seed each, so the size of the gains is uncertain, but all three runs that met a payer gain at all three tables of payers and at both stages.
- **Recognizing the table is not what limits adapting: the board already tells.** `orc` and `ouc` are `stc` after 480 iterations at 2e-4 and 240 small ones, with half the environments among three `payc`, `rlc` or `zhum`. `orc` is told which of them it faces, through an embedding of the label on every token; `ouc` is not.
  One seat alone on the fresh games, from SR1 / quarter 1 (± 0.013):

  | | `payc` | `zapc` | `rlc` | `zac` | `zhum` |
  |---|---|---|---|---|---|
  | `orc`, told | +0.08 / +0.10 | +0.11 / +0.09 | -0.01 / -0.01 | -0.05 / +0.01 | +0.33 / +0.31 |
  | `orc`, the label withheld | -0.06 / -0.01 | -0.02 / -0.04 | -0.02 / -0.03 | -0.03 / +0.02 | +0.31 / +0.29 |
  | `ouc`, never told | +0.10 / +0.06 | +0.11 / +0.09 | -0.03 / -0.01 | -0.02 / 0.00 | +0.32 / +0.32 |

  `orc` did learn to use the label: without it, it loses 0.13 among payers. But `ouc` found the same gain from the board alone. So no memory of the others' play and no model of them is needed as an input, at least to tell these kinds apart; one pair of runs.
  Both gain 0.13 to 0.17 on `stc` among payers and give nothing up among withholders, where half the environments among mostly payers (`mnd`) did.
- **Our stand-ins for people withhold too little.** People withhold at 12.2% of the dividends of the 87 games: 17 to 20% in phases 4 to 6, 1% in phase 2 and 4% at the end. At the same decisions of games it never saw the clone gives withholding 13.0%, but `zhum` 6.1%, `hum` 5.5% and `shumB` 4.7%; `std` gives 8.0%, `rlc` 9.5% and `payc` 0.
  Matches make it worse: they are played at temperature 0.5, which turns a chance of 20% into 6%, so there even the clones nearly always pay. **So every human-like table above is closer to a table of payers than people are,** and what practice against payers is worth among people is open. 
  **Pulled ten times as hard at dividends, a stand-in withholds nearly as people do.** `whum` is `zhum` after 40 more minutes of that (KL weight 2 at dividends, 0.2 elsewhere). On the games it never saw it gives withholding 10.8% (people 12.5%, `zhum` 6.1%), near people in every phase, and predicts their dividends slightly better than the clone does (0.306 nats against 0.316).
  It is closer to people in the rest too: 74.2% first choice and 0.77 nats a move (`zhum` 73.8% and 0.82, the clone 75.2% and 0.67). It has fewer opening float orders than `zhum`: 11 different first fours in 48 games against 15. It replaces `zhum`, at its own odds (temperature 1); one seat alone among three of it, from SR1 / quarter 1 (± 0.01):

  | | among `whum` | among `zhum` | among `cloneB` |
  |---|---|---|---|
  | `scc` | +0.59 / +0.53 | +0.46 / +0.43 | +0.82 / +0.75 |
  | `sp` | +0.58 / +0.55 | +0.47 / +0.43 | +0.82 / +0.76 |
  | `go1`, the pilot | +0.57 / +0.54 | +0.46 / +0.45 | +0.81 / +0.75 |
  | `mnd` | +0.57 / +0.56 | +0.48 / +0.42 | +0.81 / +0.76 |
  | `std` | +0.53 / +0.50 | +0.45 / +0.39 | +0.81 / +0.75 |
  | `rlc`, a withholder | +0.48 / +0.47 | +0.35 / +0.37 | +0.80 / +0.73 |
  | `payc`, never withholds | +0.46 / +0.46 | +0.31 / +0.30 | +0.82 / +0.77 |

  All stand-ins play at temperature 1. Both specialists trail the networks that practiced against several styles by about 0.1 among `whum`. The best four are level: the pilot's gain among networks does not show here. Practice against a strong payer does: `sp` over `std` is +0.047 / +0.049 among `whum`, and +0.046 / +0.059 with the second seed; against the weak payer it is +0.001 / +0.036 (`wp2` over `std2`). The clone is too weak to tell any of them apart.
  There will be no more human games to learn from: the maintainers of 18xx.games will not export any, and their rules forbid scraping. The 87 on disk are what there is.
- **The networks already withhold more among payers, and practice among payers makes them do it more.** Share of dividends at which one seat wants to withhold (chance above 1/2), 48 games from the opening, ± 1 to 3 points:

  | One seat | Among three `payc` | Among three `zhum` | Among three `rlc` | In its own games, all seats |
  |---|---|---|---|---|
  | `scc` | 23% | 15% | 13% | 17% |
  | `mnd` | 28% | 10% | 19% | 11% |
  | `ssl` | 26% | 11% | 11% | 11% |
  | `hd` | 20% | 11% | 6% | 10% |
  | `std` | 14% | 10% | 10% | 8% |

  In their own games `payc`, `cool2` and `zapc` never want to, `zhum` at 2%, `hum` 5%, `zac` 9%, `rlc` 14%. `scc`, `mnd` and `ssl`, the three of these that practiced among payers, are also the three that score best among `payc`. `hd` withholds there nearly as often and scores no better than `std`, so how often is not all of it.
- **Pulled four times as hard towards human play, a network plays nearly as people do and is far stronger than the clone.** `zhum` is `zac` after an hour of self-play (241 iterations) with KL weight 0.2 to the clone of half A. On the other half of the games, which it never saw:

  | Network | Picks the human's move | In stock rounds | Nats a human move | Gives the human's move under 1% | Different first four floats in 48 games |
  |---|---|---|---|---|---|
  | The clone | 75.2% | 73.8% | 0.67 | 0.7% | 42 |
  | `zhum` (KL 0.2) | 73.8% | 71.1% | 0.82 | 3.6% | 15 |
  | `hum` (KL 0.05) | 69.5% | 64.5% | 1.54 | 15% | 5 |
  | `mnc` (none) | 60.2% | 49.0% | 2.89 | 31% | 2 |

  Three of them hold a strong network to +0.23 to +0.36 (three clones: +0.66 to +0.72, three `hum`: -0.06 to +0.17). It still floats TR last but one, where people float it third on average. It is the best stand-in for people so far, and replaces `hum` in the tests below.
  From SR1 / quarter 1 of the fresh games: `scc` +0.36 / +0.34, `mnd` +0.35 / +0.32, `ssl` and `mqc` +0.32 / +0.30, `std` +0.30 / +0.26, `stc` +0.27 / +0.26, `rlc` +0.23 / +0.23 (± 0.011).
  **It repeats:** `shumB`, from `std` towards the clone of the other half, picks the human's move in 73.4% of the games it never saw (0.86 nats, 4.1% under 1%), is level with `zhum` (-0.030 ± 0.016 alone, -0.010 ± 0.010 two against two), and gives the networks the same marks:
  `mnd` +0.39 / +0.33, `scc` +0.38 / +0.34, `std` +0.36 / +0.32, `mqc` +0.34 / +0.30, `ssl` +0.32 / +0.32, `rlc` +0.24 / +0.23. The two are twins once more: `zhum` gives `shumB`'s moves 0.41 nats, where `shumB` itself has 0.37. So they are one stand-in, not two samples of people.
  Here practice among others helps (`mnd` - `std` +0.05 / +0.06, `mqc` - `stc` +0.04 / +0.04, ± 0.015). At a table of one each of `zac`, `zapc` and `zhum` the order is the same but the gaps small: `scc` +0.38 / +0.30, `std` +0.35 / +0.32, `stc` +0.31 / +0.28.
- **Among three of `hum` the auction decides, and practice at mixed tables gives nothing after it.** One seat against three `hum`, which none of them has met (± 0.02):

  | | Opening | SR1 | Quarter 1 | Quarter 2 | The auction (opening - SR1) |
  |---|---|---|---|---|---|
  | `std` | +0.158 | +0.167 | +0.163 | +0.158 | -0.01 |
  | `stc` | -0.139 | +0.119 | +0.112 | +0.116 | -0.26 |
  | `mqsc` | -0.031 | +0.128 | +0.152 | +0.122 | -0.16 |
  | `mnd` | -0.047 | +0.125 | +0.138 | +0.149 | -0.17 |
  | `mqc` | -0.085 | +0.090 | +0.085 | +0.117 | -0.18 |
  | `mnc` | -0.202 | +0.086 | +0.130 | +0.112 | -0.29 |
  | `rlc` | -0.148 | +0.007 | +0.051 | +0.107 | -0.16 |
  | `payc` | -0.275 | -0.135 | -0.064 | -0.055 | -0.14 |

  The payers `cool2` and `payc` do badly after the auction too. `std` and `stc` are self-play only, and are no worse than the networks with mixed practice (`mnd`, `mqc`, `mqsc`, `mnc`).
  One table can't rank networks this close: from SR1, differences under about 0.12 are within the error of having only 17 positions (Section 5).
- **Fixed price lists meet, and ¥5 decides who owns what.** `hum` pays up to 20/30/45/60/65/80/150 for the seven privates. `mnc`'s list has UTF ¥5 higher, so it buys UTF in 96% of 160 auctions, keeps ¥224 where the others keep ¥316 to ¥361, and `hum`'s critic puts it at -0.21;
  against its own copies the same purchase is worth 0. `stc` buys SMR in 72% (-0.13). `std` spreads its purchases and loses nothing.
  In 87 human games prices vary far more: MF 30 to 50, ER 40 to 60, SMR 55 to 85, DR 60 to 90 (10th to 90th percentile). Nor is UTF a mistake there: its 40 buyers finish +0.11 ± 0.11 on a scale from +1 (first) to -1 (last).
  **Practice against varied bidders does not cure it.** `pl` is `std` again with 30% of the environments among copies of itself that bid by random price lists, spread as people's prices are. Two against two it is 0.118 behind `std` from the opening, which training luck alone can do (see the entry on the seed), and level after the auction (-0.010, -0.013, -0.006).
  From the opening it scores below 0 among `cool2`, `payc`, `hum` and `wcl2` (-0.03 to -0.12; `std` has +0.14 among `hum`).
- **Starting games from unfamiliar positions gains nothing.** `std` again with 20% of the games from auctions under way among random bidders (`oda`), or 30% from just after one random move (`odd`), in place of openings. Two against two against `std`:
  -0.028, -0.004 and +0.003 (`oda`), +0.022, -0.006 and +0.009 (`odd`) from the opening, SR1 and quarter 1 (± 0.01). Alone among payers both are behind `std` on average, by 0.12 and 0.10 from the opening and 0.03 to 0.06 from SR1 and quarter 1; among `cloneB`, whose play is the least familiar, they are level with it.
  Nor from first stock rounds floated in the order of a human game (`vf`, 30% of the games). Two against two it gains 0.050 ± 0.009 on `std` from 200 such rounds it had not seen, and is level with it from the usual positions.
  But alone at nine tables from the 512 fresh games, whose floats vary as much, it is 0.021 ± 0.006 behind from SR1 and 0.012 ± 0.005 from quarter 1, most among three `zhum` (-0.042).
- **A network trained only to beat `stc` does so in the auction, and nowhere else.** Every environment seats one learner among three frozen `stc`, for 480 iterations and 240 small steps. Alone among three `stc`:

  | Exploiter | Opening | SR1 | Quarter 1 | Quarter 2 |
  |---|---|---|---|---|
  | from `stc` (`exss`) | +0.408 | -0.012 | -0.008 | -0.009 |
  | from `stc`, six times the entropy bonus (`exes`) | +0.494 | +0.005 | -0.006 | -0.021 |
  | from `cool2`, which starts at -0.57 and -0.53 (`excs`) | +0.196 | -0.134 | -0.159 | -0.066 |
  | `std`, no exploiter: self-play from `stc` | -0.045 | -0.027 | +0.029 | +0.018 |

  Before the small steps `exs` stood at +0.282 and -0.130, so step noise alone costs 0.12 there. After the auction more entropy finds nothing either.
  The same against `mqc`, which practiced among other networks (`exqs`, from `mqc`, alone among three): +0.246 from the opening, -0.022, -0.031 and -0.009 from SR1 and quarters 1 and 2. So its auction can be exploited too, by less than `stc`'s, and nothing else can.
- **After the auction `stc` can be beaten from positions practiced thousands of times, and only from those, and only `stc`.** `fxs` is `exss` with every game from the 17 positions the SR1 matches use. ± 0.017:

  | Alone, from SR1 | 17 practiced positions, among `stc` | 16 other positions, among `stc` | 17 practiced positions, mean over seven other networks |
  |---|---|---|---|
  | `fxs` | +0.222 (+0.094 before the small steps) | -0.076 | +0.102 |
  | `stc` itself | 0 | 0 | +0.129 |
  | `std` | -0.027 | +0.070 | not measured |

  So the winning moves exist and the trainer finds them, given enough games on one position; what it learns is specific to that position and those opponents. Among the seven others `fxs` is level with `stc` or behind it (`cool2` -0.099 v +0.005, `wcl2` +0.019 v +0.104, `std` -0.012 v -0.043, the rest within 0.02).
  Training on the position at hand would therefore help in play only as far as the opponents are modelled correctly, which look-ahead showed too.
- **Every network bids by a fixed price list, and that is what gets exploited.** At temperature 0.5, 240 auctions of `stc` against itself end at the same prices every time: TR 20, MF 30, ER 55, SMR 65, DR 70, SIR 85, UTF 150. `mqc`, `std` and `mnd` each have one list of their own.
  `exes` takes DR at 75 in 71% of its auctions, never buys MF, SIR or UTF, and keeps more cash. The gain is against `stc` alone: from the opening it has -0.037 among `mqc`, -0.126 among `std`, -0.208 among `wcl2`, +0.047 among `cool2` and +0.186 among `wf47`.
  So a score from the opening between two networks rests on one or a few auctions, which is why it swings between seeds and tables; and a player who learns a network's list can use it.
- **The first stock rounds are as fixed as the auction.** The order in which companies are floated, at 4 players (64 games of each network against itself at temperature 0.5; 87 human games at 3 to 5 players, 33 of them at 4):

  | | Different first fours | Most common | Company floated first |
  |---|---|---|---|
  | `mnc` | 1 | UR IR KO KU, 100% | UR 100% |
  | `mqc` | 2 | UR IR SR KO, 98% | UR 98%, SR 2% |
  | `std` | 4 | SR KO UR IR, 81% | SR 100% |
  | `stc` | 5 | SR KO IR AR, 52% | SR 89%, UR 11% |
  | `mnd` | 6 | UR IR SR KO, 59% | UR 100% |
  | `wflc` | 9 | SR KO UR AR, 48% | SR 75%, IR 16%, UR 9% |
  | People, 4 players | 31 in 33 games | none | IR 30%, UR 27%, TR 24%, AR 9%, KU 3%, SR 3%, KO 3% |

  People float TR early (2.8th of 7 on average; first in 29% of all 87 games); the networks float it 5th to 7th. People leave KU to the end (6.3rd), which `mnc` floats 4th and `mqc` 5th. So self-play hardly visits the openings people choose; half the games start from the opening, and those are nearly all alike.
  **Floating UR first is a habit, not a finding.** One first stock round of an `mnc` game, played out from each choice of the first company (256 to 384 games a choice, one network in every seat, ± 0.03):

  | Play-outs by | UR | SR | IR | KO | AR | KU | TR |
  |---|---|---|---|---|---|---|---|
  | `mnc` (floats UR first) | +0.080 | -0.168 | -0.210 | -0.313 | -0.349 | -0.343 | -0.352 |
  | `mqc` (UR) | +0.028 | -0.158 | -0.184 | -0.295 | -0.442 | -0.284 | -0.389 |
  | `std` (SR) | -0.071 | -0.174 | -0.118 | -0.117 | -0.123 | -0.117 | -0.267 |
  | `wcl2` | +0.027 | +0.123 | +0.070 | +0.050 | -0.116 | -0.345 | -0.446 |

  Only the two networks that always open with UR see a large gain in it. In 87 human games the player who floated UR first of all finished badly: -0.56 ± 0.15 in 18 games, on a scale from +1 (first) to -1 (last), where all first floats average -0.13 and TR first (24 games) +0.01.
  Among each table's first floats, SR did best (+0.30 ± 0.11, 39) and UR worst (-0.22 ± 0.10, 66). This is an association in few games. All four networks put TR first last or nearly so, which people do in 29% of games at no loss.
- **The mean of a run's last four checkpoints does not replace the small steps.** `ras` averaged so loses to `ras` itself (-0.043 from the opening, -0.015 at SR1) and to `rasc`, its 240 small steps (-0.150, -0.070).
- **From a finished network, small steps all the way are at least as good as big steps with small ones at the end.** Both go on from `mqc` at its tables for 960 iterations: `ssl` at 5e-5 throughout, `ssbc` at 2e-4 for 720 and then 5e-5 for 240. Two against two
  `ssl` beats `ssbc` by 0.063, 0.022, 0.032, 0.014 and 0.011 from the opening, SR1 and quarters 1 to 3 (± 0.01). Against `mqc` it gains 0.063, 0.053 and 0.052 from SR1 and quarters 1 and 2, `ssbc` 0.039, 0.033 and 0.012. Alone at the usual tables neither leads.
  So a long run can take small steps once play has settled, and then every checkpoint can be measured as it is. One pair, and only 960 iterations: over many thousands big steps might still travel further.
- **Pushing play towards such moves blindly does harm.** Two runs of an hour from `wflc`, against the same hour of plain self-play, two against two (± 0.013): `sf2`, which keeps selling at 5% or more of every stock decision
  that allows it, -0.108 from the opening, -0.092 at SR1 and -0.095 in quarter 1; `try3`, which plays one of the next three moves at 3% of the decisions that matter and trains its logit directly, -0.191, -0.085 and -0.059.
  The network already sold at 8-10% of those decisions, so this was no vanished habit as withholding was (2.7). **Inferred:** look-ahead wants the extra sales at particular moments, which a floor does not pick out.
- **Every game among others is worse than half.** `mx`, 480 iterations with a lone seat among five kinds of opponent in every environment, lost to `mn` by 0.059 from the opening and 0.070 at SR1, and alone among `wf47` scored
  -0.193 and -0.046. Two things differ (the share, and four paying opponents of five), so the cause is open.

## 3. What to build

| # | Decision | Rests on | Confidence |
|---|---|---|---|
| D1 | Train by PPO self-play instead of search and a replay buffer | 2.1, 2.2 | high |
| D2 | Network: v2's design at d192, 8 layers, or d256, 15 layers | 2.3, 2.13, 2.14 | open: at equal games the larger one leads its control by 0.045 after the auction (one pair) but not the best small networks. Earlier it gained nothing in runs of up to 4 hours. 3, 4 and 6 attention heads play alike, and a readout for each kind of decision gained nothing when repeated |
| D3 | Critic on the final results of fresh games, policy on GAE (λ 0.98); keep v2's value head | 2.4, 2.13 | high from a trained start (two seeds, two machines, and a lead that grew to 1,440 iterations); from random weights use GAE targets first |
| D4 | Half the games start from varied positions (human, random stock round, random economy), drawn so that human games are not swamped | 2.8 | low: a small gain on human positions in one pair of 20-minute runs on GAE targets, judged on positions the varied run had started games from; a later pair showed at most +0.015 (2.13) |
| D5 | Once play has settled and the withholding stage is done: in half the environments one learning seat among copies of a payer, a withholder or a human-leaning network; before that, plain self-play. Not a different opponent in each seat | 2.14 | **December 27: human-like networks belong in the mix too, beside payers (2.14, `gm`): half the environments among `hum` gained 0.03 to 0.09 at all five human-leaning tables from SR1, four of them never met, and cost 0.03 among payers. Shares not settled.** Otherwise medium: the gain among payers held in three pairs of runs at a share of half, which costs strength at even tables; a fifth kept half to three quarters of it at no such cost, in three pairs, one from random weights with the opponents in from iteration 300. Those tables are three copies of one payer, most of them relatives of the practice opponents; on 512 fresh games it holds there, for an unfamiliar payer too, but costs 0.03 to 0.09 among withholders and gives nothing among `hum` or at a mixed table. A different opponent in every seat was no better |
| D6 | Layout 4's four cheap input groups; no hex rows | 2.5 | medium: offline only. Weakest on the hex rows: they were judged by value error, which GAE targets limited (2.13), not by tile play |
| D7 | A stock buy ends the turn, with "buy c, then sell c" slots; no bid grid | 2.6 | high that nothing is lost; no gain seen in 75 minutes, so optional |
| D8 | An exploration floor for DIVIDEND: keep withholding at 5% or more | 2.7: left alone the policy drops it, and never sees the cases where it pays; kept in play, it learns them | high at even tables: three pairs of runs (`wf47`, `wfl`, `wfl2`); open for a lone seat among payers. Not from random weights: switch `withhold_floor` on once play has settled; for the small steps at the end it makes no difference |
| D9 | At play time, the raw policy at a low temperature for now. Look-ahead only if its play-outs have opponents who play like those at the table | 2.14: it gains 0.7 a game against copies of the network, but its changes are worth -0.04 to +0.05 each against other networks; 64 simulations of the old search add +0.036 ± 0.034 (2.1) | medium: 32 games a test, against networks only; no live play until the network is strong, by choice |
| D10 | No forced or rewarded economy in the main network, no factored value head, no auxiliary targets | 2.4, 2.7 | medium-high |
| D11 | A separate D-train network as an opponent in at most a fifth of the games | 2.9 | low to medium: it beats D players, but the gain on human games is mostly lower confidence |
| D12 | In training: no bid above twice face value, and after the pass cap a player who can buy the topmost private must; every bid the minimum and one open bid a private (`auction_minimum_bids`). From December 30: a limit of three rounds of income in a row (`auction_pass_limit`) in place of the first two | 2.10 | high; the minimum bids medium: level in one pair of strong runs, on for what they rule out; the limit of three makes no clear difference in training (4.2) |
| D13 | Train on a third of the decisions, drawn by the size of their policy gradient and reweighted | 2.11 | high that it loses nothing and halves the cost of a game; medium that it gains strength, a little in both of two runs |
| D14 | Reward as it is: three quarters places, evenly spaced, one quarter share of the money; not weighted towards first place | the user, December 28 | decided: the bot plays for the best finish it can get, not all or nothing for first. In second place of four it takes a gamble between first and last only at a chance of first of two thirds or more (one half with three players, three quarters with five) |
| D15 | `certainty_cap` 500: the likeliest move gets at most 99.8%, and each other legal move is pushed back up to an equal share of the rest | 4.1: moves the network is all but sure of stay as they are, right or wrong | on, with a push of 0.002 (`certainty_cap_weight`): after 960 iterations level with no cap in matches, and it frees a few of those moves, only while it is on |

**Order of work.** Each step ends with something that runs.

1. **Port the trainer (built).** `python -m train.ppo --config train_configs/1889-v3.json`: D1-D5, D12 and D13, with TensorBoard logging, resume,
   a watchdog and tests. Its checkpoints are in `train/checkpoint.py`'s format, so tournaments and `g1889_selfplay_log` load them unchanged
   (live play, `utils_18xx/live.py`, supports only RSS).
   `train/PIPELINE.md` ("PPO") has the details. D12 is the engine option `auction_no_stalling`. RSS and its v2 lock are not touched.
2. **Inputs and actions together (D6, D7),** since each breaks checkpoints. Bring layout 4 over from its branch without the hex rows
   and TRACK's misleading slots 24-25. The engine keeps the full legal set for replay and live play.
3. **A local run,** overnight on the 9070 XT, before paying for anything. It costs nothing, and these results came from runs of 20 to 45 minutes.
4. **A cloud run** only if the local one passes Section 4.

## 4. Go/no-go for the long run

The longest line will have 8,640 iterations when its current run (`sc1`) ends. A week on a 5090 with opponents in a fifth of the environments is about 80,000 at runpod's
7.5 s an iteration and 125,000 at vast.ai's 4.8 s (self-play alone: 4.9 s and 3.5 s). On fresh positions doubling `rasc` to `rlc` gained 0.04 to 0.11 at three tables, all of another line (2.14), so length still paid at 4,320.

**Before it starts**

- **Met (2.14):** doubling a run (`rlc`'s 4,320 iterations to 8,640) gains 0.04 or more for a lone seat at tables of networks from another line, from positions no run has started games from. The last quarter alone gained that.
- Where its opponents come from: three copies of one network at a table (2.14), since December 27 a payer, a withholder or a human-leaning one; whether to refresh them is being tested. A weak one teaches too, so frozen payers may keep working after they fall behind, and the run can make its own. It repeats with a second seed; the strong payer is the better one.
- The learning rate of the body of the run: small steps throughout did at least as well in one pair (2.14), and the pilot below took nothing else.
- **A pilot gained all the way.** `go1` goes on from `scc` for 4,320 iterations at 5e-5 with a fifth of the environments among three `payc` or three `ssl` (5.5 hours on vast.ai). Two against two, from the opening, SR1 and quarters 1 to 3 (± 0.01, less in the later quarters):

  | | Opening | SR1 | Q1 | Q2 | Q3 |
  |---|---|---|---|---|---|
  | Halfway against `scc` | +0.170 | +0.083 | +0.067 | +0.033 | +0.017 |
  | The end against `scc` | +0.094 | +0.113 | +0.093 | +0.062 | +0.018 |
  | The end against halfway | +0.111 | +0.039 | +0.030 | +0.026 | +0.008 |

  **But alone among other networks only the first half gained.** On the mean of the nine tables of the fresh games, from SR1 / quarter 1: halfway +0.042 / +0.054 over `scc`, the end +0.041 / +0.058, the second half -0.001 / +0.003 (± 0.006). What it learned late works against its own kind alone, which is the stop rule below. So a week of the same is not justified yet.
  **The opponents made that first half.** In plain self-play (`gs`, the same 2,160 iterations from `scc`) the gain two against two is the same: +0.087, +0.075 and +0.040 from SR1 and quarters 1 and 2. But alone at the nine tables it gains nothing on `scc` on average (-0.019 / -0.001), 0.06 behind the pilot's middle:
  it gains among withholders (`zac` +0.13 / +0.08, `rlc` +0.07 / +0.05) and loses among all three payers (-0.02 to -0.10). So matches at even tables cannot judge the long run, and it needs payers in its games all along.
  **Small steps are not what stops it.** `gb2` repeats the second half as 1,440 iterations at 2e-4 and 720 at 5e-5. Alone at the nine tables it stands at -0.019 / -0.022 (± 0.005) against the pilot's middle, which one pair of runs cannot tell from nothing; two against two it gains 0.01 on it from SR1 on, and is behind the pilot's end by 0.02 to 0.04.
  **Nor does half the practice among a balanced mix clearly break it.** `gh` is the second half with half the environments among three `payc`, `rlc` or `zhum`. Two against two it is level with the pilot's middle; alone at the nine tables it stands at +0.020 / +0.009 on it, under the 0.03 that luck gives.
  It moves by table: +0.04 to +0.06 among all three payers, two of them unmet, +0.07 / +0.05 among `zhum`, -0.05 / -0.03 among `hum`. Among three `whum` it has the best score yet, +0.63 / +0.58 against +0.57 / +0.54 for the pilot's end, but `whum` was made from `zhum`, which `gh` practiced against. Human-leaning networks of other lines do not confirm it: against the pilot's middle it stands at -0.04 / +0.01 among `hum`, 0.00 / -0.04 among `humB` and +0.04 / +0.04 among `shumB`, who plays much like `zhum` (all at temperature 1, ± 0.015).
  So it learned `zhum`'s kind, not human-like play at large.
  **The mean of the weights of several second halves passes it.** `so_go` is the mean of `go1`'s end, `gb2` and `gh`, each trained for 2,160 iterations from the pilot's middle. One seat alone at the nine tables of the fresh games, from SR1 / quarter 1 (± 0.005):

  | `so_go` against | Mean of nine tables |
  |---|---|
  | the pilot's middle, their parent | +0.049 / +0.029 |
  | `go1`'s end | +0.047 / +0.024 |
  | `gb2`, larger steps | +0.063 / +0.048 |
  | `gh`, the balanced mix | +0.021 / +0.014 |
  | `scc` | +0.082 / +0.077 |

  From SR1 it is ahead of the parent at all nine tables (by 0.01 to 0.08), withholders and payers alike. Among three `whum` it is level with the pilot's end (+0.017 / +0.009) and behind `gh`.
  **It repeats on another family.** `so_nine` is the mean of nine children of `stc` with 480 small steps each (`std`, `sp` and `wp` with both seeds, `mzp`, `mz`, `hd`): ahead of seven of them by 0.02 to 0.07 on the mean of the tables, and level with the two best, `sp` and `sp2`. So a mean is worth 0.03 to 0.04 more than its members are on average, for no training but theirs.
  **One run's own checkpoints give most of it, for free.** `so_t36` is the mean of the 36 checkpoints of `go1`'s second half, one every 60 iterations: +0.031 / +0.031 on the middle and +0.032 / +0.025 on `go1`'s own end at the nine tables, ahead of either at every table. The mean of the three runs is ahead of it by 0.015 from SR1 and level from quarter 1; a fourth run in that mean (`so_go4`, with `gr`) adds nothing (-0.003 / +0.007).
  So most of the plateau is noise in the weights, which the trainer's own average is too short to remove: `ema_decay` 0.98 spans about 50 iterations, `so_t36` 2,160. An older mean of a run's last four checkpoints at the larger steps was worse than its last one (`ras_av`): this is for small steps.
  Being measured: whether the averaged network still improves from the first half to the second (`so_e18`, `so_l18`: iterations 1,080 to 2,160 and 3,240 to 4,320), which decides whether a longer run pays, and whether a third round of averaging every 240 iterations adds anything (`br3`).
  **Averaging every 240 iterations does not add up.** Three branches of 240 iterations, their mean, and again from there: after one round +0.018 / +0.012 on the pilot's middle at the nine tables (`br1`), after two +0.014 / +0.011 (`br2`), half of what `so_t36` has. The window has to be long.
  **The averaged pilot still rises, slowly:** its mean over epochs 54-71 against 18-35, 2,160 iterations apart, +0.012 / +0.013 (`so_l18`, `so_e18`), less than one pair of runs can prove.
  **The strongest network so far is the mean of three runs' long means** (`so_all`: 36 epochs each of `go1`, `gh` and `gr`): +0.058 / +0.047 on the pilot's middle, and +0.024 / +0.019 on the pilot's own long mean.
  **Doubling the pilot's training does as well as those three branches:** the mean of its iterations 6,480 to 8,640 (`so_q4`) is +0.025 / +0.015 on that of 2,160 to 4,320 (`so_t36`), and level with `so_all` (+0.001 / -0.003). So a longer run still pays, slowly: about 0.02 for 4,320 iterations. Two against two the same step looks
  larger (+0.14 from the opening, +0.05 at SR1, +0.04 and +0.03 at quarters 1 and 2).
  **But past about 7,300 iterations the gain is only against networks like our own.** From `so_sc36` (the middle of its window at 7,320 iterations of its line) to `so_q4` (16,200), SR1 / quarter 1, ± 0.01:

  | Alone among | Change |
  |---|---|
  | Payers (`payc`, `zapc`, `cool2`) | +0.149 / +0.153 |
  | Withholders (`rlc`, `zac`) | +0.202 / +0.164 |
  | Networks that lean on human play (`zhum`, `hum`, `whum`) | -0.013 / +0.003 |

  Before that all three kinds still gained (`so_sc36` on `so_Cl`: +0.12 / +0.08 among the human-leaning). `so_all`, one of whose branches trained among `zhum`, has +0.040 from quarter 1. Two of the nine tables are human-leaning and the mean of nine hides this, so **a longer run of this recipe can't be expected to play people better**. The three
  stand-ins all come from the same 87 games, so whether it holds for people is not known. It is no ceiling: at SR1 the payers' and withholders' tables passed `hum`'s (+0.21) on their way to +0.28, and look-ahead gains 0.26 at `hum`'s. At `whum`'s (+0.60) it may partly be one.
  **Nor is it the temperature.** Matches are played at temperature 0.5 (stand-ins marked so at 1). With the lone seat at its likeliest move every time, `so_sc36`, `so_q4` and `so_all` gain +0.014 ± 0.005 / +0.005 ± 0.004 on average among `hum`, `whum` and `payc`, and the comparisons
  stand: `so_q4` on `so_sc36` is -0.013 / +0.001 among `hum`, -0.009 / -0.014 among `whum`, and +0.212 / +0.165 among `payc`. With everyone at it, the same among `hum` and `payc`. So 0.5 stays, for comparison with the cells we have; a network's final test should also be at 0.
  **Some practice against a human-leaning network does not lift it.** `gh` is the pilot's second half with half the environments among `payc`, `rlc` and `zhum`. Its averaged weights (`so_gh36`) against those of its sibling without `zhum` (`so_t36`): +0.022 / +0.015 among `zhum`, its own opponent, +0.025 / +0.012 among `whum`,
  made from `zhum`, +0.012 / +0.012 among `shumB`, -0.039 / -0.007 among `hum`; +0.003 / +0.007 on the three together, where +0.03 among those it had not met was the mark set beforehand.
  **Enough practice against the hardest of them does, and it carries over.** `gm` is `gh` with `hum` as the only opponent, in half the environments. Its averaged weights (`so_gm36`) against `so_t36`, SR1 / quarter 1 (± 0.014 a table; one pair of runs):

  | Opponents | Gain |
  |---|---|
  | `hum`, which it practiced against, at temperature 0.5 / at 1 | +0.059 / +0.046, +0.050 / +0.041 |
  | Not met: `zhum` | +0.085 / +0.025 |
  | Not met: `whum` | +0.035 / +0.035 |
  | Not met: `humB` | +0.068 / +0.020 |
  | Not met: `shumB` | +0.028 / +0.031 |
  | Payers (`payc`, `zapc`, `cool2`) | -0.024 / -0.028 |
  | Withholders (`rlc`, `zac`) | +0.011 / -0.021 |
  | Mean of the nine tables | +0.012 / -0.004 |

  So the stall comes from the opponents practiced against, not from a limit of the network or its critic, but at the same length it is a trade: what it gains there it loses among payers (`payc` -0.06), whom `so_t36` met in a fifth of its environments and `gm` never. All these networks lean on the same 87 games.
  **The mean of the two keeps both.** `so_tm`, the mean of `so_t36`'s and `so_gm36`'s weights, against `so_t36`: +0.046 / +0.032 among `zhum`, `hum` and `whum`, +0.030 / +0.035 among the stand-ins at temperature 1, +0.019 / -0.004 among payers, +0.037 / +0.013 among withholders, +0.029 / +0.011 on the nine. It is level with `so_all` (+0.002 / -0.006),
  and 0.04 ahead of it among the human-leaning from SR1. So branches with different opponents, then their mean, is one way to have both; `gp`, one run with both in its mix, is the other.
  **One run learns both as well.** `gp`: half the environments, `payc` and `hum` in turn, 2,160 iterations from `go1mid`, averaged like the others. It is level with `so_tm` on the nine (-0.003 / +0.001) for half the training, and against `so_t36` it gains +0.048 / +0.033 among the human-leaning, +0.032 / +0.027 among the stand-ins at temperature 1, +0.043 / +0.023 among payers
  and +0.026 / +0.012 on the nine. Among withholders, whom it never practices against, it is behind: -0.014 / -0.019 on `so_t36` and -0.051 / -0.032 on `so_tm`. So the mix follows what it is made of, and `gq` adds a withholder (`rlc`), a third each. It is level with `gp` (-0.007 ± 0.021 / -0.006 / -0.006, opening / SR1 / quarter 1 on the nine): it gains among withholders (+0.031 / +0.017 after the auction) and loses among payers (-0.054 ± 0.016 from the opening). So the choice of opponents moves strength about rather than adding to it, at equal shares of the environments. Having opponents at all does add: `go1`'s middle, with payers in a fifth, is +0.061 / +0.056 on `gs`, self-play from the same start for the same 2,160 iterations. A quarter of `so_gm36` added to `so_all` changes little (+0.002 / +0.000).
  **A long mean helps every run tried, and can stand in for the small steps at the end.** At the nine tables, SR1 / quarter 1: `gs` (self-play for the same length as `go1`'s second half) +0.023 / +0.018 on its own last checkpoint (`so_gs36`); the large-step
  half of `rlc`'s run, averaged, +0.008 / +0.023 on `rlc`, which ended in 240 small-step iterations; `scc`'s, averaged, level with `scc` (0.000 / +0.003). A third round of averaging every 240 iterations added nothing (`br3` - `br2` -0.005 / -0.005).
  **With the noise averaged out, what opponents add is plainer:** `so_t36` (a fifth of the environments among strong payers) against `so_gs36` (self-play), +0.065 / +0.062, most of it among `cool2` and `payc`, and +0.028 / +0.014 among `whum`. But `so_t36` also has 2,160 more iterations. At equal length the mean of `go1`'s iterations 1,080 to 2,160 (`so_e18`) is +0.042 / +0.043 on it: +0.09 among payers, +0.02 among the human-leaning, +0.01 among withholders.
- **Running, 26 to 28 December: does the network's design hold the recipe back?** The earlier tests of size, of a readout per decision and of a separate value network (2.13, 2.14) were short, mostly started from copies of a
  small network, came before the present recipe, and were judged two against two; and "weaker for the same time" counts for less once more time gains nothing. So each is tested again, alone, in pairs and all together, as the
  whole recipe from random weights: 300 iterations with GAE targets, 660 with final results, 480 with the withholding floor, 2,880 small steps with a fifth of the environments among `payc` or `ssl`.

  | Run | 3× the size (d256, 15 layers) | Own network for the values | Readout MLP per decision | Parameters |
  |---|---|---|---|---|
  | `drs` (control, seed 95), `nC` (control, seed 96) | | | | 4.4M |
  | `nL` | x | | | 13.7M |
  | `nS` | | x | | 8.9M |
  | `nP` | | | x | 7.8M |
  | `nLS` | x | x | | 27.4M |
  | `nLP` | x | | x | 19.6M |
  | `nSP` | | x | x | 12.2M |
  | `nLSP` | x | x | x | 33.3M |

  **A value network of its own keeps a random network in the economy without late trains.** `nS`, `nSP` and `nLSP` hold 0.6, 0.1 and 0 sixes a game at the end of stage 3, with the withholding floor on; the control, `nP` and `nL`, whose policy and values share a trunk, are far past that by then (the control 1.3). After its 4,320 iterations `nS` has 0.6 sixes and 0.2 Ds, against
  1.6 and 1.3, and it does not catch up. Three of three against none of three, with one seed. It is as if learning the values is what teaches the shared trunk what the policy then needs. This says nothing about a value network split off from a trained one, which is tested below (`gqS`).
  So on December 27 `nLSP` was stopped in stage 4, at iteration 461 of 2,880, and `nLS` dropped: both would mostly measure this again, and the mean of four paired differences below can't be had for size or for the separate network. `nSP` runs to its end and `nLP` follows. In their place `nL` and the control go on from 2,880 to 7,200 iterations of stage 4, 8,640 in all,
  to see whether the larger network pulls ahead with length: the means of the last 2,160 iterations of each, by the same measure, and again a difference below 0.03 says nothing.

  **It does (December 28).** Three times the size against the control at equal games; the opening's errors are over tables (2.10), the others' over positions:

  | Larger minus control | Opening | SR1 | Quarter 1 |
  |---|---|---|---|
  | After 2,880 iterations of stage 4, nine tables | | -0.017 ± 0.005 | -0.001 ± 0.005 |
  | After 5,040, nine tables | | +0.021 ± 0.006 | +0.032 ± 0.005 |
  | After 7,200, nine tables | +0.036 ± 0.019 | +0.052 ± 0.006 | +0.036 ± 0.005 |
  | After 7,200, stand-ins at temperature 1 | -0.002 ± 0.010 | +0.019 ± 0.007 | +0.028 ± 0.007 |
  | After 7,200, 3 players | -0.020 ± 0.050 | -0.011 ± 0.007 | +0.040 ± 0.006 |
  | After 7,200, 5 players | +0.030 ± 0.019 | +0.014 ± 0.005 | +0.030 ± 0.004 |

  One pair of runs, and the lead is smaller among the human-leaning networks (+0.02) than among payers and withholders (+0.05 to +0.09). Both are still well behind `so_all` (the larger one by 0.08), which practiced against more kinds of opponents. So the next pair, `gqL` and `gqC`, goes on from these two with the settled mix of opponents
  (`payc`, `hum` and `rlc` in half the environments, 2,160 iterations): does the size keep its lead there? A readout per decision alone lost a little at 2,880 (`nP` -0.031 / -0.020); `nLP` comes after `gqL`.

  **It keeps its lead under the settled mix (December 28).** `so_gqL36` minus `so_gqC36`, both 2,160 iterations on, 10,800 in all; the opening's errors are over tables:

  | Larger minus control | Opening | SR1 | Quarter 1 |
  |---|---|---|---|
  | Nine tables | +0.027 ± 0.025 | +0.047 ± 0.005 | +0.045 ± 0.005 |
  | Stand-ins at temperature 1 | -0.008 ± 0.008 | +0.022 ± 0.007 | +0.017 ± 0.006 |
  | 3 players | +0.089 ± 0.048 | +0.046 ± 0.007 | +0.038 ± 0.006 |
  | 5 players | +0.162 ± 0.044 | +0.042 ± 0.005 | +0.038 ± 0.005 |

  So at this length three times the size is worth about 0.045 at equal games, less among the human-leaning (+0.02), for about 1.9 times the time an iteration. Both gained +0.05 to +0.07 after the auction and about +0.1 from the opening over where they stood, but that is the mix and 2,160 more iterations together, and as many iterations of the old kind were worth +0.045 to +0.076. From the opening they gained +0.15 to +0.17 at tables of networks they practice with and +0.07 at the others.
  **Larger steps in stage 4 are not what the older line had over the control.** `drH` is the control's stage 4 again at four times the learning rate (2e-4): over the same window -0.008 ± 0.017 from the opening (29 tables) and -0.013 / -0.006 on the nine from SR1 and quarter 1. It moved strength from payers (-0.049 / -0.020) to the human-leaning (+0.039 / +0.012), and lost 0.023 / 0.030 at 3 players. One pair. So there is no reason to redo the early training before a long run.
  **It is a lead over the control, not yet over the best small networks.** Against `so_q4` (small, the older line, 16,200 iterations to its 10,800) `so_gqL36` has -0.016 / -0.022 on the nine: -0.104 / -0.086 among withholders, +0.022 / +0.030 among the human-leaning. So the larger network has been shown to climb faster, not to end higher; the one-day run needs a small network beside it.
  **At 10,800 iterations the larger network matches a small one with 12,960.** `so_gqL36` is level with `so_gq36` after the auction (-0.006 / -0.012 on the nine) and ahead from the opening over all 29 tables at 3 to 5 players (+0.039 ± 0.017). `so_gqC36` is 0.055 behind `so_gq36` after the auction. `gq` comes from the older line (`rlc`, `sc1`, `go1mid`),
  which had 2,160 iterations more, 4,320 of its iterations at four times the learning rate, and other opponents. Which of these makes the difference is not known. It is as large as the gain from size, so it is worth knowing before a long run from random weights.

  **Split off from a trained network, a separate value network does no harm, and no established good.** `gqS` is `gq` (`payc`, `hum` and `rlc` in half the environments, 2,160 iterations from `go1mid`) with the start's weights copied into a network of its own for the values. `so_gqS36` minus `so_gq36`, opening / SR1 / quarter 1:
  +0.007 ± 0.027 / +0.011 / +0.006 at the nine tables, +0.006 ± 0.020 / +0.032 / +0.013 at 3 players and +0.021 ± 0.040 / +0.008 / +0.003 at 5. Nearly every difference is above zero and nearly every one is under 0.03, for twice the parameters. With 2.4's finding that the critic is near its floor, it is not worth its place in the recipe.

  **The recipe's last stage repeats (December 28).** `gq2` is `gq` with another seed, from the same start. `so_gq2_36` minus `so_gq36`, opening / SR1 / quarter 1: +0.002 ± 0.022 / +0.001 / -0.005 at the nine tables, +0.009 ± 0.037 / +0.004 / -0.009 at 3 players and -0.003 ± 0.026 / -0.006 / +0.003 at 5. So for averaged weights
  from one start the luck of the run is under 0.01 after the auction, and differences of 0.02 between such runs mean something; the luck of the earlier stages is not in this. At one table the opening still differs by up to 0.1 at 4 players and 0.2 at 3, which is why its errors go over tables.
  Auction habits do depend on the seed: among copies `so_gq36` never raises its own bids, and `so_gq2_36` does so in 23% of them.

  `nP` changes two things: its per-decision readout weights are 3-D tensors, which Muon leaves to AdamW (`train/optimizers.py`), where the control's single readout layer is trained by Muon.

  **`nLP` never took off, so it says nothing about its design (December 29).** Its mean is 0.55 behind `so_La` at every kind of table. After stage 1 its entropy was 0.10 and it bought one 5-train a game; the control (0.145 and 0.8) looks no better there, but reached late trains in stage 2,
  and `nLP` ended stage 2 with 2.2 5-trains and no Ds, and all 2,880 iterations of stage 4 with no Ds and 380 decisions a game for the usual 620. One seed. A run from random weights can get stuck like this, so look at the end of stage 2 before going on: near 3 5-trains a game and some Ds.

  **From random weights, start with ten times the entropy bonus and let it fall (December 29).** `eC` is the control's whole recipe (`nC`, the same seed) with an entropy bonus of 0.05, 0.02, 0.01 and 0.005 in its four stages, for 0.005 throughout. After 960 iterations it leads by +0.151 / +0.136 / +0.145
  (opening / SR1 / quarter 1, mean of five tables); a start at 0.15 and 0.05 (`eD`) by +0.111 / +0.036 / +0.032. At the end, 4,320 iterations, `so_eCa` against both controls:

  | `so_eCa` minus | Tables | Opening | SR1 | Quarter 1 |
  |---|---|---|---|---|
  | `so_nCa` | nine | +0.016 ± 0.038 | +0.035 ± 0.006 | +0.020 ± 0.005 |
  | | 3 players | +0.007 ± 0.047 | +0.035 ± 0.008 | +0.041 ± 0.006 |
  | | 5 players | +0.015 ± 0.032 | +0.018 ± 0.005 | +0.031 ± 0.005 |
  | `so_Ca` | nine | +0.032 ± 0.022 | +0.032 ± 0.006 | +0.028 ± 0.005 |
  | | 3 players | -0.049 ± 0.049 | +0.041 ± 0.007 | +0.043 ± 0.006 |
  | | 5 players | +0.015 ± 0.020 | +0.021 ± 0.005 | +0.021 ± 0.005 |

  The head start repeats with another seed (`eF` against `nF`, seed 97, 960 iterations): +0.114 / +0.129 / +0.086 on the same five tables, ahead at each of them after the auction. Two runs of one recipe differ by 0.01 to 0.07 at that length.

  At the end it is about +0.03 after the auction, where the two controls differ by 0.01 or less, and nothing established from the opening. One full run. At +0.12 for each doubling of the iterations it is worth a fifth more training at this length, and the lead shrinks as both go on. It bears on runs from random weights alone.

  Fixed before any result: they are compared at equal iterations, so equal decisions played (131,072 an iteration, 566 million in all), **not at equal time**. The measure is a lone seat on the 512 fresh positions, the mean of the nine
  tables from SR1 and quarter 1, for the mean weights of stage 4's last 2,160 iterations; the human-like tables beside it. A change's effect is the mean of its four paired differences (with and without it, all else equal), which halves
  the luck of single runs; one pair below 0.03 says nothing. The same lone seat is also scored at 3 and at 5 players, on 512 fresh games each, since the network has to serve all three counts. The means over stage 4's two halves show whether a design is still rising at the end.

  **Results so far**, each design's mean of stage 4's last 2,160 iterations against the control's, SR1 / quarter 1 (± 0.005 to 0.008 for the games; one pair of runs, so below 0.03 says nothing):

  | | Nine tables | Payers | Withholders | Human-leaning (`zhum`, `hum`, `whum`) | 3 players | 5 players | Second half on first half (control +0.112 / +0.096) |
  |---|---|---|---|---|---|---|---|
  | `nP` | -0.031 / -0.020 | -0.058 / -0.037 | -0.010 / -0.008 | -0.025 / -0.010 | -0.014 / -0.022 | -0.018 / -0.017 | +0.103 / +0.081 |
  | `nL` | -0.017 / -0.001 | -0.033 / -0.001 | -0.018 / +0.004 | +0.008 / +0.006 | -0.004 / +0.008 | -0.003 / -0.007 | +0.118 / +0.111 |
  | `nS` | -0.503 / -0.457 | -0.405 / -0.333 | -0.536 / -0.561 | -0.473 / -0.409 | -0.615 / -0.532 | -0.319 / -0.308 | +0.075 / +0.078 |

  **The control's result (`so_Ca`), SR1 / quarter 1, ± about 0.006:** +0.074 / +0.031 on the mean of `rlc`'s second half, the older recipe at the same length, so the recipe is worth that much (two against two they looked level). But it is -0.252 / -0.226 behind `so_all`,
  whose line has two to four times the iterations, and it still climbs fast: the mean of stage 4's second half is +0.112 / +0.096 on its first half's, 1,440 iterations earlier, where the pilot's line now gains about 0.02 in 4,320.
  **So this test measures how fast a design climbs, not where it ends.** The averaged networks of all our lines lie close to one curve, about +0.12 / +0.11 for each doubling of the iterations (from 2,160 to 16,200, residuals up to 0.02), and the control is on it. The two halves of stage 4 are too
  close together to rank the designs by slope, so the best designs have to be carried on, with the control, before one is dropped or chosen.
  **A fresh payer does not break it.** `gr` is the second half with `pagc`, a payer made from the pilot's own middle, in `payc`'s place: +0.008 / +0.001 on the middle at the nine tables, and two against two level with `go1`'s end. `pagc` is no stronger than `payc` (-0.014 / +0.011).
- In the trainer: the whole schedule in the config, no option that exists only in scratch code, and milestones kept.
- **Speed (December 29).** On a 5090, `torch.compile`, Muon's steps batched by matrix shape, the attention bias as one product, and copies to the GPU made before the networks run take an iteration with opponents from 4.95 to 2.7 seconds for the
  small network and from 9.5 to 5.6-5.7 for the larger one: about 32,000 and 15,000 iterations a day, one run to a card. It computes the same up to rounding. Two large runs of 240 iterations on the new code beat two on the old from the opening, two against two (+0.04 to +0.10 in all four pairings,
  level after the auction), but alone among eight kinds of table they are level: +0.012 ± 0.013 from the opening.

**While it runs:** a day first, the week only if the day still gains. Measure every 2,000 iterations or so (4 hours): the run itself if it takes small steps throughout (2.14), else a branch of 240 small-step iterations.

- **Stop** if two days in a row bring less than 0.03 at the tables of payers and withholders it never practices with and less than 0.01 at those of human-leaning ones: the rest is learning its own habits and its opponents'.
- **Warnings:** fewer kinds of auction, float order or price; fewer games that reach the 6s. Less agreement with human moves in stock rounds is a reason to look at games, not a warning by itself (section 5, on what the human games can tell).
- **Judge strength from the opening and after the auction,** one seat alone against three, with the tables of its practice opponents read apart from the others. Two against two between a payer and a withholder shows whose economy a half-and-half table suits, and the opening shows one auction (2.13, 2.14).
- **Before live play:** you read a few games, since every number here is a model playing other models.

### 4.1 The one-day run (December 29 and 30)

**Set up.** `dayL` (d256, 15 layers, 13.7M parameters) goes on from `so_gqL36` and `dayS` (d192, 8 layers, 4.5M) from `so_gp63`, 15,360 iterations each: 24 and 12 hours on a 5090. Steps of 5e-5 throughout, minimum bids (2.10), the lays on offer as inputs (`track_offers`), and in half the environments one learning seat among
three `payc`, `hum`, `rlc` or `humS`, drawn evenly. The results are for `so_dayL256` and `so_dayS256`, the means of the weights of the last 36 epochs (2,160 iterations).

**Both are clearly stronger than where they started.** One seat alone among three others, opening / SR1 / quarter 1. After the auction the errors are about 0.005 for the groups of eight and nine tables and 0.008 for the human-leaning three:

| Tables | Larger, on its start | Small, on its start | Larger on small |
|---|---|---|---|
| Nine, 4 players | +0.207 ± 0.026 / +0.181 / +0.132 | +0.164 ± 0.041 / +0.117 / +0.085 | -0.002 ± 0.026 / +0.022 / +0.010 |
| Eight never met in training, 4 players | +0.170 ± 0.035 / +0.148 / +0.119 | +0.108 ± 0.024 / +0.106 / +0.080 | +0.010 ± 0.025 / +0.014 / +0.013 |
| Human-leaning three of the nine | +0.175 ± 0.046 / +0.148 / +0.107 | +0.143 ± 0.053 / +0.077 / +0.073 | -0.031 ± 0.020 / +0.012 / +0.017 |
| 3 players | +0.105 ± 0.028 / +0.205 / +0.150 | +0.115 ± 0.055 / +0.148 / +0.112 | +0.012 ± 0.025 / +0.022 / +0.007 |
| 5 players | +0.197 ± 0.052 / +0.120 / +0.095 | +0.191 ± 0.042 / +0.070 / +0.063 | +0.001 ± 0.025 / -0.009 / -0.004 |

- **The larger one met its marks,** set before the run for tables it never met. Mean of payers, withholders, human-leaning and mixed tables, SR1 and quarter 1 together: +0.140 (mark +0.07). Human-leaning alone: +0.107 (+0.02). From the opening: +0.170 (-0.03).
- **Played directly, the two are level.** Half the difference between one seat of A among three of B and one of B among three of A: the larger beats the small by -0.001 / -0.018 / -0.002 (± about 0.009 after the auction). It beats its own start by +0.300 / +0.294 / +0.208, and the small one beats its start by +0.261 / +0.152 / +0.115.
- **Neither levels off.** The mean of the four groups on the start, by the iterations in a network's whole line:

  | | | | | A doubling |
  |---|---|---|---|---|
  | Larger, at 17,100 / 21,600 / 26,160 | +0.066 | +0.110 | +0.140 | 0.10 to 0.11 |
  | Small, at 20,900 / 25,400 / 30,000 | +0.046 | +0.076 | +0.098 | 0.09 |

  A week holds about 2.3 doublings of the larger one and 3 of the small, which would be +0.26 and +0.28 at the same rate. That is a straight line drawn on, not a forecast. At equal iterations the larger learns more.
- **At 3 and 5 players too, among the human-leaning tables never met in training.** The larger on its start: +0.190 ± 0.037 / +0.148 / +0.121 at 3 players and +0.177 ± 0.054 / +0.094 / +0.077 at 5. The larger on the small: within 0.03 everywhere.
- **Three alike beat either one alone.** One larger among three small ones scores -0.193 / -0.106 / -0.045, and one small among three larger ones -0.192 / -0.070 / -0.040.
- **All of it is against our own networks.** How either does against people is not known.

**Joining the map is learned late.** How often Kouchi (F9) is joined, within 7 tiles, to a city in the north or east about 51 decisions before the end; 96 games of four copies each, ± 3 to 5 points. Humans: 90%.

| Iterations into the run | Start | 2,040 | 6,300 | 10,800 | 15,360 |
|---|---|---|---|---|---|
| Small | 35% | 14% | 32% | 50% | 68% |
| Larger | 26% | | 28% | 59% | 60% |

The links still missing are mostly 2 or 3 lays long. Of those of 2 lays 50% cost ¥80, 33% ¥160 and 17% nothing; for a company that owns Sumitomo 81% are free.

**Moves the network is sure of get stuck.** 3,000 decisions from the small network early in the run (epoch 33), and whether it has another favorite 13,300 iterations later:

| The favorite's chance then | 50-95% | 95-99% | 99-99.9% | 99.9-99.99% | above 99.99% (63% of decisions) |
|---|---|---|---|---|---|
| Another favorite later | 38% | 36% | 17% | 20% | 4% |

- **Some of the sure moves look wrong.** In one game with look-ahead in every seat, look-ahead changed 98 moves that the network gave 95% or more, each for a gain above two standard errors. The network's median chance for the better move was 4 in a million, so self-play almost never tries it.
- **1,920 more iterations don't free them,** nor does more entropy: look-ahead's move becomes the favorite in 0 to 3 of the 98 in each of six runs, one of them with four times the entropy bonus for the first half.
- **But they are mistakes only against copies.** Everyone in that game was a copy. Each of the 98 was played on 48 times with either move, by the same network against three others, at six tables of networks and one of copies. Look-ahead's move gained 0.207 ± 0.017 against copies and nothing against the others (-0.016 ± 0.012; between -0.026 and +0.006 at each table), and what a move gains against copies says nothing about what it gains against the others (correlation 0.04). Against the others it was clearly better at 27% of the 98 and clearly worse at 35%. *Caveat:* all 98 come from one game.
- **The others agree more with each other:** corrected for noise, their gains correlate at 0.22 to 0.55 for 13 of the 15 pairs of tables. Taking look-ahead's move only where the five other tables favor it gains 0.020 ± 0.008 a decision at the sixth. So varied opponents can teach the network something here that copies can't.
- **`certainty_cap`** (D15) is the answer being tried. At 100 a 4-player game would have about 5.4 odd moves in 734 decisions, at 1,000 0.5, so about 1.1 at the 500 being tried. Pushes at 3% to 5% of the decisions they acted on made play weaker (2.14), but for the one towards withholding (2.7).
- **It frees a few of them, while it is on.** Runs from the final small network, at 500; the score is in 2 v 2 matches from the opening, stock round 1, and the first quarter, on average (± 0.006), against the run without the cap:

| | Look-ahead's move the favorite, of the 98 | At 10% or more | Score |
|---|---|---|---|
| No cap, 1,920 iterations | 0% | 7% | |
| Push 0.02, 1,920 iterations | 5% | 13% | +0.004 |
| Push 0.002, 960 iterations | 5% | 11% | +0.007 |
| The same, then 960 without the cap | 1% | 4% | -0.002 |

- **Push gently.** 82% of that network's other moves were below their floors, half of them by a factor of 150,000 or more. At 0.02 the push flattened its play: against the training opponents it fell from +0.39 to -0.48 within 30 iterations and was at +0.29 after 1,920. At 0.002 it fell to +0.24. After 960 iterations 0.002 beat 0.02 by 0.025 ± 0.006. Both overshoot: where the network had been 99.9% sure, the other moves get 3% together, not 0.2%. This costs in training's games, at temperature 1, more than in matches at 0.5.

**Workers.** The run had 12 environment workers on boxes with 48 processors, a number carried over from the first cloud box and its quota of 12.75 cores. Seconds to step the games of one iteration, nothing else running in them, on such a box (while another run used 12 workers):

| Workers | 12 | 24 | 36 | 48 | 64 |
|---|---|---|---|---|---|
| Today's inputs | 0.80 | 0.69 | 0.67 | 0.66 | 0.66 |
| With build distance and the D trade-in (`v3-inputs`) | 1.76 | 1.17 | 1.01 | 1.03 | 1.01 |

So with today's inputs 12 cost little: an iteration takes 2.8 and 5.7 s, and part of the stepping overlaps with the network's work. An input as dear as build distance needs more, and with 36 or more it adds at most 0.35 s an iteration.

### 4.2 After the one-day run (December 30 and 31)

All scores are one seat alone among three others (two and four at 3 and 5 players), opening / SR1 / quarter 1, on the nine tables of 4 players unless a table says otherwise. After the auction the errors are about 0.005.

**The new options are worth 0.02 to 0.03, and training still pays.** Two small networks (d192, 8 layers) were distilled from `so_dayS256` and trained 15,360 iterations each with the one-day run's recipe: `stN` with `planning_inputs`, `dividend_record`, `skip_repeats`, `train_price_keep_one`, `certainty_cap` 500 (weight 0.002), and `auction_pass_limit` 3 in place of `auction_no_stalling`; `stC` with none of them. Means of the weights of the last 35 epochs:

| | 3 players | 4 players | 5 players |
|---|---|---|---|
| `so_stN256` on `so_stC256` | +0.028 ± 0.023 / +0.010 / +0.031 | +0.039 ± 0.017 / +0.013 / +0.032 | +0.013 ± 0.006 / +0.027 / +0.034 |
| `so_stN256` on its teacher | +0.069 ± 0.031 / +0.085 / +0.096 | +0.087 ± 0.021 / +0.082 / +0.075 | +0.058 ± 0.011 / +0.078 / +0.069 |
| `so_stC256` on its teacher | +0.042 ± 0.019 / +0.074 / +0.065 | +0.048 ± 0.010 / +0.069 / +0.042 | +0.045 ± 0.010 / +0.051 / +0.035 |
| `so_stN256` on the larger `so_dayL256` | +0.057 ± 0.016 / +0.062 / +0.089 | +0.089 ± 0.021 / +0.060 / +0.065 | +0.057 ± 0.025 / +0.087 / +0.073 |

- **`so_stN256` was our strongest network then,** and a small one. One pair of runs; the lead over `stC` was as large at 2,000 and 5,300 iterations, but for 5 players at 5,300 (+0.004 after the auction).
- **Both still climbed at the end:** `stN` gained 0.03 to 0.04 over its last 9,000 iterations at every player count.
- **Its openings vary more.** Among 200 auctions of copies its commonest one makes up 45%, against 98% at 3,960 iterations; `stC`'s 78%. `stN` starts Uwajima first in 92% of the games, `stC` Sanuki in 96%, though it started Uwajima in every game at 5,300 iterations. So a favorite first company is partly habit.

**The auction rules alone make no clear difference.** 1,920 iterations from `so_dayS256` under the new pair of rules (`p0`) against the same under the old (`rA`): -0.018 ± 0.032 / -0.005 / -0.009. They stay for what they rule out (2.10).

**From random weights, the falling entropy bonus holds up** (section 4): +0.046 / +0.054 / +0.040 on average over three pairs of runs, two small and one larger. It says nothing about runs that start from a trained network.

**Short tests from a network at a standstill can only show harm.** Five runs of 1,920 iterations from `so_dayS256` and their controls all ended level. The controls themselves gained nothing on the start (+0.003 ± 0.014 / -0.002 / -0.008 and +0.001 ± 0.038 / -0.008 / -0.006):

| Change | Minus its control |
|---|---|
| Opponents in 80% of the environments instead of half | -0.011 ± 0.021 / +0.005 / +0.006 |
| In all of them | -0.002 ± 0.027 / +0.015 / +0.006 |
| Eight opponents instead of four, all of about the same age | -0.009 ± 0.032 / +0.012 / +0.013 |
| Half the learning rate | -0.002 ± 0.022 / +0.003 / +0.003 |
| Personalities (below) in the half without opponents | +0.018 ± 0.037 / +0.004 / +0.003 |

None of the first three carried over to `humX`, a human-leaning network none of them had met.

**Personalities** (`games/g1889_personalities.py`, the user's idea): seats played by the network being trained under a rule that takes moves away, so that opponents differ in behavior and need no training of their own.

- **What a rule costs its seat.** `so_stN256`, two such seats and two plain ones, 96 games from the opening at temperature 1, ± 0.03: loyal -0.06, payer -0.11, floater -0.13, connector -0.18, withholder -0.23, dumper -0.50. The dumper is never trained with: it is the test of an unknown player.
- **They don't replace the frozen opponents.** With personalities in every environment and no opponents, a run ends -0.169 ± 0.058 / -0.068 / -0.031 behind the control. Plain self-play had ended 0.246 / 0.099 / 0.079 behind, so they win back a quarter to two fifths.
- **They don't make the network's own play more varied.** The run with both starts Uwajima first in 100% of its games among copies.
- **The longer pair from `so_stN256` shows no gain on average** (`cP`, 4.3).

**How different is an opponent?** The share of choices that differ from the last checkpoint of `stN`, at the same 3,000 positions of its own games, temperature 1:

| Network | All | In the auction |
|---|---|---|
| `stN` 180 iterations earlier | 5.5% | 8% |
| 2,040 earlier | 9% | 41% |
| 10,020 earlier | 11% | 30% |
| At its start, 15,300 earlier | 15% | 41% |
| `so_stC256` | 13% | 33% |
| `payc`, `rlc`, `hum`, `humS` | 26 to 32% | 42 to 82% |

- **A run's recent checkpoints are copies of it.** Older ones differ mostly in the auction. That may be why playing against past selves never helped at even tables (2.8, 2.14).
- **Altering the weights or the chances costs strength without giving a style.** One altered seat among three `so_stN256`, 96 games, ± 0.05. Noise of 10, 20 and 30% of each weight matrix's size: -0.09, -0.30 to -0.35 and -0.48 to -0.58. The checkpoint 10,020 iterations back scores -0.18, and with its differences from the current network exaggerated (chances current x (old / current)^w), -0.37 at w = 2 and -0.48 at w = 3. Sales, purchases, withholding and tokens stay as they were in all of them.
- **A rule is the cheapest style.** Payers by rule end 0.22 a game behind the plain seats at their table and `payc` 0.98, both withholding nothing. But `payc` differs in more than its dividends.

### 4.3 Opponents, inputs and resilience (December 31 and January 1)

**How designs are judged now** (the user's rule). One network has to hold up against many kinds of opponents and situations, so a change is judged by kind, not by one average:

- Each kind of table counts once: three alike that lean on human play, three payers, three withholders, three different networks, seats played by a rule. Tables of three different networks count about twice, as a real table is mixed (`ppo/resil.py`).
- A sharp drop against one kind rejects a change even if the average rises. An average lower by up to about 0.01 is fine if the worst kinds clearly improve.
- Scenario tests (`ppo/scen.py`) start where self-play doesn't go: opponents that play 10 to 50% of their moves at random, auctions and first stock rounds played by people making random moves, the first OR of the 33 human 4-player games, and seats taken over in the middle of a game.

**The luck of a run is about 0.01.** `c0` and `c0b` are one recipe with two seeds: 7,680 more iterations from `so_stN256`. After the auction a mean over one kind of table differs between them by about 0.01. From the opening it is 0.01 to 0.04, and 0.09 at the tables with personalities. So every run below is compared with the mean of both. All are 4-player games, one seat alone, means of the weights of the last 35 epochs; "after the auction" is the mean of SR1 and quarter 1.

| Run from `so_stN256` | Human-like x3 | Payers x3 | Withholders x3 | Three different | Opening, kinds equal |
|---|---|---|---|---|---|
| `mx`: every opponent's seat draws its own player | -0.072 | -0.067 | -0.055 | +0.021 | -0.104 |
| `bk`: the same in half the games, three alike in the rest | -0.037 | -0.037 | -0.040 | +0.007 | -0.049 |
| `cP`: personalities in the half without opponents | +0.002 | -0.001 | -0.007 | +0.001 | +0.003 |
| `ld`: build distance | +0.014 | +0.017 | +0.012 | +0.004 | +0.001 |
| `ldb`: the same, second seed | +0.008 | +0.004 | -0.004 | +0.000 | +0.006 |
| None: `so_stN256` itself, 15,360 iterations | -0.011 | -0.013 | -0.024 | -0.013 | -0.020 |
| None: `so_stN128`, 7,680 iterations | -0.037 | -0.040 | -0.073 | -0.035 | -0.045 |

- **Training longer still helps against every kind, by less each time.** After the auction, kinds equal: -0.046 at 7,680 iterations, -0.015 at 15,360, 0 at 23,040. At the tables with the gobbler (below), from the opening, the last 7,680 iterations were worth 0.14 (two tables, ± 0.04).
- **Playing only at mixed tables (`mx`) trades one skill for another.** It loses to three of a kind and gains at tables of three different opponents, but there mostly with one strong relative of its training partners among weaker players (+0.07 / +0.06 / +0.04; +0.01 / +0.01 / 0.00 without one). At tables of strangers trained from random weights the gain is gone (-0.03 / 0.00 / +0.01).
- **Half of each (`bk`) fails too:** it drops by 0.04 against all three kinds of three alike and gains less than 0.01 at mixed tables. In the scenario tests it gains 0.046 at mixed tables and loses 0.012 against three copies.
- **Personalities in training (`cP`) are a swap between kinds:** better against three payers under the rule (+0.09 after the auction), worse against withholders under theirs (-0.04), even elsewhere.
- **Build distance (`lay_distances`) does no harm, and no gain is shown.** The nine usual tables after the auction: +0.016 in the first pair of runs, +0.002 in the second. It stays an option; the networks meant for play use it.
- **The larger network is worth about 0.02 after the auction at equal games,** as before: `lgN` (d256, 15 layers, 7,680 iterations) on `so_stN128` +0.010 ± 0.012 / +0.033 / +0.007. The small network's next 7,680 iterations were worth twice that.

**No scenario breaks a network.** Seven networks score above even in every cell: 0.05 (a seat taken over in mid-game against three copies of `so_dayS256`) to 0.96 (three opponents that err 30% of the time). After human openings 0.13 against three copies and 0.32 at a mixed table, the same from the 17 games held out of training. `c0` and `c0b` differ by 0.016 at most there.

**Three more personalities:** the tweaker values each private at its recent average price and an offset of up to ¥10 either way (`private_prices`, `tweaker_spread`), the gobbler buys as many as it can, at up to 60% above face value (`gobbler_premium` 0.6), and the second-choice player plays its second-likeliest move where that has 5% or more (`second_floor`). None of them beats any of seven networks. The gobbler, like the dumper, is never trained with.

**Copies trained under a rule or another goal hardly change.** Eight copies of `so_stN256`, 720 iterations each at twice the rate: 8 to 12% of their choices differ, as between checkpoints of one run, and most of that within 180 iterations. Playing for first place alone (`own_goal`) brought more last places and no more firsts; playing not to be last, fewer firsts and as many lasts. Only the copy pulled towards human play (`anchor`) differed most and cost nothing.

**Self-play sees few openings.** The effective number of different sets of floated companies in 33 games (at the first OR / after SR3 / after SR5):

| | First OR | SR3 | SR5 |
|---|---|---|---|
| Self-play, temperature 1 | 2.4 | 8.4 | 1.1 |
| Self-play, temperature 0.5 | 1.7 | 3.5 | 1.1 |
| After an odd first stock round, mixed table | 10.0 | 23.4 | 3.7 |
| Humans | 11.5 | 20.5 | 3.9 |

Uwajima floats first in 72% of the games. With one floater at the table that falls to 26%, but the other seats still go for it. Tosa floats by the first OR in 52% of the human games and in at most 2% of ours.

**Blocked moves** (the user's idea; `block_move_chance`, `block_company_chance`): now and then the likeliest move of a learning seat is made illegal, or nobody may start a certain company for a stock round, so that the network has to find another way.

- The seat sees the blocked move as legal and draws again if it draws it. The critic doesn't learn from the forced decision, and the advantages of earlier decisions end at its value of the forced position.
- **A forced move must train as if the blocked one were illegal,** as a choice among the rest. Scored by its chance among all moves instead, it pushed every alternative down, since most forced moves are worse: after one epoch the entropy at the same positions fell from 0.237 to 0.202. With the fix it is 0.244.
- Forced moves beat the critic's expectation in about a quarter of the cases. Whether the run gains is open (`bl`, and `cx` with personalities beside it).

**More targets for the critic don't help: closed.** Nine arms in two offline tests, with 2 to 3 million positions each, were taught more than the result: floated companies, trains, incomes, share prices and certificates at the next stock rounds; the phase the game ends in, who goes bankrupt, the best routes at the next two ORs, ¥325 at SR1. Every head learned its target. Against play-outs at 480 held-out positions the error of the value stayed at 0.150, within 1% of the same training without them.

**Bankruptcies alone don't help either.** They end 3.3% of the self-play games, nearly always over the last train, a D. Near one the critic looks too hopeful, but those positions were picked because a bankruptcy followed; over all positions it expects 0.68% where 0.65% happen. Fifty facts about trains, money and sister companies foresee them no better than the critic's own features do (AUC 0.816 against 0.833). They cost about 0.004 a seat and game.

## 5. Not tested, and risks

- **Nothing tried mends the critic; its error is close to a floor for this way of learning.** Against play-outs `so_all`'s critic errs by 0.17 at random positions and 0.29 before its largest changes over ten decisions (rms, noise removed), and most of its changes come at moves the policy was sure of. Its estimates vary by 0.43, so it has about 87% of what can be known
  of a result. Asked 40 decisions later it errs by 0.11, 80 later by 0.09. Three tests on `so_all`'s own games (December 27, `critfit*.py`), error at random positions in new games:
  - *Targets*: final results, lambda-returns, a penalty on changes at sure moves and more weight on positions before large changes all end within 2% of each other.
  - *Facts of the state*: whose turn it is, cash, trains about to rust, income, the bank and certificates together explain none of the error.
  - *Separate games, size, the map*: three million positions from 40,000 games or from about 270,000, at equal steps. At four times the trainer's rate every network learned the 40,000 games by heart and none the 270,000; more games cut the error by 5% (`so_all`), 6% (`so_Ca`) and 11% (`so_La`, which memorises most), but by 1.4% at the trainer's own rate. On many games the network
    of three times the size falls exactly as far as the control (-0.7%, -1.2 to -0.2), and reading the whole map changes nothing (0.0% ± 0.1).
  The best of all these is 5% below `so_all` (0.162 against 0.171), and the advantage follows a move's worth no better (correlation 0.51 to 0.52; track 0.17, tokens 0.2, against 0.6 for shares and 0.7 for dividends). Looking ahead is what makes estimates much better.
- **No human has played it.** The strength claims are model against model. Its lead over v2 is smallest from human positions.
- **Human games are no measure of strong play, and differing from them is no fault by itself.** The 87 games are the latest finished ones, not chosen by strength, so they likely include beginners. They cannot be sorted by it either: 182 of their 232 players appear once, and two appear more than four times. Every network that leans on human play
  imitates this mix. So:
  - Human figures (withholding, bankruptcies, tokens, private prices, stock-round moves) say where to look, not what to aim for. As the networks improve, moving away from them may be better play. Whether a difference is a fault is for play-outs, look-ahead and matches to say, or a strong player's judgement.
  - A bankruptcy, for one, may be an opponent punished. Three `whum` with a fourth go bankrupt in 3% of games; with `so_all` in the fourth seat 16% of games end so, and 60 of those 62 bankruptcies are the `whum`s' (December 26). That shows it puts them under pressure, not whether strong players would escape it. Its lead does not rest on those games.
  - Scores among the human-leaning networks say how it does against imitations of average play. Neither a gain nor a stall there says how it would do against strong players.
  - **Not known: how strong it is against known-strong people, and what their games look like.** Only games against such players can tell, as they did for RSS's v2 in summer 2026.
- **One run per setting, except two.** `gq`'s last stage repeats within 0.01 after the auction (2.14), and `s1`'s recipe was repeated: the two runs end within 0.016 of each other everywhere (2.11). Other settings may
  vary more between runs, so read small differences with care, above all from the opening.
- **The human test positions were not held out.** Every run from `l1` to `fs` started 15% of its games from a file that also holds all the positions of
  quarters 1 to 4 tested here; v2 started games from human positions too. Runs with the same start positions compare fairly. Leads over v2 from human
  positions may be flattered: `l2`, with varied starts, was only 0.016 and 0.051 ahead of `p1`, without, in the first two quarters. Since then
  17 of the 33 four-player games are held out (`human_starts_v3_{train,test}.npz`), in `1889-v3.json` and its matches. But `finc`, `finlong`, `cool` and `cool2` still trained on the whole file, and `wflc`, `std`, `mnc`, `mqc`, `payc` and `hum` descend from them.
  The lines from random weights (`wcl2`, `rlc`, `easc`, `humB`) do not. Comparisons within a line are fair; between the two they may favor the first.
- **The errors printed for matches from human positions are too small.** They count games, but the games start from 17 positions, and a lone seat's result differs between positions by 0.13 to 0.19 (standard deviation; 0.2 for the difference
  between two networks, whose good and bad positions are unrelated). At 512 games from SR1 the real error is about twice the printed one, 0.045 for one network and 0.07 for the difference of two, and more games hardly shrink it. So a difference
  under about 0.14 at one table from SR1 is not established. What holds is what repeats over several tables, stages and pairs of runs. 2.14 has the main comparisons again on 512 fresh games, where the errors are honest.
- **Only 32% of the training games have 4 players,** the only count most tests use: 38% have 3 and 30% have 5. The mix seems to matter little: `mq5` (`mq` with 60% of the games from the opening at 5 players and 20% at 4) is level with `mq` after the auction at 3, 4 and 5 players,
  two against two (within 0.017, ± 0.01 to 0.015), and is ahead by 0.098 and 0.148 only from the opening at 4 and 3, where one auction decides. Alone at 5 players it gains 0.02 on average after the auction, which is not established either.
  **The order found at 4 players holds at 3 and 5** (December 26; one seat alone, 512 fresh games a cell, mean of eight tables, ± 0.007 or less):

  | SR1 / quarter 1 | 3 players | 4 players | 5 players |
  |---|---|---|---|
  | `so_all` - `go1` | +0.059 / +0.019 | +0.058 / +0.049 | +0.054 / +0.033 |
  | `go1` - `scc` | +0.071 / +0.082 | +0.042 / +0.053 | +0.039 / +0.045 |
  | `so_all` - `scc` | +0.131 / +0.100 | +0.100 / +0.102 | +0.093 / +0.078 |
- **D6 has not been trained with PPO.** It could help less than the offline numbers suggest.
- **Buying, bidding or passing in the company auction may be the weakest part of the network's play, but the size varies between checkpoints.** The move audit plays decisions of a network's own games
  out 64 times an option. The best option beats the first choice by 0.219 ± 0.053 for `finlong` at 1,440 iterations, by 0.069 ± 0.021 for `flc` (the same after an hour more of self-play) and
  by 0.105 ± 0.024 for `aent` (the same hour with six times the entropy bonus there), against 0.040 ± 0.006 for `finlong` over all kinds of decision. The errors allow for auctions that
  repeat the same position. The higher bonus did not keep the bidding varied and left the network level with `flc`. Under test: extra practice of the auction alone.
- **By area, the auction and track are where the strongest network, `so_all`, leads human play least.** Gain = how much better the best option was than the network's choice, played out one move at a time (± clustered by position). Swap = the change in its lone-seat score
  from the opening when a clone of human play decides that area for it, at tables of `payc` and of `whum`:

  | Area | Decisions a seat and game | Gain a decision, own games | From human positions | Swap |
  |---|---|---|---|---|
  | Auction | 4 | 0.061 ± 0.012 | 0.049 ± 0.014 | -0.07, -0.03 |
  | Stock rounds | 79 | 0.028 ± 0.012 | 0.022 ± 0.009 | -0.82, -0.91 |
  | Track | 29 | 0.010 ± 0.004 | 0.009 ± 0.004 | -0.08, -0.14 |
  | Other OR moves | 44 | 0.027 ± 0.007 | 0.015 ± 0.004 | -1.03, -0.98 |

  The audit misses plans of several moves, so it flatters track and tokens (next points). The clone's trains may also fit the network's stock play badly, which would exaggerate that swap.
- **The move audit finds blunders, not habits.** It plays out alternatives with the network's own policy in every seat, so a move that pays only if the
  player or the table then plays differently looks bad.
- **Cities are left unbuilt and tokens unplaced (found by the user in a game of `go1`, December 26).** Ends of 4-player games, 128 of self-play for each network (T 0.5):

  | | Tokens left, of 8 that can be bought | Tokens on I4 | I4 brown | F9 brown |
  |---|---|---|---|---|
  | Humans (33 games) | 0.48 | 1.06 | 85% | 91% |
  | `go1` | 2.80 | 0.23 | 43% | 49% |
  | `so_all` | 2.21 | 1.38 | 59% | 58% |

  In that game I4 could be laid on 30 track turns and never was. In 18 of them it added nothing to the company's next run; the inputs also show the gain with the next train (above 0 in 11 of those 18) and the revenue within reach (above 0 in all), but not what the hex is worth once upgraded or what others gain. The president of KO and KU stood to gain most from it, about ¥125 a round once
  brown against ¥88 for the player who beat them by ¥82. Played out by `so_all`, withholding once with KO, then building I4 and placing its token there, was worth ¥80 to ¥107 to them (+0.03 to +0.04, too late to leave last place), though
  withholding without the rest cost 0.14 to 0.17. On their earlier turns building I4 was even or worse, by up to 0.6. So the move audit rates track and tokens as nearly fine, since it changes one move at a time.
- **A review of the track design (December 28, by an outside model) found no code bug and no better design,** `scratchpad/reviews/2026-12-28-track/review.md`. Hex first and tile second stays: one choice a lay would need about 103 rows for 46.
  A small network taught directly what a lay prepares did no better at picking the best lay when it also saw every hex's tile. Rules that override `so_all`'s track with the route solver's best lay lose 0.05 to 0.27 a game, or are level for free preparing lays;
  that says little about whether a trained network could use such a preview, since the rest of its play doesn't follow it up.
  Faults in what the inputs say: the TRACK row takes each number's best over different tiles (2 to 3% of the rows with a choice for the company's own numbers, 8 to 13% with the rivals' slots); "others helped" counts reach, not runs, and misses 50 to 67% of the lays that raise another company's run, and counts the president's own companies as others.
  The critic doesn't see what lays a company has on offer: the president's value rises by 0.021 ± 0.004 for each ¥100 on offer by its next track turn. It stays with controls for all the company's row shows (+0.023 ± 0.005), but it is 0.2% of the variance of those changes, so mending it can gain little by itself.
- **The lays on offer as inputs: the critic reads them, and its error hardly changes.** `track_offers` (branch `v3-track-inputs`) gives each company's best lay (its gain now and with the next train, its cost), each hex's best single lay beside the old mixed row, and what a lay does to the runs of rivals and of the president's other companies.
  The critic of `so_gqA36` refitted with and without them on the same self-play, on 4,000 held-out games: the slope above falls from 0.0122 to 0.0086 per ¥100, a free lay earns 0.0057 ± 0.0010 for each ¥100 it adds to the next offer instead of 0.0004, and the squared error to the results goes from 0.15319 to 0.15315.
  Training with them costs no time, since the environments wait for the GPU. **In play they gain about 0.01, no more than the luck between runs:** `gqT` against `gqA`, one run each, opening / SR1 / quarter 1:
  nine tables +0.01 ± 0.02 / +0.016 / +0.015, 3 players +0.04 ± 0.03 / +0.002 / +0.003, 5 players +0.01 ± 0.02 / +0.006 / +0.004 (after the auction ± 0.005); over all 29 opening tables +0.021 ± 0.013. They go into the long run, since they cost nothing.
  **Inferred:** the network needs to see what a city will be worth once upgraded, and what a token takes from rivals (D6 has the rivals' route gains).
  **Placing more tokens is not the cure:** one seat of `go1` or `so_all` made to place a token whenever it could scored 0.03 lower on average over three tables and three stages (± about 0.01),
  though `so_all`, with every seat made to, leaves as few as humans (0.41);
  a mild push changed nothing, and never placing cost 0.09. The network chose the places, and its opponents were networks, so better places and opponents who block are untested.
- **Kouchi's direct link to the north is mostly missing from our maps, and building it doesn't pay the company that would have to (December 29).** `scratchpad/v3_experiments/loop/`. About 50 decisions before
  the end of 4-player games, Kouchi is within 7 tiles of Saijou, Niihama or Kotohira in 86% of 29 human games, 12% of the small network's (`so_dayS123`) and 23% of the larger one's (`so_dayL33`; 48 games each).
  The hexes left out all cost ¥80 (F7: 62% against 6 and 12%). On these maps one D-train could earn the best three companies ¥564 on average for humans, ¥440 and ¥388 for ours.
  Then the company with the most to gain laid the missing tiles on its own turns with its own money, and the game was played on 12 times with and without. The change in its president's value:

  | Plan | Small, 4 players | Larger, 4 players | Small, 3 players | Small, 5 players |
  |---|---|---|---|---|
  | Up to 2 tiles, from phase 4 on | +0.007 ± 0.018 | -0.022 ± 0.023 | -0.027 ± 0.038 | -0.107 ± 0.035 |
  | 3 tiles, from phase 3 on | -0.089 ± 0.020 | -0.013 ± 0.021 | +0.043 ± 0.037 | -0.037 ± 0.031 |

  A first 95 positions of the upper row gave +0.045 ± 0.020; all 372 give -0.007 ± 0.011. Added for free in phase 5 the tiles were worth 0.20 ± 0.04 and 0.08 ± 0.05 to whoever gained most: from phase 4 on, over half of the
  added D-train income goes to other companies. Our networks play both sides, on maps they made, so a link they would use badly is undervalued here. No change to training follows from this.
- **Over-sure policies.** PPO's move probabilities fit human moves worse than v2's (2.38 against 1.31 nats a move), and moves it has
  dropped, like withholding, are effectively gone. **Inferred:** this also weakens search on top of it.
- **Cycling.** Strength is not fully transitive: `p1` iteration 20 beat iteration 10 by +0.122 while scoring lower against v2.
- **Longer runs** gain more slowly. `p75`'s end (iteration 480) against its own checkpoints, 500 games a cell, ± 0.015: from the opening +0.083, -0.008
  and -0.037 over iterations 120, 240 and 360; averaged over SR1 and quarters 1 and 2, +0.061, +0.033 and +0.013. From human positions after the auction, `c1` gained +0.05 to +0.08 over its start in 51 minutes and +0.08 to
  +0.11 in 75 (± 0.016). Scores from the opening swing by up to 0.2 between checkpoints ten minutes apart, mostly through the auction (2.10).
- **An unattended run can hang.** `long1` froze when other jobs shared the GPU. The trainer now ends a run that stalls, and a loop around it resumes from
  the last checkpoint (README).
- **Precision.** All of this ran in fp16 on ROCm. The cloud's bf16 has about 10 times fp16's rounding error; PPO in bf16 is untested.

## 6. Reproducing it

Everything is in `scratchpad/v3_experiments/`: `NOTES.md` is the log. Training: `ppo/ppo.py` (`p1`), `ppo/ppo2.py` (`l1`, `s2`,
`l2`), `ppo/ppo3.py` (`f1`); arguments are the first line of each `ppo/<run>/log.txt`. Matches: `ppo/match.py`, `ppo/cross.py`, `ppo/econ.py`,
and `vecenv/smatch.py` with search. Offline: `offline/arms.py`, `audit/tr4.py`. Audit: `audit/REPORT.md`. Human games:
`human/human_bench.py`. The folder is not in git, so copy what you want to keep before cleaning it.
