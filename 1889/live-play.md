# Playing 1889 on 18xx.games

The live server of [`README.md`](../README.md#live-18xxgames-play) plays Rolling
Stock Stars and 1889. This page is 1889's side: how a move is made, when the bot
leaves its turn to a person, and what is still to be tried on a real server.

## 1. The parts

| Part | Where |
| --- | --- |
| Game feed, API client, move worker, control server: shared with RSS | `utils_18xx/game_feed.py`, `api_client.py`, `live.py` |
| The seam: what a game gives the server (`LiveGame`, `LiveEngine`), `models.json` by game, `AttentionLog` | `utils_18xx/live_game.py` |
| A turn of 1889: sync, decide, check | `utils_18xx/g1889_live.py` |
| The Ruby engine as a running program | `utils_18xx/g1889_ruby.py`, `g1889_live.rb` |
| Ruby's state as JSON, and our state from it | `utils_18xx/g1889_extract_states.rb`, `g1889_snapshot.py` |
| Our decisions as 18xx.games actions, shared with the self-play log | `utils_18xx/g1889_selfplay_log.py`, `g1889_compose.rb` |

The worker picks the game by the `title` in 18xx.games' data. Everything that is not
`1889` goes to RSS, as before.

## 2. How a move is made

Whenever 18xx.games waits for a bot, the worker plans **one** 18xx.games action, posts it,
waits for it to come back through the feed, and plans again. So another player's move or an
undo never leaves half a plan behind, and a restart in the middle of a turn needs nothing
special.

1. **Sync.** Ruby loads the game from its log, and our state is built from Ruby's
   (`load_state`), not by replaying the log through our engine. Whatever people did is in
   it: odd prices, routes below the best, moves out of turn, undo and redo, programmed
   moves, chat. Then `compare` checks our state against Ruby's, legal moves, routes'
   graphs and costs included. What the network reads and Ruby doesn't keep (the auction's
   payouts after a round of passes, and who withheld dividends) the extractor counts.
   `tests/g1889/live/test_sync.py` checks that the network's inputs are those of a game
   played through our own engine, under training's options too.
2. **Decide.** The network chooses under the engine options of its checkpoint, on a copy.
   The real state has all options off, as people may make moves that training leaves out.
   Our engine splits an action into several decisions (a private, then the bid; a hex, then
   the tile), so the bot decides until an action is complete. Decisions our engine makes by
   itself become actions where Ruby asks for them: routes, a pass with nothing else to do.

   One thing would get lost: 18xx.games ends a stock turn, or skips it, once its player has
   nothing to buy or sell, where our engine still offers DR's exchange and MF's port tile.
   The v3 networks count on that: in their 3-player opening the bot buys a fourth share of
   IR, then exchanges DR for the fifth, so that IR runs in the first operating round. So
   before an action that ends the turn, the bot asks the network what it would do in the
   rest of it, and makes such a move first (`_sooner`).
3. **Check.** Ruby makes the action and applies it to the game as the site will, which
   validates it. Ruby's state must then be one our engine expects: after the decision, or
   at one of the forced decisions that follow it.
4. **Post**, with the moves that other players have programmed
   (`expected_auto_actions.rb`), which the site checks.

**The choice** is the policy's, as in PPO training: no search. `--policy-temperature`
(default 0.5, as in our matches) samples a move in proportion to its chance to the power of
1/temperature; 0 takes the likeliest. It sits behind `Chooser` in `g1889_live.py`, where one
that looks ahead by play-outs can go. Search is not connected: `mcts.search` could run on
the same state and evaluator, but its settings for PPO's networks are untested.

**Posts** go out once each. If the reply is lost, the worker looks in the feed, and after
30 s in a fresh download, whether the action arrived, and plans again from there. After
four lost posts in a row the turn goes to a person.

Against 18xx.games the client spaces its requests 10 s apart (`--api-min-interval`), so an
operating turn of six actions takes about a minute.

## 3. What the bot is asked outside its turn

| Ruby waits for | Answer |
| --- | --- |
| A train discard, when another company's purchase changes the phase | the network's |
| ER's bonus tile, after a company bought ER from the bot | the network's |

18xx.games asks no one else. A company may buy another president's train or private
company at any price its range allows; the buyer's browser only reminds them to get
consent, and the seller never sees a question. The bot can't refuse, never buys across
presidents itself (its training options rule it out), and says nothing at the table. When
someone buys from it, it plays on, and `/attention` shows a notice, so that its owner can
object.

## 4. When a person must play

The bot posts nothing and lists the game under `needs_person` at `/attention`, with the
reason and the position, if

- the game has optional rules (the beginner game), is pinned to an old version of the
  site's engine, is archived or not started, or has a number of players that its
  checkpoint doesn't play (the v3 networks: 3 to 5), or `models.json` names no checkpoint;
- our state differs from Ruby's before the move, or after it;
- Ruby or the server refuses the action, or Ruby doesn't answer within a minute;
- posts keep failing, or the feed has no current data;
- the game isn't followed (`/listen`). A `/poke` alone is not enough: without the feed
  every action would need a download.

The entry goes once the game moves on. Play the turn with the bot's account; if the bot is
still to act after that, it goes on by itself. `/poke/GAME_ID` makes it try again at once.

## 5. Known limits

- **DR and MF on a stock turn that 18xx.games skips.** Our engine offers them on every
  stock turn of their owner, and 18xx.games only on one with something to buy or sell
  (Section 2). On a later turn that is skipped after someone else's move the bot isn't
  asked, and gets to use them on its next real turn, or in the turn of a company it is
  president of. In nine games of a v3 network it wanted to do so on such a turn 0.01 times
  in all.
- **The moment of the post.** The worker checks for changes just before it sends. A move by
  someone else in the fraction of a second after that meets the site's own check: the
  action is refused unless it is legal there too.
- **The site's version of the engine.** Every check runs in `submodules/18xx`, and the site
  may be newer. It validates each post itself, so a difference shows as a refused action.
  One is likely after an old copy: the bot's post must name what other players' programs do
  next, and since December 30, 2026 they can buy shares without stopping for others, or from
  a treasury. So **update the submodule before a real game**: sync the fork, move the
  pointer, and run `tests/g1889`, `tests/games_18xx` and `tests/test_*18xx*`.
- Notices and open turns are kept in memory. After a restart, open turns are found again;
  notices are only in the log.

## 6. Tried on a local copy of the site, not on 18xx.games

On January 1, 2027 `so_ld` (temperature 0.5) played on local copies of the site, one of
September 2026 and one of December 31, through the real server, its MessageBus and sessions:

- **One bot against simulated people:** four games of 3 and 4 players to the end, two on
  each version. The people were another network that also undid over 80 moves, while the bot
  was thinking and right after its posts, bought its trains for ¥1, programmed passes and,
  on the newer version, purchases. The live server was killed 11 times in the middle of a
  game and went on after each restart. The site took all 663 posts.
- **Bots in every seat:** a 3-player game to the end on the newer version, with a forced
  discard.
- **The beginner variant:** nothing posted, and `/attention` showed why.

A move takes 1 to 2 s there, most of it in the Ruby processes started for each.

Not tested: 18xx.games itself, with its distance, its load and the 10 s between requests,
and real people. The first game there should be one among friends who know that a seat is a
bot, with `--model-output`, and `/attention` checked now and then.
