# Game review

Our 1889 games in the 18xx.games interface, served from this machine to a phone or computer on the home network.

```bash
.venv/bin/python -m game_review.server    # from the repo root; --port to change 1889
```

It prints the address to open, at present `http://192.168.0.105:1889/`. Pick a game there; `‹ Games` in its menu leads back.

- **Games**: the 1889 hotseat logs in `scratchpad/v3_experiments/read/` and `export/`.
- **Review positions**: `scratchpad/review/set-N/q*.json`, with each question from that set's `questions.md` under `Question`.

New files appear when the list is reloaded. Moves tried in a game stay in the open page: Undo takes them back, and reloading the page starts afresh. Nothing is written here, and answers to the review questions still go in `questions.md`.

The server only serves files its own rules find (`Library` in `server.py`), never a path from a request. `set-N-key` folders, with the answers to the blind tests, don't match those rules, nor do notes beside the games. `tests/test_game_review.py` checks this.

## Building the interface

```bash
game_review/build.sh    # about 10 s; then restart the server
```

Needed once, and again after an update of `submodules/18xx` or a change to `review.rb`. It compiles a copy of the submodule's frontend, with 1889 as its only game, in the submodule's Docker image (`18xx_rack:dev`; `IMAGE=` names another) into the ignored `build/`, and downloads the Lato font and normalize.css the first time. `review.rb` holds what we change in the frontend: no server behind it, the menu's links, and a map that fits a phone.

The frontend is by the authors of [18xx.games](https://github.com/tobymao/18xx), under the MIT license, kept in `LICENSE-18xx`: a method in `review.rb` is adapted from theirs.
