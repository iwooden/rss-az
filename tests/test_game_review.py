"""What the game review server lists and serves, and above all what it doesn't."""

import json
from pathlib import Path

import pytest

from game_review.server import create_app

SECRET = "the answer key"
QUESTIONS = """# Set 1

The key is elsewhere.

## 1. q01.json

**Player 3** is to move <now>.

**A.** Pass.

- Choice: B, my own answer
- Why:

---

## 2. q02.json

Another question.
"""


def hotseat(**changes) -> str:
    players = [{"id": 1, "name": "Seat 1"}, {"id": 2, "name": "Seat 2"}]
    game = {"id": "hs_selfplay_7", "title": "1889", "description": "a game", "status": "finished", "mode": "hotseat",
            "players": players, "actions": [{"type": "pass", "id": 1}], "updated_at": 1_700_000_000}
    return json.dumps(game | changes)


@pytest.fixture
def scratchpad(tmp_path: Path) -> Path:
    root = tmp_path / "scratchpad"
    files = {
        "v3_experiments/read/old.json": hotseat(),
        "v3_experiments/read/new.json": hotseat(description="b <i>game", updated_at=1_800_000_000),
        "v3_experiments/export/other.json": hotseat(updated_at=1_750_000_000),
        "v3_experiments/read/old.played.json": hotseat(description=SECRET),
        "v3_experiments/read/notes.json": json.dumps([SECRET]),
        "v3_experiments/read/rss.json": hotseat(title="Rolling Stock Stars", description=SECRET),
        "v3_experiments/read/broken.json": hotseat()[:-9],
        "v3_experiments/read/notes.md": SECRET,
        "v3_experiments/private.json": hotseat(description=SECRET),
        "review/set-1/q01.json": hotseat(id="q01", status="active"),
        "review/set-1/q02.json": hotseat(id="q02", status="active"),
        "review/set-1/extra.json": hotseat(description=SECRET),
        "review/set-1/questions.md": QUESTIONS,
        "review/set-1/notes.md": SECRET,
        "review/set-1-key/q01.json": hotseat(description=SECRET),
        "review/set-1-key/questions.md": SECRET,
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    # Links to the key: a whole set, a position, a game, and a set's questions.
    (root / "review/set-2").symlink_to(root / "review/set-1-key")
    (root / "review/set-1/q03.json").symlink_to(root / "review/set-1-key/q01.json")
    (root / "v3_experiments/read/link.json").symlink_to(root / "review/set-1-key/q01.json")
    (root / "review/set-3").mkdir()
    (root / "review/set-3/q01.json").write_text(hotseat(id="q01"))
    (root / "review/set-3/questions.md").symlink_to(root / "review/set-1-key/questions.md")
    return root


@pytest.fixture
def client(scratchpad: Path, tmp_path: Path):
    public = tmp_path / "public"
    (public / "assets").mkdir(parents=True)
    (public / "assets/review.js").write_text("run()" * 100)
    (public / "SOURCE").write_text(SECRET)
    (public / "assets/link.js").symlink_to(scratchpad / "review/set-1-key/q01.json")
    return create_app(scratchpad, public).test_client()


def listed(client) -> list[str]:
    parts = client.get("/").text.split('<a href="/fixture/1889/')
    return [part.split('"')[0] for part in parts[1:]]


def test_lists_games_and_positions_newest_first(client, scratchpad):
    assert listed(client) == ["set-3/q01", "set-1/q01", "set-1/q02", "read/new", "export/other", "read/old"]
    page = client.get("/").text
    assert "b &lt;i&gt;game" in page and "2 players" in page and "1 actions" in page
    assert SECRET not in page

    (scratchpad / "v3_experiments/read/newest.json").write_text(hotseat(updated_at=1_900_000_000))
    (scratchpad / "v3_experiments/read/old.json").write_text(hotseat(description="now changed"))
    assert listed(client)[3] == "read/newest"
    assert "now changed" in client.get("/").text


def test_every_listed_game_can_be_opened(client):
    ids = set()
    for game_id in listed(client):
        assert client.get(f"/fixture/1889/{game_id}").status_code == 200
        game = client.get(f"/fixtures/1889/{game_id}.json").get_json()
        assert game["loaded"] and game["mode"] == "hotseat" and len(game["actions"]) == 1
        ids.add(game["id"])
    assert len(ids) == 6
    # The number stays first: it's the random seed of a game without one.
    assert "hs_7_read_new" in ids


def test_a_question_comes_without_the_rest_of_its_file(client):
    for address in ("/", "/fixture/1889/set-1/q01"):
        page = client.get(address).text
        assert "<b>Player 3</b> is to move &lt;now&gt;." in page
        assert "my own answer" not in page and "The key is" not in page
    assert "Another question" not in client.get("/fixture/1889/set-1/q01").text
    assert 'id="question"' not in client.get("/fixture/1889/read/new").text


@pytest.mark.parametrize("game_id", [
    "set-1-key/q01", "set-2/q01", "set-1/q03", "set-1/extra", "set-1/questions", "read/link", "read/old.played",
    "read/notes", "read/rss", "read/broken", "v3_experiments/private", "read/../private", "read/%2e%2e/private",
    "read/..%2fprivate", "read/%252e%252e/private", "set-1/../set-1-key/q01", "set-1%2f..%2fset-1-key%2fq01",
    "set-1-key%2fq01", "set-1/..%5cset-1-key%5cq01", "SET-1-KEY/q01", "set-1/q01%00", "", ".", "..",
])
def test_no_other_game_is_served(client, game_id):
    for address in (f"/fixtures/1889/{game_id}.json", f"/fixtures/1889/{game_id}", f"/fixture/1889/{game_id}"):
        response = client.get(address, follow_redirects=True)
        assert response.status_code == 404 and SECRET not in response.text


@pytest.mark.parametrize("address", [
    "/scratchpad/review/set-1-key/q01.json", "/review/set-1-key/q01.json", "/set-1-key/", "/assets", "/assets/",
    "/assets/link.js", "/SOURCE", "/assets/../SOURCE", "/assets/..%2f..%2fscratchpad/review/set-1-key/q01.json",
    "/%2e%2e/scratchpad/review/set-1-key/q01.json", "//etc/passwd", "/%2fetc%2fpasswd", "/server.py", "/fixture/1889/",
    "/fixtures/1889/set-1/questions.md", "/fixtures/1889/read/notes.md",
])
def test_no_other_file_is_served(client, address):
    response = client.get(address, follow_redirects=True)
    assert response.status_code == 404 and SECRET not in response.text


def test_nothing_can_be_sent(client):
    for address in ("/", "/fixtures/1889/read/new.json", "/fixture/1889/read/new", "/api/game", "/assets/review.js"):
        for method in (client.post, client.put, client.patch, client.delete):
            assert method(address, json={}).status_code in (404, 405)


def test_files_are_compressed_and_cached(client):
    script = client.get("/assets/review.js", headers={"Accept-Encoding": "gzip"})
    assert script.headers["Content-Encoding"] == "gzip" and len(script.data) < 100
    assert "immutable" not in script.headers["Cache-Control"]
    source = client.get("/fixture/1889/read/new").text.split('src="')[1].split('"')[0]
    assert "immutable" in client.get(source).headers["Cache-Control"]

    game = client.get("/fixtures/1889/read/new.json")
    again = client.get("/fixtures/1889/read/new.json", headers={"If-None-Match": game.headers["ETag"]})
    assert game.headers["Cache-Control"] == "no-cache" and again.status_code == 304
