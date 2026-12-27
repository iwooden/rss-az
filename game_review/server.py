"""Serve our 1889 games for review in the 18xx.games interface, on the home network.

    .venv/bin/python -m game_review.server

Read-only. Request paths are never turned into file paths: they're looked up among
the files that `Library` and `_public_files` found by their own rules.
"""

import argparse
import gzip
import hashlib
import json
import re
import socket
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from flask import Flask, Response, abort, render_template, request
from markupsafe import Markup, escape
from werkzeug.serving import make_server

HERE = Path(__file__).resolve().parent
SCRATCHPAD = HERE.parent / "scratchpad"
PUBLIC = HERE / "build" / "public"
TITLE = "1889"

# A game's id and address: the last part of its folder, then the file's name.
GAME_FOLDERS = ("v3_experiments/read", "v3_experiments/export")
GAME_FILE = re.compile(r"[\w.-]+(?<!\.played)\.json", re.ASCII)
# Digits only: set-N-key beside set-N holds the answers to a blind test.
REVIEW_SET = re.compile(r"set-[0-9]+")
REVIEW_FILE = re.compile(r"q[0-9]+\.json")

SECURITY_HEADERS = {
    # The page can reach this server only.
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}
MIME_TYPES = {
    ".js": "text/javascript",
    ".css": "text/css",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class Game(NamedTuple):
    id: str  # e.g. "read/all-1" or "set-1/q01", as in its address
    path: Path
    description: str
    players: int
    actions: int
    finished: bool
    updated: datetime

    @property
    def name(self) -> str:
        return self.path.stem


@lru_cache(maxsize=4096)
def _read_game(game_id: str, path: Path, mtime_ns: int, size: int) -> Game | None:
    """The game in a hotseat log of 1889; None if the file is anything else."""
    del size  # like the time, there to notice that the file has changed
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):  # ValueError: e.g. still being written
        return None
    if not isinstance(data, dict) or data.get("title") != TITLE:
        return None
    if not isinstance(data.get("actions"), list) or not isinstance(data.get("players"), list):
        return None
    updated = data.get("updated_at")
    return Game(
        id=game_id,
        path=path,
        description=str(data.get("description") or ""),
        players=len(data["players"]),
        actions=len(data["actions"]),
        finished=data.get("status") == "finished",
        updated=datetime.fromtimestamp(updated if isinstance(updated, int) else mtime_ns / 1e9),
    )


class Library:
    """The games that may be served: a fixed set of folders and file names, with no
    symbolic link anywhere below `root`. Looked up anew at each request."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def _files(self, folder: str, pattern: re.Pattern[str]) -> list[Path]:
        directory = self.root / folder
        if not directory.is_dir() or directory.resolve() != directory:
            return []
        return [
            path for path in directory.iterdir()
            if pattern.fullmatch(path.name) and path.is_file() and not path.is_symlink()
        ]

    def _games(self, folder: str, pattern: re.Pattern[str]) -> list[Game]:
        games = []
        for path in self._files(folder, pattern):
            stat = path.stat()
            game_id = f"{path.parent.name}/{path.stem}"
            games.append(_read_game(game_id, path, stat.st_mtime_ns, stat.st_size))
        return [game for game in games if game]

    def games(self) -> list[Game]:
        """Self-play games, newest first."""
        games = [game for folder in GAME_FOLDERS for game in self._games(folder, GAME_FILE)]
        return sorted(games, key=lambda g: (-g.updated.timestamp(), g.id))

    def review_sets(self) -> dict[str, list[Game]]:
        """Each set's positions in order, the newest set first."""
        review = self.root / "review"
        names = [p.name for p in review.iterdir() if REVIEW_SET.fullmatch(p.name)] if review.is_dir() else []
        names.sort(key=lambda name: int(name.removeprefix("set-")), reverse=True)
        sets = {name: self._games(f"review/{name}", REVIEW_FILE) for name in names}
        return {name: sorted(games, key=lambda g: g.id) for name, games in sets.items() if games}

    def questions(self, set_name: str) -> dict[str, Markup]:
        """Position id -> its question, from the set's questions.md. Nothing else in that
        file is served, nor the answers the user writes under a question."""
        if not REVIEW_SET.fullmatch(set_name):
            return {}
        for path in self._files(f"review/{set_name}", re.compile(r"questions\.md")):
            parts = re.split(r"^## +\d+\. +(q[0-9]+)\.json *$", path.read_text(encoding="utf-8"), flags=re.M)
            return {
                f"{set_name}/{name}": _markdown(re.split(r"^(?:- Choice:|---)", text, flags=re.M)[0])
                for name, text in zip(parts[1::2], parts[2::2])
            }
        return {}

    def find(self, game_id: str) -> Game | None:
        everything = [self.games(), *self.review_sets().values()]
        return next((game for games in everything for game in games if game.id == game_id), None)


def _markdown(text: str) -> Markup:
    """Paragraphs and bold type, all that the questions use."""
    paragraphs = [str(escape(p.strip())) for p in re.split(r"\n\s*\n", text) if p.strip()]
    return Markup("".join(f"<p>{re.sub(r'[*]{2}(.+?)[*]{2}', r'<b>\1</b>', p)}</p>" for p in paragraphs))


def _hotseat_data(game: Game) -> bytes:
    """The game's file as the frontend wants it: loaded, and with an id of its own (the
    self-play games share a few). Like the frontend's import, the id keeps the original's
    number first, as it's the random seed of a game without one."""
    data = json.loads(game.path.read_bytes())
    number = re.search(r"\d+", str(data.get("id", "")))
    data["id"] = f"hs_{number[0] if number else 0}_{game.id.replace('/', '_')}"
    data["mode"] = "hotseat"
    data["loaded"] = True
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()


@lru_cache(maxsize=64)
def _compress(body: bytes) -> bytes:
    return gzip.compress(body, mtime=0)


def _respond(body: bytes, mime_type: str, cache_control: str) -> Response:
    response = Response(body, content_type=mime_type)
    response.headers["Cache-Control"] = cache_control
    response.headers["Vary"] = "Accept-Encoding"
    if mime_type.startswith("text/") or mime_type.endswith(("json", "svg+xml")):
        if request.accept_encodings["gzip"]:
            response.set_data(_compress(body))
            response.headers["Content-Encoding"] = "gzip"
    response.add_etag()
    response.make_conditional(request)
    return response


def _public_files(public: Path) -> dict[str, Path]:
    """Address -> file, of what build.sh made."""
    return {
        path.relative_to(public).as_posix(): path
        for path in public.rglob("*")
        if path.suffix in MIME_TYPES and path.is_file() and path.resolve() == path
    }


def create_app(scratchpad: Path = SCRATCHPAD, public: Path = PUBLIC) -> Flask:
    app = Flask(__name__, static_folder=None)
    library = Library(scratchpad)
    public_files = _public_files(public.resolve())
    digest = hashlib.sha256()
    for path in sorted(public_files.values()):
        digest.update(path.read_bytes())
    version = digest.hexdigest()[:12]

    def page(template: str, **values) -> Response:
        html = render_template(template, version=version, **values)
        return _respond(html.encode(), "text/html; charset=utf-8", "no-cache")

    @app.after_request
    def add_security_headers(response: Response) -> Response:
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.get("/")
    def index() -> Response:
        sets = library.review_sets()
        questions = {game_id: text for name in sets for game_id, text in library.questions(name).items()}
        return page("index.html", sets=sets, questions=questions, games=library.games())

    @app.get(f"/fixture/{TITLE}/<path:game_id>")
    def show(game_id: str) -> Response:
        game = library.find(game_id) or abort(404)
        question = library.questions(game_id.split("/")[0]).get(game_id)
        return page("game.html", game=game, question=question)

    @app.get(f"/fixtures/{TITLE}/<path:game_id>.json")
    def data(game_id: str) -> Response:
        game = library.find(game_id) or abort(404)
        return _respond(_hotseat_data(game), "application/json", "no-cache")

    @app.get("/<path:name>")
    def public_file(name: str) -> Response:
        path = public_files.get(name) or abort(404)
        # The pages ask for files by version, so a rebuild changes their addresses.
        age = "31536000, immutable" if request.args.get("v") == version else "86400"
        return _respond(path.read_bytes(), MIME_TYPES[path.suffix], f"max-age={age}")

    return app


def _lan_address() -> str:
    """This machine's address on the network of its default route. Sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            return probe.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Review our 1889 games from a phone or another computer.")
    parser.add_argument("--host", default="0.0.0.0", help="address to listen on (default: all)")
    parser.add_argument("--port", type=int, default=1889)
    args = parser.parse_args()
    if not (PUBLIC / "assets" / "review.js").is_file():
        sys.exit("The interface isn't built yet: run game_review/build.sh first.")

    server = make_server(args.host, args.port, create_app(), threaded=True)
    host = _lan_address() if args.host == "0.0.0.0" else args.host
    print(f"Open on the phone: http://{host}:{args.port}/   (Ctrl+C stops the server)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
