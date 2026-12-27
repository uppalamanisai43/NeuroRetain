"""Atomic JSON artifacts plus a portable SQLite catalog indexed by local run ID."""
import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def run_path(root, name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", name):
        raise ValueError("Invalid experiment ID")
    root = Path(root).resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise ValueError("Experiment outside root")
    return path


@contextmanager
def connect(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "experiments.sqlite", timeout=30)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS experiments(
            id TEXT PRIMARY KEY, status TEXT, updated TEXT, config TEXT, completed INTEGER)""")
        db.execute("""CREATE TABLE IF NOT EXISTS metrics(
            id TEXT, task INTEGER, payload TEXT, PRIMARY KEY(id,task))""")
        yield db


def record(path, cfg, history, status):
    with connect(path.parent) as db:
        db.execute("INSERT OR REPLACE INTO experiments VALUES(?,?,?,?,?)",
                   (path.name, status, now(), json.dumps(cfg), len(history)))
        db.execute("DELETE FROM metrics WHERE id=? AND task>?", (path.name, len(history)))
        db.executemany("INSERT OR REPLACE INTO metrics VALUES(?,?,?)",
                       [(path.name, h["task"], json.dumps(h, allow_nan=False)) for h in history])


def experiments(root):
    with connect(root) as db:
        rows = db.execute("SELECT * FROM experiments ORDER BY updated DESC").fetchall()
    return [dict(id=n, status=s, updated=u, config=json.loads(c), completed=t)
            for n, s, u, c, t in rows]


def metrics(root, name):
    with connect(root) as db:
        rows = db.execute("SELECT payload FROM metrics WHERE id=? ORDER BY task",
                          (name,)).fetchall()
    return [json.loads(row[0]) for row in rows]
