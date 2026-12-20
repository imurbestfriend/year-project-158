"""Inspect local experiments and export individual summaries for review."""

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..paths import RESULTS, backups_dir, runs_dir
from .core import journal, project_root


def _status(row: sqlite3.Row) -> str:
    # A killed process cannot execute the context manager's finally block.
    if row["status"] == "running" and Path("/proc/self").exists():
        if not Path(f"/proc/{row['pid']}").exists():
            return "interrupted"
    return str(row["status"])


def backup(db: sqlite3.Connection, target: Path) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    path = target / datetime.now(UTC).strftime("journal-%Y%m%dT%H%M%S%fZ.sqlite3")
    path.touch(mode=0o600, exist_ok=False)
    with closing(sqlite3.connect(path)) as copy:
        db.backup(copy)
    return path


def read_run(db: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown run ID: {run_id}")
    result = dict(row)
    result["status"] = _status(row)
    result["config"] = json.loads(row["config"])
    result["steps"] = [
        {"step": step, "recorded": recorded, "metrics": json.loads(metrics)}
        for step, recorded, metrics in db.execute(
            "SELECT step, recorded, metrics FROM steps WHERE run_id = ? ORDER BY step", (run_id,)
        )
    ]
    return result


def export(db: sqlite3.Connection, run_id: str, target: Path) -> Path:
    result = read_run(db, run_id)
    if result["status"] == "running" or result["kind"] != "experiment":
        raise ValueError("Only finished experiments can be exported")
    result.pop("pid")
    steps = result.pop("steps")
    result["last_step"] = steps[-1] if steps else None
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{run_id}.json"
    with path.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return path


def list_runs(db: sqlite3.Connection, limit: int) -> None:
    rows = db.execute(
        """SELECT r.*, s.step, s.metrics FROM runs r LEFT JOIN steps s
           ON s.run_id = r.id AND s.step = (SELECT MAX(step) FROM steps WHERE run_id = r.id)
           ORDER BY r.started DESC, r.rowid DESC LIMIT ?""",
        (limit,),
    )
    print("UTC start            ID                Status       Kind        Name / latest metrics")
    for row in rows:
        print(
            f"{row['started'][:19]}  {row['id']}  {_status(row):12} {row['kind']:11} "
            f"{row['name']}  {row['error'] or ''} "
            f"{row['step'] if row['step'] is not None else '-'} {row['metrics'] or ''}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list").add_argument("--limit", type=int, default=20)
    commands.add_parser("backup")
    for command in ("show", "export"):
        commands.add_parser(command).add_argument("run_id")
    args = parser.parse_args()
    root = project_root()
    with journal(runs_dir(root)) as db:
        try:
            if args.command == "list":
                list_runs(db, args.limit)
            elif args.command == "backup":
                print(backup(db, backups_dir(root)))
            elif args.command == "show":
                print(json.dumps(read_run(db, args.run_id), ensure_ascii=False, indent=2))
            else:
                print(export(db, args.run_id, root / RESULTS))
        except (ValueError, FileExistsError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
