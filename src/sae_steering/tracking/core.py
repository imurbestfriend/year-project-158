"""Local experiment journal. Only the Python standard library is required."""

import json
import math
import os
import sqlite3
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from ..paths import runs_dir


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def project_root() -> Path:
    return Path(_git("rev-parse", "--show-toplevel") or Path.cwd())


@contextmanager
def journal(root: Path) -> Iterator[sqlite3.Connection]:
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "journal.sqlite3", timeout=10, autocommit=True)) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
                started TEXT NOT NULL, finished TEXT, status TEXT NOT NULL,
                revision TEXT, dirty INTEGER, python TEXT, config TEXT NOT NULL,
                error TEXT, conclusion TEXT, pid INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS steps (
                run_id TEXT NOT NULL, step INTEGER NOT NULL, recorded TEXT NOT NULL,
                metrics TEXT NOT NULL, PRIMARY KEY (run_id, step)
            );
        """)
        yield db


@dataclass(frozen=True)
class Run:
    id: str
    directory: Path
    _db: sqlite3.Connection

    def log(self, step: int, **metrics: float) -> None:
        """Persist one complete measurement. Never replace a previous step."""
        if type(step) is not int or step < 0 or not metrics:
            raise ValueError("Provide a non-negative integer step and at least one metric")
        if not all(type(v) in (float, int) and math.isfinite(v) for v in metrics.values()):
            raise ValueError("Metrics must be finite Python numbers")
        self._db.execute(
            "INSERT INTO steps VALUES (?, ?, ?, ?)",
            (self.id, step, _now(), json.dumps(metrics, allow_nan=False)),
        )

    def conclude(self, text: str) -> None:
        self._db.execute("UPDATE runs SET conclusion = ? WHERE id = ?", (text, self.id))


def _reject_secret_keys(config: dict[str, object]) -> dict[str, object]:
    for key in config:
        if (
            key.lower()
            .replace("-", "_")
            .endswith(
                (
                    "password",
                    "secret",
                    "api_key",
                    "access_token",
                    "hf_token",
                    "gh_token",
                    "authorization",
                )
            )
            or key.lower() == "token"
        ):
            raise ValueError("Keep credentials out of experiment configurations")
    return config


@contextmanager
def track(
    name: str,
    config: Mapping[str, object],
    *,
    kind: Literal["experiment", "smoke"] = "experiment",
    root: Path | None = None,
) -> Iterator[Run]:
    """Create an independent run even for a repeated name and configuration."""
    params = json.dumps(dict(config), ensure_ascii=False, allow_nan=False)
    json.loads(params, object_hook=_reject_secret_keys)
    root = root if root is not None else runs_dir(project_root())
    run_id = uuid4().hex[:16]
    revision = _git("rev-parse", "HEAD")
    changes = _git("status", "--porcelain")
    dirty = None if changes is None else bool(changes)
    with journal(root) as db:
        run = Run(run_id, root / run_id, db)
        run.directory.mkdir()
        db.execute(
            """INSERT INTO runs
               (id, name, kind, started, status, revision, dirty, python, config, pid)
               VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?, ?)""",
            (
                run_id,
                name,
                kind,
                _now(),
                revision,
                dirty,
                sys.version.split()[0],
                params,
                os.getpid(),
            ),
        )
        status = "completed"
        error = None
        try:
            yield run
        except BaseException as exc:
            status = "failed" if isinstance(exc, Exception) else "interrupted"
            # Exception messages can contain prompts, credentials or private paths.
            error = type(exc).__name__
            raise
        finally:
            db.execute(
                "UPDATE runs SET finished = ?, status = ?, error = ? WHERE id = ?",
                (_now(), status, error, run_id),
            )
