import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from sae_steering.tracking import journal, track
from sae_steering.tracking.cli import backup, export, list_runs, read_run


def test_live_progress_and_separate_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = {"model": "fixture", "seed": 42}
    with track("test", config, root=tmp_path) as run:
        run.log(0, accuracy=0.5)
        with journal(tmp_path) as reader:
            assert read_run(reader, run.id)["status"] == "running"
            list_runs(reader, 20)
            assert "0.5" in capsys.readouterr().out
            with pytest.raises(ValueError):
                export(reader, run.id, tmp_path / "out")
        with track("test", config, root=tmp_path) as other:
            assert run.directory != other.directory
            other.log(0, accuracy=0.1)
        run.log(1, accuracy=0.75)
        run.conclude("Проверка")
    with journal(tmp_path) as db:
        record = read_run(db, run.id)
        assert record["config"] == config
        assert record["status"] == "completed"
        assert record["finished"] and record["started"]
        assert record["conclusion"] == "Проверка"
        assert [s["metrics"]["accuracy"] for s in record["steps"]] == [0.5, 0.75]
        assert read_run(db, other.id)["steps"][0]["metrics"] == {"accuracy": 0.1}


@pytest.mark.parametrize(
    ("error", "status"), [(RuntimeError, "failed"), (KeyboardInterrupt, "interrupted")]
)
def test_failure_preserves_progress(
    tmp_path: Path, error: type[BaseException], status: str
) -> None:
    with pytest.raises(error):
        with track("trial", {}, root=tmp_path) as run:
            run.log(0, samples=12)
            raise error("sensitive input")
    with journal(tmp_path) as db:
        result = read_run(db, run.id)
        assert result["status"] == status
        assert result["error"] == error.__name__
        assert "sensitive input" not in str(result)
        assert result["steps"][0]["metrics"] == {"samples": 12}


def test_invalid_steps_do_not_overwrite(tmp_path: Path) -> None:
    with track("trial", {}, root=tmp_path) as run:
        run.log(1, score=0.4)
        with pytest.raises(sqlite3.IntegrityError):
            run.log(1, score=0.7)
        with pytest.raises(ValueError):
            run.log(2, score=float("nan"))
        with pytest.raises(ValueError):
            run.log(-1, score=1)
    with journal(tmp_path) as db:
        steps = read_run(db, run.id)["steps"]
        assert len(steps) == 1
        assert steps[0]["metrics"] == {"score": 0.4}


def test_export_summary_only(tmp_path: Path) -> None:
    target = tmp_path / "reports"
    with track("trial", {"seed": 123}, root=tmp_path) as run:
        (run.directory / "private.txt").write_text("secret artifact")
        run.log(0, samples=1)
        run.log(1, samples=2)
    with journal(tmp_path) as db:
        output = export(db, run.id, target)
        data = json.loads(output.read_text())
        assert "secret artifact" not in output.read_text()
        assert data["last_step"]["metrics"] == {"samples": 2}
        assert "steps" not in data
        with pytest.raises(FileExistsError):
            export(db, run.id, target)
        with pytest.raises(ValueError):
            read_run(db, "unknown")


def test_smoke_is_not_a_research_result(tmp_path: Path) -> None:
    with track("test", {}, kind="smoke", root=tmp_path) as run:
        run.log(0, cells=61)
    with journal(tmp_path) as db, pytest.raises(ValueError):
        export(db, run.id, tmp_path / "out")


def test_backup_keeps_a_consistent_snapshot(tmp_path: Path) -> None:
    with track("live", {}, root=tmp_path) as run, journal(tmp_path) as db:
        run.log(0, examples=8)
        path = backup(db, tmp_path / "snapshots")
        run.log(1, examples=16)
    with closing(sqlite3.connect(path)) as snapshot:
        assert snapshot.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert snapshot.execute("SELECT count(*) FROM steps").fetchone()[0] == 1


def test_nested_secret_rejected(tmp_path: Path) -> None:
    with (
        pytest.raises(ValueError, match="credentials"),
        track("bad", {"client": [{"HF_TOKEN": "private"}]}, root=tmp_path),
    ):
        pytest.fail("should reject before starting")
    assert not (tmp_path / "journal.sqlite3").exists()


@pytest.mark.skipif(not Path("/proc/self").exists(), reason="Linux process status")
def test_abrupt_exit_preserves_metrics(tmp_path: Path) -> None:
    child = """
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from sae_steering.tracking import track

with track("crash", {}, root=Path(sys.argv[1])) as run:
    run.log(0, examples=8)
    os._exit(3)
"""
    src = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run([sys.executable, "-c", child, str(tmp_path), str(src)])
    assert result.returncode == 3
    with journal(tmp_path) as db:
        run_id = db.execute("SELECT id FROM runs").fetchone()[0]
        record = read_run(db, run_id)
        assert record["status"] == "interrupted"
        assert record["steps"][0]["metrics"] == {"examples": 8}
