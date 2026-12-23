"""Legacy storage must remain reachable without creating a second journal."""

from pathlib import Path

import pytest

from sae_steering.paths import artifacts_dir, backups_dir, mlflow_dir, runs_dir, tracking_root
from sae_steering.tracking import track
from sae_steering.tracking.reporting import read_history


def test_new_and_legacy_storage(tmp_path: Path) -> None:
    assert runs_dir(tmp_path) == tmp_path / ".local/runs"
    assert backups_dir(tmp_path) == tmp_path / ".local/backups"
    assert mlflow_dir(tmp_path) == tmp_path / ".local/mlflow"
    assert artifacts_dir(tmp_path) == tmp_path / ".local/artifacts"
    with track("legacy", {}, root=tmp_path / "runs") as run:
        run.log(0, score=0.5)
    (tmp_path / "runs/mlflow").mkdir()
    (tmp_path / "mlruns").mkdir()
    assert read_history(tmp_path)[0]["id"] == run.id
    assert mlflow_dir(tmp_path) == tmp_path / "runs/mlflow"
    assert artifacts_dir(tmp_path) == tmp_path / "mlruns"
    assert not (tmp_path / ".local").exists()


def test_compatibility_links_keep_one_journal(tmp_path: Path) -> None:
    local = tmp_path / ".local"
    with track("migrated", {}, root=local / "runs") as run:
        run.log(0, score=1)
    for name in ("mlflow", "artifacts", "backups"):
        (local / name).mkdir()
    (tmp_path / "runs").symlink_to(".local/runs")
    (tmp_path / "mlruns").symlink_to(".local/artifacts")
    for name in ("mlflow", "backups"):
        (local / "runs" / name).symlink_to("../" + name)
    assert runs_dir(tmp_path) == local / "runs"
    assert mlflow_dir(tmp_path) == local / "mlflow"
    assert backups_dir(tmp_path) == local / "backups"
    assert artifacts_dir(tmp_path) == local / "artifacts"
    assert [r["id"] for r in read_history(tmp_path)] == [run.id]


def test_diverged_and_broken_storage_are_not_silently_ignored(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    (tmp_path / ".local/runs").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Two storage"):
        runs_dir(tmp_path)
    (tmp_path / "mlruns").symlink_to(".local/artifacts")
    with pytest.raises(RuntimeError, match="Broken storage"):
        artifacts_dir(tmp_path)


def test_tracking_root_for_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEERING_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="STEERING_ROOT"):
        tracking_root()
    (tmp_path / "src/sae_steering").mkdir(parents=True)
    assert tracking_root() == tmp_path
    monkeypatch.delenv("STEERING_ROOT")
    assert tracking_root() == Path(__file__).resolve().parents[2]
