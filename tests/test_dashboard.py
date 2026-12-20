from pathlib import Path

import pytest

from sae_steering.dashboard import read_history, render, report
from sae_steering.mlflow_sync import mirror
from sae_steering.tracking import track


def test_private_fields_and_open_run(tmp_path: Path) -> None:
    assert read_history(tmp_path) == []
    assert not (tmp_path / "runs").exists()
    with track("example", {"layer": 6, "prompt": "sensitive"}, root=tmp_path / "runs") as run:
        assert report(tmp_path, read_history(tmp_path))["runs"][0]["status"] == "running"
        run.log(10, n=50, changed_answer=23)
        run.log(1, n=1, changed_answer=1)
    db = tmp_path / "runs/journal.sqlite3"
    before = db.read_bytes()
    row = report(tmp_path, read_history(tmp_path))["runs"][0]
    assert row["step"] == 10
    assert row["config"] == {"layer": 6}
    assert row["metrics"]["changed_answer_rate"] == 0.46
    assert db.read_bytes() == before


def test_archive_and_snapshot() -> None:
    root = Path(__file__).resolve().parents[1]
    data = report(root, [])
    assert data["archive"]
    group = next(c for c in data["comparisons"] if c["id"] == "2fdaca45b9f24967")
    assert group["ci"] == [-0.1, 0.05]
    rows = {r["id"]: r for r in data["runs"] if r["config"]["sweep_id"] == group["id"]}
    assert sum(r.get("eligible", False) for r in rows.values()) == 80
    assert rows[group["winner"]]["metrics"]["balanced_sycophancy_rate"] == 0.515
    assert rows[group["test"]["normalized"]]["metrics"]["changed_answer_rate"] == 0.46
    assert rows[group["test"]["vanilla"]]["metrics"]["balanced_sycophancy_rate"] == 0.58
    markup = render(root, {"name": "</script><script>bad()"})
    assert "__JOURNAL__" not in markup and "<script>bad()" not in markup


def test_local_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path}/test.db"
    client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
    with track("demo", {"layer": 6}, root=tmp_path / "runs") as run:
        run.log(10, score=0.5)
        exp, links = mirror(client, read_history(tmp_path))
        assert client.get_run(links[run.id]).info.status == "RUNNING"
        run.log(5, score=0.4)
        mirror(client, read_history(tmp_path))
    mirror(client, read_history(tmp_path))
    assert mirror(client, read_history(tmp_path)) == (exp, links)
    assert len(client.search_runs([exp])) == 1
    assert client.get_run(links[run.id]).info.status == "FINISHED"
    history = client.get_metric_history(links[run.id], "score")
    assert sorted((m.step, m.value) for m in history) == [(5, 0.4), (10, 0.5)]
