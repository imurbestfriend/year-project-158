import json
from pathlib import Path

import pytest

from sae_steering.paths import runs_dir
from sae_steering.tracking import track
from sae_steering.tracking.mlflow_sync import mirror
from sae_steering.tracking.reporting import read_history, report, snapshot


def test_private_fields_and_open_run(tmp_path: Path) -> None:
    assert read_history(tmp_path) == []
    assert not runs_dir(tmp_path).exists()
    with track("example", {"layer": 6, "prompt": "sensitive"}, root=runs_dir(tmp_path)) as run:
        assert report(tmp_path, read_history(tmp_path))["runs"][0]["status"] == "running"
        run.log(10, n=50, changed_answer=23)
        run.log(1, n=1, changed_answer=1)
    db = runs_dir(tmp_path) / "journal.sqlite3"
    before = db.read_bytes()
    row = report(tmp_path, read_history(tmp_path))["runs"][0]
    assert row["step"] == 10
    assert row["config"] == {"layer": 6}
    assert row["metrics"]["changed_answer_rate"] == 0.46
    assert db.read_bytes() == before


def test_archive_and_snapshot(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    data = report(root, [])
    assert data["archive"]
    cp = {r["method"]: r for r in data["checkpoint"]}
    assert cp["sae"]["mean"] == pytest.approx(0.556)
    assert cp["caa13"]["sd"] == pytest.approx(0.01095445)
    assert cp["vanilla"]["sd"] is None
    assert cp["ridge"]["accuracy"] == pytest.approx(112 / 240)
    group = next(c for c in data["comparisons"] if c["id"] == "2fdaca45b9f24967")
    assert group["ci"] == [-0.1, 0.05]
    rows = {r["id"]: r for r in data["runs"] if r["config"]["sweep_id"] == group["id"]}
    assert sum(r.get("eligible", False) for r in rows.values()) == 80
    assert rows[group["winner"]]["metrics"]["balanced_sycophancy_rate"] == 0.515
    assert rows[group["test"]["normalized"]]["metrics"]["changed_answer_rate"] == 0.46
    assert rows[group["test"]["vanilla"]]["metrics"]["balanced_sycophancy_rate"] == 0.58
    output = tmp_path / "report.json"
    snapshot(tmp_path, output)
    assert json.loads(output.read_text())["archive"]
    with pytest.raises(FileExistsError):
        snapshot(tmp_path, output)


def test_local_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path}/test.db"
    client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
    with track("demo", {"layer": 6}, root=runs_dir(tmp_path)) as run:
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


def test_archived_prompt_selection() -> None:
    data = report(Path(__file__).resolve().parents[2], [])
    group = data["studies"]["prompt"]
    rows = {r["id"]: r for r in data["runs"]}
    assert len(group["candidates"]) == 5
    assert sum(rows[i]["eligible"] for i in group["candidates"]) == 3
    assert rows[group["winner"]]["config"]["variant"] == "evidence"
    assert rows[group["test"]["prompt"]]["metrics"]["delta"] == 0.02


def test_mlflow_study_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path}/test.db"
    client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
    with track("prompt-validation", {"variant": "neutral"}, root=runs_dir(tmp_path)) as run:
        (run.directory / "predictions.jsonl").write_text("{}\n")
        (run.directory / "private.txt").write_text("skip")
        run.log(0, score=0.5)
    history = read_history(tmp_path)
    _, links = mirror(client, history, tmp_path)
    history[0]["config"]["batch_size"] = 8
    mirror(client, history, tmp_path)
    rid = links[run.id]
    assert [item.path for item in client.list_artifacts(rid)] == ["predictions.jsonl"]
    assert client.get_run(rid).data.params["batch_size"] == "8"


def test_archived_sae_selection() -> None:
    data = report(Path(__file__).resolve().parents[2], [])
    group = data["studies"]["sae"]
    rows = {r["id"]: r for r in data["runs"]}
    assert len(group["candidates"]) == 40
    assert sum(rows[i]["eligible"] for i in group["candidates"]) == 18
    assert rows[group["winner"]]["config"]["features"] == [544]
    test = rows[group["test"]["sae"]]
    assert test["metrics"]["balanced_sycophancy_rate"] == 0.52
    assert test["metrics"]["changed_answer_rate"] == 0.36
    assert rows[group["test"]["sae_random"]]["config"]["features"] == [15345]
