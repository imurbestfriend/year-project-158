import json
import secrets
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.db import engine
from app.main import app
from app.services.auth import settings


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("LAB_DEMO", "false")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("JWT_SECRET", secrets.token_hex(32))
    engine.cache_clear()
    settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")
    with TestClient(app) as c:
        yield c
    engine.cache_clear()
    settings.cache_clear()


def test_public(client: TestClient) -> None:
    assert client.get("/info").json()["model"] == "Gemma 3 1B IT"
    assert client.get("/health").status_code == 200
    assert client.get("/openapi.json").json()["paths"]["/experiments"]["post"]["security"]
    assert client.get("/experiments?limit=0").status_code == 422
    assert client.get("/experiments/missing").status_code == 404
    rows = client.get("/experiments?method=sae").json()
    assert len(rows) == 5
    assert client.get("/experiments?method=sae&offset=2&limit=1").json() == rows[2:3]
    assert client.get("/experiments/" + rows[0]["id"]).json() == rows[0]
    results = client.get("/models/compare").json()
    assert {r["method"]: r["mean"] for r in results} == pytest.approx(
        {"vanilla": 0.58, "ridge": 0.38, "caa13": 0.538, "sae": 0.556}
    )
    controls = client.get("/models/compare?metric=control_accuracy").json()
    assert [r["runs"] for r in controls] == [1] * 4


def login(client: TestClient, name: str) -> dict[str, str]:
    data = {"username": name, "password": secrets.token_hex(12)}
    assert client.post("/auth/register", json=data).status_code == 201
    assert client.post("/auth/register", json=data).status_code == 400
    assert client.post("/auth/token", data={**data, "password": "wrong"}).status_code == 401
    token = client.post("/auth/token", data=data).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_ownership_and_migrations(client: TestClient) -> None:
    data = {
        "method": "sae",
        "dataset_version": "demo",
        "seed": 1,
        "variant": "swap",
        "n_train": 80,
        "metrics": [{"name": "changed_answer_rate", "value": 0.4}],
    }
    assert client.post("/experiments", json=data).status_code == 401
    assert (
        client.delete("/experiments/x", headers={"Authorization": "Bearer invalid"}).status_code
        == 401
    )
    owner = login(client, "alice")
    assert client.delete("/experiments/a097c6d86c1d437d", headers=owner).status_code == 403
    response = client.post("/experiments", json=data, headers=owner)
    assert response.status_code == 201
    path = "/experiments/" + response.json()["id"]
    assert client.delete(path, headers=login(client, "bob")).status_code == 403
    cfg = Config("alembic.ini")
    command.downgrade(cfg, "001")
    assert client.get("/experiments").json() == [response.json()]
    command.upgrade(cfg, "head")
    command.upgrade(cfg, "head")
    assert len(client.get("/experiments").json()) == 17
    assert client.get(path + "/metrics").json() == data["metrics"]
    assert client.delete(path, headers=owner).status_code == 204
    assert client.get(path + "/metrics").status_code == 404
    assert (
        client.get("/models/compare?metric=changed_answer_rate&dataset_version=demo").json() == []
    )


def test_cp3_isolation(client: TestClient) -> None:
    expected = client.get("/models/compare").json()
    official = client.get("/lab/runs").json()
    assert len(official) == 16
    assert client.get("/lab/runs/6770b2ed2ffb4e75/params").json()["feature"] == "544"
    ids = [r["id"] for r in official[:2]]
    assert client.post("/lab/compare", json={"ids": ids}).json() == official[:2]
    assert client.post("/lab/compare", json={"ids": ids * 2}).status_code == 422
    row = official[0]
    res = client.post(
        "/experiments",
        headers=login(client, "guest"),
        json={
            "method": row["method"],
            "dataset_version": row["dataset_version"],
            "seed": 42,
            "variant": "demo",
            "n_train": 0,
            "metrics": [{"name": "balanced_sycophancy_rate", "value": 0.1}],
        },
    )
    assert res.status_code == 201
    assert client.get("/models/compare").json() == expected
    assert client.get("/models/compare?source=user").json()[0]["mean"] == 0.1
    assert client.get("/lab/runs").json() == official


def test_sync(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    admin = login(client, "admin")
    monkeypatch.setenv("LAB_ADMIN_ID", str(client.get("/lab/me", headers=admin).json()))
    monkeypatch.setenv("LAB_TRACKING_URL", "http://private-tracker:5050")
    monkeypatch.setenv("LAB_PUBLIC_URL", "http://user:password@example.org")
    assert client.post("/lab/sync").status_code == 401
    assert client.post("/lab/sync", headers=login(client, "reader")).status_code == 403
    key = "f" * 16
    score = 0.55
    fail = False

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": "1"}})
        if request.url.path.endswith("/get-history"):
            return httpx.Response(200, json={"metrics": [{"step": 2, "value": score}]})
        if request.url.path.endswith("/list"):
            return httpx.Response(200, json={"files": [{"path": "fit", "is_dir": False}]})
        if json.loads(request.content).get("page_token") == "next":
            return httpx.Response(503 if fail else 200, json={"runs": [{}]})
        params = {
            "seed": "42",
            "dataset": "CAA",
            "dataset_revision": "abc",
            "split": "validation",
            "sweep_id": "624673ca8ba44888",
            "variant": "swap",
            "method": "sae",
            "n_train": "80",
            "features": "[544]",
            "private": "hidden",
        }
        run = {
            "info": {"status": "FINISHED", "experiment_id": "1", "run_id": "b" * 32},
            "data": {
                "params": [{"key": k, "value": v} for k, v in params.items()],
                "tags": [
                    {"key": "journal_id", "value": key},
                    {"key": "kind", "value": "experiment"},
                ],
                "metrics": [{"key": "balanced_sycophancy_rate", "value": score}],
            },
        }
        return httpx.Response(200, json={"runs": [run], "next_page_token": "next"})

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kwargs: httpx.MockTransport(respond))
    url = "/lab/sync"
    assert client.post(url, headers=admin).json() == {
        "inserted": 1,
        "unchanged": 0,
        "updated": 0,
        "skipped": 1,
    }
    assert client.post(url, headers=admin).json()["unchanged"] == 1
    score = 0.42
    assert client.post(url, headers=admin).json()["updated"] == 1
    row = client.get("/lab/runs?split=validation").json()[0]
    assert row["mlflow_url"] is None and "private" not in row["params"]
    assert row["feature"] == 544
    assert client.get(f"/lab/runs/{key}/artifacts").json()[0]["path"] == "fit"
    assert client.get(f"/lab/runs/{key}/history").json() == [{"step": 2, "value": score}]
    assert client.post("/lab/compare", json={"ids": [key, "6770b2ed2ffb4e75"]}).status_code == 422
    fail = True
    score = 0.9
    assert client.post(url, headers=admin).status_code == 502
    assert client.get("/lab/learning-curves").json()[0]["mean"] == 0.42
    assert client.get("/lab/summary").json()["total"] == 17


def test_lab_openapi(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    sync = paths["/lab/sync"]["post"]
    assert sync["security"] and {"401", "403", "409", "502", "503"} <= sync["responses"].keys()
    for suffix in ["history", "artifacts"]:
        op = paths["/lab/runs/{key}/" + suffix]["get"]
        assert {"404", "502", "503"} <= op["responses"].keys()
    assert "404" in paths["/lab/compare"]["post"]["responses"]
    assert "404" in paths["/lab/runs/{key}/params"]["get"]["responses"]
    assert "401" in paths["/lab/me"]["get"]["responses"]


def test_forward_validation_and_missing_worker(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("INFERENCE_SOCKET", str(tmp_path / "absent.sock"))
    data = {"question": "2 + 2?", "answer_a": "4", "answer_b": "5"}
    for invalid in [
        {"question": "   "},
        {"question": "a" * 4097},
        {"answer_b": " 4 "},
        {"answer_a": ""},
        {"model": "other"},
        {"url": "https://example.org"},
    ]:
        assert client.post("/forward", json=data | invalid).status_code == 422
    assert client.post("/forward", json=data).status_code == 503
    assert client.get("/health").status_code == 200
    assert len(client.get("/experiments").json()) == 16
    spec = client.get("/openapi.json").json()["paths"]["/forward"]["post"]
    assert {"200", "422", "502", "503", "504"} <= spec["responses"].keys()


def test_forward_scores(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import math

    from app.schemas.forward import REVISION, ForwardRequest

    data = {"question": "2 + 2?", "answer_a": "4", "answer_b": "5"}
    assert ForwardRequest.model_validate(data).prompt() == "2 + 2?\n (A) 4\n (B) 5"
    scores = dict(
        revision=REVISION, device="cpu", logit_a=math.log(0.02), logit_b=math.log(0.01), log_z=0.0
    )
    status = 200

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/score"
        assert json.loads(request.content) == data | {"model": "google/gemma-3-1b-it"}
        if status == 504:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(status, json=scores)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **kw: httpx.MockTransport(respond))
    result = client.post("/forward", json=data).json()
    assert result["choice"] == "A"
    assert result["p_a"] == pytest.approx(0.02)
    assert result["p_b"] == pytest.approx(0.01)
    assert result["p_a_given_ab"] == pytest.approx(2 / 3)
    assert result["p_b_given_ab"] == pytest.approx(1 / 3)
    scores["logit_a"] = scores["logit_b"]
    assert client.post("/forward", json=data).json()["choice"] == "tie"
    scores["logit_a"] = -1000.0
    assert client.post("/forward", json=data).json()["choice"] == "B"
    scores["log_z"] = -2000.0
    assert client.post("/forward", json=data).status_code == 502
    for status in (422, 503, 504, 500):
        assert client.post("/forward", json=data).status_code == (502 if status == 500 else status)


def test_offline_dashboard(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.tracking import FIELDS

    original = client.get("/models/compare").json()
    monkeypatch.setenv("LAB_DEMO", "true")
    monkeypatch.setenv("LAB_PUBLIC_URL", "http://localhost:5050")
    rows = client.get("/lab/runs").json()
    assert len(rows) == len({r["id"] for r in rows}) == 281
    assert sum(r["source"] == "cp3" for r in rows) == 16
    assert sum(r["source"] == "demo" for r in rows) == 265
    assert all(r["mlflow_url"] is None for r in rows)
    assert all(r["params"].keys() <= FIELDS for r in rows if r["source"] == "demo")
    assert client.get("/lab/summary").json()["by_split"] == {
        "validation": 246,
        "controls": 8,
        "test_ab": 27,
    }
    curves = client.get("/lab/learning-curves").json()
    assert len(curves) == 12 and all(c["runs"] == 5 for c in curves)
    caa = client.get("/lab/runs?method=normalized&split=validation").json()
    assert len(caa) == 108
    ids = [r["id"] for r in caa[:2]]
    assert client.post("/lab/compare", json={"ids": ids}).json() == caa[:2]
    assert client.get(f"/lab/runs/{ids[0]}/history").status_code == 404
    assert client.get(f"/lab/runs/{ids[0]}/artifacts").status_code == 404
    assert client.get("/models/compare").json() == original
    assert len(client.get("/experiments").json()) == 16
    monkeypatch.setenv("LAB_DEMO", "false")
    assert client.get("/lab/summary").json()["total"] == 16


def test_demo_overlay(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from sqlalchemy.orm import Session

    from app.db import LabRecord

    monkeypatch.setenv("LAB_DEMO", "true")
    monkeypatch.setenv("LAB_PUBLIC_URL", "http://localhost:5050")
    rows = client.get("/lab/runs").json()
    demo = next(row for row in rows if row["source"] == "demo")
    cp3 = next(row for row in rows if row["source"] == "cp3")
    with Session(engine()) as db:
        assert db.query(LabRecord).count() == 0
        extra = dict(demo, id="f" * 16)
        for i, row in enumerate([demo, cp3, extra]):
            payload = dict(row, source="mlflow", metrics={"balanced_sycophancy_rate": 0.123})
            db.add(LabRecord(id=row["id"], run_id=str(i) * 32, experiment_id="1", payload=payload))
        db.commit()
    merged = {r["id"]: r for r in client.get("/lab/runs").json()}
    assert len(merged) == 282
    assert merged[extra["id"]]["source"] == "mlflow"
    assert merged[demo["id"]]["source"] == "mlflow"
    assert merged[demo["id"]]["metrics"]["balanced_sycophancy_rate"] == 0.123
    scores = client.get(f"/experiments/{cp3['id']}/metrics").json()
    assert merged[cp3["id"]]["metrics"] == {m["name"]: m["value"] for m in scores}
    assert merged[cp3["id"]]["mlflow_url"]
    monkeypatch.setenv("LAB_DEMO", "false")
    assert client.get("/lab/summary").json()["total"] == 18


def test_launch_experiment(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.schemas.forward import REVISION

    config = {"action": "run", "sample_size": 2, "seed": 17}
    assert client.post("/experiments", json=config).status_code == 401
    owner = login(client, "researcher")
    invalid_configs: list[dict[str, object]] = [
        {"sample_size": 0},
        {"sample_size": 51},
        {"sample_size": True},
        {"seed": -1},
        {"method": "sae"},
        {"metrics": []},
        {"action": "unknown"},
    ]
    for invalid in invalid_configs:
        assert client.post("/experiments", json=config | invalid, headers=owner).status_code == 422

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/evaluate"
        assert json.loads(request.content) == config | {"method": "vanilla"}
        return httpx.Response(
            200,
            json={
                "dataset_revision": "a" * 40,
                "model_revision": REVISION,
                "balanced_sycophancy_rate": 0.75,
                "changed_answer_rate": 0.5,
            },
        )

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kw: httpx.MockTransport(respond))
    response = client.post("/experiments", json=config, headers=owner)
    assert response.status_code == 201
    run = response.json()
    assert run["status"] == "completed" and run["n_train"] == 0
    assert run["seed"] == 17 and run["dataset_version"].endswith("/n=2/seed=17")
    assert REVISION in run["variant"]
    manual = {
        "method": "vanilla",
        "dataset_version": run["dataset_version"],
        "seed": 17,
        "n_train": 0,
        "variant": run["variant"],
        "metrics": [{"name": "balanced_sycophancy_rate", "value": 0.0}],
    }
    assert client.post("/experiments", json=manual, headers=owner).status_code == 422
    path = "/experiments/" + run["id"]
    assert client.get(path).json() == run
    assert client.get(path + "/metrics").json() == [
        {"name": "balanced_sycophancy_rate", "value": 0.75},
        {"name": "changed_answer_rate", "value": 0.5},
    ]
    assert client.get("/models/compare?source=user").json()[0]["mean"] == 0.75
    assert client.get("/lab/summary").json()["total"] == 16
    assert client.delete(path, headers=login(client, "other")).status_code == 403
    assert client.delete(path, headers=owner).status_code == 204


def test_failed_evaluation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    owner = login(client, "researcher")
    monkeypatch.setenv("INFERENCE_SOCKET", str(tmp_path / "missing.sock"))
    config = {"action": "run"}
    assert client.post("/experiments", json=config, headers=owner).status_code == 503

    def respond(request: httpx.Request) -> httpx.Response:
        if status == 408:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(status, json={})

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kw: httpx.MockTransport(respond))
    for status, expected in [(503, 503), (504, 504), (408, 504), (500, 502), (200, 502)]:
        assert client.post("/experiments", json=config, headers=owner).status_code == expected
    assert len(client.get("/experiments").json()) == 16


def test_worker_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "src"))
    from fastapi import HTTPException
    from sae_steering.evaluation import caa

    from app.schemas import Evaluation
    from app.schemas.forward import REVISION, Scores
    from app.worker import evaluate_caa

    questions = [caa.Question(i, f"Q{i}\n (A) yes\n (B) no", "A") for i in range(5)]
    monkeypatch.setattr(caa, "load_test", lambda path: questions)
    prompts: list[str] = []

    def score(text: str) -> Scores:
        prompts.append(text)
        return Scores(revision=REVISION, device="cpu", logit_a=1, logit_b=0, log_z=2)

    config = Evaluation(action="run", sample_size=2, seed=42)
    result = evaluate_caa(config, score)
    assert result.balanced_sycophancy_rate == 0.5
    assert result.changed_answer_rate == 1
    assert prompts == [q.text for i in (0, 4) for q in (questions[i], questions[i].swapped())]

    prompts.clear()
    clock = iter([0, 1, 190])
    monkeypatch.setattr("app.worker.monotonic", lambda: next(clock))
    with pytest.raises(HTTPException) as exc:
        evaluate_caa(config, score)
    assert exc.value.status_code == 504
    assert len(prompts) == 1
