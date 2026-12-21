import secrets
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from apps.api.db import engine
from apps.api.main import app
from apps.api.services.auth import settings


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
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
