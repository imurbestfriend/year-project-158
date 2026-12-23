"""Serve MLflow locally and mirror the experiment journal."""

import argparse
import fcntl
import os
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

from sae_steering.paths import artifacts_dir, mlflow_dir, runs_dir, tracking_root
from sae_steering.tracking.mlflow_sync import mirror
from sae_steering.tracking.reporting import read_history

ROOT = tracking_root()
HOST = "127.0.0.1"
ML_PORT = int(os.getenv("MLFLOW_PORT", "5050"))
STORE = mlflow_dir(ROOT)
URI = f"sqlite:///{STORE}/tracking.db"


def refresh(client: Any) -> bool:
    history = read_history(ROOT)
    exp, links = mirror(client, history, ROOT)
    print(f"MLflow experiment {exp}, {len(links)} runs", flush=True)

    return any(r["status"] == "running" for r in history)


def changes() -> dict[Path, int]:
    runs = runs_dir(ROOT)
    paths = [
        runs / "journal.sqlite3",
        runs / "journal.sqlite3-wal",
        *runs.glob("*/audit.json"),
        *runs.glob("*/selection.json"),
    ]
    return {p: p.stat().st_mtime_ns for p in paths if p.is_file()}


def serve(client: Any) -> None:
    stamp = changes()
    active = refresh(client)
    proc = subprocess.Popen(
        [
            str(Path(sys.executable).with_name("mlflow")),
            "server",
            "--host",
            HOST,
            "--port",
            str(ML_PORT),
            "--workers",
            "1",
            "--no-serve-artifacts",
            "--default-artifact-root",
            str(artifacts_dir(ROOT).resolve()),
            "--backend-store-uri",
            URI,
        ],
        cwd=STORE,
    )
    print(f"http://{HOST}:{ML_PORT}/", flush=True)
    try:
        while proc.poll() is None:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    current = changes()
                    if active or stamp != current:
                        active = refresh(client)
                        stamp = current
                except Exception:
                    traceback.print_exc()
        raise SystemExit(f"MLflow stopped ({proc.returncode})")
    finally:
        proc.terminate()
        proc.wait()


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--sync", action="store_true")
    options = args.parse_args()
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    from mlflow import MlflowClient

    STORE.mkdir(parents=True, exist_ok=True)
    with (STORE / "sync.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another process is already syncing the journal.") from None
        client = MlflowClient(tracking_uri=URI, registry_uri=URI)
        if options.sync:
            refresh(client)
        else:
            serve(client)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
