"""Mirror the journal locally and serve a loopback-only metrics page."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from sae_steering.paths import artifacts_dir, mlflow_dir, runs_dir
from sae_steering.tracking.dashboard import read_history, render, report
from sae_steering.tracking.mlflow_sync import mirror

ROOT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"
PORT = 8765
ML_PORT = 5050
STORE = mlflow_dir(ROOT)
URI = f"sqlite:///{STORE}/tracking.db"


class Page(BaseHTTPRequestHandler):
    content: dict[str, bytes] = {}

    def do_GET(self) -> None:
        if self.headers.get("Host") not in {f"{HOST}:{PORT}", f"localhost:{PORT}"}:
            self.send_error(403)
            return
        body = self.content.get(self.path)
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header(
            "Content-Type",
            ("text/html" if self.path == "/" else "application/json") + "; charset=utf-8",
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def refresh(client: Any) -> bool:
    history = read_history(ROOT)
    payload = report(ROOT, history)
    exp, links = mirror(client, history, ROOT)
    payload.update(links=links, experiment=exp)
    Page.content = {
        "/": render(ROOT, payload).encode(),
        "/runs.json": json.dumps(payload, ensure_ascii=False).encode(),
    }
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
    with ThreadingHTTPServer((HOST, PORT), Page) as http:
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
        print(f"http://{HOST}:{PORT}/", flush=True)
        threading.Thread(target=http.serve_forever, daemon=True).start()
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
    args.add_argument("--snapshot", type=Path)
    args.add_argument("--sync", action="store_true")
    options = args.parse_args()
    if options.snapshot:
        if options.snapshot.suffix.lower() != ".html":
            raise SystemExit("Choose a new .html file")
        page = render(ROOT, report(ROOT, read_history(ROOT)))
        with options.snapshot.open("x", encoding="utf-8") as output:
            output.write(page)
        return
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    from mlflow import MlflowClient

    STORE.mkdir(parents=True, exist_ok=True)
    with (STORE / "sync.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Dashboard is already syncing the journal.") from None
        client = MlflowClient(tracking_uri=URI, registry_uri=URI)
        if options.sync:
            exp, links = mirror(client, read_history(ROOT), ROOT)
            print(f"MLflow experiment {exp}, {len(links)} runs")
        else:
            serve(client)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
