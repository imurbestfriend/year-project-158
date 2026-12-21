"""Idempotent MLflow SQLite mirror of experiment metrics."""

import json
from datetime import datetime
from itertools import batched
from pathlib import Path
from typing import Any

from ..paths import artifacts_dir, runs_dir
from .dashboard import Row, metrics

STATES = {
    "completed": "FINISHED",
    "failed": "FAILED",
    "interrupted": "KILLED",
    "running": "RUNNING",
}


def millis(iso: str) -> int:
    return round(datetime.fromisoformat(iso).timestamp() * 1000)


def study_artifacts(client: Any, root: Path, row: Row, prior: Any) -> None:
    """Copy only known, completed study files to this project's local MLflow store."""
    if row["status"] != "completed" or prior.data.tags.get("study_artifacts") == "v1":
        return
    study_files = {
        "cp3-cache": ["cache.json", "split.json"],
        "cp3-study": ["study.json", "split.json"],
        "cp3-eval": ["predictions.jsonl"],
        "cp3-control": ["predictions.jsonl"],
        "cp3-controls": ["controls.json"],
    }
    if (
        row["name"] not in study_files
        and row["name"] != "paired-analysis"
        and row["name"]
        not in {f"{k}-{p}" for k in ("sae", "prompt") for p in ("sweep", "validation", "test_ab")}
    ):
        return
    folder = runs_dir(root) / row["id"]
    if not folder.is_dir() or folder.resolve().parent != runs_dir(root).resolve():
        return
    uri = prior.info.artifact_uri.removeprefix("file://")
    if not Path(uri).resolve().is_relative_to(artifacts_dir(root).resolve()):
        raise ValueError("Expected a local MLflow artifact directory")
    rid = prior.info.run_id
    files = ["contrasts.json"] if row["name"] == "paired-analysis" else ["predictions.jsonl"]
    if row["name"] in study_files:
        files = study_files[row["name"]]
        if (folder / "fit.safetensors").exists():
            files.append("fit.safetensors")
    if row["name"].endswith("-sweep"):
        files = ["selection.json", "validation.json", "test.json", "split.json"]
        if row["name"] == "sae-sweep":
            files.extend(["features.json", "directions.safetensors"])
        winner = json.loads((folder / "selection.json").read_text())["winner"]
        if winner:
            client.set_tag(rid, "winner_validation_id", winner["id"])
    for name in files:
        file = folder / name
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"Missing or unsafe artifact {name}")
        client.log_artifact(rid, str(file))
    client.set_tag(rid, "study_artifacts", "v1")


def mirror(client: Any, history: list[Row], root: Path | None = None) -> tuple[str, dict[str, str]]:
    from mlflow.entities import Metric, Param, RunTag

    name = "SAE Steering"
    experiment = client.get_experiment_by_name(name)
    if experiment:
        exp = experiment.experiment_id
    elif root is not None:
        location = artifacts_dir(root).resolve() / "sae-steering"
        exp = client.create_experiment(name, artifact_location=str(location))
    else:
        exp = client.create_experiment(name)
    existing = {}
    token = None
    while True:
        page = client.search_runs([exp], max_results=500, page_token=token)
        existing.update({r.data.tags.get("journal_id"): r for r in page})
        token = page.token
        if not token:
            break
    links = {}
    for row in reversed(history):
        key = row["id"]
        cfg = row["config"]
        prior = existing.get(key)
        if prior is None:
            label = " ".join(
                str(cfg[k])
                for k in ("method", "variant", "layer", "position", "k", "alpha", "n_train")
                if k in cfg
            )
            prior = client.create_run(
                exp,
                start_time=millis(row["started"]),
                run_name=f"{row['name']} {label} · {key[:6]}",
                tags={
                    "journal_id": key,
                    "kind": row["kind"],
                    "git_dirty": str(row["dirty"]),
                    "mlflow.source.git.commit": row["revision"] or "unknown",
                },
            )
        rid = links[key] = prior.info.run_id
        if root is not None:
            study_artifacts(client, root, row, prior)
        params = [Param(k, str(v)) for k, v in cfg.items() if k not in prior.data.params]
        if prior.info.status == STATES[row["status"]] != "RUNNING":
            if params:
                client.log_batch(rid, params=params)
            continue
        previous = int(prior.data.tags.get("journal_step", "-1"))
        # Step IDs are unique, but the journal permits out-of-order inserts.
        count = int(prior.data.tags.get("journal_step_count", "0"))
        if sum(s["step"] <= previous for s in row["steps"]) != count:
            # Exact metric replays are idempotent in the local SQLite store.
            previous = -1
        pending = [
            Metric(k, float(v), millis(s["recorded"]), s["step"])
            for s in row["steps"]
            if s["step"] > previous
            for k, v in metrics(s["metrics"]).items()
        ]
        for batch in batched(pending, 900):
            client.log_batch(rid, metrics=list(batch))
        tags = [
            RunTag("journal_status", row["status"]),
            RunTag("journal_step_count", str(len(row["steps"]))),
        ]
        if row["steps"]:
            tags.append(RunTag("journal_step", str(row["steps"][-1]["step"])))
        client.log_batch(rid, params=params, tags=tags)
        if row["status"] != "running":
            end = row["finished"] or (row["steps"] or [{}])[-1].get("recorded", row["started"])
            client.set_terminated(rid, STATES[row["status"]], millis(end))
    return exp, links
