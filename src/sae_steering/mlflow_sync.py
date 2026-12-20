"""Idempotent MLflow SQLite mirror of experiment metrics."""

from datetime import datetime
from itertools import batched
from typing import Any

from .dashboard import Row, metrics

STATES = {
    "completed": "FINISHED",
    "failed": "FAILED",
    "interrupted": "KILLED",
    "running": "RUNNING",
}


def millis(iso: str) -> int:
    return round(datetime.fromisoformat(iso).timestamp() * 1000)


def mirror(client: Any, history: list[Row]) -> tuple[str, dict[str, str]]:
    from mlflow.entities import Metric, Param, RunTag

    name = "SAE Steering"
    experiment = client.get_experiment_by_name(name)
    exp = experiment.experiment_id if experiment else client.create_experiment(name)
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
                for k in ("method", "variant", "layer", "position", "k", "alpha")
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
        if prior.info.status == STATES[row["status"]] != "RUNNING":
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
        params = [Param(k, str(v)) for k, v in cfg.items() if k not in prior.data.params]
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
