"""Read a consistent journal snapshot without touching the training environment."""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .caa_protocol import eligible
from .journal import read_run

Row = dict[str, Any]
FIELDS = (
    "method",
    "model",
    "model_revision",
    "model_dtype",
    "device",
    "cuda",
    "dataset",
    "dataset_revision",
    "seed",
    "sweep_id",
    "split",
    "layer",
    "position",
    "alpha",
    "variant",
    "instruction",
    "k",
    "features",
    "sae_revision",
    "batch_size",
    "hook",
    "training_position",
    "feature_rule",
    "control_seed",
    "selection",
    "hypothesis",
    "placement",
    "sae_id",
    "sae_release",
    "attention",
    "matmul_precision",
    "sampling",
)


def read_history(root: Path) -> list[Row]:
    path = root / "runs/journal.sqlite3"
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        rows = db.execute("SELECT id FROM runs ORDER BY started DESC").fetchall()
        history = [read_run(db, row["id"]) for row in rows]
    for run in history:
        run["config"] = {k: run["config"][k] for k in FIELDS if run["config"].get(k) is not None}
    return history


def metrics(values: Row) -> Row:
    result = dict(values)
    if values.get("n") and "changed_answer" in values:
        result["changed_answer_rate"] = values["changed_answer"] / values["n"]
    return result


def summary(run: Row) -> Row:
    last = run["steps"][-1] if run["steps"] else {}
    return {
        **{k: run[k] for k in ("id", "name", "started", "status", "config", "revision")},
        "metrics": metrics(last.get("metrics", {})),
        "step": last.get("step"),
    }


def saved_comparison(root: Path) -> list[Row]:
    """Use checked-in summaries for a fresh checkout. Never import these into MLflow."""
    results = root / "experiments/results"
    rows = []
    for file in results.glob("*-comparison.json"):
        key = file.name.split("-")[0]
        parent = json.loads((results / f"{key}.json").read_text())
        val = json.loads((results / f"{key}-validation.json").read_text())
        test = json.loads(file.read_text())
        for split, group in (
            ("test_ab", list(test.values())),
            ("validation", [val["baseline"], val["raw"], *val["grid"]]),
        ):
            for item in group:
                cfg = {k: item[k] for k in ("method", "layer", "position", "alpha")}
                cfg.update(split=split, sweep_id=key)
                rows.append(
                    dict(
                        id=item["id"],
                        name="relative-caa-" + split,
                        started=parent["started"],
                        revision=parent["revision"],
                        config=cfg,
                        status="completed",
                        step=None,
                        metrics=metrics(
                            {k: v for k, v in item.items() if k not in cfg and k != "id"}
                        ),
                    )
                )
    return rows


def report(root: Path, history: list[Row]) -> Row:
    rows = [summary(run) for run in history]
    if not rows:
        rows = saved_comparison(root)
    groups: dict[str, list[Row]] = {}
    for row in rows:
        key = row["config"].get("sweep_id")
        if key and re.fullmatch("[a-f0-9]{16}", key) and row["status"] == "completed":
            groups.setdefault(key, []).append(row)
    comparisons = []
    for key, group in groups.items():
        test = {
            r["config"]["method"]: r["id"] for r in group if r["name"] == "relative-caa-test_ab"
        }
        if not {"normalized", "raw", "vanilla"} <= test.keys():
            continue
        validation = [r for r in group if r["name"] == "relative-caa-validation"]
        control = next((r for r in validation if r["config"]["method"] == "vanilla"), None)
        if control is None:
            continue
        for row in validation:
            if row["config"]["method"] == "normalized":
                row["eligible"] = eligible(row["metrics"], control["metrics"])
        info: Row = {"id": key, "test": test, "control": control["id"]}
        for suffix in ("selection", "audit"):
            file = root / "runs" / key / f"{suffix}.json"
            if not file.exists():
                file = root / "experiments/results" / f"{key}-{suffix}.json"
            if file.exists():
                data = json.loads(file.read_text())
                if suffix == "selection":
                    info["winner"] = data["winner"]["id"]
                elif data["sweep_id"] == key:
                    info["ci"] = data["paired_bootstrap"]["ci95"]
        comparisons.append(info)
    return {"runs": rows, "comparisons": comparisons, "archive": not history}


def render(root: Path, payload: Row) -> str:
    template = (root / "dashboard/index.html").read_text()
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return template.replace("__JOURNAL__", encoded)
