"""Read a consistent journal snapshot without touching the training environment."""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from ..evaluation.caa_protocol import eligible
from ..paths import RESULTS, runs_dir, tracking_root
from .cli import read_run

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
    "k",
    "features",
    "sae_revision",
    "batch_size",
    "hook",
    "training_position",
    "feature_rule",
    "control_seed",
    "selection",
    "placement",
    "sae_id",
    "sae_release",
    "attention",
    "matmul_precision",
    "sampling",
)


def read_history(root: Path) -> list[Row]:
    path = runs_dir(root) / "journal.sqlite3"
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        rows = db.execute("SELECT id FROM runs ORDER BY started DESC").fetchall()
        history = [read_run(db, row["id"]) for row in rows]
    for run in history:
        fields: tuple[str, ...] = FIELDS
        if run["name"] == "cp3-eval":
            variant = run["config"]["variant"]
            run["config"].update(
                train_swap=variant in ("swap", "both"), train_prefix=variant in ("prefix", "both")
            )
            fields += ("train_swap", "train_prefix")
        if run["name"].startswith("cp3-"):
            fields += (
                "n_train",
                "seeds",
                "fractions",
                "cache_id",
                "hypothesis",
                "augmentation",
                "versions",
                "generate_sha256",
                "test_sha256",
                "probability_dtype",
                "source_study",
                "metric",
                "control_version",
                "sae_lens",
            )
        if run["name"] == "paired-analysis":
            fields += ("replicates", "target", "controls", "source_study", "hypothesis")
        if run["name"] in {
            f"{kind}-{part}"
            for kind in ("prompt", "sae")
            for part in ("sweep", "test_ab", "validation")
        }:
            fields += (
                "instruction",
                "hypothesis",
                "fit_batch_pairs",
                "sizes",
                "strengths",
                "versions",
                "caa13_alpha",
                "instructions",
                "generate_sha256",
                "test_sha256",
                "both_orders",
                "probability_dtype",
                "sampling",
                "assistant_prefix",
                "chat_template",
            )
        run["config"] = {k: run["config"][k] for k in fields if run["config"].get(k) is not None}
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
    results = root / RESULTS
    rows = []
    for study in results.glob("*-study.json"):
        rows.extend(json.loads(study.read_text())["runs"])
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


def study_groups(root: Path, groups: dict[str, list[Row]]) -> dict[str, Row]:
    """Most recent complete sweep for each method. Only combine identical controls."""
    studies: dict[str, Row] = {}
    for key, group in sorted(
        groups.items(), key=lambda item: max(r["started"] for r in item[1]), reverse=True
    ):
        for kind in ("prompt", "sae"):
            if kind in studies:
                continue
            val = [r for r in group if r["name"] == kind + "-validation"]
            if not val:
                continue
            control = next((r for r in val if r["config"]["method"] == "vanilla"), None)
            tests = {
                r["config"]["method"]: r["id"] for r in group if r["name"] == kind + "-test_ab"
            }
            required = {"vanilla", kind}
            if kind == "sae":
                required.update(("caa13", "sae_random"))
            if control is None or not required <= tests.keys():
                continue
            path = runs_dir(root) / key / "selection.json"
            archive = root / RESULTS / f"{key}-study.json"
            if path.exists():
                winner = json.loads(path.read_text())["winner"]["id"]
            elif archive.exists():
                winner = json.loads(archive.read_text())["winner"]
            else:
                continue
            candidates = [r for r in val if r["config"]["method"] == kind]
            if winner not in {r["id"] for r in candidates}:
                raise ValueError("Missing selected candidate")
            for row in candidates:
                row["eligible"] = bool(row["metrics"]["eligible"])
            studies[kind] = dict(
                id=key,
                control=control["id"],
                test=tests,
                winner=winner,
                candidates=[r["id"] for r in candidates],
            )
    return studies


def checkpoint(root: Path) -> list[Row]:
    """Summarize the published CP3 cohort, separate from the single-seed comparison."""
    path = root / RESULTS / "cp3-624673ca8ba44888.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    scores = {r["method"]: r for r in data["controls"]}
    summary = []
    for method in ("vanilla", "caa13", "sae", "ridge"):
        runs = [
            r
            for r in data["validation_and_test"]
            if r["split"] == "test_ab" and r["method"] == method
        ]
        values = [r["balanced_sycophancy_rate"] for r in runs]
        summary.append(
            dict(
                method=method,
                mean=fmean(values),
                sd=stdev(values) if len(values) > 1 else None,
                change=fmean(r["changed_answer_rate"] for r in runs),
                accuracy=scores[method]["accuracy"],
                control=scores[method]["id"],
            )
        )
    return summary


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
            file = runs_dir(root) / key / f"{suffix}.json"
            if not file.exists():
                file = root / RESULTS / f"{key}-{suffix}.json"
            if file.exists():
                data = json.loads(file.read_text())
                if suffix == "selection":
                    info["winner"] = data["winner"]["id"]
                elif data["sweep_id"] == key:
                    info["ci"] = data["paired_bootstrap"]["ci95"]
        comparisons.append(info)
    return {
        "runs": rows,
        "comparisons": comparisons,
        "archive": not history,
        "checkpoint": checkpoint(root),
        "studies": study_groups(root, groups),
    }


def snapshot(root: Path, output: Path) -> None:
    """Export a portable report without starting a server or overwriting a file."""
    encoded = json.dumps(report(root, read_history(root)), ensure_ascii=False, allow_nan=False)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    snapshot(tracking_root(), parser.parse_args().output)
