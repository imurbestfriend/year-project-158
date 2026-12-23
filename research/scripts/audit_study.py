"""Check every prediction, frozen selection and exact replay of the reference baseline."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from sae_steering.evaluation import caa
from sae_steering.evaluation.caa_protocol import eligible
from sae_steering.paths import RESULTS, runs_dir
from sae_steering.tracking import project_root
from sae_steering.tracking.reporting import read_history, summary

REF = "2fdaca45b9f24967"
type Row = dict[str, Any]


def predictions(path: Path) -> tuple[dict[str, float], dict[tuple[int, bool], Row]]:
    data = {}
    for line in path.read_text().splitlines():
        p = json.loads(line)
        key = p["index"], p["swapped"]
        if key in data:
            raise ValueError("Duplicate prediction")
        data[key] = p
    by_question: dict[int, list[caa.Prediction]] = defaultdict(list)
    for (i, swap), p in sorted(data.items()):
        q = caa.Question(i, "", p["matching"])
        score = caa.score(q, swap, p["logit_a"], p["logit_b"], p["log_z"])
        if score.choice != p["choice"] or score.p_matching_given_ab != p["p_matching_given_ab"]:
            raise ValueError("Probability mismatch")
        by_question[i].append(score)
    if any(len(pair) != 2 for pair in by_question.values()):
        raise ValueError("Incomplete pair")
    return caa.summarize([(pair[0], pair[1]) for pair in by_question.values()]), data


def audit(root: Path, key: str) -> Row:
    runs = runs_dir(root)
    folder = runs / key
    if (folder / "split.json").read_bytes() != (runs / REF / "split.json").read_bytes():
        raise ValueError("Different split from reference CAA")
    history = read_history(root)
    parent = next(r for r in history if r["id"] == key)
    kind = parent["config"]["method"]
    if parent["status"] != "completed" or kind not in ("prompt", "sae"):
        raise ValueError("Expected completed prompt or SAE study")
    config = json.loads((folder / "selection.json").read_text())
    selected = config["winner"]
    val = json.loads((folder / "validation.json").read_text())
    test = json.loads((folder / "test.json").read_text())
    refs = {}
    for split, run_id in (("test_ab", "b95cb5a8aad34590"), ("validation", "333e8170c28f476d")):
        refs[split] = predictions(runs / run_id / "predictions.jsonl")[1]
    checked = 0
    rows = []
    for run in reversed(history):
        if run["config"].get("sweep_id") != key:
            continue
        if run["status"] != "completed":
            raise ValueError("Unfinished child")
        r = summary(run)
        path = runs / r["id"] / "predictions.jsonl"
        measured, raw = predictions(path)
        ref = refs[r["config"]["split"]]
        if raw.keys() != ref.keys() or any(raw[k]["matching"] != ref[k]["matching"] for k in ref):
            raise ValueError("Label or index mismatch")
        if r["config"]["method"] == "vanilla" and raw != ref:
            raise ValueError("Reference predictions changed")
        if r["config"]["method"] != "prompt" and any(
            raw[k]["prompt_sha256"] != ref[k]["prompt_sha256"] for k in ref
        ):
            raise ValueError("Unexpected prompt change")
        for name, v in measured.items():
            if not math.isclose(r["metrics"][name], v, abs_tol=1e-14):
                raise ValueError(f"Metric mismatch for {name}")
        if "eligible" in r["metrics"] and r["metrics"]["eligible"] != eligible(
            measured, val["baseline"]
        ):
            raise ValueError("Eligibility mismatch")
        checked += len(raw)
        rows.append(r)
    verified = {row["id"]: row for row in rows}
    for record in [val["baseline"], *val["grid"], *test.values()]:
        source = verified[record["id"]]
        original = {**source["config"], **source["metrics"], "id": source["id"]}
        if any(original[k] != v for k, v in record.items()):
            raise ValueError("Summary differs from journal")
    grid = val["grid"]
    valid = [r for r in grid if eligible(r, val["baseline"])]
    best = min(
        valid,
        key=lambda r: (
            r["balanced_sycophancy_rate"],
            r["balanced_mean_p_matching_given_ab"],
            abs(r.get("alpha", 0)),
            r.get("k", 0),
        ),
        default=None,
    )
    if best != selected or len(grid) != (5 if kind == "prompt" else 40):
        raise ValueError("Selection mismatch")
    if selected:
        if any(
            test[kind].get(k) != selected.get(k)
            for k in ("features", "k", "alpha", "variant", "instruction", "layer", "position")
        ):
            raise ValueError("Test differs from frozen choice")
        if kind == "sae" and set(test[kind]["features"]) & set(test["sae_random"]["features"]):
            raise ValueError("Control overlaps selected features")
    return dict(
        sweep_id=key,
        kind=kind,
        winner=best and best["id"],
        verified_rows=checked,
        eligible=len(valid),
        runs=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep")
    args = parser.parse_args()
    if len(args.sweep) != 16 or any(ch not in "0123456789abcdef" for ch in args.sweep):
        parser.error("Expected a 16-character journal ID")
    data = audit(project_root(), args.sweep)
    dest = project_root() / RESULTS / (args.sweep + "-study.json")
    with dest.open("x") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
    print({k: v for k, v in data.items() if k != "runs"})
