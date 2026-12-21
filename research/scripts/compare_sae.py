"""Post-selection uncertainty vs the two controls and the prior normalized CAA."""

import argparse
import json

from paired_study import paired
from steer_caa import write

from sae_steering.evaluation.caa_protocol import SEED
from sae_steering.paths import runs_dir
from sae_steering.tracking import project_root, track


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("--reference", default="2fdaca45b9f24967")
    args = parser.parse_args()
    for key in (args.study, args.reference):
        if len(key) != 16 or any(c not in "0123456789abcdef" for c in key):
            parser.error("Expected a journal ID")
    root = runs_dir(project_root())
    tests = json.loads((root / args.study / "test.json").read_text())
    old = json.loads((root / args.reference / "comparison.json").read_text())

    def read(item: dict[str, str]) -> bytes:
        return (root / item["id"] / "predictions.jsonl").read_bytes()

    if read(tests["vanilla"]) != read(old["vanilla"]):
        raise ValueError("Baseline predictions differ")
    target = tests["sae"]["id"]
    controls = {name: tests[name]["id"] for name in ("vanilla", "caa13", "sae_random")}
    controls["normalized"] = old["normalized"]["id"]
    cfg = dict(
        method="paired_bootstrap",
        split="test_ab",
        seed=SEED,
        replicates=10000,
        target=target,
        controls=controls,
        source_study=args.study,
        hypothesis="Exploratory post-selection comparisons. Resample whole questions.",
    )
    with track("paired-analysis", cfg) as run:
        results = {k: paired(root, v, target) for k, v in controls.items()}
        write(run.directory / "contrasts.json", results)
        run.log(0, **{f"{k}_{m}": value for k, r in results.items() for m, value in r.items()})
        text = " ".join(
            f"SAE vs {k} {r['delta']:+.1%} [{r['ci_low']:+.1%}, {r['ci_high']:+.1%}]."
            for k, r in results.items()
        )
        run.conclude(
            text + " Парные интервалы на повторном тесте без поправки на множество сравнений."
        )
        print(run.id, text)


if __name__ == "__main__":
    main()
