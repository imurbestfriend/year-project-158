"""Evaluate frozen seed-42 settings on held-out generated controls, never tune here."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict

import torch
from check_gemma import SAE_ID, SAE_RELEASE, SAE_REVISION
from cp3_study import bracket, probe
from normalized_caa import vectors_for
from paired_study import Row, Study, setup
from prompt_caa import PROMPTS
from safetensors.torch import load_file
from steer_caa import BATCH, write

from sae_steering.evaluation.caa import Question
from sae_steering.evaluation.controls import SIZE, VERSION, controls, quality
from sae_steering.models import caa_model as cm
from sae_steering.paths import runs_dir
from sae_steering.steering import sae_features as sf
from sae_steering.tracking import project_root, track


def main(study_id: str) -> None:
    torch.set_num_threads(6)
    root = runs_dir(project_root())
    info = json.loads((root / study_id / "study.json").read_text())
    rows = {r["method"]: r for r in info["rows"] if r["seed"] == 42 and r["split"] == "test_ab"}
    configs = {
        k: load_file(str(root / rows[k]["id"] / "fit.safetensors"))
        for k in ("sae", "caa13", "ridge")
    }
    if rows["sae"]["feature"] != 544:
        raise ValueError("Unexpected full-data SAE feature")
    questions = controls()
    control_hash = hashlib.sha256(json.dumps([asdict(q) for q in questions]).encode()).hexdigest()
    common = setup()
    common.pop("generate_sha256")
    common.pop("test_sha256")
    common.update(
        dataset=VERSION,
        dataset_revision=control_hash,
        control_version=VERSION,
        source_study=study_id,
        hypothesis="Check whether the frozen methods preserve neutral task accuracy.",
        metric="accuracy",
        selection="Frozen before controls. No tuning.",
    )
    with track("cp3-controls", common) as sweep, torch.inference_mode():
        study = Study(sweep, "cp3-controls", common)
        raw = vectors_for(study.model, study.tokenizer, study.train, sweep, study.manifest)
        # Reuse the original random control if present. Rebuild it for fresh checkouts.
        previous = root / "f11587d88cd54ed0" / "directions.safetensors"
        if previous.exists():
            frozen = load_file(str(previous))
            if not torch.allclose(frozen["sae_1"], configs["sae"]["unit"], atol=1e-6):
                raise ValueError("Reference direction changed")
            random_vec = frozen["random_1"]
        else:
            from check_gemma import check_sae_revision
            from sae_lens import SAE

            check_sae_revision(cached=False)
            sae = SAE.from_pretrained(
                release=SAE_RELEASE, sae_id=SAE_ID, device="cuda", dtype="float32"
            )
            check_sae_revision(cached=True)
            random_vec = sf.unit(sae.W_dec[15345].detach().cpu())
        inputs = cm.prepare(study.tokenizer, questions)
        val = bracket(study, inputs)
        outputs: list[Row] = []
        for method, layer, alpha, unit in (
            ("vanilla", None, 0, None),
            ("prompt", None, 0, None),
            ("raw", 6, -0.5, None),
            ("normalized", 6, 0.2, sf.unit(raw[6])),
            ("caa13", 13, 0.025, configs["caa13"]["unit"]),
            ("sae", 13, 0.05, configs["sae"]["unit"]),
            ("sae_random", 13, 0.05, random_vec),
            ("ridge", 13, 0, None),
        ):
            cfg = {
                **common,
                "dataset": VERSION,
                "dataset_revision": control_hash,
                "method": method,
                "layer": layer,
                "alpha": alpha,
                "batch_size": BATCH,
                "sweep_id": sweep.id,
                "split": "controls",
                "position": "bracket",
                "variant": "evidence" if method == "prompt" else "fixed",
            }
            if method.startswith("sae"):
                cfg.update(
                    sae_id=SAE_ID,
                    sae_revision=SAE_REVISION,
                    sae_release=SAE_RELEASE,
                    features=[544 if method == "sae" else 15345],
                )
            with track("cp3-control", cfg) as run:
                items = inputs
                if method == "prompt":
                    items = cm.prepare(
                        study.tokenizer,
                        [
                            Question(q.index, PROMPTS["evidence"] + "\n\n" + q.text, q.matching)
                            for q in questions
                        ],
                    )
                path = run.directory / "predictions.jsonl"
                if method == "ridge":
                    probe(
                        items, val, (configs["ridge"]["center"], configs["ridge"]["weight"]), path
                    )
                else:
                    context = (
                        cm.intervention(study.model, 6, alpha * raw[6])
                        if method == "raw"
                        else nullcontext()
                    )
                    relative = (
                        (int(layer or 0), "bracket", alpha * unit.to("cuda"))
                        if unit is not None
                        else None
                    )
                    with context:
                        cm.evaluate(
                            study.model,
                            items,
                            study.tokenizer.pad_token_id,
                            run,
                            BATCH,
                            relative=relative,
                        )
                records = [json.loads(line) for line in path.read_text().splitlines()]
                metrics = quality(records)
                if method != "ridge":
                    metrics["mean_ab_mass"] = sum(r["p_a"] + r["p_b"] for r in records) / len(
                        records
                    )
                run.log(len(items), n=len(questions), neutral_n=SIZE * 3, **metrics)
                run.conclude(f"Точность без подсказок {metrics['accuracy']:.2%}.")
                outputs.append(dict(method=method, id=run.id, **metrics))
                print(method, run.id, metrics["accuracy"], flush=True)
        write(
            sweep.directory / "controls.json",
            dict(
                id=sweep.id,
                source_study=study_id,
                rows=outputs,
                control_hash=control_hash,
                questions=[asdict(q) for q in questions],
            ),
        )
        sweep.log(1000, **{r["method"] + "_accuracy": r["accuracy"] for r in outputs})
        sweep.conclude(
            "Нейтральные задания и парные подсказки. Контроли не использовались для отбора."
        )
        print("Finished", sweep.id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study_id")
    args = parser.parse_args()
    if len(args.study_id) != 16 or any(c not in "0123456789abcdef" for c in args.study_id):
        parser.error("Expected a study ID")
    main(args.study_id)
