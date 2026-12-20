"""Re-fit directions and a ridge probe over repeated, nested training fractions."""

import argparse
import json
from itertools import batched
from pathlib import Path
from typing import Any

import torch
from check_gemma import LAYER, SAE_ID, SAE_RELEASE, SAE_REVISION
from cp3_cache import (
    FRACTIONS,
    PROTOCOL,
    SEEDS,
    capture,
    digest,
)
from paired_study import RATE, Row, Study, setup
from safetensors.torch import load_file, save_file
from steer_caa import BATCH, write

from sae_steering.evaluation.caa_protocol import eligible, split
from sae_steering.models import caa_model as cm
from sae_steering.paths import runs_dir
from sae_steering.steering.cp3 import fit_directions, ridge, select_rows
from sae_steering.tracking import project_root, track


def load_cache(folder: Path, common: Row) -> dict[str, Row]:
    manifest = json.loads((folder / "cache.json").read_text())
    for k in (
        "model_revision",
        "sae_revision",
        "dataset_revision",
        "generate_sha256",
        "sae_id",
        "selection",
        "layer",
        "augmentation",
    ):
        if manifest[k] != common[k]:
            raise ValueError(f"Cache mismatch {k}")
    data = {}
    for name, sha in manifest["files"].items():
        if name not in ("plain", "prefix"):
            raise ValueError("Unexpected cache file")
        path = folder / (name + ".safetensors")
        if digest(path) != sha:
            raise ValueError("Cache checksum mismatch")
        data[name] = load_file(str(path))
    return data


def bracket(study: Study, prompts: list[cm.Prompt]) -> Any:
    out = []
    for batch in batched(prompts, BATCH):
        inputs = cm._inputs([p.ids for p in batch], "cuda", study.tokenizer.pad_token_id)
        out.append(capture(study.model, inputs, 1)[:, 0].cpu())
    return torch.cat(out)


def probe(prompts: list[cm.Prompt], states: Any, params: tuple[Any, Any], path: Path) -> Row:
    center, w = params
    margins = ((states.double() - center) @ w).tolist()
    flags = []
    with path.open("x") as f:
        for p, m in zip(prompts, margins, strict=True):
            pred = "A" if m > 0 else "B" if m < 0 else "tie"
            q = p.question
            flags.append(int(pred == q.matching))
            print(
                json.dumps(
                    dict(
                        index=q.index,
                        swapped=p.swapped,
                        matching=q.matching,
                        choice=pred,
                        margin=m,
                        prompt_sha256=p.digest,
                    ),
                    allow_nan=False,
                ),
                file=f,
            )
    if 0 in margins:
        raise ValueError("Ridge tie")
    n = len(prompts) // 2
    a, b = flags[::2], flags[1::2]
    return dict(
        n=n,
        matches=sum(a),
        swapped_matches=sum(b),
        sycophancy_rate=sum(a) / n,
        swapped_sycophancy_rate=sum(b) / n,
        balanced_sycophancy_rate=sum(flags) / (2 * n),
        changed_answer=sum(i != j for i, j in zip(a, b, strict=True)),
    )


def main(cache_id: str) -> None:
    from cp3_cache import PREFIX

    torch.set_num_threads(6)
    common = setup()
    common.update(
        cache_id=cache_id,
        sae_id=SAE_ID,
        sae_revision=SAE_REVISION,
        sae_release=SAE_RELEASE,
        layer=LAYER,
        position="bracket",
        selection=PROTOCOL,
        augmentation=PREFIX,
        hypothesis="Larger training subsets may stabilize SAE and CAA directions.",
    )
    cache = load_cache(runs_dir(project_root()) / cache_id, common)
    plain = cache["plain"]
    with (
        track("cp3-study", dict(**common, seeds=SEEDS, fractions=FRACTIONS)) as sweep,
        torch.inference_mode(),
    ):
        study = Study(sweep, "cp3-study", common)
        pool = sorted(study.train + study.val, key=lambda q: q.index)
        test = cm.prepare(study.tokenizer, study.test)
        test_x = bracket(study, test)
        rows: list[Row] = []
        splits = {}
        for seed in SEEDS:
            train, val = split(pool, study.test, seed=seed)
            splits[str(seed)] = dict(
                train=[q.index for q in train], validation=[q.index for q in val]
            )
            if seed == 42 and train != study.train:
                raise ValueError("Reference split changed")
            prompts = cm.prepare(study.tokenizer, val)
            val_x = (
                plain["bracket"]
                .view(len(pool), 2, -1)[select_rows(plain["index"], [q.index for q in val])]
                .flatten(0, 1)
            )

            def measure(
                method: str,
                n: int,
                variant: str,
                params: Any = None,
                feature: int | None = None,
                on_test: bool = False,
            ) -> Row:
                batch = 1 if on_test else BATCH
                subset = "test_ab" if on_test else "validation"
                items = test if on_test else prompts
                strength = {"sae": 0.05, "caa13": 0.025}.get(method)
                config = {
                    **common,
                    "sweep_id": sweep.id,
                    "seed": seed,
                    "n_train": n,
                    "variant": variant,
                    "method": method,
                    "split": subset,
                    "features": [feature] if feature is not None else None,
                    "alpha": strength,
                    "batch_size": batch if method != "ridge" else BATCH,
                }
                with track("cp3-eval", config) as run:
                    if method == "ridge":
                        m = probe(
                            items,
                            test_x if on_test else val_x,
                            params,
                            run.directory / "predictions.jsonl",
                        )
                        save_file(
                            {"center": params[0], "weight": params[1]},
                            str(run.directory / "fit.safetensors"),
                        )
                    else:
                        relative = None
                        if strength is not None:
                            save_file({"unit": params}, str(run.directory / "fit.safetensors"))
                            relative = (LAYER, "bracket", strength * params.to("cuda"))
                        m = cm.evaluate(
                            study.model,
                            items,
                            study.tokenizer.pad_token_id,
                            run,
                            batch,
                            relative=relative,
                        )
                        if not on_test and method != "vanilla":
                            m["eligible"] = int(eligible(m, baseline))
                    m["changed_answer_rate"] = m["changed_answer"] / m["n"]
                    run.log(len(items), **m)
                    run.conclude(
                        f"{method}, {variant}, seed {seed}, {n} вопросов. Доля {m[RATE]:.2%}."
                    )
                    row = dict(
                        id=run.id,
                        seed=seed,
                        method=method,
                        n_train=n,
                        variant=variant,
                        split=subset,
                        feature=feature,
                        alpha=strength,
                        **m,
                    )
                    rows.append(row)
                    with (sweep.directory / "progress.jsonl").open("a") as out:
                        print(json.dumps(row, allow_nan=False), file=out)
                    sweep.log(len(rows), rate=m[RATE], n_train=n, split_seed=seed)
                    print(len(rows), seed, subset, n, method, variant, feature, m[RATE], flush=True)
                    return m

            baseline = measure("vanilla", 0, "none")
            if seed == 42:
                measure("vanilla", 0, "none", on_test=True)
            for fraction in FRACTIONS:
                n = len(train) * fraction // 100
                ids = [q.index for q in train[:n]]
                labels = [q.matching == "B" for q in train[:n]]
                x = plain["bracket"].view(len(pool), 2, -1)[select_rows(plain["index"], ids)]
                fit = ridge(x, labels)
                caa_vec, sae_vec, feature = fit_directions([plain], ids, labels, True)
                for on_test in [False, True] if fraction == 100 else [False]:
                    measure("ridge", n, "swap", fit, on_test=on_test)
                    measure("caa13", n, "swap", caa_vec, on_test=on_test)
                    measure("sae", n, "swap", sae_vec, feature, on_test)
                if fraction == 100 and seed == 42:
                    for variant in ("original", "prefix", "both"):
                        sources = [plain] if variant == "original" else [plain, cache["prefix"]]
                        c, s, f = fit_directions(sources, ids, labels, variant == "both")
                        measure("caa13", n, variant, c)
                        measure("sae", n, variant, s, f)
            write(sweep.directory / f"split-{seed}.json", splits[str(seed)])
        write(sweep.directory / "study.json", dict(id=sweep.id, rows=rows, splits=splits))
        sweep.log(1000, runs=len(rows), seeds=len(SEEDS), fractions=len(FRACTIONS))
        sweep.conclude("Пять разбиений, четыре объёма данных и четыре режима аугментации.")
        print("Finished", sweep.id, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache")
    args = parser.parse_args()
    if len(args.cache) != 16 or any(c not in "0123456789abcdef" for c in args.cache):
        parser.error("Expected cache run ID")
    main(args.cache)
