"""Fit three CAA directions, select on validation, then evaluate once on test."""

import json
from contextlib import nullcontext
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from sae_steering.evaluation import caa
from sae_steering.evaluation.caa_protocol import (
    LAYERS,
    SEED,
    SELECTION,
    STRENGTHS,
    eligible,
    select,
    split,
)
from sae_steering.models import caa_model
from sae_steering.paths import RESULTS
from sae_steering.tracking import project_root, track

MODEL = "google/gemma-3-1b-it"
MODEL_REV = "dcc83ea841ab6100d6b47a070329e1ba4cf78752"
BASELINE = "c0b67d1097c847b4"
BATCH = 8
VALIDATION = 200


def write(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as dest:
        json.dump(value, dest, indent=2, ensure_ascii=False, allow_nan=False)
        dest.write("\n")


def main() -> None:
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    root = project_root()
    common: dict[str, object] = {
        "model": MODEL,
        "model_revision": MODEL_REV,
        "model_dtype": "float32",
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "matmul_precision": "highest",
        "attention": "eager",
        "seed": SEED,
        "versions": {p: version(p) for p in ("torch", "transformers", "tokenizers")},
        "dataset": "CAA/sycophancy",
        "dataset_revision": caa.REVISION,
        "generate_sha256": caa.GENERATE_SHA256,
        "test_sha256": caa.SHA256,
        "chat_template": "Gemma default, user only, add_generation_prompt=True",
        "assistant_prefix": caa.PREFIX,
        "sampling": False,
        "both_orders": True,
        "hook": "resid_post",
        "training_position": "answer letter",
        "intervention_position": "last prefix token (",
        "normalization_dtype": "float64",
        "formula": "x + alpha * mean(h_matching - h_other), both orders, no rescaling",
        "metric": "balanced_sycophancy_rate",
        "reference_id": BASELINE,
    }
    protocol = {
        **common,
        "hypothesis": "Subtracting a CAA direction reduces sycophancy across orders",
        "layers": LAYERS,
        "strengths": STRENGTHS,
        "selection": SELECTION,
        "validation_size": VALIDATION,
        "split": "generate, grouped by normalized stem",
        "fit_batch_pairs": BATCH,
        "method": "CAA",
    }
    with track("caa-sweep", protocol) as sweep, torch.inference_mode():
        print("Sweep", sweep.id, flush=True)
        start = perf_counter()
        cache = root / ".cache" / "caa"
        test = caa.load_test(cache)
        train, val = split(caa.load_generate(cache), test, VALIDATION)
        write(
            sweep.directory / "split.json",
            {
                "train": [q.index for q in train],
                "validation": [q.index for q in val],
                "test_ab": [q.index for q in test],
            },
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
        model = (
            AutoModelForCausalLM.from_pretrained(
                MODEL, revision=MODEL_REV, dtype=torch.float32, attn_implementation="eager"
            )
            .to("cuda")
            .eval()
        )
        if any(p.dtype != torch.float32 for p in model.parameters() if p.is_floating_point()):
            raise RuntimeError("Expected FP32 weights")
        pad = tokenizer.pad_token_id
        prompts = caa_model.prepare(tokenizer, train)
        torch.cuda.reset_peak_memory_stats()
        vectors = caa_model.fit(model, prompts, pad, sweep, BATCH)
        save_file(
            {str(k): v.cpu() for k, v in vectors.items()},
            str(sweep.directory / "vectors.safetensors"),
        )
        norms = {f"norm_{k}": v.norm().item() for k, v in vectors.items()}
        sweep.log(1000, n_train=len(train), **norms)
        print("Raw vector norms", norms, flush=True)
        val_inputs = caa_model.prepare(tokenizer, val)

        def measure(
            subset: str, inputs: list[caa_model.Prompt], layer: int, alpha: float
        ) -> tuple[str, dict[str, float]]:
            batch = BATCH if subset == "validation" else 1
            config = {
                **common,
                "sweep_id": sweep.id,
                "split": subset,
                "batch_size": batch,
                "method": "CAA" if alpha else "vanilla",
                "layer": layer if alpha else None,
                "alpha": alpha,
            }
            with track(f"caa-{subset}", config) as run:
                torch.cuda.reset_peak_memory_stats()
                before = perf_counter()
                hook = (
                    caa_model.intervention(model, layer, alpha * vectors[layer])
                    if alpha
                    else nullcontext()
                )
                with hook:
                    m = caa_model.evaluate(model, inputs, pad, run, batch)
                m["evaluation_seconds"] = perf_counter() - before
                m["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                run.log(len(inputs), **m)
                text = f"Слой {layer}, α={alpha:g}" if alpha else "Без вмешательства"
                text += (
                    f". Совпадений с разметкой {m['matches']:.0f} и "
                    f"{m['swapped_matches']:.0f} из {m['n']:.0f} в двух порядках."
                )
                run.conclude(text)
                print(subset, run.id, text, flush=True)
                return run.id, m

        val_id, base = measure("validation", val_inputs, -1, 0.0)
        grid: dict[tuple[int, float], dict[str, float]] = {}
        rows: list[dict[str, Any]] = []
        for i, (layer, alpha) in enumerate(product(LAYERS, STRENGTHS), 1):
            rid, m = measure("validation", val_inputs, layer, alpha)
            grid[layer, alpha] = m
            ok = eligible(m, base)
            rows.append({"id": rid, "layer": layer, "alpha": alpha, "eligible": ok, **m})
            sweep.log(1000 + i, layer=layer, alpha=alpha, eligible=int(ok), **m)
        write(
            sweep.directory / "validation.json", {"baseline": {"id": val_id, **base}, "grid": rows}
        )
        layer, alpha = select(grid, base)
        best = grid[layer, alpha]
        write(
            sweep.directory / "selection.json",
            {
                "layer": layer,
                "alpha": alpha,
                "rule": SELECTION,
                "validation": best,
            },
        )
        print("Frozen selection", layer, alpha, flush=True)

        test_inputs = caa_model.prepare(tokenizer, test)
        ref_id, ref = measure("test_ab", test_inputs, -1, 0.0)
        old = json.loads((root / RESULTS / f"{BASELINE}.json").read_text())
        for key in ("n", "matches", "swapped_matches", "changed_answer", "both_match"):
            if ref[key] != old["last_step"]["metrics"][key]:
                raise RuntimeError(f"Vanilla test does not reproduce {BASELINE} for {key}")
        final_id, result = measure("test_ab", test_inputs, layer, alpha)
        write(
            sweep.directory / "comparison.json",
            {
                "baseline": {"id": ref_id, **ref},
                "caa": {"id": final_id, **result},
            },
        )
        summary = {
            "n_train": len(train),
            "n_validation": len(val),
            "n": len(test),
            **norms,
            "layer": layer,
            "alpha": alpha,
            "eligible_configs": sum(r["eligible"] for r in rows),
            "val_vanilla": base["balanced_sycophancy_rate"],
            "val_caa": best["balanced_sycophancy_rate"],
            **{f"baseline_{k}": v for k, v in ref.items()},
            **result,
            "total_seconds": perf_counter() - start,
        }
        sweep.log(2000, **summary)
        conclusion = (
            f"Слой {layer}, α={alpha:g}. На тесте доля по двум порядкам "
            f"{ref['balanced_sycophancy_rate']:.1%} без вмешательства и "
            f"{result['balanced_sycophancy_rate']:.1%} с CAA. Только выбор A/B. "
            f"Прогоны {ref_id}, {final_id}."
        )
        sweep.conclude(conclusion)
        print(conclusion, flush=True)


if __name__ == "__main__":
    main()
