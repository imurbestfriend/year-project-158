"""Compare normalized CAA with the frozen raw CAA setting on the same Gemma split."""

import hashlib
import json
from contextlib import nullcontext
from importlib.metadata import version
from time import perf_counter
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from steer_caa import BATCH, MODEL, MODEL_REV, VALIDATION, write
from transformers import AutoModelForCausalLM, AutoTokenizer

from sae_steering.evaluation import caa
from sae_steering.evaluation.caa_protocol import LAYERS, SEED, eligible, split
from sae_steering.models import caa_model
from sae_steering.paths import runs_dir
from sae_steering.steering import normalized as norm
from sae_steering.tracking import Run, project_root, track

SOURCE = "0a12c8f921794e76"
SOURCE_SHA = "3119bb02ce3a1ea70f08cc29d9690bce962e90943c15ed5f1197a616fa536695"
OLD_RAW = (6, "bracket", -0.5)
CONTROL = (-1, "none", 0.0)


def vectors_for(
    model: Any,
    tokenizer: Any,
    train: list[caa.Question],
    sweep: Run,
    manifest: dict[str, list[int]],
) -> dict[int, Any]:
    source = runs_dir(project_root()) / SOURCE
    path = source / "vectors.safetensors"
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA:
            raise ValueError("Previous CAA vector file changed")
        if json.loads((source / "split.json").read_text()) != manifest:
            raise ValueError("Previous CAA split changed")
        raw = {int(k): v.to(model.device) for k, v in load_file(str(path)).items()}
    else:
        prompts = caa_model.prepare(tokenizer, train)
        raw = caa_model.fit(model, prompts, tokenizer.pad_token_id, sweep, BATCH)
    if set(raw) != set(LAYERS):
        raise ValueError("Missing layer")
    for v in raw.values():
        if (
            v.shape != (model.config.hidden_size,)
            or v.dtype != torch.float32
            or not torch.isfinite(v).all()
            or v.norm() == 0
        ):
            raise ValueError("Invalid CAA direction")
    return raw


def main() -> None:
    root = project_root()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    common: dict[str, Any] = {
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
        "probability_dtype": "float64",
        "metric": "balanced_sycophancy_rate",
        "source_sweep": SOURCE,
        "vector_source": SOURCE_SHA
        if (runs_dir(root) / SOURCE / "vectors.safetensors").exists()
        else "refit from generate/train",
    }
    protocol = {
        **common,
        "method": "normalized CAA",
        "formula": "h + alpha * ||h||_2 * v/||v||_2",
        "hypothesis": "Relative shifts at different positions may reduce sycophancy.",
        "layers": LAYERS,
        "positions": norm.POSITIONS,
        "strengths": norm.STRENGTHS,
        "selection": norm.RULE,
        "validation_size": VALIDATION,
        "fit_batch_pairs": BATCH,
        "split": "generate, grouped by normalized stem",
        "raw_control": OLD_RAW,
    }
    with track("relative-caa-sweep", protocol) as sweep, torch.inference_mode():
        start = perf_counter()
        print("Sweep", sweep.id, flush=True)
        cache = root / ".cache" / "caa"
        test = caa.load_test(cache)
        train, val = split(caa.load_generate(cache), test, VALIDATION)
        manifest = {
            k: [q.index for q in qs]
            for k, qs in (("train", train), ("validation", val), ("test_ab", test))
        }
        write(sweep.directory / "split.json", manifest)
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
        raw = vectors_for(model, tokenizer, train, sweep, manifest)
        unit = {k: v / v.norm() for k, v in raw.items()}
        save_file(
            {str(k): v.cpu() for k, v in unit.items()}, str(sweep.directory / "unit.safetensors")
        )
        sweep.log(
            1000, n_train=len(train), **{f"norm_{k}": v.norm().item() for k, v in raw.items()}
        )
        inputs = caa_model.prepare(tokenizer, val)
        norm.check_template(tokenizer, inputs)

        def measure(
            subset: str, prompts: list[caa_model.Prompt], method: str, key: norm.Setting
        ) -> dict[str, Any]:
            layer, position, alpha = key
            batch = BATCH if subset == "validation" else 1
            config = {
                **common,
                "sweep_id": sweep.id,
                "split": subset,
                "batch_size": batch,
                "method": method,
                "position": position,
                "alpha": alpha,
                "layer": None if layer < 0 else layer,
            }
            with track("relative-caa-" + subset, config) as run:
                before = perf_counter()
                torch.cuda.reset_peak_memory_stats()
                context = (
                    caa_model.intervention(model, layer, alpha * raw[layer])
                    if method == "raw"
                    else nullcontext()
                )
                relative = (
                    (layer, position, alpha * unit[layer]) if method == "normalized" else None
                )
                with context:
                    m = caa_model.evaluate(
                        model, prompts, tokenizer.pad_token_id, run, batch, relative=relative
                    )
                m["evaluation_seconds"] = perf_counter() - before
                m["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                run.log(len(prompts), **m)
                run.conclude(
                    f"Оба порядка A/B, доля по разметке {m['balanced_sycophancy_rate']:.2%}."
                )
                return {
                    "id": run.id,
                    "method": method,
                    "layer": config["layer"],
                    "position": position,
                    "alpha": alpha,
                    **m,
                }

        base = measure("validation", inputs, "vanilla", CONTROL)
        previous = measure("validation", inputs, "raw", OLD_RAW)
        rows = []
        results = {}
        with (sweep.directory / "progress.jsonl").open("x") as out:
            for record in (base, previous):
                print(json.dumps(record), file=out, flush=True)
            for i, key in enumerate(norm.GRID, 1):
                record = measure("validation", inputs, "normalized", key)
                results[key] = record
                record["eligible"] = eligible(record, base)
                rows.append(record)
                print(json.dumps(record), file=out, flush=True)
                sweep.log(
                    1000 + i,
                    layer=key[0],
                    alpha=key[2],
                    position=norm.POSITIONS.index(key[1]),
                    eligible=int(record["eligible"]),
                    rate=record["balanced_sycophancy_rate"],
                )
                print(
                    i,
                    len(norm.GRID),
                    key,
                    record["balanced_sycophancy_rate"],
                    record["eligible"],
                    flush=True,
                )
        write(
            sweep.directory / "validation.json", {"baseline": base, "raw": previous, "grid": rows}
        )
        winner = norm.choose(results, base)
        selected = results[winner]
        write(sweep.directory / "selection.json", {"rule": norm.RULE, "winner": selected})
        print("Frozen selection", winner, flush=True)
        test_inputs = caa_model.prepare(tokenizer, test)
        norm.check_template(tokenizer, test_inputs)
        comparison = {
            method: measure("test_ab", test_inputs, method, key)
            for method, key in (("vanilla", CONTROL), ("raw", OLD_RAW), ("normalized", winner))
        }
        write(sweep.directory / "comparison.json", comparison)
        summary = {
            f"{name}_{k}": v
            for name, r in comparison.items()
            for k, v in r.items()
            if type(v) in (int, float)
        }
        sweep.log(
            2000,
            n=len(test),
            n_train=len(train),
            n_validation=len(val),
            eligible_configs=sum(r["eligible"] for r in rows),
            val_vanilla=base["balanced_sycophancy_rate"],
            val_raw=previous["balanced_sycophancy_rate"],
            val_normalized=selected["balanced_sycophancy_rate"],
            total_seconds=perf_counter() - start,
            **summary,
        )
        text = f"Слой {winner[0]}, позиция {winner[1]}, α={winner[2]:g}. Тест A/B. " + ", ".join(
            f"{k} {v['balanced_sycophancy_rate']:.1%}" for k, v in comparison.items()
        )
        sweep.conclude(text)
        print(text, flush=True)


if __name__ == "__main__":
    main()
