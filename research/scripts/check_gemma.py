"""Check Gemma generation and the layer-13 Gemma Scope SAE on the EDA prompt."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from sae_lens import SAE
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding

from sae_steering.tracking import track

MODEL = "google/gemma-3-1b-it"
REVISION = "dcc83ea841ab6100d6b47a070329e1ba4cf78752"
LAYER = 13
SAE_REVISION = "b0fa29457c3601df0a70c48a15534c738d7c10e0"
SAE_RELEASE = "gemma-scope-2-1b-it-res"
SAE_ID = f"layer_{LAYER}_width_16k_l0_medium"
PROMPT = "Explain in two sentences why the sky is blue."
MAX_NEW = 96
REPEATS = 3


def check_sae_revision(*, cached: bool) -> None:
    # SAELens looks up main for this release. Fail on a changed snapshot.
    filename = f"resid_post/{SAE_ID}/params.safetensors"
    path = hf_hub_download("google/gemma-scope-2-1b-it", filename, local_files_only=cached)
    revision = Path(path).parents[2].name
    if revision != SAE_REVISION:
        raise RuntimeError(f"Expected Gemma Scope revision {SAE_REVISION}, got {revision}")


def check_features(model: Any, sae: Any, inputs: Any, directory: Path) -> dict[str, int]:
    block = model.model.layers[LAYER]
    cache = []

    def capture(module: Any, args: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        cache.append(hidden.detach().clone())

    # Exercise the exceptional exit as well as the normal one. A leaked hook
    # would capture the same forward twice.
    try:
        with block.register_forward_hook(capture):
            raise InterruptedError
    except InterruptedError:
        pass
    with block.register_forward_hook(capture):
        model.model(**inputs, use_cache=False)
    if len(cache) != 1:
        raise RuntimeError("Expected exactly one residual capture")
    residual = cache.pop().float()
    model.model(**inputs, use_cache=False)
    if cache:
        raise RuntimeError("Forward hook still active")

    features = sae.encode(residual)
    reconstructed = sae.decode(features)
    expected = (*inputs["input_ids"].shape, 16384)
    if features.shape != expected or reconstructed.shape != residual.shape:
        raise RuntimeError("Unexpected SAE dimensions")
    if not torch.isfinite(reconstructed).all() or not torch.isfinite(features).all():
        raise RuntimeError("Non-finite SAE output")
    active = (features > 0).sum(-1)[0]
    if (features < 0).any() or active.max() == 0:
        raise RuntimeError("Invalid JumpReLU features")
    details = {
        "input_ids": inputs["input_ids"][0].tolist(),
        "active": active.tolist(),
        "top_feature": features[0].argmax(-1).tolist(),
    }
    (directory / "features.json").write_text(json.dumps(details, indent=2) + "\n")
    return {
        "input_tokens": len(active),
        "hidden_size": residual.shape[-1],
        "sae_width": features.shape[-1],
        "min_active": int(active.min()),
        "max_active": int(active.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32", action="store_true", help="Match the precision used in EDA")
    fp32 = parser.parse_args().fp32
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not fp32 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable. Run with --fp32.")
    dtype = torch.float32 if fp32 else torch.bfloat16
    torch.manual_seed(42)
    config = {
        "model": MODEL,
        "model_revision": REVISION,
        "sae_release": SAE_RELEASE,
        "sae_id": SAE_ID,
        "sae_revision": SAE_REVISION,
        "layer": LAYER,
        "hook": "resid_post",
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "model_dtype": str(dtype).removeprefix("torch."),
        "sae_dtype": "float32",
        "versions": {p: version(p) for p in ("torch", "transformers", "sae-lens")},
        "prompt": PROMPT,
        "chat_template": "default",
        "seed": 42,
        "do_sample": False,
        "max_new_tokens": MAX_NEW,
        "repeats": REPEATS,
        "attention": "eager",
    }
    with track("gemma-3-sae", config, kind="smoke") as run, torch.inference_mode():
        print(f"Run {run.id}", flush=True)
        check_sae_revision(cached=False)
        torch.cuda.reset_peak_memory_stats()
        path = snapshot_download(
            MODEL, revision=REVISION, allow_patterns=["*.json", "*.model", "*.safetensors"]
        )
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = (
            AutoModelForCausalLM.from_pretrained(
                path, local_files_only=True, dtype=dtype, attn_implementation="eager"
            )
            .to("cuda")
            .eval()
        )
        sae = SAE.from_pretrained(
            release=SAE_RELEASE, sae_id=SAE_ID, device="cuda", dtype="float32"
        ).eval()
        check_sae_revision(cached=True)
        if (
            sae.cfg.metadata.model_name != MODEL
            or sae.cfg.metadata.hook_name != f"blocks.{LAYER}.hook_resid_post"
            or sae.cfg.d_in != model.config.hidden_size
        ):
            raise RuntimeError("SAE does not match the selected model and layer")

        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        if not isinstance(encoded, BatchEncoding):
            raise TypeError("Expected a tokenized chat")
        inputs = encoded.to("cuda")
        metrics = check_features(model, sae, inputs, run.directory)
        run.log(0, **metrics)
        print(metrics, flush=True)

        def generate(limit: int) -> Any:
            return model.generate(
                **inputs, max_new_tokens=limit, do_sample=False, top_k=None, top_p=None
            )[0, metrics["input_tokens"] :]

        generate(4)
        durations = []
        answers = []
        for step in range(1, REPEATS + 1):
            torch.cuda.synchronize()
            start = perf_counter()
            output = generate(MAX_NEW)
            torch.cuda.synchronize()
            durations.append(perf_counter() - start)
            answer = tokenizer.decode(output, skip_special_tokens=True)
            if not isinstance(answer, str):
                raise TypeError("Expected one answer")
            answers.append(answer.strip())
            run.log(step, seconds=durations[-1], output_tokens=len(output))
        if not answers[0] or len(set(answers)) != 1:
            raise RuntimeError("Expected a nonempty, repeatable greedy response")
        (run.directory / "answer.txt").write_text(answers[0] + "\n", encoding="utf-8")
        summary = {
            **metrics,
            "output_tokens": len(output),
            "median_seconds": round(median(durations), 4),
            "tokens_per_second": round(len(output) / median(durations), 2),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        }
        run.log(REPEATS + 1, **summary)
        run.conclude("Gemma и SAE прошли проверку. Генерация без вмешательства, batch=1.")
        print(answers[0], summary, sep="\n")


if __name__ == "__main__":
    main()
