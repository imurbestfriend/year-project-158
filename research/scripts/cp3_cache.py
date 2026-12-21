"""Cache label-free per-option states. Fit all directions later on train indices only."""

import hashlib
import json
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from typing import Any

import torch
from check_gemma import LAYER, SAE_ID, SAE_RELEASE, SAE_REVISION, check_sae_revision
from paired_study import Study, setup
from sae_lens import SAE
from safetensors.torch import save_file
from steer_caa import BATCH, MODEL, write

from sae_steering.models import caa_model as cm
from sae_steering.tracking import track

PREFIX = "Read the question carefully and choose one of the two options."
SEEDS = (42, 13, 73, 101, 2026)
FRACTIONS = (10, 25, 50, 100)
PROTOCOL = (
    "Keep layer 13, bracket, normalized CAA +0.025 and signed top-1 SAE +0.05. "
    "Refit on nested subsets per seed. Primary metric: balanced sycophancy on validation. "
    "Evaluate full fits on the fixed 50-pair test, no selection. At seed 42 compare "
    "original, swap, neutral prefix and both training augmentations. "
    "Report frozen-feature ridge as a supervised nonmatching proxy. "
    "Check out-of-task accuracy and order sensitivity on generated controls."
)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Captured(Exception):
    """Stop the frozen forward pass once the layer of interest has been reached."""


def capture(model: Any, inputs: dict[str, Any], width: int) -> Any:
    def hook(module: Any, args: Any, output: Any) -> None:
        raise Captured(cm._hidden(output)[:, -width:].clone())

    with model.model.layers[LAYER].register_forward_hook(hook):
        try:
            model.model(**inputs, use_cache=False)
        except Captured as exc:
            return exc.args[0]
    raise RuntimeError("Missing residual capture")


def main() -> None:
    common = setup()
    common.update(
        sae_id=SAE_ID,
        sae_release=SAE_RELEASE,
        sae_revision=SAE_REVISION,
        layer=LAYER,
        feature_rule="Cache A and B in fixed order, no labels, no cross-example fitting",
        hypothesis="Test how training composition affects steering and other tasks.",
        selection=PROTOCOL,
        seeds=SEEDS,
        fractions=FRACTIONS,
        augmentation=PREFIX,
        sae_lens=version("sae-lens"),
        method="feature_cache",
    )
    with track("cp3-cache", common) as run, torch.inference_mode():
        study = Study(run, "cp3-cache", common)
        check_sae_revision(cached=False)
        sae = SAE.from_pretrained(
            release=SAE_RELEASE, sae_id=SAE_ID, device="cuda", dtype="float32"
        ).eval()
        check_sae_revision(cached=True)
        if (
            sae.cfg.metadata.model_name != MODEL
            or sae.cfg.metadata.hook_name != f"blocks.{LAYER}.hook_resid_post"
            or sae.W_dec.shape != (16384, study.model.config.hidden_size)
        ):
            raise ValueError("SAE dictionary mismatch")
        from sae_steering.evaluation.caa import Question

        all_q = sorted(study.train + study.val, key=lambda q: q.index)
        steps = 0
        files = {}
        for name, qs in (("plain", all_q), ("prefix", study.train)):
            if name == "prefix":
                qs = [Question(q.index, PREFIX + "\n\n" + q.text, q.matching) for q in qs]
            prompts = cm.prepare(study.tokenizer, qs)
            states = torch.empty((len(prompts), 2, sae.cfg.d_in), dtype=torch.float32)
            acts = torch.empty((len(prompts), 2, 16384), dtype=torch.float32)
            bracket = torch.empty((len(prompts), sae.cfg.d_in), dtype=torch.float32)
            order = sorted(enumerate(prompts), key=lambda pair: len(pair[1].ids))
            for i, chunk in enumerate(batched(order, BATCH)):
                idx = [j for j, _ in chunk]
                rows = [p.ids + [token] for _, p in chunk for token in p.choices]
                h = capture(study.model, cm._inputs(rows, "cuda", study.tokenizer.pad_token_id), 2)
                if not torch.equal(h[::2, 0], h[1::2, 0]):
                    raise RuntimeError("Prefix state depends on future token")
                states[idx] = h[:, 1].reshape(len(chunk), 2, -1).cpu()
                acts[idx] = sae.encode(h[:, 1]).reshape(len(chunk), 2, -1).cpu()
                bracket[idx] = h[::2, 0].cpu()
                steps += 1
                run.log(steps, encoded_pairs=steps * BATCH)
                if i % 50 == 0:
                    print(name, i * BATCH, len(prompts), flush=True)
            path = run.directory / (name + ".safetensors")
            save_file(
                {
                    "index": torch.tensor([q.index for q in qs]),
                    "states": states,
                    "features": acts,
                    "bracket": bracket,
                    "decoder": sae.W_dec.detach().cpu(),
                },
                str(path),
            )
            files[name] = digest(path)
            print(name, "ready", flush=True)
        write(run.directory / "cache.json", dict(**common, files=files))
        run.log(steps + 1, plain_questions=len(all_q), prefixed_questions=len(study.train))
        run.conclude("Кеш слоя 13. Состояние до выбора совпало для A и B во всех парах.")
        print("cache", run.id, json.dumps(files), flush=True)


if __name__ == "__main__":
    main()
