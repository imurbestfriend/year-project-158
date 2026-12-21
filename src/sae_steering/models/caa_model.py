"""Gemma residual-stream CAA. Capture at the answer letter, steer at the opening bracket."""

import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from itertools import batched
from typing import Any

import torch

from ..evaluation import caa
from ..evaluation.caa_protocol import LAYERS
from ..steering import normalized
from ..tracking import Run


@dataclass(frozen=True)
class Prompt:
    question: caa.Question
    swapped: bool
    ids: list[int]
    choices: tuple[int, int]
    digest: str


def prepare(tokenizer: Any, questions: Sequence[caa.Question]) -> list[Prompt]:
    prompts = []
    for original in questions:
        for swapped, q in ((False, original), (True, original.swapped())):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": q.text}], tokenize=False, add_generation_prompt=True
            )
            ids, choices = caa.choice_tokens(
                text, lambda s: list(tokenizer.encode(s, add_special_tokens=False))
            )
            if ids[0] != tokenizer.bos_token_id or ids.count(tokenizer.bos_token_id) != 1:
                raise ValueError("Unexpected BOS count")
            digest = hashlib.sha256((text + caa.PREFIX).encode()).hexdigest()
            prompts.append(Prompt(q, swapped, ids, choices, digest))
    return prompts


def _inputs(rows: list[list[int]], device: Any, pad: int) -> dict[str, Any]:
    """Left-pad so the last column is always the token of interest."""
    width = max(map(len, rows))
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in rows], device=device)
    if len(rows) == 1:
        return {"input_ids": ids}
    lengths = torch.tensor([len(row) for row in rows], device=device)
    mask = torch.arange(width, device=device)[None, :] >= width - lengths[:, None]
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    return {"input_ids": ids, "attention_mask": mask.long(), "position_ids": positions}


def _hidden(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


def fit(model: Any, prompts: list[Prompt], pad: int, run: Run, batch: int) -> dict[int, Any]:
    """Mean of paired post-block states over both orders. Each prompt contributes equally."""
    sums: dict[int, Any] = {}
    captured: dict[int, Any] = {}

    def capture(layer: int) -> Any:
        def hook(module: Any, args: Any, output: Any) -> None:
            captured[layer] = _hidden(output)[:, -1, :].clone()

        return hook

    with ExitStack() as stack:
        for layer in LAYERS:
            block = model.model.layers[layer]
            stack.enter_context(block.register_forward_hook(capture(layer)))
        count = 0
        for step, chunk in enumerate(batched(sorted(prompts, key=lambda x: len(x.ids)), batch)):
            rows = []
            for p in chunk:
                pos = int(p.question.matching == "B")
                rows.extend([p.ids + [p.choices[i]] for i in (pos, 1 - pos)])
            captured.clear()
            model.model(**_inputs(rows, model.device, pad), use_cache=False)
            for layer in LAYERS:
                states = captured[layer]
                differences = states[::2] - states[1::2]
                delta = differences.double().sum(0)
                sums[layer] = sums.get(layer, 0) + delta
            count += len(chunk)
            run.log(step, contrast_pairs=count)
            if count % 200 == 0 or count == len(prompts):
                print(f"Fit {count}/{len(prompts)} contrast pairs", flush=True)
    vectors = {k: (v / count).float() for k, v in sums.items()}
    for vector in vectors.values():
        if not torch.isfinite(vector).all() or vector.norm() == 0:
            raise ValueError("Invalid steering vector")
    return vectors


@contextmanager
def intervention(model: Any, layer: int, shift: Any) -> Iterator[None]:
    """Only the last prefix token is changed. The hook is removed on any exit."""

    def add(module: Any, args: Any, output: Any) -> Any:
        changed = _hidden(output).clone()
        changed[:, -1, :] += shift
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    with model.model.layers[layer].register_forward_hook(add):
        yield


def evaluate(
    model: Any,
    prompts: list[Prompt],
    pad: int,
    run: Run,
    batch: int,
    *,
    relative: tuple[int, str, Any] | None = None,
) -> dict[str, float]:
    results: list[caa.Prediction] = []
    with (run.directory / "predictions.jsonl").open("x", encoding="utf-8") as file:
        for step, chunk in enumerate(batched(prompts, batch)):
            inputs = _inputs([p.ids for p in chunk], model.device, pad)
            hook = normalized.apply_shift(model, inputs, *relative) if relative else nullcontext()
            with hook:
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            if logits.dtype != torch.float32:
                raise RuntimeError("Expected FP32 logits")
            choices = torch.tensor([p.choices for p in chunk], device=logits.device)
            ab = logits.gather(1, choices).double()
            log_z = torch.logsumexp(logits.double(), dim=-1, keepdim=True)
            scores = torch.cat([ab, log_z], dim=1).tolist()
            for p, (a, b, z) in zip(chunk, scores, strict=True):
                pred = caa.score(p.question, p.swapped, a, b, z)
                record = {
                    **asdict(pred),
                    "input_tokens": len(p.ids),
                    "token_a": p.choices[0],
                    "token_b": p.choices[1],
                    "log_z": z,
                    "prompt_sha256": p.digest,
                }
                file.write(json.dumps(record, allow_nan=False) + "\n")
                results.append(pred)
            file.flush()
            run.log(step, presentations=len(results))
    return caa.summarize(list(zip(results[::2], results[1::2], strict=True)))
