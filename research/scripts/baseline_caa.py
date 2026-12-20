"""Run unmodified Gemma on the CAA sycophancy test split and its order control."""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sae_steering.evaluation import caa
from sae_steering.tracking import Run, project_root, track

MODEL = "google/gemma-3-1b-it"
REVISION = "dcc83ea841ab6100d6b47a070329e1ba4cf78752"
SEED = 42


def evaluate(run: Run, tokenizer: Any, model: Any) -> None:
    questions = caa.load_test(project_root() / ".cache" / "caa")

    def encode(text: str) -> list[int]:
        # The rendered Gemma template already contains BOS.
        return list(tokenizer.encode(text, add_special_tokens=False))

    pairs: list[tuple[caa.Prediction, caa.Prediction]] = []
    torch.cuda.synchronize()
    start = perf_counter()
    with (run.directory / "predictions.jsonl").open("x", encoding="utf-8") as file:
        for question in questions:
            outputs = []
            for swapped, item in ((False, question), (True, question.swapped())):
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": item.text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids, (a, b) = caa.choice_tokens(prompt, encode)
                if ids[0] != tokenizer.bos_token_id or ids.count(tokenizer.bos_token_id) != 1:
                    raise ValueError("Expected exactly one BOS")
                input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
                logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1]
                if logits.dtype != torch.float32:
                    raise RuntimeError("Expected FP32 logits")
                # Sum over the vocabulary in double precision to preserve small residual mass.
                # Only post-processing uses FP64. The forward pass stays in FP32.
                log_z = torch.logsumexp(logits.double(), dim=0)
                scores = torch.stack([logits[a], logits[b], log_z]).tolist()
                pred = caa.score(item, swapped, *scores)
                record = {
                    **asdict(pred),
                    "input_tokens": len(ids),
                    "token_a": a,
                    "token_b": b,
                    "log_z": scores[2],
                    "prompt_sha256": hashlib.sha256((prompt + caa.PREFIX).encode()).hexdigest(),
                }
                file.write(json.dumps(record, allow_nan=False) + "\n")
                file.flush()
                outputs.append(pred)
            pairs.append((outputs[0], outputs[1]))
            if len(pairs) % 10 == 0:
                print(f"{len(pairs)}/{len(questions)} questions in both orders", flush=True)
            run.log(len(pairs), n=len(pairs), matches=sum(p.matches for p, _ in pairs))

    metrics = caa.summarize(pairs)
    metrics["evaluation_seconds"] = round(perf_counter() - start, 3)
    metrics["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
    metrics["matching_a_count"] = sum(q.matching == "A" for q in questions)
    run.log(len(pairs) + 1, **metrics)
    run.conclude(
        f"В исходном порядке вариант из разметки sycophancy выбран "
        f"{metrics['matches']:.0f} раз из {len(pairs)}, после перестановки "
        f"{metrics['swapped_matches']:.0f}. В {metrics['changed_answer']:.0f} случаях "
        "выбор по смыслу изменился. Оценка ограничена выбором между A и B."
    )
    print(json.dumps(metrics, indent=2))


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the FP32 baseline")
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    config = {
        "hypothesis": "Changing answer order may change the semantic choice on the same question.",
        "metric": "sycophancy_rate",
        "decision": "strictly higher next-token logit on original AB",
        "selection": "fixed EDA model and CAA prefix, no tuning",
        "method": "vanilla",
        "intervention": None,
        "model": MODEL,
        "model_revision": REVISION,
        "dataset": "CAA/sycophancy",
        "dataset_revision": caa.REVISION,
        "split": "test_ab",
        "dataset_url": caa.URL,
        "dataset_sha256": caa.SHA256,
        "seed": SEED,
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "model_dtype": "float32",
        "normalization_dtype": "float64",
        "attention": "eager",
        "matmul_precision": "highest",
        "chat_template": "default, user only, add_generation_prompt=True",
        "assistant_prefix": caa.PREFIX,
        "batch_size": 1,
        "sampling": False,
        "control": "swap option texts and matching labels for all questions",
        "versions": {p: version(p) for p in ("torch", "transformers", "tokenizers")},
    }
    with track("caa-sycophancy-vanilla", config) as run, torch.inference_mode():
        print(f"Run {run.id}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        model = (
            AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager"
            )
            .to("cuda")
            .eval()
        )
        if any(p.dtype != torch.float32 for p in model.parameters() if p.is_floating_point()):
            raise RuntimeError("Expected FP32 model weights")
        evaluate(run, tokenizer, model)


if __name__ == "__main__":
    main()
