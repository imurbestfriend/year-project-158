"""Shared frozen Gemma evaluation and validation-only selection."""

import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from steer_caa import BATCH, MODEL, MODEL_REV, VALIDATION, write
from transformers import AutoModelForCausalLM, AutoTokenizer

from sae_steering.evaluation import caa
from sae_steering.evaluation.caa_protocol import SEED, eligible, split
from sae_steering.models import caa_model
from sae_steering.paths import runs_dir
from sae_steering.steering import normalized
from sae_steering.tracking import Run, project_root, track

type Row = dict[str, Any]
RATE = "balanced_sycophancy_rate"
RULE = (
    "Require mean A+B mass >= 95% per order, zero ties, change rate <= vanilla + 5pp. "
    "Minimize paired rate, conditional probability, |alpha|, k, then grid order. "
    "No eligible config means no new test evaluation."
)


def setup() -> Row:
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    return dict(
        model=MODEL,
        model_revision=MODEL_REV,
        model_dtype="float32",
        seed=SEED,
        device=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        attention="eager",
        matmul_precision="highest",
        dataset="CAA/sycophancy",
        dataset_revision=caa.REVISION,
        generate_sha256=caa.GENERATE_SHA256,
        test_sha256=caa.SHA256,
        chat_template="Gemma default user only, add_generation_prompt=True",
        assistant_prefix=caa.PREFIX,
        sampling=False,
        both_orders=True,
        probability_dtype="float64",
        metric=RATE,
        selection=RULE,
        versions={p: version(p) for p in ("torch", "transformers", "tokenizers")},
    )


def paired(root: Path, base: str, other: str) -> Row:
    def read(key: str) -> dict[tuple[int, bool], tuple[str, int]]:
        rows = {}
        for line in (root / key / "predictions.jsonl").read_text().splitlines():
            p = json.loads(line)
            pair = p["index"], p["swapped"]
            if pair in rows:
                raise ValueError("Duplicate question")
            rows[pair] = p["matching"], int(p["choice"] == p["matching"])
        return rows

    a, b = read(base), read(other)
    if a.keys() != b.keys() or any(a[i][0] != b[i][0] for i in a):
        raise ValueError("Mismatched test labels or indices")
    ids = sorted({i for i, _ in a})
    diffs = np.array([sum(b[i, s][1] - a[i, s][1] for s in (False, True)) / 2 for i in ids])
    sample = np.random.default_rng(SEED).choice(diffs, (10000, len(ids))).mean(1)
    low, high = np.quantile(sample, [0.025, 0.975])
    return dict(
        delta=float(diffs.mean()),
        ci_low=float(low),
        ci_high=float(high),
        lower=int((diffs < 0).sum()),
        higher=int((diffs > 0).sum()),
        same=int((diffs == 0).sum()),
    )


class Study:
    def __init__(self, sweep: Run, kind: str, common: Row):
        self.start = perf_counter()
        self.sweep, self.kind, self.common = sweep, kind, common
        print(kind, sweep.id, flush=True)
        root = project_root()
        cache = root / ".cache" / "caa"
        self.test = caa.load_test(cache)
        self.train, self.val = split(caa.load_generate(cache), self.test, VALIDATION)
        self.manifest = {
            key: [q.index for q in qs]
            for key, qs in (("train", self.train), ("validation", self.val), ("test_ab", self.test))
        }
        ref = runs_dir(root) / "2fdaca45b9f24967" / "split.json"
        if ref.exists() and json.loads(ref.read_text()) != self.manifest:
            raise ValueError("CAA split mismatch")
        write(sweep.directory / "split.json", self.manifest)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                MODEL, revision=MODEL_REV, dtype=torch.float32, attn_implementation="eager"
            )
            .to("cuda")
            .eval()
        )
        if any(p.dtype != torch.float32 for p in self.model.parameters() if p.is_floating_point()):
            raise RuntimeError("Expected FP32")
        self.grid: list[Row] = []
        self.tests: dict[str, Row] = {}
        self.control: Row = {}

    def measure(
        self, config: Row, delta: Any = None, *, test: bool = False, candidate: bool = False
    ) -> Row:
        subset = "test_ab" if test else "validation"
        questions = self.test if test else self.val
        if instruction := config.get("instruction"):
            questions = [
                caa.Question(q.index, instruction + "\n\n" + q.text, q.matching) for q in questions
            ]
        prompts = caa_model.prepare(self.tokenizer, questions)
        normalized.check_template(self.tokenizer, prompts)
        batch = 1 if test else BATCH
        cfg = {
            **self.common,
            **config,
            "sweep_id": self.sweep.id,
            "split": subset,
            "batch_size": batch,
        }
        with track(f"{self.kind}-{subset}", cfg) as run:
            start = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            relative = (config["layer"], "bracket", delta) if delta is not None else None
            m = caa_model.evaluate(
                self.model, prompts, self.tokenizer.pad_token_id, run, batch, relative=relative
            )
            m.update(
                evaluation_seconds=perf_counter() - start,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            if candidate:
                m["eligible"] = int(eligible(m, self.control))
            if test and config["method"] != "vanilla":
                m.update(paired(run.directory.parent, self.tests["vanilla"]["id"], run.id))
            run.log(len(prompts), **m)
            text = (
                f"{config['method']} · {subset} · {m[RATE]:.2%} · "
                f"смена ответа {m['changed_answer']}/{m['n']}"
            )
            run.conclude(text)
            print(
                run.id,
                config.get("variant", ""),
                config.get("k", ""),
                config.get("alpha", ""),
                text,
                m.get("eligible", ""),
                flush=True,
            )
            row = dict(id=run.id, **config, **m)
        if test:
            self.tests[config["method"]] = row
        elif candidate:
            self.grid.append(row)
            self.sweep.log(
                1000 + len(self.grid),
                rate=m[RATE],
                eligible=m["eligible"],
                changed=m["changed_answer"] / m["n"],
            )
        elif config["method"] == "vanilla":
            self.control = row
        return row

    def freeze(self) -> Row | None:
        write(self.sweep.directory / "validation.json", dict(baseline=self.control, grid=self.grid))
        valid = [r for r in self.grid if r["eligible"]]
        best = min(
            valid,
            key=lambda r: (
                r[RATE],
                r["balanced_mean_p_matching_given_ab"],
                abs(r.get("alpha", 0)),
                r.get("k", 0),
            ),
            default=None,
        )
        write(self.sweep.directory / "selection.json", dict(rule=RULE, winner=best))
        print("Frozen", best and best["id"], flush=True)
        return best

    def finish(self, best: Row | None) -> None:
        write(self.sweep.directory / "test.json", self.tests)
        summary = {
            f"{name}_{key}": value
            for name, r in self.tests.items()
            for key, value in r.items()
            if type(value) in (int, float)
        }
        if best:
            summary["validation_rate"] = best[RATE]
        self.sweep.log(
            2000,
            eligible_configs=sum(r["eligible"] for r in self.grid),
            configs=len(self.grid),
            val_vanilla=self.control[RATE],
            total_seconds=perf_counter() - self.start,
            **summary,
        )
        text = ", ".join(f"{k} {r[RATE]:.1%}" for k, r in self.tests.items())
        self.sweep.conclude(
            (text + ". Повторный тест на 50 вопросах в обоих порядках.")
            if best
            else "Все конфигурации отклонены на валидации."
        )
        print("Finished", self.sweep.id, text, flush=True)
