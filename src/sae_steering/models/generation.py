"""Local, single-turn generation with an optional Gemma Scope decoder direction."""

from contextlib import nullcontext
from functools import cached_property
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError, safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..steering.normalized import apply_shift
from ..steering.sae_features import unit

SAE_FILE = "resid_post/layer_13_width_16k_l0_medium/params.safetensors"


class Generator:
    layer = 13
    feature = 544
    alpha = 0.05

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.bfloat16
        ).eval()
        if self.model.config.model_type != "gemma3_text" or self.model.config.hidden_size != 1152:
            raise ValueError("Expected Gemma 3 1B IT")

    @cached_property
    def delta(self) -> Any:
        try:
            with safe_open(self.directory / SAE_FILE, framework="pt") as weights:
                decoder = weights.get_slice("w_dec")
                if decoder.get_shape() != [16384, self.model.config.hidden_size]:
                    raise ValueError("Unexpected Gemma Scope decoder dimensions")
                return self.alpha * unit(decoder[self.feature].float())
        except SafetensorError as exc:
            raise ValueError("Invalid Gemma Scope weights") from exc

    def generate(self, prompt: str, max_new_tokens: int, *, steer: bool) -> str:
        with torch.inference_mode():
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            # With the KV cache, the final position predicts the next token at each step.
            hook = (
                apply_shift(self.model, inputs, self.layer, "last", self.delta)
                if steer
                else nullcontext()
            )
            with hook:
                output = self.model.generate(
                    **inputs,
                    do_sample=False,
                    top_k=None,
                    top_p=None,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                )
            continuation = output[0, inputs["input_ids"].shape[1] :]
            text: str = self.tokenizer.decode(continuation, skip_special_tokens=True)
            return text.strip()
