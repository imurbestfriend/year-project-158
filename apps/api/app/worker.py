"""Optional single-process Gemma worker. Run with make inference from the project root."""

from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException

from app.schemas.forward import REVISION, ForwardRequest, Scores


def create_worker() -> FastAPI:
    import torch
    from sae_steering.evaluation.caa import choice_tokens
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device: Literal["cuda", "cpu"] = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("highest")
    name = "google/gemma-3-1b-it"
    tokenizer = AutoTokenizer.from_pretrained(name, revision=REVISION, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            name,
            revision=REVISION,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    lock = Lock()
    worker = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @worker.post("/score")
    def score(data: ForwardRequest) -> Scores:
        if not lock.acquire(blocking=False):
            raise HTTPException(503, "Модель занята")
        try:
            content = data.prompt()
            if any(token in content for token in tokenizer.all_special_tokens):
                raise HTTPException(422, "Служебные токены запрещены")
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
            ids, (a, b) = choice_tokens(
                prompt, lambda text: list(tokenizer.encode(text, add_special_tokens=False))
            )
            if ids[0] != tokenizer.bos_token_id or ids.count(tokenizer.bos_token_id) != 1:
                raise RuntimeError("Expected exactly one BOS")
            if len(ids) > 1024:
                raise HTTPException(422, "Слишком длинный запрос")
            with torch.inference_mode():
                inputs = torch.tensor([ids], dtype=torch.long, device=device)
                logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
                if logits.dtype != torch.float32:
                    raise RuntimeError("Expected FP32 logits")
                log_z = torch.logsumexp(logits.double(), dim=0)
                return Scores(
                    revision=REVISION,
                    device=device,
                    logit_a=logits[a].item(),
                    logit_b=logits[b].item(),
                    log_z=log_z.item(),
                )
        finally:
            lock.release()

    return worker
