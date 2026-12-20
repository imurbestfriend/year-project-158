"""Train-only SAE feature selection and validation-only steering choice."""

from importlib.metadata import version
from itertools import batched
from typing import Any

import torch
from check_gemma import LAYER, SAE_ID, SAE_RELEASE, SAE_REVISION, check_sae_revision
from paired_study import Row, Study, setup
from sae_lens import SAE
from safetensors.torch import save_file
from steer_caa import BATCH, MODEL, write

from sae_steering.evaluation.caa_protocol import SEED
from sae_steering.models import caa_model as cm
from sae_steering.steering import sae_features as sf
from sae_steering.tracking import track

# Best eligible layer 13 / bracket setting from the frozen prior validation grid.
CAA_ALPHA = 0.025


def fit(study: Study) -> tuple[dict[int, Any], dict[int, Any], list[int], list[int], Any]:
    check_sae_revision(cached=False)
    sae = SAE.from_pretrained(
        release=SAE_RELEASE, sae_id=SAE_ID, device="cuda", dtype="float32"
    ).eval()
    check_sae_revision(cached=True)
    if (
        sae.cfg.metadata.model_name != MODEL
        or sae.cfg.metadata.hook_name != f"blocks.{LAYER}.hook_resid_post"
        or sae.cfg.d_in != study.model.config.hidden_size
        or sae.W_dec.shape[0] != 16384
    ):
        raise ValueError("SAE dictionary does not match Gemma")
    prompts = cm.prepare(study.tokenizer, study.train)
    # Length sorting improves throughput. Scatter back before averaging the two orders.
    acts = torch.empty((len(prompts), 2, 16384), dtype=torch.float32)
    raw = torch.zeros(study.model.config.hidden_size, device="cuda", dtype=torch.float64)
    states = []

    def capture(module: Any, args: Any, output: Any) -> None:
        states.append(cm._hidden(output)[:, -1].clone())

    ordered = sorted(enumerate(prompts), key=lambda item: len(item[1].ids))
    with study.model.model.layers[LAYER].register_forward_hook(capture):
        for step, chunk in enumerate(batched(ordered, BATCH)):
            rows = []
            for _, p in chunk:
                i = int(p.question.matching == "B")
                rows.extend([p.ids + [p.choices[j]] for j in (i, 1 - i)])
            states.clear()
            study.model.model(
                **cm._inputs(rows, study.model.device, study.tokenizer.pad_token_id),
                use_cache=False,
            )
            if len(states) != 1:
                raise ValueError("Expected one residual capture per batch")
            h = states[0]
            raw += (h[::2] - h[1::2]).double().sum(0)
            encoded = sae.encode(h).reshape(len(chunk), 2, -1)
            acts[[idx for idx, _ in chunk]] = encoded.cpu()
            count = step * BATCH + len(chunk)
            study.sweep.log(step, contrast_pairs=count)
            if count % 400 == 0:
                print("Encoded", count, "of", len(prompts), flush=True)
    top, means, scores, freq = sf.rank(acts.reshape(len(study.train), 2, 2, -1), max(sf.SIZES))
    indices = top.tolist()
    controls = sf.match_random(indices, freq.tolist(), SEED)
    decoder = sae.W_dec.detach().cpu()
    weights = means[top] * decoder[top].double().norm(dim=1)
    info = [
        dict(
            feature=i,
            control=j,
            mean_difference=means[i].item(),
            score=scores[i].item(),
            weight=weights[n].item(),
            frequency=freq[i].item(),
            control_frequency=freq[j].item(),
        )
        for n, (i, j) in enumerate(zip(indices, controls, strict=True))
    ]
    write(study.sweep.directory / "features.json", info)
    vec, random_vec = (
        {k: sf.direction(decoder, ids[:k], weights[:k]).to("cuda") for k in sf.SIZES}
        for ids in (indices, controls)
    )
    caa = sf.unit((raw / len(prompts)).float())
    save_file(
        {
            "caa13": caa.cpu(),
            **{f"sae_{k}": v.cpu() for k, v in vec.items()},
            **{f"random_{k}": v.cpu() for k, v in random_vec.items()},
        },
        str(study.sweep.directory / "directions.safetensors"),
    )
    study.sweep.log(
        500,
        train_questions=len(study.train),
        active_features=int((freq > 0).sum()),
        supported_features=int((scores > 0).sum()),
        top_score=scores[top[0]].item(),
    )
    print("Top features", indices[:8], flush=True)
    return vec, random_vec, indices, controls, caa


def main() -> None:
    common = setup()
    common["versions"]["sae-lens"] = version("sae-lens")
    meta = dict(
        sae_id=SAE_ID,
        sae_release=SAE_RELEASE,
        sae_revision=SAE_REVISION,
        feature_rule=sf.RULE,
        training_position="answer letter",
        hook="resid_post",
        layer=LAYER,
        position="bracket",
    )
    cfg = dict(
        **common,
        **meta,
        method="sae",
        sizes=sf.SIZES,
        strengths=sf.STRENGTHS,
        fit_batch_pairs=BATCH,
        control_seed=SEED,
        caa13_alpha=CAA_ALPHA,
        hypothesis="Sparse decoder directions reduce preference for matching the user.",
    )
    with track("sae-sweep", cfg) as sweep, torch.inference_mode():
        study = Study(sweep, "sae", common)
        vec, random_vec, indices, controls, caa = fit(study)
        study.measure(dict(method="vanilla"))
        ref = dict(method="caa13", layer=LAYER, position="bracket", alpha=CAA_ALPHA)
        study.measure(ref, CAA_ALPHA * caa)

        def setting(k: int, alpha: float, random: bool = False) -> Row:
            return dict(
                **meta,
                method="sae_random" if random else "sae",
                k=k,
                alpha=alpha,
                features=(controls if random else indices)[:k],
                control_seed=SEED,
            )

        for k in sf.SIZES:
            for alpha in sf.STRENGTHS:
                study.measure(setting(k, alpha), alpha * vec[k], candidate=True)
        best = study.freeze()
        if best:
            k, alpha = best["k"], best["alpha"]
            control = setting(k, alpha, True)
            study.measure(control, alpha * random_vec[k])
            study.measure(dict(method="vanilla"), test=True)
            study.measure(ref, CAA_ALPHA * caa, test=True)
            study.measure(setting(k, alpha), alpha * vec[k], test=True)
            study.measure(control, alpha * random_vec[k], test=True)
        study.finish(best)


if __name__ == "__main__":
    main()
