"""P2 (Session 22): offline layer budgets, ReasonAlloc's layer tier (arXiv 2606.11164, section 4.1, Eqs. 1-3, App. I).

Run from R-KV/HuggingFace with .venv-gpu active (GPU, ~10-15 min):

    PYTHONPATH=$PWD python3 ../../tools/layer_profile.py --out ../../our_results/p2_alloc/layer_budgets_b512.json

Pre-registered settings (OSINT round 5, P2; the paper's published values, nothing tuned on our data):
  probes   8 MATH-500 problems drawn with random.Random(0) from rows 350-499 (outside test 0-249 and pilot 250-349),
           prompt built exactly as run_math.py builds it (chat template).
  trace    plain FullKV generation, T 0.6, top-p 0.95, up to 2048 new tokens, torch seed 1000 + probe number.
  demand   one forward pass over prompt + trace. At every R-KV compression point t (t = 512, 640, ... < length, the
           128-step grid) the window of 8 queries ending at t attends causally to keys [0, t). For each query and
           each of the 32 query heads, demand = the smallest number of top keys whose attention sums to >= rho = 0.93.
           B_raw(layer) = mean demand over heads, queries, points and probes. (The paper does not say whether heads
           are averaged; it defines demand per layer. Averaging is our choice, fixed here.)
  budgets  Eq. 1: x = B_raw ** 0.5 (gamma 0.5). Eq. 2: proportional to x with total 512 x 32 = 16384, clipped to
           [0.25, 2] x 512 = [128, 1024]. The paper's Eq. 3 floors after renormalising, which can break both the sum
           and the clip; we resolve it by iterating clip-and-renormalise (clipped layers fixed, the rest rescaled)
           until stable, then largest-remainder rounding, so the budgets sum to exactly 16384 and stay in [128, 1024].
"""
import argparse
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

PROMPT = ("You are given a math problem.\n\nProblem: {question}\n\n You need to solve the problem step by step. "
          "First, you need to provide the chain-of-thought, then provide the final answer.\n\n Provide the final "
          "answer in the format: Final answer:  \\boxed{{}}")


def allocate(raw, mean_budget, gamma=0.5, lo_frac=0.25, hi_frac=2.0):
    """Eqs. 1-3: y_l = clip(s * raw_l ** gamma, lo, hi), with the scale s found by bisection so that the clipped
    budgets sum to mean_budget x layers (the sum is monotone in s, and L*lo <= total <= L*hi, so s exists), then
    largest-remainder rounding to integers that keep the exact total and the clip."""
    L = len(raw)
    total, lo, hi = mean_budget * L, lo_frac * mean_budget, hi_frac * mean_budget
    x = [max(r, 1e-12) ** gamma for r in raw]
    f = lambda s: sum(min(hi, max(lo, s * v)) for v in x)
    a, b = 0.0, hi / min(x)
    for _ in range(200):
        m = (a + b) / 2
        a, b = (m, b) if f(m) < total else (a, m)
    y = [min(hi, max(lo, b * v)) for v in x]
    base = [math.floor(v) for v in y]
    short = int(round(total - sum(base)))
    for i in sorted((i for i in range(L) if base[i] < hi), key=lambda i: y[i] - base[i], reverse=True)[:short]:
        base[i] += 1
    out = [int(v) for v in base]
    assert sum(out) == total and min(out) >= lo and max(out) <= hi, (out, sum(out))
    return out


def window_attention(mod, args_, kwargs, t, window):
    """Attention of the `window` queries ending at t over keys [0, t), rebuilt from a LlamaAttention pre-hook's
    inputs (post-RoPE, GQA expanded). (bsz, heads, window, t), float32, rows sum to 1."""
    hs = kwargs.get("hidden_states", args_[0] if args_ else None)
    cos, sin = kwargs["position_embeddings"]
    bsz, n, _ = hs.shape
    hd = mod.head_dim
    q = mod.q_proj(hs).view(bsz, n, -1, hd).transpose(1, 2)
    k = mod.k_proj(hs).view(bsz, n, -1, hd).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = repeat_kv(k, q.shape[1] // k.shape[1])
    att = (q[:, :, t - window : t].float() @ k[:, :, :t].float().transpose(-1, -2)) / math.sqrt(hd)
    pos = torch.arange(t, device=att.device)
    qpos = torch.arange(t - window, t, device=att.device)
    return att.masked_fill(pos.view(1, 1, 1, t) > qpos.view(1, 1, -1, 1), float("-inf")).softmax(-1)


def demand(att, rho):
    """Smallest number of top keys whose attention sums to >= rho, per row."""
    return (att.sort(dim=-1, descending=True).values.cumsum(-1) < rho).sum(-1) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    ap.add_argument("--data", default="data/math.jsonl")
    ap.add_argument("--rows", default="350:500")
    ap.add_argument("--n_probes", type=int, default=8)
    ap.add_argument("--gen", type=int, default=2048)
    ap.add_argument("--rho", type=float, default=0.93)
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--every", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    a, b = map(int, args.rows.split(":"))
    rows = [json.loads(l) for l in open(args.data)]
    picks = sorted(random.Random(0).sample(range(a, b), args.n_probes))

    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map="auto",
                                                 attn_implementation="sdpa")
    model.eval()
    layers = model.model.layers
    L = len(layers)
    sums, counts = [0.0] * L, [0] * L
    state = {"points": None}

    def make_hook(li):
        def hook(mod, args_, kwargs):
            for t in state["points"]:
                d = demand(window_attention(mod, args_, kwargs, t, args.window), args.rho)  # (1, H, W)
                sums[li] += d.float().sum().item()
                counts[li] += d.numel()
            return None
        return hook

    probes = []
    t0 = time.time()
    for j, r in enumerate(picks):
        prompt = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=rows[r]["problem"])}],
                                         tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
        torch.manual_seed(1000 + j)
        with torch.no_grad():
            out = model.generate(ids, do_sample=True, temperature=0.6, top_p=0.95, max_new_tokens=args.gen,
                                 pad_token_id=tok.eos_token_id)
        n = out.shape[1]
        state["points"] = list(range(args.budget, n, args.every))
        if not state["points"]:
            probes.append({"row": r, "unique_id": rows[r]["unique_id"], "prompt": ids.shape[1], "length": n,
                           "points": 0})
            continue
        hs_ = [layer.self_attn.register_forward_pre_hook(make_hook(i), with_kwargs=True)
               for i, layer in enumerate(layers)]
        with torch.no_grad():
            model(out, use_cache=False, logits_to_keep=1)
        for h in hs_:
            h.remove()
        probes.append({"row": r, "unique_id": rows[r]["unique_id"], "prompt": ids.shape[1], "length": n,
                       "points": len(state["points"])})
        print(f"probe {j} row {r}: prompt {ids.shape[1]}, length {n}, {len(state['points'])} points, "
              f"{time.time() - t0:.0f}s", flush=True)

    raw = [s / c for s, c in zip(sums, counts)]
    budgets = allocate(raw, args.budget)
    res = {"settings": vars(args), "probes": probes, "raw_demand": raw, "budgets": budgets,
           "uniform": [args.budget] * L, "sum": sum(budgets),
           "note": "ReasonAlloc layer tier (2606.11164): gamma 0.5, clip [0.25, 2] x mean, rho 0.93; "
                   "iterated clip-renormalise + largest remainder (see docstring)"}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("raw demand:", [round(x, 1) for x in raw])
    print("budgets:   ", budgets, "sum", sum(budgets))


if __name__ == "__main__":
    main()
