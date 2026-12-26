"""Session 31: why does random b512 beat R-KV b512 on R1-Distill-Qwen-7B (+7.8 [+4.2, +11.2] at n = 100)?

Teacher-forced replay of saved traces through the model, patched exactly as run_math.py patches it, on the CPU (the
GPU stays with the queue). Each trace (the prompt built as run_math.py builds it, plus the saved output re-tokenized)
is fed one token at a time with its true cache_position, so compression fires at the same steps as in the run
(model.length % 128 == 0). The selection is SRKV's with the run's settings (budget, window 8, lambda 0.1, retain 0.2,
"last"): tau = beta = 0 is R-KV (byte-identical to upstream R1KV; the Qwen smoke checked this on the GPU), and
--srkv_random keeps the prompt plus a uniform random subset of the rest, per head. Each trace is replayed under both
rules, so any difference in what is kept comes from the rule alone, on the same text.

A wrapper around SRKV.keep carries, per layer and KV head, the original position of every cache slot. After each
compression step it logs, averaged over layers x KV heads, the share still in the cache of
  prompt   the prompt's tokens
  digit    generated tokens whose text contains a digit 0-9
  other    the other generated tokens
plus per-layer values, and how often the model's argmax equals the trace's next token (a check that the replay feeds
the model what it saw: a wrong template or tokenization drops it sharply).

    cd R-KV/HuggingFace && source .venv-gpu/bin/activate
    PYTHONPATH=$PWD python3 ../../tools/replay_selection.py --model <path or hub id> --budget 512 --max_new 2048 \\
        --traces '<glob of run_math.py output files>' --pick test/algebra/1072.json:0 ... --out <jsonl>
"""
import argparse
import glob
import json
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--budget", type=int, default=512)
ap.add_argument("--max_new", type=int, default=2048, help="replay at most this many generated tokens per trace")
ap.add_argument("--traces", required=True, help="glob of run_math.py output files holding the picked traces")
ap.add_argument("--pick", nargs="+", required=True, help="UNIQUE_ID:K = the K-th sample (file order) of that problem")
ap.add_argument("--rules", default="rkv,random")
ap.add_argument("--threads", type=int, default=20)
ap.add_argument("--out", required=True)
args = ap.parse_args()
torch.set_num_threads(args.threads)

from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache  # noqa: E402
from rkv.monkeypatch import replace_llama, replace_qwen2  # noqa: E402
from rkv.compression.sr_kv import SRKV, PROMPT_STATE  # noqa: E402
from run_math import prompt_template  # noqa: E402

WINDOW = 8
config = {  # run_math.py's compression_config for srkv_run.sh's R-KV arm (METHOD=srkv, TAU=BETA=0, ROUNDS=1)
    "method": "srkv",
    "method_config": dict(budget=args.budget, window_size=WINDOW, mix_lambda=0.1, retain_ratio=0.2,
                          retain_direction="last", first_tokens=4, srkv_tau=0.0, srkv_beta=0.0, srkv_rounds=1,
                          srkv_seed=0, srkv_stats=False, srkv_center=False, srkv_protect=0, srkv_explore=0,
                          srkv_explore_stuck=-1, srkv_sinks=4, srkv_random=False, srkv_persist=False),
    "compression": None,
    "update_kv": True,
}
(replace_llama if "llama" in args.model.lower() else replace_qwen2)(config)
tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                             use_cache=True, attn_implementation="sdpa")
model.eval()
model.config.update({"divide_method": "step_length", "divide_length": 128, "compression_content": "all"})
layers = model.model.layers
clusters = [ly.self_attn.kv_cluster for ly in layers]
for i, c in enumerate(clusters):
    c._layer = i
H = model.config.num_key_value_heads

# ---- position tracking: wrap SRKV.keep (called by both the R-KV and the random path) ----
POS, LAST, TRUE_LEN, FIRED = {}, {}, [0], set()
_orig_keep = SRKV.keep


def keep(self, key_states, value_states, indices):
    l = self._layer
    cur = torch.cat([POS[l], torch.arange(LAST[l], TRUE_LEN[0]).expand(H, -1)], dim=-1)
    assert cur.shape[-1] == key_states.shape[-2], (l, cur.shape, key_states.shape)
    POS[l] = torch.cat([cur[:, :-WINDOW].gather(-1, indices[0].cpu()), cur[:, -WINDOW:]], dim=-1)
    LAST[l] = TRUE_LEN[0]
    FIRED.add(l)
    return _orig_keep(self, key_states, value_states, indices)


SRKV.keep = keep

# ---- traces ----
rows = {}
for f in sorted(glob.glob(args.traces)):
    for r in map(json.loads, open(f)):
        rows.setdefault(r["unique_id"], []).append(r)


def retention(cls, n_seen):
    """Per layer: share of prompt / gen-digit / gen-other positions seen so far that are still in the cache."""
    tot = torch.bincount(cls[:n_seen], minlength=3).clamp(min=1).float()
    per = []
    for l in range(len(layers)):
        k = POS[l]
        c = torch.stack([(cls[k] == j).sum(-1) for j in range(3)], dim=-1).float() / tot  # (H, 3)
        per.append(c.mean(0))
    return torch.stack(per)  # (layers, 3)


out = open(args.out, "a")
for pick in args.pick:
    uid, k = pick.rsplit(":", 1)
    r = rows[uid][int(k)]
    prompt = tok.apply_chat_template([{"role": "user", "content": prompt_template.format(question=r["question"])}],
                                     tokenize=False, add_generation_prompt=True)
    ids_p = tok(prompt, add_special_tokens=False).input_ids
    ids_o = tok.encode(r["output"], add_special_tokens=False)
    P = len(ids_p)
    assert P == r["prefill_tokens"], f"{uid}: prompt {P} tokens, the run had {r['prefill_tokens']}"
    ids = ids_p + ids_o[: args.max_new]
    pieces = tok.convert_ids_to_tokens(ids)
    is_dig = torch.tensor([any(ch.isdigit() and ch.isascii() for ch in tok.convert_tokens_to_string([p]))
                           for p in pieces])
    cls = torch.where(torch.arange(len(ids)) < P, 0, torch.where(is_dig, 1, 2))
    for rule in args.rules.split(","):
        for c in clusters:
            c.random = rule == "random"
        model.__dict__.pop("length", None)  # as run_math.py does per problem
        model.config.compression = None     # first-problem state: the prefill takes the prefill branch
        PROMPT_STATE["len"] = P
        cache = DynamicCache()
        for l in range(len(layers)):
            POS[l] = torch.empty((H, 0), dtype=torch.long); LAST[l] = 0
        events, agree, t0 = [], 0, time.time()
        with torch.no_grad():
            for i in range(P - 1, len(ids)):
                x = ids[: P] if i == P - 1 else [ids[i]]
                start = 0 if i == P - 1 else i
                TRUE_LEN[0] = i + 1
                FIRED.clear()
                o = model(input_ids=torch.tensor([x]), past_key_values=cache, use_cache=True,
                          cache_position=torch.arange(start, i + 1), position_ids=torch.arange(start, i + 1)[None],
                          logits_to_keep=1)
                if i + 1 < len(ids):
                    agree += int(o.logits[0, -1].argmax().item() == ids[i + 1])
                if FIRED:
                    assert len(FIRED) == len(layers), f"only {len(FIRED)} layers compressed"
                    ret = retention(cls, i + 1)
                    events.append(dict(gen=i + 1 - P, cache=int(POS[0].shape[-1]),
                                       prompt=ret[:, 0].mean().item(), digit=ret[:, 1].mean().item(),
                                       other=ret[:, 2].mean().item(), per_layer=ret.tolist()))
        n = len(ids) - P
        rec = dict(model=args.model, budget=args.budget, rule=rule, uid=uid, sample=int(k), P=P,
                   output_tokens=r["output_tokens"], retokenized=len(ids_o), replayed=n,
                   digit_share=float((cls[P:] == 1).float().mean()), argmax_agree=agree / max(1, n - 1),
                   seconds=round(time.time() - t0), events=events)
        out.write(json.dumps(rec) + "\n"); out.flush()
        ev = [e for e in events if e["gen"] > 0]
        m = lambda key: sum(e[key] for e in ev) / max(1, len(ev))
        print(f"{uid}:{k} {rule:6} P={P} replayed {n} (run {r['output_tokens']}, retok {len(ids_o)}) digits "
              f"{100 * rec['digit_share']:.0f}%  agree {100 * rec['argmax_agree']:.0f}%  {len(ev)} compressions  "
              f"mean kept: prompt {m('prompt'):.2f} digit {m('digit'):.2f} other {m('other'):.2f}  "
              f"[{rec['seconds']} s]", flush=True)
