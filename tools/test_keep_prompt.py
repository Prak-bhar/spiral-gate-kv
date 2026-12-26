"""Unit checks for rule E's arm, R-KV + keep the prompt (sr_kv.py --srkv_keep_prompt). Run from R-KV/HuggingFace:

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD python3 ../../tools/test_keep_prompt.py

Checks, on Llama-8B shapes (8 KV / 32 query heads) and Qwen-7B shapes (4 KV / 28 query heads), bf16:
  1. flag off: byte-identical to SRKV at tau = beta = 0 and to upstream R1KV, whatever PROMPT_STATE says;
  2. flag on: exact budget, window verbatim, every prompt key kept and in the first slots of every head, the other
     kept keys a subset of what plain R-KV keeps among the generated tokens (pinning only displaces R-KV's weakest);
  3. the prompt survives a second compression (the invariant that it sits first again);
  4. prompt longer than the candidate slots: the first budget - window positions are kept;
  5. PROMPT_STATE["len"] = 0: identical to plain R-KV;
  6. illegal combinations raise; the global RNG is untouched;
  7. stats: kp_events / kp_pinned counted, kp_missing == 0; the dup file has no kp keys when the flag is off;
  8. a batch of K = 4 rows is compressed row by row exactly as alone.
"""
import json
import os
import tempfile

import torch

from rkv.compression import R1KV, SRKV
from rkv.compression import sr_kv
from rkv.compression.sr_kv import PROMPT_STATE, _KP_STATS

dev = "cuda" if torch.cuda.is_available() else "cpu"
B, W = 512, 8
CFG = dict(budget=B, window_size=W, kernel_size=7, mix_lambda=0.1, retain_ratio=0.2, retain_direction="last")
KP = dict(CFG, srkv_keep_prompt=True)
n_checks = 0


def check(name, ok):
    global n_checks
    n_checks += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


def inputs(seed, kv=8, qh=32, t=B + 128):
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = torch.randn(1, kv, t, 128, generator=g)
    q = torch.randn(1, qh, W, 128, generator=g)
    v = torch.randn(1, kv, t, 128, generator=g)
    return [x.to(dev, torch.bfloat16) for x in (k, q, v)]


def sources(out, k):
    """For each head, the input position each kept (non-window) output row came from."""
    n = k.shape[-2] - W
    eq = (out[0, :, : B - W, None, :] == k[0, :, None, :n, :]).all(-1)  # (heads, B - W, n)
    assert bool((eq.sum(-1) == 1).all()), "every kept row must match exactly one input row"
    return eq.float().argmax(-1)  # (heads, B - W)


for label, kv, qh in [("Llama shapes", 8, 32), ("Qwen shapes", 4, 28)]:
    print(f"--- {label}")
    for P in (150, 37):
        PROMPT_STATE["len"] = P
        k, q, v = inputs(P + kv, kv, qh)
        # 1. flag off
        a, av = SRKV(**CFG).update_kv(k, q, v)
        b, bv = SRKV(**CFG, srkv_keep_prompt=False).update_kv(k, q, v)
        c, cv = R1KV(**CFG).update_kv(k, q, v)
        check(f"P={P} off: identical to SRKV tau=beta=0 and to R1KV",
              torch.equal(a, b) and torch.equal(av, bv) and torch.equal(a, c) and torch.equal(av, cv))
        # 2. flag on
        rng = torch.get_rng_state()
        ko, vo = SRKV(**KP).update_kv(k, q, v)
        check(f"P={P} on: global RNG untouched", torch.equal(rng, torch.get_rng_state()))
        check(f"P={P} on: output length == budget", ko.shape[-2] == B and vo.shape[-2] == B)
        check(f"P={P} on: recent window kept verbatim", torch.equal(ko[:, :, -W:], k[:, :, -W:]) and
              torch.equal(vo[:, :, -W:], v[:, :, -W:]))
        src, plain = sources(ko, k), sources(a, k)
        check(f"P={P} on: every prompt key kept, in the first {P} slots of every head",
              all(set(r[:P].tolist()) == set(range(P)) for r in src))
        check(f"P={P} on: values follow their keys", torch.equal(vo[0, :, : B - W], v[0].gather(
              1, src.unsqueeze(-1).expand(-1, -1, 128))))
        lost = [P - int((r < P).sum()) for r in plain]
        # R-KV's score tensor as select() receives it, for plain R-KV and for the arm (bf16 scores tie a lot, so
        # compare scores, not kept sets: two topk calls with different k may break ties differently)
        seen, orig = [], SRKV.select
        SRKV.select = lambda self, fs, cos, g=None: (seen.append(fs.clone()), orig(self, fs, cos, g))[1]
        SRKV(**CFG).update_kv(k, q, v); SRKV(**KP).update_kv(k, q, v)
        SRKV.select = orig
        fs_plain, fs_kp = seen
        check(f"P={P} on: R-KV's score untouched outside the prompt, +inf on it",
              torch.equal(fs_kp[..., P:], fs_plain[..., P:]) and bool(torch.isinf(fs_kp[..., :P]).all()))
        n = k.shape[-2] - W
        valid = True
        for h in range(kv):
            kept = set(src[h, P:].tolist()); gone = sorted(set(range(P, n)) - kept)
            s = fs_plain[0, h].float()
            valid &= len(kept) == B - W - P and bool(s[sorted(kept)].min() >= s[gone].max())
        check(f"P={P} on: the other {B - W - P} slots are R-KV's top scores among the generated tokens (ties allowed); "
              f"plain R-KV evicts {min(lost)}-{max(lost)} of the {P} prompt keys per head", valid)
        check(f"P={P} on: the arm differs from plain R-KV here", not torch.equal(ko, a))
        # 3. second compression: 128 new tokens, compress again
        g = torch.Generator(device="cpu").manual_seed(99)
        k2 = torch.cat([ko, torch.randn(1, kv, 128, 128, generator=g).to(dev, torch.bfloat16)], dim=2)
        v2 = torch.cat([vo, torch.randn(1, kv, 128, 128, generator=g).to(dev, torch.bfloat16)], dim=2)
        q2 = torch.randn(1, qh, W, 128, generator=g).to(dev, torch.bfloat16)
        k3, _ = SRKV(**KP).update_kv(k2, q2, v2)
        check(f"P={P} on: the prompt survives a second compression, first again",
              all(set(r[:P].tolist()) == set(range(P)) for r in sources(k3, k2)) and
              all(set(map(tuple, k3[0, h, :P].float().tolist())) == set(map(tuple, k[0, h, :P].float().tolist()))
                  for h in range(kv)))

    # 4. prompt longer than the candidate slots
    PROMPT_STATE["len"] = 600
    k, q, v = inputs(5, kv, qh)
    ko, _ = SRKV(**KP).update_kv(k, q, v)
    check("P=600 > budget - window: the first 504 positions are kept",
          all(set(r.tolist()) == set(range(B - W)) for r in sources(ko, k)))
    # 5. no prompt recorded
    PROMPT_STATE["len"] = 0
    check("P=0: identical to plain R-KV", torch.equal(SRKV(**KP).update_kv(k, q, v)[0], R1KV(**CFG).update_kv(k, q, v)[0]))

# 6. illegal combinations
for bad in [dict(srkv_tau=0.25), dict(srkv_beta=1.0), dict(srkv_random=True), dict(srkv_tau=0.25, srkv_persist=True),
            dict(srkv_tau=0.25, srkv_explore=16), dict(srkv_protect=16)]:
    try:
        SRKV(**KP, **bad); raised = False
    except AssertionError:
        raised = True
    check(f"keep_prompt with {bad} raises", raised)

# 7. stats
for key in _KP_STATS:
    _KP_STATS[key] = 0
PROMPT_STATE["len"] = 150
k, q, v = inputs(8)
for _ in range(3):
    SRKV(**KP, srkv_stats=True).update_kv(k, q, v)
check(f"stats: {_KP_STATS}", _KP_STATS == {"kp_events": 3, "kp_pinned": 450, "kp_missing": 0})
SRKV(**KP).update_kv(k, q, v)
check("stats: nothing counted without srkv_stats", _KP_STATS["kp_events"] == 3)
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "dup.json"); os.environ["SRKV_STATS"] = path
    sr_kv._dump_dup_stats(); on = json.load(open(path))
    for key in _KP_STATS:
        _KP_STATS[key] = 0
    sr_kv._dump_dup_stats(); off = json.load(open(path))
    del os.environ["SRKV_STATS"]
check("dup file: kp keys written when the flag ran, absent when it did not",
      on["kp_missing"] == 0 and on["kp_events"] == 3 and not any(x.startswith("kp_") for x in off))

# 8. a batch of K = 4 rows
ks, qs, vs = zip(*(inputs(20 + s) for s in range(4)))
kb, qb, vb = (torch.cat(x) for x in (ks, qs, vs))
ob, _ = SRKV(**KP).update_kv(kb, qb, vb)
same = sum(torch.equal(ob[s : s + 1], SRKV(**KP).update_kv(ks[s], qs[s], vs[s])[0]) for s in range(4))
check(f"batch: shape {tuple(ob.shape)}, {same}/4 rows bit-identical to batch 1", tuple(ob.shape) == (4, 8, B, 128) and same == 4)
PROMPT_STATE["len"] = 0

print(f"all {n_checks} keep-prompt checks passed")
