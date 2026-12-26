"""Unit checks for SR-KV (rkv/compression/sr_kv.py). Run from R-KV/HuggingFace:

    PYTHONPATH=$PWD python3 ../../tools/test_srkv.py

PYTHONPATH matters: without it `rkv` resolves to the installed R-KV/rkv package,
which has no SRKV. CUDA_VISIBLE_DEVICES="" runs it on the CPU.
"""

import torch

from rkv.compression import R1KV, SRKV
from rkv.compression.sr_kv import _DUP_STATS, similarity_matrix_and_score
from rkv.utils import cal_similarity

dev = "cuda" if torch.cuda.is_available() else "cpu"
B, W = 512, 8
CFG = dict(budget=B, window_size=W, kernel_size=7, mix_lambda=0.1, retain_ratio=0.2, retain_direction="last")


def inputs(seed, t=B + 128, dup=0):
    """Llama-8B shapes: 32 query heads over 8 KV heads, head_dim 128, bf16."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = torch.randn(1, 8, t, 128, generator=g)
    if dup:  # plant near-copies of the first `dup` keys
        k[:, :, dup : 2 * dup] = k[:, :, :dup] + 0.01 * torch.randn(1, 8, dup, 128, generator=g)
    q = torch.randn(1, 32, W, 128, generator=g)
    v = torch.randn(1, 8, t, 128, generator=g)
    return [x.to(dev, torch.bfloat16) for x in (k, q, v)]


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


# 1. the similarity helper reproduces cal_similarity's score exactly
k, q, v = inputs(0)
_, score = similarity_matrix_and_score(k, retain_ratio=0.2)
check("similarity score == cal_similarity", torch.equal(score, cal_similarity(k, retain_ratio=0.2)))

# 2. tau = beta = 0 is bit-identical to R-KV, over several seeds and lengths
same = True
for s in range(5):
    k, q, v = inputs(s, t=B + 1 + 37 * s)
    ka, va = R1KV(**CFG).update_kv(k, q, v)
    kb, vb = SRKV(**CFG).update_kv(k, q, v)
    same &= torch.equal(ka, kb) and torch.equal(va, vb)
check("tau=0 beta=0 bit-identical to R1KV", same)

# 3. sampling: exact budget, no repeats, window kept, global RNG untouched
k, q, v = inputs(1)
before_cpu, before_gpu = torch.get_rng_state(), (torch.cuda.get_rng_state() if dev == "cuda" else None)
srkv = SRKV(**CFG, srkv_tau=0.5, srkv_beta=1.0, srkv_rounds=4, srkv_seed=7)
ko, vo = srkv.update_kv(k, q, v)
after_cpu, after_gpu = torch.get_rng_state(), (torch.cuda.get_rng_state() if dev == "cuda" else None)
check("output length == budget", ko.shape[-2] == B and vo.shape[-2] == B)
check("recent window kept verbatim", torch.equal(ko[:, :, -W:], k[:, :, -W:]))
cos, _ = similarity_matrix_and_score(k)
idx = srkv.select(torch.randn(1, 8, k.shape[-2] - W, device=dev), cos[:, :, :-W, :-W])
check("no index kept twice", all(len(set(r.tolist())) == B - W for r in idx[0]))
check("global CPU RNG untouched", torch.equal(before_cpu, after_cpu))
if dev == "cuda":
    check("global CUDA RNG untouched", torch.equal(before_gpu, after_gpu))

# 4. temperature endpoints: tiny tau recovers top-k, huge tau ~ uniform
z = torch.randn(1, 8, 2000, device=dev)
cos0 = torch.zeros(1, 8, 2000, 2000, device=dev)
top = set(z.topk(B - W).indices[0, 0].tolist())
cold = set(SRKV(**CFG, srkv_tau=1e-4).select(z, cos0)[0, 0].tolist())
hot = set(SRKV(**CFG, srkv_tau=1e4).select(z, cos0)[0, 0].tolist())
check(f"tau=1e-4 overlap with top-k {len(top & cold) / len(top):.3f} > 0.99", len(top & cold) / len(top) > 0.99)
check(f"tau=1e4 overlap with top-k {len(top & hot) / len(top):.3f} ~ chance {(B - W) / 2000:.3f}",
      abs(len(top & hot) / len(top) - (B - W) / 2000) < 0.08)

# 5. the set penalty reduces kept near-duplicates
k, q, v = inputs(2, dup=200)
rates = {}
for beta in (0.0, 2.0):
    for key in _DUP_STATS:
        _DUP_STATS[key] = 0
    SRKV(**CFG, srkv_beta=beta, srkv_rounds=4, srkv_stats=True).update_kv(k, q, v)
    rates[beta] = _DUP_STATS["dup@0.9"] / _DUP_STATS["kept"]
check(f"planted duplicates kept: beta=0 {rates[0.0]:.3f} -> beta=2 {rates[2.0]:.3f}", rates[2.0] < rates[0.0])

# 6. deterministic set-aware mode (tau=0, beta>0) is repeatable
a = SRKV(**CFG, srkv_beta=1.0).select(z, cos0)
b = SRKV(**CFG, srkv_beta=1.0).select(z, cos0)
check("tau=0 beta>0 deterministic", torch.equal(a, b))

# 7. beta keeps its effect as tau shrinks (penalty applied before 1/tau)
k, q, v = inputs(2, dup=200)
for key in _DUP_STATS:
    _DUP_STATS[key] = 0
SRKV(**CFG, srkv_tau=0.05, srkv_beta=2.0, srkv_rounds=4, srkv_stats=True).update_kv(k, q, v)
r = _DUP_STATS["dup@0.9"] / _DUP_STATS["kept"]
check(f"small tau still de-duplicates: {r:.3f} < beta=0 {rates[0.0]:.3f}", r < rates[0.0])

# 8. keys with a shared direction (as in the real model, where 94% of kept keys
#    have raw cos > 0.7): count planted pairs (i, i+200) with BOTH copies kept
g = torch.Generator(device="cpu").manual_seed(3)
n = 1000
base = torch.randn(1, 8, n, 128, generator=g)
base[:, :, 200:400] = base[:, :, :200] + 0.05 * torch.randn(1, 8, 200, 128, generator=g)
base = (base + 4.0 * torch.randn(1, 8, 1, 128, generator=g)).to(dev)
def cosm(x):
    x = x / x.norm(dim=-1, keepdim=True)
    c = x @ x.transpose(-1, -2); c.diagonal(dim1=-2, dim2=-1).zero_(); return c
raw = cosm(base)
cen = cosm(base - base.mean(dim=-2, keepdim=True))
z = torch.randn(1, 8, n, device=dev)
pairs = {}
for name, pen, beta in (("none", raw, 0.0), ("raw", raw, 2.0), ("centred", cen, 2.0)):
    kept = torch.zeros(1, 8, n, dtype=torch.bool, device=dev)
    kept.scatter_(-1, SRKV(**CFG, srkv_tau=0.0, srkv_beta=beta, srkv_rounds=4).select(z, pen), True)
    pairs[name] = int((kept[..., :200] & kept[..., 200:400]).sum())
check(f"pairs kept twice: no penalty {pairs['none']}, raw {pairs['raw']}, centred {pairs['centred']}",
      pairs["centred"] < pairs["raw"] and pairs["centred"] < pairs["none"])
kp, vp = SRKV(**CFG, srkv_center=True).update_kv(*inputs(4))
ka, va = R1KV(**CFG).update_kv(*inputs(4))
check("center flag without beta is still bit-identical to R1KV", torch.equal(kp, ka) and torch.equal(vp, va))

# 9. split budget (Arms A/B): exact size, no repeats, window kept, global RNG untouched
from rkv.compression.sr_kv import LOOP_STATE, repetition_fraction
ARM = dict(CFG, srkv_tau=1.0, srkv_beta=1.0, srkv_center=True, srkv_protect=64, srkv_explore=64)
k, q, v = inputs(5)
before_cpu = torch.get_rng_state()
ko, vo = SRKV(**ARM).update_kv(k, q, v)
check("split: output length == budget", ko.shape[-2] == B and vo.shape[-2] == B)
check("split: recent window kept verbatim", torch.equal(ko[:, :, -W:], k[:, :, -W:]))
check("split: global CPU RNG untouched", torch.equal(before_cpu, torch.get_rng_state()))
n = k.shape[-2] - W
z = torch.randn(1, 8, n, device=dev)
vr = torch.rand(1, 8, n, device=dev)
idx = SRKV(**ARM).select_split(z, torch.zeros(1, 8, n, n, device=dev), vr)
check("split: no index kept twice", all(len(set(r.tolist())) == B - W for r in idx[0]))

# 10. protection: sinks first, then the largest value ranges, all kept
vr2 = vr.clone(); vr2[..., :4] = -1.0  # sinks have small range, as in real models
idx = SRKV(**ARM).select_split(z, torch.zeros(1, 8, n, n, device=dev), vr2)
sinks_first = all(set(r[:4].tolist()) == {0, 1, 2, 3} for r in idx[0])
top_vr = vr2[..., 4:].topk(60).indices + 4
check("split: sinks at positions 0-3", sinks_first)
check("split: top value-range tokens all kept",
      all(set(t.tolist()) <= set(r.tolist()) for t, r in zip(top_vr[0], idx[0])))

# 11. importance slots are plain top-k (beta = 0); stuck mode widens the explore slice
cos0 = torch.zeros(1, 8, n, n, device=dev)
nb = dict(CFG, srkv_tau=1.0, srkv_explore=64, srkv_explore_stuck=128)
def has_top(sel, m):
    return all(set(t.tolist()) <= set(r.tolist()) for t, r in zip(z.topk(m).indices[0], sel[0]))
LOOP_STATE["stuck"] = False
calm = SRKV(**nb).select_split(z, cos0, vr)
LOOP_STATE["stuck"] = True
stuck = SRKV(**nb).select_split(z, cos0, vr)
LOOP_STATE["stuck"] = False
check("calm: top 440 by score kept", has_top(calm, B - W - 64))
check("stuck: top 376 by score kept, size unchanged", has_top(stuck, B - W - 128) and stuck.shape[-1] == B - W)
check("stuck: explore slice really larger (fewer of the top 440 kept)",
      sum(len(set(z.topk(440).indices[0, h].tolist()) & set(stuck[0, h].tolist())) for h in range(8))
      < sum(len(set(z.topk(440).indices[0, h].tolist()) & set(calm[0, h].tolist())) for h in range(8)))

# 12. loop detector: random text ~0, a repeated paragraph ~1
g = torch.Generator().manual_seed(0)
rand_ids = torch.randint(0, 32000, (3000,), generator=g).tolist()
para = torch.randint(0, 32000, (300,), generator=g).tolist()
loop_ids = rand_ids[:1000] + para * 7
check(f"repetition: random {repetition_fraction(rand_ids):.2f}, looping {repetition_fraction(loop_ids):.2f}",
      repetition_fraction(rand_ids) < 0.05 and repetition_fraction(loop_ids) > 0.9)

# 13. random baseline (Session 14): prompt always kept and first again, exact budget, window kept, RNG untouched
from rkv.compression.sr_kv import PROMPT_STATE, reset_noise
PROMPT_STATE["len"] = P = 150
RND = dict(CFG, srkv_random=True)
k, q, v = inputs(6)
n = k.shape[-2] - W
before_cpu = torch.get_rng_state()
ko, vo = SRKV(**RND).update_kv(k, q, v)
check("random: output length == budget", ko.shape[-2] == B and vo.shape[-2] == B)
check("random: recent window kept verbatim", torch.equal(ko[:, :, -W:], k[:, :, -W:]))
check("random: global CPU RNG untouched", torch.equal(before_cpu, torch.get_rng_state()))
idx = SRKV(**RND).select_random(k)
check("random: no index kept twice", all(len(set(r.tolist())) == B - W for r in idx[0]))
check("random: prompt kept, in the first slots", all(set(r[:P].tolist()) == set(range(P)) for r in idx[0]))
rest = idx[0, :, P:].float().mean().item()
check(f"random: rest spread over the trace (mean position {rest:.0f} ~ {(P + n - 1) / 2:.0f})",
      abs(rest - (P + n - 1) / 2) < 0.05 * n)
PROMPT_STATE["len"] = 0

# 14. reset_noise: a problem's seed fixes its noise whatever ran before; another seed draws differently
sr = SRKV(**CFG, srkv_tau=0.25, srkv_beta=1.0, srkv_center=True)
k, q, v = inputs(7)
reset_noise(123); a, _ = sr.update_kv(k, q, v)
b, _ = sr.update_kv(k, q, v)
reset_noise(123); c, _ = sr.update_kv(k, q, v)
reset_noise(124); d, _ = sr.update_kv(k, q, v)
check("noise: stream advances without a reset", not torch.equal(a, b))
check("noise: reset_noise(seed) repeats the draw exactly", torch.equal(a, c))
check("noise: a different problem seed draws differently", not torch.equal(a, d))

# 15. a batch of k = 4 samples: each row is compressed exactly as it would be alone (deterministic paths)
ks, qs, vs = zip(*(inputs(10 + s) for s in range(4)))
kb, qb, vb = (torch.cat(x) for x in (ks, qs, vs))
for name, cfg in [("R-KV path", CFG), ("set-aware tau=0 beta=1", dict(CFG, srkv_beta=1.0, srkv_center=True))]:
    ob, _ = SRKV(**cfg).update_kv(kb, qb, vb)
    same = sum(torch.equal(ob[s : s + 1], SRKV(**cfg).update_kv(ks[s], qs[s], vs[s])[0]) for s in range(4))
    check(f"batch ({name}): shape {tuple(ob.shape)}, {same}/4 rows bit-identical to batch 1",
          tuple(ob.shape) == (4, 8, B, 128) and same == 4)

print("all SR-KV checks passed")
