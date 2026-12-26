"""Unit checks for the AvoKV-E reimplementation (rkv/compression/avokv.py). Run from R-KV/HuggingFace:

    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES="" python3 ../../tools/test_avokv.py

Each scoring term is compared with a slow, literal transcription of the paper's equation (float64 loops),
then selection and the all-layer gather are checked on a fake cache.
"""
import math

import numpy as np
import torch

from rkv.compression import R1KV, SRKV, SnapKV, StreamingLLM, H2O, AvoKV
from rkv.compression.avokv import SINKS, payload, percentile_rank, read_pressure, redundancy

torch.manual_seed(0)


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


def close(a, b, tol=1e-5):
    return torch.allclose(a.double(), b.double(), atol=tol, rtol=tol)


# 1. percentile rank (Eq. 8), average ranks for ties
check("rank: [3, 1, 2] -> [1, 0, .5]", torch.equal(percentile_rank(torch.tensor([[3.0, 1.0, 2.0]])), torch.tensor([[1.0, 0.0, 0.5]])))
check("rank: ties averaged, [1, 1, 2, 0] -> [.5, .5, 1, 0]",
      close(percentile_rank(torch.tensor([[1.0, 1.0, 2.0, 0.0]])), torch.tensor([[0.5, 0.5, 1.0, 0.0]])))
check("rank: all tied -> all .5", torch.equal(percentile_rank(torch.ones(2, 5)), torch.full((2, 5), 0.5)))

# 2. read pressure (Eq. 5): mean over the last W queries and all query heads of the causal softmax attention
bsz, hq, hkv, W, L, d = 2, 8, 2, 4, 20, 16
q, k = torch.randn(bsz, hq, W, d), torch.randn(bsz, hkv, L, d)
ref = torch.zeros(bsz, L, dtype=torch.float64)
for b_ in range(bsz):
    for h in range(hq):
        for j in range(W):
            t = L - W + j  # this query's position; it sees keys 0..t
            logit = [float(q[b_, h, j].double() @ k[b_, h // (hq // hkv), i].double()) / math.sqrt(d) for i in range(t + 1)]
            z = np.exp(np.array(logit) - max(logit))
            ref[b_, : t + 1] += torch.from_numpy(z / z.sum())
ref /= hq * W
check("read pressure == literal Eq. 5 (GQA, causal)", close(read_pressure(q, k), ref))

# 3. key redundancy (Eq. 6): mean over KV heads of max cosine to another candidate
n = 12
kc = torch.randn(bsz, hkv, n, d)
ref = torch.zeros(bsz, n, dtype=torch.float64)
for b_ in range(bsz):
    for h in range(hkv):
        for i in range(n):
            ref[b_, i] += max(float(torch.cosine_similarity(kc[b_, h, i].double(), kc[b_, h, j].double(), dim=0))
                              for j in range(n) if j != i) / hkv
check("redundancy == literal Eq. 6 (self excluded)", close(redundancy(kc), ref))

# 4. value payload (Eq. 7): ||v_i|| / (median ||v_j|| + eps), median as numpy's (even n interpolates)
vc = torch.randn(bsz, hkv, n, d)
ref = torch.zeros(bsz, n, dtype=torch.float64)
for b_ in range(bsz):
    for h in range(hkv):
        norms = vc[b_, h].double().norm(dim=-1).numpy()
        ref[b_] += torch.from_numpy(norms / (np.median(norms) + 1e-6)) / hkv
check("payload == literal Eq. 7 (numpy median)", close(payload(vc), ref))

# 5. W_delay rule and guards
check("delay: budget 512 -> 32, 256 -> 32, 1024 -> 8",
      (AvoKV(budget=512).delay, AvoKV(budget=256).delay, AvoKV(budget=1024).delay) == (32, 32, 8))
for kwargs, why in [(dict(budget=600), "512 < B < 768 refused"), (dict(budget=512, avokv_delay=4), "W_delay < W_obs refused")]:
    try:
        AvoKV(**kwargs)
        check(why, False)
    except ValueError:
        check(why, True)


class FakeCache:
    def __init__(self, keys, values):
        self.key_cache, self.value_cache = list(keys), list(values)


def event(bsz, layers, L, B=64, seed=0):
    """One compression event on a fake cache. Values carry their position in channel 0, so the gather is traceable."""
    g = torch.Generator().manual_seed(seed)
    cmp = [AvoKV(budget=B, window_size=8) for _ in range(layers)]  # one instance per layer, as in modeling.py
    ks = [torch.randn(bsz, 2, L, 16, generator=g) for _ in range(layers)]
    vs = [torch.randn(bsz, 2, L, 16, generator=g) for _ in range(layers)]
    for v in vs:
        v[..., 0] = torch.arange(L, dtype=v.dtype)
    qs = [torch.randn(bsz, 8, 8, 16, generator=g) for _ in range(layers)]
    cache = FakeCache([k.clone() for k in ks], [v.clone() for v in vs])
    for l in range(layers):
        out_k, out_v = cmp[l].update_kv(cache.key_cache[l], qs[l], cache.value_cache[l])
        check_identity = out_k is cache.key_cache[l]
        cache.key_cache[l], cache.value_cache[l] = out_k, out_v
        cmp[l].finalize(cache, l)
    return cmp[0], ks, vs, qs, cache, check_identity


# 6. no-op below budget
c = AvoKV(budget=64, window_size=8)
k6, v6 = torch.randn(1, 2, 64, 16), torch.randn(1, 2, 64, 16)
out = c.update_kv(k6, torch.randn(1, 8, 8, 16), v6)
check("L <= budget: cache untouched, nothing recorded", out[0] is k6 and out[1] is v6 and AvoKV._acc == [])

# 7. a full event over 3 layers, batch 2
B, L, layers = 64, 64 + 127, 3
c, ks, vs, qs, cache, ident = event(2, layers, L, B)
kept = cache.value_cache[0][..., 0].long()  # (bsz, heads, B) positions kept
check("update_kv leaves each layer's cache for finalize", ident)
check("every layer and head cut to the budget", all(x.shape[-2] == B for x in cache.key_cache + cache.value_cache))
check("one keep set: identical across layers and heads",
      all(torch.equal(cache.value_cache[l][..., 0].long(), kept) for l in range(layers)) and torch.equal(kept[:, 0], kept[:, 1]))
pos = kept[:, 0]
check("kept positions sorted and unique", bool((pos[:, 1:] > pos[:, :-1]).all()))
check("4 sinks and the W_delay = 32 most recent kept",
      all(set(range(SINKS)) | set(range(L - 32, L)) <= set(p.tolist()) for p in pos))
n = L - 32
p = torch.stack([read_pressure(q[:, :, -8:], k)[:, :n] for q, k in zip(qs, ks)]).mean(0)
r = torch.stack([redundancy(k[:, :, :n]) for k in ks]).mean(0)
b = torch.stack([payload(v[:, :, :n]) for v in vs]).mean(0)
s = 0.1 * percentile_rank(p) - 0.9 * percentile_rank(r) + 0.05 * percentile_rank(b)
s[:, :SINKS] = float("inf")
want = [set(s[i].topk(B - 32).indices.tolist()) | set(range(n, L)) for i in range(2)]
check("kept set == Eq. 9 on layer-averaged terms", all(set(pos[i].tolist()) == want[i] for i in range(2)))
check("keys gathered at the same positions as values",
      all(torch.equal(cache.key_cache[l], ks[l].gather(2, kept[..., None].expand(-1, -1, -1, 16))) for l in range(layers)))
check("accumulator emptied after the event", AvoKV._acc == [])

# 8. each sequence of a batch is selected on its own
_, _, _, _, solo, _ = event(2, layers, L, B)  # same seed: same tensors
c1 = [AvoKV(budget=B, window_size=8) for _ in range(layers)]
cache1 = FakeCache([k[1:] for k in ks], [v[1:] for v in vs])
for l in range(layers):
    cache1.key_cache[l], cache1.value_cache[l] = c1[l].update_kv(cache1.key_cache[l], qs[l][1:], cache1.value_cache[l])
    c1[l].finalize(cache1, l)
check("batch row 1 alone keeps the same positions as in the batch",
      torch.equal(cache1.value_cache[0][0, 0, :, 0].long(), solo.value_cache[0][1, 0, :, 0].long()))

# 9. with read pressure and payload tied, redundancy decides (weight 0.9, sign -)
n9 = 100
r9 = torch.rand(1, n9)
c9 = AvoKV(budget=64, window_size=8)
keep9 = c9.select(torch.ones(1, n9), r9, torch.ones(1, n9), n9 + 32)[0].tolist()
lowest = set((r9[0, SINKS:].argsort()[: 64 - 32 - SINKS] + SINKS).tolist())
check("ties elsewhere: the least redundant candidates are kept", set(keep9) == set(range(SINKS)) | lowest | set(range(n9, n9 + 32)))

# 10. the modeling.py hook only fires for AvoKV-E
check("no other compressor defines finalize()",
      not any(hasattr(cls, "finalize") for cls in (R1KV, SRKV, SnapKV, StreamingLLM, H2O)) and hasattr(AvoKV, "finalize"))

print("all AvoKV-E checks passed")
