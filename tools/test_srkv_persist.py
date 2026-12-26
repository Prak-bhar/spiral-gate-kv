"""Unit checks for SR-KV-P, persistent Gumbel noise (sr_kv.py, srkv_persist). Run from R-KV/HuggingFace:

    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES="" python3 ../../tools/test_srkv_persist.py [OLD_SR_KV.py]

OLD_SR_KV.py (optional): the frozen sr_kv.py that produced grid_k4 srkv_t025_b1c. Without srkv_persist the
new file must give byte-identical output to it.
"""

import importlib.util
import sys

import torch

from rkv.compression import R1KV, SRKV
from rkv.compression import sr_kv
from rkv.compression.sr_kv import _PERSIST_STATS, reset_noise

dev = "cuda" if torch.cuda.is_available() else "cpu"
B, W = 512, 8
CFG = dict(budget=B, window_size=W, kernel_size=7, mix_lambda=0.1, retain_ratio=0.2, retain_direction="last")
FROZEN = dict(srkv_tau=0.25, srkv_beta=1.0, srkv_rounds=4, srkv_center=True, srkv_seed=0)


def rand(seed, bsz, t, heads=8, d=128):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(bsz, heads, t, d, generator=g).to(dev, torch.bfloat16)


def inputs(seed, t=B + 128, bsz=1):
    return rand(seed, bsz, t), rand(seed + 1000, bsz, W, heads=32), rand(seed + 2000, bsz, t)


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


def run_steps(c, steps, bsz=1, seed=0, record=None):
    """Prefill-sized cache, then `steps` decode compressions of 128 new tokens each, as R-KV runs them."""
    k, q, v = inputs(seed, bsz=bsz)
    outs = []
    for s in range(steps):
        if record is not None:
            orig = c.persistent_gumbel
            def spy(ks, orig=orig):
                g = orig(ks)
                record.append(g.clone())
                return g
            c.persistent_gumbel = spy
        k, v = c.update_kv(k, q, v)
        if record is not None:
            c.persistent_gumbel = orig
        outs.append((k.clone(), v.clone()))
        k = torch.cat([k, rand(seed + 10 + s, bsz, 128)], dim=2)
        v = torch.cat([v, rand(seed + 50 + s, bsz, 128)], dim=2)
        q = rand(seed + 90 + s, bsz, W, heads=32)
    return outs


# 1. tau = 0 never draws noise: persist changes nothing
reset_noise(1)
same = True
for s in range(3):
    k, q, v = inputs(s, t=B + 1 + 37 * s)
    ka, va = R1KV(**CFG).update_kv(k, q, v)
    kb, vb = SRKV(**CFG, srkv_persist=True).update_kv(k, q, v)
    kc, vc = SRKV(**CFG, srkv_beta=1.0, srkv_center=True).update_kv(k, q, v)
    kd, vd = SRKV(**CFG, srkv_beta=1.0, srkv_center=True, srkv_persist=True).update_kv(k, q, v)
    same &= torch.equal(ka, kb) and torch.equal(va, vb) and torch.equal(kc, kd) and torch.equal(vc, vd)
check("tau=0: persist is bit-identical (beta 0 == R1KV, beta 1 == non-persist)", same)

# 2. without persist, the new file == the frozen file, on a multi-step run (needs the old file)
if len(sys.argv) > 1:
    src = open(sys.argv[1]).read().replace("from . import compute_attention_scores",
                                           "from rkv.compression import compute_attention_scores")
    spec = importlib.util.spec_from_loader("sr_kv_old", loader=None)
    old = importlib.util.module_from_spec(spec)
    exec(compile(src, sys.argv[1], "exec"), old.__dict__)
    old.reset_noise(123); reset_noise(123)
    a = run_steps(old.SRKV(**CFG, **FROZEN), 6, bsz=4)
    old.reset_noise(123); reset_noise(123)
    b = run_steps(SRKV(**CFG, **FROZEN), 6, bsz=4)
    check("no persist: byte-identical to the frozen sr_kv.py (6 compressions, K=4)",
          all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a, b)))
else:
    print("SKIP  frozen-file comparison (no OLD_SR_KV.py given)")

# 3. alignment: every token kept by compression t carries the same draw into compression t+1
reset_noise(5)
c = SRKV(**CFG, **FROZEN, srkv_persist=True)
rec = []
k, q, v = inputs(3, bsz=4)
idx_hist = []
orig_select = c.select
def select_spy(*a, **kw):
    i = orig_select(*a, **kw)
    idx_hist.append(i.clone())
    return i
c.select = select_spy
run_steps(c, 5, bsz=4, seed=3, record=rec)
ok = True
for t in range(4):
    g_prev, g_next, idx = rec[t], rec[t + 1], idx_hist[t]
    carried = torch.cat([g_prev[:, :, :-W].gather(-1, idx), g_prev[:, :, -W:]], dim=-1)  # (4, 8, B)
    ok &= torch.equal(g_next[:, :, :B], carried)
    ok &= g_next.shape[-1] == B + 128
check("draws follow their tokens through 4 compactions (K=4, 8 heads)", ok)
check("stored draws are those of the kept keys, in cache order",
      torch.equal(c._g, torch.cat([rec[-1][:, :, :-W].gather(-1, idx_hist[-1]), rec[-1][:, :, -W:]], dim=-1)))

# 4. new positions get fresh, independent draws: per row, per head, and not reused
g = rec[1]
check("rows (samples) draw different noise", not torch.equal(g[0], g[1]))
check("heads draw different noise", not torch.equal(g[0, 0], g[0, 1]))
fresh = rec[0]  # first compression: every draw is fresh (4 x 8 x 640)
check("fresh draws look Gumbel(0,1): mean ~0.577, std ~1.28",
      abs(fresh.mean().item() - 0.5772) < 0.05 and abs(fresh.std().item() - 1.2825) < 0.05)

# 5. reset_noise starts a problem fresh, and the same seed gives the same run
before = dict(_PERSIST_STATS)
reset_noise(77)
c2 = SRKV(**CFG, **FROZEN, srkv_persist=True)
r1 = run_steps(c2, 3, bsz=2, seed=9)
reset_noise(77)
r2 = run_steps(c2, 3, bsz=2, seed=9)  # same instance, old state must be dropped
check("reset_noise: second problem starts fresh", _PERSIST_STATS["persist_fresh"] - before["persist_fresh"] == 2)
check("same seed, same instance, after reset: identical output",
      all(torch.equal(x[0], y[0]) for x, y in zip(r1, r2)))
c3 = SRKV(**CFG, **FROZEN, srkv_persist=True)
reset_noise(77)
r3 = run_steps(c3, 3, bsz=2, seed=9)
check("fresh instance, same seed: identical output", all(torch.equal(x[0], y[0]) for x, y in zip(r1, r3)))
check("no mismatches inside one problem", _PERSIST_STATS["persist_mismatch"] == before["persist_mismatch"])

# 6. a cache that is not the one compressed last time (no reset_noise) is detected
m0 = _PERSIST_STATS["persist_mismatch"]
k, q, v = inputs(999, bsz=2)
c3.update_kv(k, q, v)  # c3 holds the current problem's draws (c2's were superseded by the last reset)
check("unrelated cache, same epoch: detected and drawn fresh", _PERSIST_STATS["persist_mismatch"] == m0 + 1)

# 7. persist actually changes the selection vs per-round redraws (otherwise the arm is a no-op)
reset_noise(11)
a = run_steps(SRKV(**CFG, **FROZEN), 4, bsz=1, seed=4)
reset_noise(11)
b = run_steps(SRKV(**CFG, **FROZEN, srkv_persist=True), 4, bsz=1, seed=4)
check("persist selects differently from the frozen SR-KV", not torch.equal(a[-1][0], b[-1][0]))
check("output length == budget at every step", all(x[0].shape[-2] == B for x in b))

# 8. global RNG untouched (token sampling must not move)
cpu0 = torch.get_rng_state()
run_steps(SRKV(**CFG, **FROZEN, srkv_persist=True), 2, bsz=1, seed=6)
check("global CPU RNG untouched", torch.equal(cpu0, torch.get_rng_state()))

# 9. persist is refused with the split / random paths
for bad in (dict(srkv_random=True), dict(srkv_protect=16), dict(srkv_explore=16)):
    try:
        SRKV(**CFG, srkv_tau=0.25, srkv_persist=True, **bad)
        check(f"persist refused with {bad}", False)
    except AssertionError:
        check(f"persist refused with {bad}", True)

print("ALL PASS")
