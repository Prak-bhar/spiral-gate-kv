#!/usr/bin/env python3
"""Recompute the paper's accuracy tables from per-sample outputs, independently of the analysis scripts, and check
them against the numbers printed in paper_iclr/main_adaptive.tex.   python3 tools/verify_paper_numbers.py"""
import json, sys, os
from collections import defaultdict
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent / "our_results"
CAP, REPS = 16384, 10000
bad = 0

def load(d, tag, kind="math"):
    ev = next((R / d / "scored" / tag / "evaluation").rglob("*eval.jsonl"))
    sc, seen, out = defaultdict(list), defaultdict(int), defaultdict(list)
    for x in map(json.loads, open(ev)): sc[x["question"]].append(bool(x["score"][0]))
    for r in map(json.loads, open(R / d / f"{tag}.jsonl")):
        q = r["question"]; i = seen[q]; seen[q] += 1
        out[q].append((sc[q][i], r["output_tokens"] + r["prefill_tokens"] >= CAP - 2))
    assert all(len(v) == 4 for v in out.values()), tag
    return {q: np.mean(v, 0) * 100 for q, v in out.items()}

def cmp(a, b):
    ks = sorted(b); assert set(a) == set(b)
    d = np.array([a[k][0] - b[k][0] for k in ks]); g = np.random.default_rng(1)
    m = d[g.integers(0, len(d), (REPS, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5]), int((d > 0).sum()), int((d < 0).sum())

def check(name, a, ref, acc, cap, diff=None, ci=None):
    global bad
    A = np.mean([v[0] for v in a.values()]); C = np.mean([v[1] for v in a.values()]); s = f"{name:26} n={len(a):3} acc {A:6.2f} cap {C:5.2f}"
    ok = abs(A - acc) < .051 and abs(C - cap) < .051
    if diff is not None:
        d, lo, hi, w, l = cmp(a, ref); tol = .31 if len(a) > 100 else .9  # n = 30: bounds move in steps of 0.83
        s += f"  diff {d:+6.2f} [{lo:+.2f}, {hi:+.2f}] better {w} worse {l}"
        ok &= abs(d - diff) < .051 and abs(lo - ci[0]) < tol and abs(hi - ci[1]) < tol
    bad += not ok; print(s, "" if ok else "   <-- MISMATCH")

G = "grid_k4_score_s"
base = load(G + "34", "math_rkv_b512_8b")
print("Llama, MATH-500 test, against R-KV 512")
check("R-KV 512", base, None, 73.7, 12.2)
for n, d, t, *e in [
    ("Full cache", G + "34", "math_fullkv_8b", 80.4, 3.4, 6.7, (4.0, 9.5)),
    ("R-KV 2048", G + "34", "math_rkv_b2048_8b", 79.0, 5.6, 5.3, (2.9, 7.8)),
    ("V2-Q", G + "34", "math_v2q_b1984_8b", 78.9, 4.0, 5.2, (2.1, 8.4)),
    ("R-KV-Q", G + "34", "math_rkvq_b1984_8b", 78.8, 5.8, 5.1, (2.1, 8.2)),
    ("R-KV 1024", G + "34", "math_rkv_b1024_8b", 78.3, 8.5, 4.6, (2.5, 6.8)),
    ("Random 1024", G + "30", "math_rand_b1024_8b", 76.8, 7.8, 3.1, (.7, 5.4)),
    ("V2", G + "34", "math_gate_b512_8b", 76.6, 7.7, 2.9, (1.0, 4.9)),
    ("V2-eq", G + "34", "math_v2eq_b320_8b", 75.3, 8.5, 1.6, (-.8, 3.9)),
    ("R-KV + layer budgets", G + "25", "math_rkv_alloc_b512_8b", 73.7, 11.2, 0.0, (-2, 2)),
    ("Random 512", G + "19", "math_rand_b512_8b", 72.9, 14.6, -.8, (-3.1, 1.5)),
    ("R-KV original counter", G + "30", "math_e4_rkv_b512_nr_8b", 73.1, 12.3, -.6, (-2.3, 1.1)),
    ("R-KV lambda 0.5", G + "30", "math_lam05_b512_8b", 71.5, 8.5, -2.2, (-4.4, 0.0)),
    ("SR-KV-P", G + "25", "math_srkvp_t025_b1c_8b", 70.4, 15.9, -3.3, (-5.9, -.8)),
    ("SR-KV-P + layer budgets", G + "25", "math_srkvp_alloc_b512_8b", 69.6, 17.0, -4.1, (-6.6, -1.7)),
    ("R-KV 320", G + "34", "math_rkv_b320_8b", 67.7, 14.4, -6.0, (-8.7, -3.4)),
    ("SR-KV", G + "19", "math_srkv_t025_b1c_8b", 66.5, 5.7, -7.2, (-9.9, -4.6)),
    ("SnapKV", "snap_score", "math_snapkv_b512_8b", 61.8, 7.1, -11.9, (-15.4, -8.5)),
    ("AvoKV-E", G + "19", "math_avokv_b512_8b", 58.1, 25.7, -15.6, (-19.5, -11.9)),
    ("Sliding window", G + "26", "math_window_b512_8b", 50.6, 2.4, -23.1, (-27.7, -18.8))]:
    try: check(n, load(d, t), base, *e)
    except Exception as x: bad += 1; print(n, "ERROR", repr(x)[:150])
print("Llama, other pairs")
L = lambda s, t: load(G + s, t)
check("V2-eq vs R-KV 320", L("34", "math_v2eq_b320_8b"), L("34", "math_rkv_b320_8b"), 75.3, 8.5, 7.6, (5.0, 10.2))
check("V2-Q vs R-KV-Q", L("34", "math_v2q_b1984_8b"), L("34", "math_rkvq_b1984_8b"), 78.9, 4.0, .1, (-1.1, 1.4))
check("R-KV-Q vs R-KV 2048", L("34", "math_rkvq_b1984_8b"), L("34", "math_rkv_b2048_8b"), 78.8, 5.8, -.2, (-2.6, 2.2))
check("SR-KV-P vs SR-KV", L("25", "math_srkvp_t025_b1c_8b"), L("19", "math_srkv_t025_b1c_8b"), 70.4, 15.9, 3.9, (1.7, 6.1))
check("Random 1024 vs R-KV 1024", L("30", "math_rand_b1024_8b"), L("34", "math_rkv_b1024_8b"), 76.8, 7.8, -1.5, (-3.3, .3))
check("R-KV 1024 vs full", L("34", "math_rkv_b1024_8b"), L("34", "math_fullkv_8b"), 78.3, 8.5, -2.1, (-3.9, -.4))
print("Qwen, MATH-500 test")
Q = lambda t: load("qwen7b_score_s36", f"math_{t}_q7b"); q = Q("rkv_b512")
check("R-KV 512", q, None, 73.1, 13.3)
check("Full cache", Q("fullkv"), q, 91.2, 2.4, 18.1, (14.0, 22.3))
check("Random 512", Q("rand_b512"), q, 79.1, 13.0, 6.0, (3.7, 8.4))
check("Prompt kept", Q("kp_b512"), q, 74.5, 15.1, 1.4, (-.6, 3.5))
check("Prompt kept vs random", Q("kp_b512"), Q("rand_b512"), 74.5, 15.1, -4.6, (-6.8, -2.5))
check("V2", Q("gate_b512"), q, 80.4, 10.4, 7.3, (5.0, 9.8))
check("V2-eq vs R-KV 320", Q("v2eq_b320"), Q("rkv_b320"), 75.0, 12.5, 8.4, (6.0, 10.9))
check("Random 512 vs R-KV 1024", Q("rand_b512"), Q("rkv_b1024"), 79.1, 13.0, -2.5, (-4.7, -.5))
print("AIME24, Llama")
A = lambda t: load("aime24_score_s37", f"aime24_{t}_8b"); a = A("rkv_b512")
check("R-KV 512", a, None, 23.3, 65.8)
check("V2-eq", A("v2eq_b320"), a, 32.5, 56.7, 9.2, (2.5, 15.8))
check("V2", A("gate_b512"), a, 31.7, 55.0, 8.3, (3.3, 15.0))
check("R-KV 1024", A("rkv_b1024"), a, 39.2, 51.7, 15.8, (7.5, 25.0))
check("Full cache", A("fullkv"), a, 45.8, 30.0, 22.5, (13.3, 32.5))
print("MISMATCHES:", bad); sys.exit(bool(bad))
