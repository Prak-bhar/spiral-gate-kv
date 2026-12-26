"""Figure 1 of the adaptive paper: one trace under R-KV and the gate, and where extra budget pays (POST HOC panels).

    <python with matplotlib, tokenizers> tools/fig_gate.py <Llama tokenizer.json>       (from optionA_rkv/)

Example trace rule: among Llama samples that hit the limit under R-KV 512, tripped the gate themselves and finished
with a right answer under V2, the one whose firing step is closest to the median (2,240); ties by problem id.
"""
import json, sys, numpy as np
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tokenizers import Tokenizer
D = {"R1-Distill-Llama-8B": ("our_results/grid_k4_score_s31", "8b"), "R1-Distill-Qwen-7B": ("our_results/qwen7b_score_s34", "q7b")}
def load(d, a, s):
    tag = f"math_{a}_{s}"; sc, n, out = defaultdict(list), defaultdict(int), defaultdict(list)
    for r in map(json.loads, open(f"{d}/scored/{tag}/evaluation/math/default-math_math_eval.jsonl")): sc[r["question"]].append(bool(r["score"][0]))
    for r in map(json.loads, open(f"{d}/{tag}.jsonl")): r["ok"] = sc[r["question"]][n[r["question"]]]; n[r["question"]] += 1; out[r["unique_id"]].append(r)
    return out
tok = Tokenizer.from_file(sys.argv[1]); W = {tok.token_to_id("Wait"), tok.token_to_id("ĠWait")}
d, s = D["R1-Distill-Llama-8B"]; base, gate = load(d, "rkv_b512", s), load(d, "gate_b512", s)
def waits(o): return np.array([i in W for i in tok.encode(o, add_special_tokens=False).ids], int)
cand = []
for u in base:
    for j, (b, g) in enumerate(zip(base[u], gate[u])):
        gf = g.get("gate_first")
        if gf and g["ok"] and g["output_tokens"] + g["prefill_tokens"] < 16382 and b["output_tokens"] + b["prefill_tokens"] >= 16382 and waits(g["output"])[max(0, gf - 1024):gf].sum() >= 10: cand.append((abs(gf - 2240), u, j, gf))
_, u, j, gf = min(cand); b, g = base[u][j], gate[u][j]; print(len(cand), "candidates; chosen", u, "sample", j, "fires", gf, "V2 length", g["output_tokens"], "R-KV length", b["output_tokens"])
def cache(P, T, fire):
    c, o = P, []
    for t in range(1, T + 1):
        c += 1; o.append(c); B = 1024 if fire and t >= fire else 512
        if t % 128 == 0 and c >= B: c = B
    return o
def count(o): c = np.concatenate([[0], np.cumsum(waits(o))]); t = np.arange(len(c)); return c - c[np.maximum(0, t - 1024)]
BLUE, ORG, INK, MUT = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8, "axes.edgecolor": "#b5b4ae", "axes.linewidth": .6,
    "xtick.color": MUT, "ytick.color": MUT, "axes.labelcolor": MUT, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})
fig = plt.figure(figsize=(5.6, 2.45)); gs = fig.add_gridspec(2, 3, width_ratios=[1.75, 1, 1], height_ratios=[1, 1.05], hspace=.28, wspace=.34, left=.105, right=.995, top=.83, bottom=.155)
XM = min(16384, int(np.ceil((g["output_tokens"] + 1500) / 1000) * 1000)); a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
cb, cg = count(b["output"]), count(g["output"])
a1.plot(cb[:XM], color=BLUE, lw=1.1); a1.plot(cg, color=ORG, lw=1.1); a1.axhline(10, color=MUT, lw=.6, ls=(0, (3, 2))); a1.set_yticks([0, 10, 20])
a1.set_ylabel("“Wait” in last\n1,024 tokens"); a1.set_xticklabels([]); a1.set_title("(a) One trace, two budgets", loc="left", fontsize=8.5, color=INK, pad=14)
a2.plot(cache(b["prefill_tokens"], XM, None), color=BLUE, lw=.9); a2.plot(cache(g["prefill_tokens"], g["output_tokens"], gf), color=ORG, lw=.9)
a2.set_ylabel("Cache slots"); a2.set_xlabel("Decoding step"); a2.set_ylim(0, 1300)
for a in (a1, a2): a.axvline(gf, color=INK, lw=.6); a.set_xlim(0, XM); a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}")) if a is a2 else None
a1.set_ylim(-1, max(24, a1.get_ylim()[1])); a1.text(gf - XM * .012, 23.5, "gate fires", fontsize=6.5, va="top", ha="right", color=INK)
a2.plot([g["output_tokens"]], [cache(g["prefill_tokens"], g["output_tokens"], gf)[-1]], "o", ms=3.5, color=ORG); a2.annotate("right\nanswer", (g["output_tokens"], 1080), xytext=(6, 0), textcoords="offset points", fontsize=6.5, color=INK, va="center")
IDX = np.random.default_rng(0).integers(0, 250, (10000, 250))
for k, (m, (d, s)) in enumerate(D.items()):
    R = {a: load(d, a, s) for a in ("rkv_b512", "gate_b512", "rkv_b1024")}; U = sorted(R["rkv_b512"]); acc = {a: np.array([100 * np.mean([r["ok"] for r in R[a][u]]) for u in U]) for a in R}
    f = np.array([bool(R["gate_b512"][u][0].get("gate_first")) for u in U]); ax = fig.add_subplot(gs[:, k + 1])
    for x, sel in enumerate((f, ~f)):
        for off, arm, col in ((-.19, "gate_b512", ORG), (.19, "rkv_b1024", BLUE)):
            v = acc[arm] - acc["rkv_b512"]; bs = (v * sel)[IDX].sum(1) / sel[IDX].sum(1); lo, hi = np.percentile(bs, [2.5, 97.5]); y = v[sel].mean(); print(m, "flagged" if x == 0 else "rest", arm, f"{y:+.1f} [{lo:+.1f}, {hi:+.1f}]")
            ax.bar(x + off, y, .34, color=col, lw=0); ax.plot([x + off] * 2, [lo, hi], color=INK, lw=.7); ax.text(x + off, max(hi, 0) + .7, f"{y:+.1f}" if abs(y) > .04 else "0", ha="center", fontsize=7, color=INK)
    ax.axhline(0, color=MUT, lw=.6); ax.set_xticks([0, 1], [f"flagged\n({f.sum()})", f"the rest\n({(~f).sum()})"]); ax.set_ylim(-2.5, 38); ax.set_title(("(b) Points over R-KV 512:\n" if k == 0 else "\n") + m.replace("R1-Distill-", ""), loc="left", fontsize=8.5, color=INK, pad=3); ax.tick_params(axis="x", length=0)
for a in fig.axes: a.spines[["top", "right"]].set_visible(False)
h = [plt.Line2D([], [], color=ORG, lw=2.5), plt.Line2D([], [], color=BLUE, lw=2.5)]
a1.legend([h[0], h[1]], ["V2 (gate, 512 → 1,024)", "R-KV 512"], loc="lower left", bbox_to_anchor=(-.02, .97), ncol=2, frameon=False, fontsize=7, handlelength=1, columnspacing=1, borderaxespad=0)
fig.axes[2].legend([h[0], h[1]], ["V2", "R-KV 1,024"], loc="upper right", frameon=False, fontsize=7, handlelength=1)
fig.savefig("paper_iclr/figs/fig_gate.pdf"); fig.savefig(sys.argv[2], dpi=220) if len(sys.argv) > 2 else None
