"""Re-score VaSE GSM8K outputs (Qwen3-4B, b512) per (problem, run) with VaSE's own grader,
verify every run against its summary.txt, then run paired problem-level tests.

Needs: sympy regex latex2sympy2 word2number datasets scipy numpy (Python 3.11).
  uv venv --python 3.11 /tmp/grader-env && VIRTUAL_ENV=/tmp/grader-env uv pip install sympy regex latex2sympy2 word2number datasets pebble timeout-decorator scipy
  /tmp/grader-env/bin/python tools/rescore_vase_gsm8k.py
"""
import glob, json, os, sys
import numpy as np
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
VASE = os.path.join(HERE, '..', 'VaSE', 'eval', 'reasoning_tasks')
RES = os.path.join(HERE, '..', 'gpu_results', 'Qwen3-4B')
OUT = os.path.join(RES, 'correct_matrix.npz')  # cache; delete to force a re-score
sys.path.insert(0, VASE)
from Utils.grader import check_is_correct
from Utils.parser import extract_answer
from datasets import load_dataset

N, RUNS = 500, 4
ds = load_dataset('openai/gsm8k', 'main', split='test')
gt = [ds['answer'][i].rsplit('#### ', 1)[-1] for i in range(N)]

CONFIGS = {
    'dense': 'dense',
    'cur_fixed_gauss': 'eviction/cur_fixed_gauss/512',
    'cur_resample_gauss (VaSE-DKV)': 'eviction/cur_resample_gauss/512',
    'attn (SnapKV)': 'eviction/attn/512_smooth',
    'range_sink_sample_attn (VaSE-AttnV)': 'eviction/range_sink_sample_attn/512_smooth_n_large=256',
    'var_sink_sample_attn': 'eviction/var_sink_sample_attn/512_smooth_n_large=256',
    'l2_sink_sample_attn': 'eviction/l2_sink_sample_attn/512_smooth_n_large=256',
    'attn_rkv lam=0.5': 'eviction/attn_rkv/512_lambda=0.5_smooth',
    'attn_rkv lam=0.9': 'eviction/attn_rkv/512_lambda=0.9_smooth',
    'attn_rkv lam=0.1': 'eviction/attn_rkv/512_lambda=0.1_smooth_n_large=256',
    'evict_large_range': 'eviction/evict_large_range/512_smooth_n_large=256',
}

if os.path.exists(OUT):
    C = dict(np.load(OUT))
else:
    C = {}
    for name, sub in CONFIGS.items():
        m = np.zeros((N, RUNS), dtype=bool)
        for r in range(RUNS):
            d = os.path.join(RES, sub, f'run_{r}')
            comps = [json.loads(l)['completion'] for l in open(os.path.join(d, 'completions.jsonl'))][:N]
            assert len(comps) == N, (name, r, len(comps))
            for i, c in enumerate(comps):
                m[i, r] = check_is_correct(extract_answer(c), gt[i])
            want = float(open(os.path.join(d, 'summary.txt')).readline().split(':')[1])
            got = round(m[:, r].mean(), 4)
            flag = 'OK' if abs(got - want) < 1e-9 else 'MISMATCH'
            print(f'{flag:8s} {name:40s} run_{r}  rescored {got:.4f}  summary {want:.4f}', flush=True)
        C[name] = m
    np.savez(OUT, **C)

print('\n== accuracy (mean of 4 runs)')
for name, m in C.items():
    print(f'  {name:40s} {m.mean():.2%}')


def paired(a_name, b_name, seed=0, n_perm=200_000, n_boot=20_000):
    a, b = C[a_name].astype(int), C[b_name].astype(int)
    ka, kb = a.sum(1), b.sum(1)          # per-problem correct count, 0..4
    d = ka - kb
    rng = np.random.default_rng(seed)
    obs = d.sum()
    flips = rng.choice([-1, 1], size=(n_perm, N))
    perm_p = (np.abs(flips @ d) >= abs(obs)).mean()
    boot = rng.integers(0, N, size=(n_boot, N))
    diffs = d[boot].mean(1) / RUNS * 100
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    w = wilcoxon(ka, kb, zero_method='wilcox').pvalue if (d != 0).any() else 1.0
    # problem-level majority: solved in >=3 of 4 runs
    ma, mb = ka >= 3, kb >= 3
    a_only, b_only = int((ma & ~mb).sum()), int((~ma & mb).sum())
    mc = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    print(f'\n== {a_name}  vs  {b_name}')
    print(f'  acc {a.mean():.2%} vs {b.mean():.2%}   diff {d.mean()/RUNS*100:+.2f} pp   95% bootstrap CI [{lo:+.2f}, {hi:+.2f}]')
    print(f'  problems where A better: {(d>0).sum()}   B better: {(d<0).sum()}   tied: {(d==0).sum()}')
    print(f'  sign-flip permutation p (problem-level, {n_perm:,} draws): {perm_p:.2g}')
    print(f'  Wilcoxon signed-rank p: {w:.2g}')
    print(f'  exact McNemar on majority-solved (>=3/4): A-only {a_only}, B-only {b_only}, p = {mc:.2g}')


paired('cur_resample_gauss (VaSE-DKV)', 'range_sink_sample_attn (VaSE-AttnV)')
paired('attn_rkv lam=0.5', 'attn_rkv lam=0.1')
paired('cur_resample_gauss (VaSE-DKV)', 'dense')
