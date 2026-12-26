"""CPU checks for tools/layer_profile.py and run_math.py --layer_budgets. Run from R-KV/HuggingFace:

    PYTHONPATH=$PWD:$PWD/../../tools CUDA_VISIBLE_DEVICES="" python3 ../../tools/test_layer_profile.py
"""
import random

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from layer_profile import allocate, demand, window_attention


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


# 1. the pre-hook rebuild of attention == the model's own eager attention (RoPE, GQA, causal mask)
torch.manual_seed(0)
cfg = LlamaConfig(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=256, attn_implementation="eager")
m = LlamaForCausalLM(cfg).eval()
ids = torch.randint(0, 100, (1, 60))
got = {}
W = 8
def mk(li):
    def hook(mod, a, kw):
        got[li] = {t: window_attention(mod, a, kw, t, W) for t in (16, 40, 60)}
    return hook
hs = [l.self_attn.register_forward_pre_hook(mk(i), with_kwargs=True) for i, l in enumerate(m.model.layers)]
with torch.no_grad():
    ref = m(ids, output_attentions=True).attentions
for h in hs:
    h.remove()
err = max((got[li][t] - ref[li][:, :, t - W : t, :t].float()).abs().max().item() for li in got for t in got[li])
check(f"window attention == eager attention (max err {err:.2e})", err < 1e-5)
check("rows sum to 1", all(torch.allclose(got[li][t].sum(-1), torch.ones(1)) for li in got for t in got[li]))

# 2. demand: smallest top-k reaching rho
a = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
check("demand rho 0.93 on [.5 .3 .15 .05] == 3", demand(a, 0.93).item() == 3)
check("demand rho 0.5 == 1, rho 0.96 == 4", demand(a, 0.5).item() == 1 and demand(a, 0.96).item() == 4)

# 3. allocation: exact total, clip respected, monotone in demand, uniform demand -> uniform budgets
for s in range(200):
    rng = random.Random(s)
    raw = [rng.uniform(1, 2000) ** rng.uniform(0.5, 2) for _ in range(32)]
    b = allocate(raw, 512)
    assert sum(b) == 16384 and min(b) >= 128 and max(b) <= 1024, b
    order = sorted(range(32), key=lambda i: raw[i])
    assert all(b[order[i]] <= b[order[i + 1]] + 1 for i in range(31)), (raw, b)
check("200 random demands: sum 16384, within [128, 1024], monotone", True)
check("uniform demand -> 512 everywhere", allocate([77.0] * 32, 512) == [512] * 32)
b = allocate([1.0] + [1e6] * 31, 512)
check(f"extreme demand clips: low layer 128, others share the rest ({b[0]}, {b[1]})", b[0] == 128 and sum(b) == 16384)
print("ALL PASS")
