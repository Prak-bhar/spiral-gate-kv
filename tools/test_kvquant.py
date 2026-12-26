"""Tests for V2-Q's simulated KV quantization (rkv/kv_quant.py and its hook in rkv/modeling.py). CPU only.
Run from R-KV/HuggingFace:

    CUDA_VISIBLE_DEVICES="" python3 ../../tools/test_kvquant.py

Part A, the quantizer: Lloyd-Max centroids and distortion against Max (1960); the rotation is orthogonal and seeded;
relative MSE at 4 bits ~ 0.0095 on Gaussian vectors AND on vectors with large outlier channels (the rotation's job);
dtype and shape kept; zero maps to zero; counters; 528 bits per 128-dim vector.

Part B, a tiny random Llama (head_dim 32) through the real monkeypatch, rkv and srkv at tau = beta = 0:
  - quantization off (no kv_quant, or kv_quant = None) is byte-identical to the unpatched-hook path;
  - every cached K and V vector is quantized exactly once: count = 2 x layers x batch x kv_heads x (prompt + new - 1),
    so eviction never re-quantizes and nothing is missed (greedy batch 1 and sampled with 2 return sequences);
  - compression still bounds the cache, and the spiral gate still raises it, with quantization on;
  - quantization changes the run (not a no-op), and its relative MSE is in the 4-bit range.

Part C (with OLD_MODELING=rkv._modeling_pre_s25, a copy of rkv/modeling.py from before Session 25): quantization off
gives tokens and cache lengths byte-identical to the old attention code, with no gate, a gate that never fires and
a gate that fires, for rkv and srkv, greedy and sampled.
"""
import hashlib
import math
import sys

import torch

sys.path.insert(0, ".")
from rkv.kv_quant import KVQuant, lloyd_max_gaussian  # noqa: E402

fails = []


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        fails.append(name)


# ---------------- Part A: the quantizer ----------------
MAX1960 = {2: ([0.4528, 1.5104], 0.1175), 3: ([0.2451, 0.7560, 1.3439, 2.1520], 0.03455),
           4: ([0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326], 0.009497)}
torch.manual_seed(0)
z = torch.randn(2_000_000, dtype=torch.float64)
for bits, (pos, dist) in MAX1960.items():
    c = lloyd_max_gaussian(bits)
    ok_c = torch.allclose(c[2 ** (bits - 1):], torch.tensor(pos, dtype=torch.float64), atol=2e-3) and \
        torch.allclose(c, -c.flip(0), atol=1e-9)
    check(f"{bits}-bit Lloyd-Max centroids match Max (1960), symmetric", ok_c)
    t = (c[1:] + c[:-1]) / 2
    mse = ((c[torch.bucketize(z, t)] - z) ** 2).mean().item()
    check(f"{bits}-bit distortion {mse:.5f} within 2% of {dist}", abs(mse / dist - 1) < 0.02)

q = KVQuant(4, 128, seed=0)
R = q._cpu[0]
check("rotation is orthogonal", torch.allclose(R @ R.T, torch.eye(128), atol=1e-5))
check("same seed, same rotation; other seed, other rotation",
      torch.equal(R, KVQuant(4, 128, seed=0)._cpu[0]) and not torch.equal(R, KVQuant(4, 128, seed=1)._cpu[0]))
check("4 bits x 128 + fp16 norm = 528 bits per vector (0.258 of bf16)", q.bits_per_vector() == 528)

x = torch.randn(4, 8, 300, 128)
xq = q(x)
rel = ((xq - x) ** 2).sum().item() / (x ** 2).sum().item()
check(f"Gaussian vectors: relative MSE {rel:.5f} in [0.008, 0.011]", 0.008 <= rel <= 0.011)
check("counter rel_mse() agrees with the direct value", abs(q.rel_mse() - rel) < 1e-6)
check("counter counts 4 x 8 x 300 vectors", q.vectors == 4 * 8 * 300)
cos = torch.nn.functional.cosine_similarity(xq, x, dim=-1).flatten()
qs = torch.quantile(cos, torch.tensor([0.001, 0.01, 0.5]))
print(f"   per-vector cosine: mean {cos.mean():.5f}, min {cos.min():.4f}, q0.001 {qs[0]:.4f} q0.01 {qs[1]:.4f} "
      f"median {qs[2]:.4f}")
# E[cos] ~ 1 - D/2 = 0.9953 at 4 bits; a broken rotation or bucket index puts many vectors near 0
check(f"mean per-vector cosine {cos.mean():.5f} in [0.994, 0.997] (theory ~0.9953)", 0.994 <= cos.mean() <= 0.997)
check(f"worst per-vector cosine {cos.min():.4f} >= 0.97", cos.min() >= 0.97)

xo = torch.randn(4, 8, 300, 128)
xo[..., [3, 17, 64, 100]] *= 30.0  # a few huge channels, as real keys have
qo = KVQuant(4, 128, seed=0)
relo = ((qo(xo) - xo) ** 2).sum().item() / (xo ** 2).sum().item()
ident = KVQuant(4, 128, seed=0)
ident._cpu = (torch.eye(128),) + ident._cpu[1:]
ident._dev = {}
reli = ((ident(xo) - xo) ** 2).sum().item() / (xo ** 2).sum().item()
print(f"   outlier channels: rotated {relo:.5f}, without rotation {reli:.5f}")
check(f"outlier channels: rotation keeps relative MSE {relo:.5f} in [0.008, 0.011]", 0.008 <= relo <= 0.011)
check("outlier channels: the rotation beats no rotation by >= 3x", reli >= 3 * relo)

xb = torch.randn(2, 8, 5, 128, dtype=torch.bfloat16)
yb = q(xb)
check("bf16 in, bf16 out, same shape", yb.dtype == torch.bfloat16 and yb.shape == xb.shape)
check("a zero vector stays zero", torch.equal(q(torch.zeros(1, 1, 1, 128)), torch.zeros(1, 1, 1, 128)))
check("an empty tensor passes through", q(torch.zeros(1, 8, 0, 128)).shape == (1, 8, 0, 128))
q.reset()
check("reset() clears the counters", q.vectors == 0 and q.rel_mse() == 0.0)
r3 = ((KVQuant(3, 128)(x) - x) ** 2).sum().item() / (x ** 2).sum().item()
check(f"3 bits is worse than 4 bits ({r3:.4f} > {rel:.4f})", r3 > 2 * rel)

# ---------------- Part B: tiny model ----------------
import importlib  # noqa: E402
import os  # noqa: E402

from transformers import LlamaConfig, LlamaForCausalLM, StoppingCriteriaList  # noqa: E402
from transformers.models.llama import modeling_llama  # noqa: E402
from rkv.modeling import LlamaAttention_forward as NEW_FORWARD  # noqa: E402
from rkv.monkeypatch import replace_llama  # noqa: E402
from run_math import SpiralGate  # noqa: E402

# Part C: OLD_MODELING=rkv._modeling_pre_s25 names a copy of rkv/modeling.py from before this session
OLD = importlib.import_module(os.environ["OLD_MODELING"]) if os.environ.get("OLD_MODELING") else None

B, GATED, EVERY, NEW, PROMPT = 64, 128, 32, 300, 40
LAYERS, KVH, HD = 3, 2, 32
NO_ID = 10**6
for method in ["rkv", "srkv"]:
    mc = {"budget": B, "window_size": 8, "mix_lambda": 0.1, "retain_ratio": 0.2, "retain_direction": "last",
          "first_tokens": 4}
    if method == "srkv":
        mc.update(srkv_tau=0.0, srkv_beta=0.0, srkv_rounds=1, srkv_seed=0)
    replace_llama({"method": method, "method_config": mc, "compression": None, "update_kv": True})
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=LAYERS,
                      num_attention_heads=4, num_key_value_heads=KVH, max_position_embeddings=4096)
    model = LlamaForCausalLM(cfg).eval()
    model.config.update({"divide_method": "step_length", "divide_length": EVERY, "compression_content": "all"})
    model.newline_token_ids, model.after_think_token_ids = [1], [2]
    assert model.model.layers[0].self_attn.head_dim == HD
    prompt = torch.randint(3, 128, (1, PROMPT))

    def attach(kvq):
        for layer in model.model.layers:
            if kvq is False:
                layer.self_attn.__dict__.pop("kv_quant", None)
            else:
                layer.self_attn.kv_quant = kvq

    def run(kw, g=None):
        torch.manual_seed(1)
        model.__dict__.pop("length", None)
        for layer in model.model.layers:  # a fired gate leaves the budget raised; every run starts at base
            layer.self_attn.kv_cluster.budget = B
        extra = {"stopping_criteria": StoppingCriteriaList([g])} if g is not None else {}
        out = model.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=NEW, min_new_tokens=NEW,
                             pad_token_id=0, return_dict_in_generate=True, **kw, **extra)
        return out.sequences, [k.shape[-2] for k in out.past_key_values.key_cache]

    h = lambda s: hashlib.md5(s.numpy().tobytes()).hexdigest()[:12]
    for name, kw, bsz in [("greedy_b1", dict(do_sample=False), 1),
                          ("sample_k2", dict(do_sample=True, temperature=1.0, num_return_sequences=2), 2)]:
        tag = f"{method} {name}"
        attach(False)
        base_seq, base_len = run(kw)
        attach(None)
        none_seq, _ = run(kw)
        check(f"{tag}: kv_quant = None is byte-identical to no kv_quant", torch.equal(base_seq, none_seq))

        kvq = KVQuant(4, HD, seed=0)
        attach(kvq)
        q_seq, q_len = run(kw)
        want = 2 * LAYERS * bsz * KVH * (PROMPT + NEW - 1)
        print(f"   {tag}: off {h(base_seq)} len {base_len} | 4-bit {h(q_seq)} len {q_len} | "
              f"vectors {kvq.vectors} (want {want}) rel_mse {kvq.rel_mse():.5f}")
        check(f"{tag}: every cached K/V vector quantized exactly once ({kvq.vectors} == {want})", kvq.vectors == want)
        check(f"{tag}: compression still bounds the cache with quantization on", max(q_len) < B + EVERY)
        check(f"{tag}: quantization changes the run (not a no-op)", not torch.equal(base_seq, q_seq))
        check(f"{tag}: relative MSE {kvq.rel_mse():.5f} in the 4-bit range [0.005, 0.02]",
              0.005 <= kvq.rel_mse() <= 0.02)

        kvq2 = KVQuant(4, HD, seed=0)
        attach(kvq2)
        fire = SpiralGate(model, PROMPT, B, GATED, list(range(4, 128)), NO_ID, NO_ID + 1, thresh=1, window=64,
                          warmup=96, every=16)
        f_seq, f_len = run(kw, fire)
        check(f"{tag}: with quantization the gate fires and the cache grows past base, below gated + interval",
              fire.first == 96 and len(set(f_len)) == 1 and B + EVERY <= f_len[0] < GATED + EVERY)
        n = PROMPT + fire.first
        check(f"{tag}: quantized gated run equals quantized ungated run up to the firing point",
              torch.equal(q_seq[:, :n], f_seq[:, :n]))
        check(f"{tag}: gated quantized run also quantizes every vector once", kvq2.vectors == want)
        attach(False)

        # ---- Part C: quantization off == the code before Session 25, byte for byte (with and without the gate) ----
        if OLD is None:
            print(f"SKIP  {tag}: OLD_MODELING not set, no pre-Session-25 comparison")
            continue
        never = lambda: SpiralGate(model, PROMPT, B, GATED, [5, 6], NO_ID, NO_ID + 1, thresh=10**6, window=64,
                                   warmup=96, every=16)
        firing = lambda: SpiralGate(model, PROMPT, B, GATED, list(range(4, 128)), NO_ID, NO_ID + 1, thresh=1,
                                    window=64, warmup=96, every=16)
        for gname, mk in [("no gate", lambda: None), ("gate never fires", never), ("gate fires", firing)]:
            new_seq, new_len = run(kw, mk())
            modeling_llama.LlamaAttention.forward = OLD.LlamaAttention_forward
            old_seq, old_len = run(kw, mk())
            modeling_llama.LlamaAttention.forward = NEW_FORWARD
            check(f"{tag}, {gname}: quantization off is byte-identical to the pre-Session-25 code",
                  torch.equal(new_seq, old_seq) and new_len == old_len)

print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
