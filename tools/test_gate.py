"""Tests for V2, the spiral-gated budget (run_math.SpiralGate). CPU only. Run from R-KV/HuggingFace:

    CUDA_VISIBLE_DEVICES="" python3 ../../tools/test_gate.py

Part A: the gate's logic on hand-built input_ids. It checks warmup, check interval, window, thresh, that rows past
</think> or EOS do not count, that any row fires for the whole batch, that it fires once, that a new gate resets
the budget, and that it never stops generation.

Part B: a tiny random Llama through the real monkeypatch (budget 64, a compression every 32 steps), for rkv and srkv
at tau = beta = 0, greedy batch 1 and sampled with 2 return sequences. It checks three things:
  - a gate that never fires gives tokens byte-identical to no gate (and a new gate resets the budget);
  - a gate that fires keeps the tokens identical up to the firing point;
  - after firing, every layer's cache grows past the base budget to the gated one.
"""
import hashlib
import sys
import types

import torch

sys.path.insert(0, ".")
from run_math import SpiralGate  # noqa: E402

fails = []


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        fails.append(name)


# ---------------- Part A: logic ----------------
def fake_model(n=3, budget=999):
    layers = [types.SimpleNamespace(self_attn=types.SimpleNamespace(kv_cluster=types.SimpleNamespace(budget=budget)))
              for _ in range(n)]
    return types.SimpleNamespace(model=types.SimpleNamespace(layers=layers))


P, WAIT, THINK, EOS, FILL = 5, [7, 8], 9, 0, 1


def ids(rows):
    """rows: list of generated-token lists (equal length); prepends a P-token prompt."""
    return torch.tensor([[2] * P + r for r in rows])


def gate(m, **kw):
    a = dict(thresh=3, window=16, warmup=16, every=4)
    a.update(kw)
    return SpiralGate(m, P, 64, 128, WAIT, THINK, EOS, **a)


m = fake_model()
g = gate(m)
check("init resets every layer's budget to base", all(l.self_attn.kv_cluster.budget == 64 for l in m.model.layers))

r = [FILL] * 12 + [7, 8, 7]  # gen = 15 < warmup
out = g(ids([r, [FILL] * 15]), None)
check("returns an all-False bool per row (never stops)", out.dtype == torch.bool and out.shape == (2,) and not out.any())
check("no check before warmup", g.first is None and g.checks == 0)

r = [FILL] * 14 + [7, 8]  # gen 16, two waits < thresh
g(ids([r, [FILL] * 16]), None)
check("two waits < thresh 3: no fire", g.first is None and g.checks == 1)

g = gate(m)
r = [FILL] * 13 + [7, 8, 8]  # gen 16: three waits
g(ids([r, [FILL] * 16]), None)
check("three waits in the window fire at the first check", g.first == 16)
check("firing sets every layer to the gated budget", all(l.self_attn.kv_cluster.budget == 128 for l in m.model.layers))
g(ids([r + [7] * 4, [FILL] * 20]), None)
check("fires once: first stays at 16", g.first == 16)

g = gate(m)
check("a new gate (next problem) resets the budget", all(l.self_attn.kv_cluster.budget == 64 for l in m.model.layers))
r = [FILL] * 14 + [7, 8, 7]  # gen 17, not a multiple of every
g(ids([r, [FILL] * 17]), None)
check("no check off the interval (gen 17, every 4)", g.first is None and g.checks == 0)

g = gate(m)
r = [7, 8, 7] + [FILL] * 29  # gen 32: the three waits are older than the 16-token window
g(ids([r, [FILL] * 32]), None)
check("waits older than the window do not count", g.first is None and g.checks == 1)

for stop, name in [(THINK, "</think>"), (EOS, "EOS")]:
    g = gate(m)
    r = [FILL] * 4 + [stop] + [FILL] * 8 + [7, 8, 7]  # gen 16, three waits, but the row already ended thinking
    g(ids([r, [FILL] * 16]), None)
    check(f"a row past {name} does not count", g.first is None)

g = gate(m)
done = [FILL] * 4 + [THINK] + [FILL] * 8 + [7, 8, 7]
spiral = [FILL] * 13 + [7, 7, 8]
g(ids([done, spiral]), None)
check("another row that is still thinking fires for the whole batch", g.first == 16)

# ---------------- Part B: tiny model ----------------
from transformers import LlamaConfig, LlamaForCausalLM, StoppingCriteriaList  # noqa: E402
from rkv.monkeypatch import replace_llama  # noqa: E402

B, GATED, EVERY, NEW, PROMPT = 64, 128, 32, 400, 40
NO_ID = 10**6  # </think> and EOS ids the tiny model cannot emit, so every row counts as still thinking
for method in ["rkv", "srkv"]:
    mc = {"budget": B, "window_size": 8, "mix_lambda": 0.1, "retain_ratio": 0.2, "retain_direction": "last",
          "first_tokens": 4}
    if method == "srkv":
        mc.update(srkv_tau=0.0, srkv_beta=0.0, srkv_rounds=1, srkv_seed=0)
    replace_llama({"method": method, "method_config": mc, "compression": None, "update_kv": True})
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096)
    model = LlamaForCausalLM(cfg).eval()
    model.config.update({"divide_method": "step_length", "divide_length": EVERY, "compression_content": "all"})
    model.newline_token_ids, model.after_think_token_ids = [1], [2]
    prompt = torch.randint(3, 128, (1, PROMPT))

    def run(kw, g=None):
        torch.manual_seed(1)
        model.__dict__.pop("length", None)
        extra = {"stopping_criteria": StoppingCriteriaList([g])} if g is not None else {}
        out = model.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=NEW, min_new_tokens=NEW,
                             pad_token_id=0, return_dict_in_generate=True, **kw, **extra)
        return out.sequences, [k.shape[-2] for k in out.past_key_values.key_cache]

    h = lambda s: hashlib.md5(s.numpy().tobytes()).hexdigest()[:12]
    for name, kw in [("greedy_b1", dict(do_sample=False)),
                     ("sample_k2", dict(do_sample=True, temperature=1.0, num_return_sequences=2))]:
        base_seq, base_len = run(kw)
        # fires at the first check: every non-special token counts as a "Wait", thresh 1
        fire = SpiralGate(model, PROMPT, B, GATED, list(range(4, 128)), NO_ID, NO_ID + 1, thresh=1, window=64, warmup=96, every=16)
        fire_seq, fire_len = run(kw, fire)
        never = SpiralGate(model, PROMPT, B, GATED, [5, 6], NO_ID, NO_ID + 1, thresh=10**6, window=64, warmup=96, every=16)
        never_seq, never_len = run(kw, never)
        tag = f"{method} {name}"
        print(f"   {tag}: no gate {h(base_seq)} len {base_len} | never {h(never_seq)} len {never_len} | "
              f"fired at {fire.first}: {h(fire_seq)} len {fire_len}")
        check(f"{tag}: a gate that never fires is byte-identical to no gate", torch.equal(base_seq, never_seq)
              and never.first is None and never.checks > 0)
        check(f"{tag}: never-fired run ends below base budget + interval", max(never_len) < B + EVERY)
        check(f"{tag}: the gate fired at its first check", fire.first == 96)
        n = PROMPT + fire.first
        check(f"{tag}: tokens identical up to the firing point", torch.equal(base_seq[:, :n], fire_seq[:, :n]))
        check(f"{tag}: after firing every layer's cache is past base and below gated + interval",
              len(set(fire_len)) == 1 and B + EVERY <= fire_len[0] < GATED + EVERY)
        check(f"{tag}: the gated run differs afterwards", not torch.equal(base_seq, fire_seq))

print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
