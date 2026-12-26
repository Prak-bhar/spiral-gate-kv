"""CPU checks for experiments E2 (forced-answer probe, rkv/force_answer.py) and E4 (--no_counter_reset). Tiny random
Llama through the real monkeypatch, sdpa attention as in the runs. One method per process, because the patch is
global. Run from R-KV/HuggingFace:

    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES="" python3 ../../tools/test_force_e2e4.py METHOD
    METHOD in: fullkv rkv srkv_t025 srkv_random avokv snapkv

1. Continuation is exact. generate(A + B tokens) against generate(A tokens) + B single-token steps through
   force_answer.step from the returned cache: same tokens for the first A, and logits bit-identical for the next B.
   Batch 2, sampled; budget 64 with a compression every 32 steps, so ~3 compression events fall inside the B steps.
   This is what makes a forced answer "the model's own continuation", compressed cache and all.
2. force_answer bookkeeping: only the requested rows come back; braces close the box; EOS stops a row; a row's
   continuation does not depend on which other rows are forced; rows = [] returns {} without touching the cache.
3. (patched methods) Counter reset: problem X after problem Y equals X alone when model.length is dropped
   (run_math.py's default), and differs when it is kept (--no_counter_reset, upstream's behaviour).
4. run_math.py wiring: the new flags exist, default off, and the reset sits under `if not args.no_counter_reset`.
"""
import ast
import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

method = sys.argv[1]
B_, EVERY = 64, 32
checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {method:12} {name}" + (f"  ({detail})" if detail else ""))


patched = method != "fullkv"
reset_noise = lambda s: None
if patched:
    from rkv.monkeypatch import replace_llama
    from rkv.compression.sr_kv import reset_noise
    mc = {"budget": B_, "window_size": 8, "mix_lambda": 0.1, "retain_ratio": 0.2,
          "retain_direction": "last", "first_tokens": 4}
    name = {"srkv_t025": "srkv", "srkv_random": "srkv"}.get(method, method)
    if name == "srkv":
        mc.update(srkv_tau=0.25 if method == "srkv_t025" else 0.0, srkv_beta=1.0 if method == "srkv_t025" else 0.0,
                  srkv_rounds=4, srkv_seed=0, srkv_stats=False, srkv_center=method == "srkv_t025",
                  srkv_protect=0, srkv_explore=0, srkv_explore_stuck=-1, srkv_sinks=4,
                  srkv_random=method == "srkv_random")
    if name == "avokv":
        mc.update(avokv_delay=-1)
    replace_llama({"method": name, "method_config": mc, "compression": None, "update_kv": True})
from rkv.force_answer import force_answer, step

torch.manual_seed(0)
cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                  num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096,
                  attn_implementation="sdpa")
model = LlamaForCausalLM(cfg).eval()
model.config.update({"divide_method": "step_length", "divide_length": EVERY, "compression_content": "all"})
model.newline_token_ids, model.after_think_token_ids = [1], [2]
EOS = cfg.eos_token_id
P = 40
prompt = torch.randint(3, 128, (1, P))


def gen(ids, n, seed=1, reset=True, **kw):
    torch.manual_seed(seed)
    reset_noise(7)
    if reset:
        model.__dict__.pop("length", None)
    return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n,
                          do_sample=True, temperature=1.0, num_return_sequences=2, pad_token_id=0,
                          return_dict_in_generate=True, **kw)


# 1. continuation is exact
A, Bn = 150, 100
full = gen(prompt, A + Bn, output_logits=True)
part = gen(prompt, A)
check("first A tokens identical", torch.equal(part.sequences, full.sequences[:, : P + A]))
pos, tok, worst = P + A - 1, part.sequences[:, -1], 0.0
for t in range(Bn):
    lg = step(model, part.past_key_values, tok, pos)
    worst = max(worst, (lg - full.logits[A + t]).abs().max().item())
    pos += 1
    tok = full.sequences[:, P + A + t]
lens_full = [k.shape[-2] for k in full.past_key_values.key_cache]
lens_part = [k.shape[-2] for k in part.past_key_values.key_cache]
check("B stepped logits == generate's own logits", worst == 0.0, f"max |diff| = {worst:.2e}")
check("cache lengths agree after the B steps", lens_full == lens_part, f"{lens_part}")
if patched:
    check("cache stayed compressed (below budget + interval)", max(lens_part) < B_ + EVERY, f"{max(lens_part)}")

# 2. force_answer bookkeeping, with a stub decode: token 5 = "{", 6 = "}", everything else "x"
decode = lambda ids: "".join({5: "{", 6: "}"}.get(int(i), "x") for i in ids)
suffix = [9, 5]  # "x{": one open brace, like "...\boxed{"


def forced(rows, eos=EOS, max_new=12):
    g = gen(prompt, A)
    return force_answer(model, g.past_key_values, g.sequences, rows, suffix, eos, decode, max_new)


r01, r1 = forced([0, 1]), forced([1])
check("only the requested rows come back", set(r01) == {0, 1} and set(r1) == {1})
check("a row's continuation does not depend on the other rows", r01[1] == r1[1])
ok = True
for r, (ids, closed) in r01.items():
    d = 1 + sum(i == 5 for i in ids) - sum(i == 6 for i in ids)
    ok &= len(ids) <= 12 and closed == (d == 0)
    if closed:  # the last token is the one that closed the box
        ok &= 1 + sum(i == 5 for i in ids[:-1]) - sum(i == 6 for i in ids[:-1]) > 0
check("brace depth and closed flag consistent, <= max_new", ok, f"{ {r: (len(v[0]), v[1]) for r, v in r01.items()} }")
first0 = r01[0][0][0] if r01[0][0] else None
if first0 is not None:
    re = forced([0], eos=first0)
    check("EOS stops a row at once", re[0] == ([], False))
g = gen(prompt, A)
before = [k.clone() for k in g.past_key_values.key_cache]
check("rows = [] returns {} and leaves the cache alone",
      force_answer(model, g.past_key_values, g.sequences, [], suffix, EOS, decode) == {}
      and all(torch.equal(a, b) for a, b in zip(before, g.past_key_values.key_cache)))
# closing token forced: make "}" the only possible token with a huge logit bias for one call
class Biased(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        y = self.m(x)
        y[..., 6] += 1e4
        return y


head = model.lm_head
model.lm_head = Biased(head)
rc = forced([0, 1])
model.lm_head = head
check("a box that closes at once is closed after one token", all(v == ([6], True) for v in rc.values()), f"{rc}")

# 3. counter reset (patched methods only; FullKV has no counter)
if patched:
    other = torch.randint(3, 128, (1, 23))
    x_alone = gen(prompt, 120).sequences
    gen(other, 77)                                      # problem Y first: counter ends at 23 + 77 - 1 = 99, 99 % 32 = 3
    x_reset = gen(prompt, 120, reset=True).sequences    # run_math.py default
    gen(other, 77)
    x_kept = gen(prompt, 120, reset=False).sequences    # --no_counter_reset
    check("counter reset: X after Y == X alone", torch.equal(x_reset, x_alone))
    check("counter kept: X after Y != X alone (coupling reproduced)", not torch.equal(x_kept, x_alone))

# 4. run_math.py wiring (static)
src = Path("run_math.py").read_text()
tree = ast.parse(src)
flags = {n.args[0].value: n for n in ast.walk(tree) if isinstance(n, ast.Call)
         and getattr(n.func, "attr", "") == "add_argument" and n.args and isinstance(n.args[0], ast.Constant)}
new = ["--no_counter_reset", "--force_answer", "--force_suffix", "--force_max_new"]
check("new flags declared", all(f in flags for f in new))
check("boolean flags default off (store_true)",
      all(any(k.arg == "action" and k.value.value == "store_true" for k in flags[f].keywords)
          for f in ["--no_counter_reset", "--force_answer"]))
guard = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "no_counter_reset" in ast.unparse(n.test)
         and "length" in ast.unparse(n)]
check("counter pop sits under `if not args.no_counter_reset`",
      len(guard) == 1 and ast.unparse(guard[0].test) == "not args.no_counter_reset")
gen_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "generate"]
check("one generate call, unchanged arguments",
      len(gen_calls) == 1 and ast.unparse(gen_calls[0]) == "model.generate(**tokenized_prompts, **generation_kwargs)")

print(f"\n{sum(checks)}/{len(checks)} passed  ({method})")
sys.exit(0 if all(checks) else 1)
