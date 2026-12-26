"""End-to-end check on a tiny random Llama through the R-KV monkeypatch, CPU only. Run from R-KV/HuggingFace:

    PYTHONPATH=<dir holding the rkv package> CUDA_VISIBLE_DEVICES="" python3 ../../tools/test_avokv_model.py METHOD

Generates 400 tokens greedily (batch 1) and 400 sampled tokens with 2 return sequences (batch 2), with budget 64
and a compression every 32 steps, so each run goes through ~12 compression events. Prints one line per run:
a hash of the generated tokens and the final cache length of every layer. Two uses:
  - METHOD=avokv: the all-layer finalize hook works inside generate (no error, caches cut, nothing left recorded);
  - METHOD=rkv under the old and the new rkv package: identical hashes, i.e. the hook leaves R-KV untouched.
"""
import hashlib
import sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from rkv.monkeypatch import replace_llama

method = sys.argv[1]
B, EVERY = 64, 32
replace_llama({
    "method": method,
    "method_config": {"budget": B, "window_size": 8, "mix_lambda": 0.1, "retain_ratio": 0.2,
                      "retain_direction": "last", "first_tokens": 4},
    "compression": None,
    "update_kv": True,
})
torch.manual_seed(0)
cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                  num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096)
model = LlamaForCausalLM(cfg).eval()
model.config.update({"divide_method": "step_length", "divide_length": EVERY, "compression_content": "all"})
model.newline_token_ids, model.after_think_token_ids = [1], [2]
prompt = torch.randint(3, 128, (1, 40))

ok = True
for name, kw in [("greedy_b1", dict(do_sample=False)),
                 ("sample_b2", dict(do_sample=True, temperature=1.0, num_return_sequences=2))]:
    torch.manual_seed(1)
    model.__dict__.pop("length", None)  # the per-problem counter reset run_math.py does under --seed_per_problem
    out = model.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=400, min_new_tokens=400,
                         pad_token_id=0, return_dict_in_generate=True, **kw)
    lens = [k.shape[-2] for k in out.past_key_values.key_cache]
    digest = hashlib.md5(out.sequences.numpy().tobytes()).hexdigest()[:12]
    print(f"{method} {name} tokens={digest} cache_len_per_layer={lens}")
    ok &= len(set(lens)) == 1 and lens[0] < B + EVERY
if method == "avokv":
    from rkv.compression.avokv import AvoKV
    ok &= AvoKV._acc == []
print(f"{'PASS' if ok else 'FAIL'}  {method}: every layer ends at one length below budget + interval, nothing left recorded")
assert ok
