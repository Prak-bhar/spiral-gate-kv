"""CPU checks for RecallKV (rkv/compression/recall_kv.py). Run from R-KV/HuggingFace:

    PYTHONPATH=$PWD python3 ../../tools/test_recallkv.py

PYTHONPATH matters: without it `rkv` resolves to the installed R-KV/rkv package, which has no RecallKV. The tensors
are small (Llama-8B head shapes, a few thousand tokens) and the end-to-end part uses a 2-layer random-weight Llama
and Qwen2, so it runs on a laptop CPU in well under a minute. CUDA is never used.

  1  recall_slots = 0 equals R1KV byte for byte over a multi-compression decode (fp32 and bf16, batch 1 and 2)
  2  shapes: the cache is `budget` long after every compression, dtype kept; below budget nothing changes
  3  the window (last W tokens) is always kept, unchanged
  4  the resident part is R1KV's own selection at budget - R on the cache minus the old recalled slots
  5  bookkeeping: every seen position is in exactly one of {resident, window, store}; the recalled slots and the
     store hold exact copies of those positions' K/V
  6  the index: block scores equal a brute-force Quest bound, the bound is >= every exact q.k in its block, and
     the recalled blocks are the bound's top blocks
  7  a cue that matches one evicted token brings that token back (recall_block = 1)
  8  determinism, a new sequence resets the store, recall_offload gives the same output (and on MPS, if present,
     a real device -> CPU store)
  9  end to end through the run_math.py monkeypatch: greedy generate with recallkv at R = 0 gives the same tokens
     as rkv; at R > 0 it runs, the cache is `budget` after each compression and recall fires
"""
import torch

from rkv.compression import R1KV, RecallKV

torch.set_num_threads(4)
B, W, H, HQ, D, STEP = 512, 8, 8, 32, 128, 128
CFG = dict(budget=B, window_size=W, kernel_size=7, mix_lambda=0.1, retain_ratio=0.2, retain_direction="last")


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


class Seq:
    """A decode: the full K/V history by position, plus one query window per compression."""

    def __init__(self, seed, total=B + 9 * STEP + 40, bsz=1, dtype=torch.float32, l0=B + 40, dev="cpu"):
        g = torch.Generator().manual_seed(seed)
        self.k = torch.randn(bsz, H, total, D, generator=g).to(dev, dtype)
        self.v = torch.randn(bsz, H, total, D, generator=g).to(dev, dtype)
        self.q = [torch.randn(bsz, HQ, W, D, generator=g).to(dev, dtype) for _ in range((total - l0) // STEP + 1)]
        self.l0, self.total = l0, total

    def run(self, comp, queries=None, before=None, after=None):
        """Feeds the compressor as the patched attention does; returns the outputs of each call. before/after are
        called around each call, so they see the compressor's state as it is for that call."""
        ck, cv, n, outs = self.k[:, :, :self.l0], self.v[:, :, :self.l0], self.l0, []
        for i, q in enumerate(queries or self.q):
            if before:
                before(i, ck, cv, n)
            ck, cv = comp.update_kv(ck, q, cv)
            outs.append((ck, cv, n))
            if after:
                after(i, ck, cv, n)
            if n + STEP > self.total:
                break
            ck = torch.cat([ck, self.k[:, :, n:n + STEP]], dim=2)
            cv = torch.cat([cv, self.v[:, :, n:n + STEP]], dim=2)
            n += STEP
        return outs


def same(a, b):
    return all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a, b)) and len(a) == len(b)


# ---------------------------------------------------------------- 1. R = 0 is R1KV
for dtype in (torch.float32, torch.bfloat16):
    for bsz in (1, 2):
        s = Seq(0, bsz=bsz, dtype=dtype)
        check(f"R=0 == R1KV over {len(s.q)} compressions ({str(dtype)[6:]}, batch {bsz})",
              same(s.run(R1KV(**CFG)), s.run(RecallKV(**CFG, recall_slots=0))))

# ---------------------------------------------------------------- 2-5. layout and bookkeeping
for R, blk, bsz in ((64, 16, 1), (128, 16, 2), (32, 1, 1), (96, 32, 1)):
    s = Seq(1, bsz=bsz)
    rec = RecallKV(**CFG, recall_slots=R, recall_block=blk)
    nk = B - W - R
    ok = dict(shape=True, window=True, resident=True, unique=True, copies=True, store=True, recalled=True)
    prev = {}

    def before(i, ck, cv, n):
        # R1KV at budget - R on this input minus the recalled slots of the previous output
        a, b = rec._n_res, rec._n_res + rec._n_rec
        pk = torch.cat([ck[:, :, :a], ck[:, :, b:]], 2)
        pv = torch.cat([cv[:, :, :a], cv[:, :, b:]], 2)
        prev["ref"] = R1KV(**{**CFG, "budget": B - R}).update_kv(pk, s.q[i], pv)
        prev["win"] = ck[:, :, -W:]

    def after(i, ok_k, ok_v, n):
        rk, rv = prev["ref"]
        ok["shape"] &= ok_k.shape == (bsz, H, B, D) and ok_k.dtype == torch.float32
        ok["window"] &= torch.equal(ok_k[:, :, -W:], prev["win"])
        ok["resident"] &= torch.equal(torch.cat([ok_k[:, :, :nk], ok_k[:, :, -W:]], 2), rk) and \
            torch.equal(torch.cat([ok_v[:, :, :nk], ok_v[:, :, -W:]], 2), rv)
        pos, sp = rec._pos, rec._store_pos
        for b_ in range(bsz):
            for h in range(H):
                live = torch.cat([pos[b_, h, :nk], pos[b_, h, -W:]])
                st = sp[b_, h]
                allp = torch.cat([live, st]).sort().values
                ok["unique"] &= torch.equal(allp, torch.arange(n, dtype=allp.dtype))  # each position exactly once
                ok["recalled"] &= bool(torch.isin(pos[b_, h, nk:nk + rec._n_rec], st).all()) and rec._n_rec == R
        gidx = pos.unsqueeze(-1).expand(-1, -1, -1, D)
        ok["copies"] &= torch.equal(ok_k, s.k.gather(2, gidx)) and torch.equal(ok_v, s.v.gather(2, gidx))
        sidx = sp.unsqueeze(-1).expand(-1, -1, -1, D)
        ok["store"] &= torch.equal(rec._store_k, s.k.gather(2, sidx)) and torch.equal(rec._store_v, s.v.gather(2, sidx))
        ok["calls"] += 1

    ok["calls"] = 0
    s.run(rec, before=before, after=after)
    tag = f"R={R} block={blk} batch {bsz}"
    check(f"{tag}: cache is budget long after each of {ok['calls']} compressions, dtype kept", ok["shape"])
    check(f"{tag}: last W tokens kept unchanged", ok["window"])
    check(f"{tag}: resident + window == R1KV(budget-R) on cache minus old recalled slots", ok["resident"])
    check(f"{tag}: every seen position in exactly one of resident/window/store", ok["unique"])
    check(f"{tag}: R recalled slots, all from the store", ok["recalled"])
    check(f"{tag}: cache slots and store are exact copies of their positions' K/V", ok["copies"] and ok["store"])

rec = RecallKV(**CFG, recall_slots=64)
k = torch.randn(1, H, B - 1, D)
out = rec.update_kv(k, torch.randn(1, HQ, W, D), k)
check("below budget: returned unchanged, no state", out[0] is k and rec.store_len == 0)

# ---------------------------------------------------------------- 6. the index
s = Seq(2)
rec = RecallKV(**CFG, recall_slots=64, recall_block=16)
s.run(rec, queries=s.q[:5])
q = torch.randn(1, HQ, W, D)
sk = rec._store_k
nb = sk.shape[2] // 16
blocks = sk[:, :, :nb * 16].reshape(1, H, nb, 16, D)
mn, mx = blocks.amin(3), blocks.amax(3)
qg = q.reshape(1, H, HQ // H * W, D)                                    # (1, H, GW, D)
ub = torch.maximum(qg[:, :, :, None] * mn[:, :, None], qg[:, :, :, None] * mx[:, :, None]).sum(-1)  # (1,H,GW,nb)
exact = torch.einsum("bhqd,bhntd->bhqnt", qg, blocks).amax(-1)          # best q.k inside each block
check("block scores == brute-force Quest bound (max over window queries x group heads)",
      torch.allclose(rec.block_scores(q), ub.amax(2), rtol=1e-5, atol=1e-4))
check("bound >= every exact q.k in its block", bool((ub >= exact - 1e-4).all()))
rec2 = RecallKV(**CFG, recall_slots=64, recall_block=16)
outs = s.run(rec2, queries=s.q[:5])
n = outs[-1][2]
ck = torch.cat([outs[-1][0], s.k[:, :, n:n + STEP]], 2)
cv = torch.cat([outs[-1][1], s.v[:, :, n:n + STEP]], 2)
q = torch.randn(1, HQ, W, D)
k_after, _ = rec2.update_kv(ck, q, cv)
want = rec2.block_scores(q).topk(64 // 16, dim=-1).indices.sort(-1).values          # index after the append
got = rec2._pos[:, :, B - W - 64:B - W]
nbl = rec2.store_len // 16
store_pos_of = rec2._store_pos[:, :, :nbl * 16].reshape(1, H, nbl, 16)[..., 0]  # first position of each block
check("recalled slots are the bound's top blocks for this cue",
      torch.equal(got.reshape(1, H, 4, 16)[..., 0], store_pos_of.gather(-1, want)))

# ---------------------------------------------------------------- 7. a cue brings an evicted token back
s = Seq(3)
rec = RecallKV(**CFG, recall_slots=32, recall_block=1)
outs = s.run(rec, queries=s.q[:6])
n = outs[-1][2]
j = rec.store_len // 3                                                  # some old evicted token, per head
target = rec._store_pos[:, :, j]                                        # (1, H)
cue = rec._store_k[:, :, j]                                             # (1, H, D)
q = (3 * cue).repeat_interleave(HQ // H, dim=1)[:, :, None].expand(1, HQ, W, D).contiguous()
ck = torch.cat([outs[-1][0], s.k[:, :, n:n + STEP]], 2)
cv = torch.cat([outs[-1][1], s.v[:, :, n:n + STEP]], 2)
in_cache_before = any(bool(torch.isin(target[0, h], rec._pos[0, h])) for h in range(H))
rec.update_kv(ck, q, cv)
back = all(bool(torch.isin(target[0, h], rec._pos[0, h, B - W - 32:B - W])) for h in range(H))
check("cue matching an evicted token recalls it in every KV head", (not in_cache_before) and back)

# ---------------------------------------------------------------- 8. determinism, reset, offload
s = Seq(4)
a = s.run(RecallKV(**CFG, recall_slots=64))
b = s.run(RecallKV(**CFG, recall_slots=64))
check("deterministic: two fresh instances, identical outputs", same(a, b))
check("R=64 differs from R1KV (recall changes the cache)", not same(a, s.run(R1KV(**CFG))))

rec = RecallKV(**CFG, recall_slots=64)
s.run(rec)
s2 = Seq(5)
rec.update_kv(s2.k[:, :, :s2.l0], s2.q[0], s2.v[:, :, :s2.l0])
check("new sequence: store reset to the first eviction, positions restart",
      rec.stats["resets"] == 1 and rec.store_len == s2.l0 - (B - 64) and rec._seen == s2.l0)
fresh, again = RecallKV(**CFG, recall_slots=64), RecallKV(**CFG, recall_slots=64)
s.run(again)                                                            # leave state from another sequence
check("stale state from another sequence does not change the result", same(s2.run(again), s2.run(fresh)))

check("recall_offload (store in CPU memory) == on-device store",
      same(s.run(RecallKV(**CFG, recall_slots=64, recall_offload=True)), a))
sl = Seq(6, total=B + 32 * STEP + 40)
rl = RecallKV(**CFG, recall_slots=64)
outl = sl.run(rl)
n = outl[-1][2]
sidx = rl._store_pos.unsqueeze(-1).expand(-1, -1, -1, D)
allp = torch.cat([rl._pos[0, 0, :B - W - 64], rl._pos[0, 0, -W:], rl._store_pos[0, 0]]).sort().values
check(f"long decode ({n} tokens, store {rl.store_len} > one 2048-slot growth step): store exact, positions complete,"
      " offload identical",
      rl.store_len > 2048 and torch.equal(rl._store_k, sl.k.gather(2, sidx)) and torch.equal(allp, torch.arange(n))
      and same(outl, sl.run(RecallKV(**CFG, recall_slots=64, recall_offload=True))))
if torch.backends.mps.is_available():
    sm = Seq(4, dev="mps")
    x = sm.run(RecallKV(**CFG, recall_slots=64, recall_offload=True))
    y = sm.run(RecallKV(**CFG, recall_slots=64, recall_offload=False))
    check("MPS compute + CPU store == MPS store (real device -> host offload)", same(x, y))
else:
    print("SKIP  MPS offload check (no MPS device)")

# ---------------------------------------------------------------- 9. end to end through the monkeypatch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from rkv.monkeypatch import replace_llama, replace_qwen2  # noqa: E402

BUD, NEW = 128, 700


def generate(family, method, **extra):
    cc = {"method": method,
          "method_config": dict(budget=BUD, window_size=W, mix_lambda=0.1, retain_ratio=0.2, retain_direction="last",
                                first_tokens=4, **extra),
          "compression": None, "update_kv": True}
    if family == "llama":
        replace_llama(cc)
        cfg, cls = LlamaConfig, LlamaForCausalLM
    else:
        replace_qwen2(cc)
        cfg, cls = Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    model = cls(cfg(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=8,
                    num_key_value_heads=2, max_position_embeddings=4096, attn_implementation="sdpa")).eval()
    model.config.update({"divide_method": "step_length", "divide_length": 128, "compression_content": "all"})
    lens, layer0 = [], model.model.layers[0].self_attn.kv_cluster
    orig = layer0.update_kv

    def spy(k, q, v):
        out = orig(k, q, v)
        lens.append((k.shape[-2], out[0].shape[-2]))
        return out

    layer0.update_kv = spy
    ids = torch.randint(0, 97, (1, 50), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, pad_token_id=0)
    return out[0, 50:], lens, layer0


for fam in ("llama", "qwen2"):
    t_rkv, l_rkv, _ = generate(fam, "rkv")
    t_r0, l_r0, _ = generate(fam, "recallkv", recall_slots=0)
    check(f"{fam} e2e: recallkv R=0 greedy tokens == rkv ({NEW} tokens, {len(l_rkv)} compression calls)",
          torch.equal(t_rkv, t_r0) and l_rkv == l_r0)
    t_r, l_r, c = generate(fam, "recallkv", recall_slots=32, recall_block=16)
    fired = [(a, b) for a, b in l_r if a >= BUD]
    check(f"{fam} e2e: recallkv R=32 cache == budget after each of {len(fired)} compressions, recall fired "
          f"({c.stats['recalled']} tokens recalled, mean age {c.stats['recalled_age'] / max(1, c.stats['recalled']):.0f}"
          f" tokens, store {c.store_len})",
          len(fired) > 0 and all(b == BUD for _, b in fired) and c.stats["recalled"] > 0 and c.store_len > 0)
    print(f"      {fam}: R=32 tokens differ from rkv at {int((t_r != t_rkv).sum())}/{NEW} positions")

print("all RecallKV checks passed")
