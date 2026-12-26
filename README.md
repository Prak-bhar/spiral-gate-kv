# Spend Cache Where the Trace Spirals

Code, run files and decision rules for *Spend Cache Where the Trace Spirals: An Adaptive KV Budget for Reasoning Models*.

The **spiral gate** counts "Wait" tokens while a reasoning model decodes and raises
[R-KV](https://github.com/Zefan-Cai/R-KV)'s cache budget only for the problems whose traces start to spiral. It needs no
training, and until it fires the output is byte-identical to R-KV's.

**What we found** (MATH-500 test split, 250 problems, 4 samples each, 95% paired bootstrap intervals):

| Comparison | R1-Distill-Llama-8B | R1-Distill-Qwen-7B |
|---|---|---|
| Gate 512→1024 vs R-KV 512 (uses 30–35% more memory-time) | +2.9 [+1.0, +4.9] | +7.3 [+5.0, +9.8] |
| Gate 320→768 vs R-KV 320 (uses 42–51% more memory-time) | +7.6 [+5.0, +10.2] | +8.4 [+6.0, +10.9] |
| Gate 512→1024 vs R-KV **at equal memory-time** | +0.3 [−1.6, +2.1] | +1.1 [−1.7, +3.6] |
| Gate 320→768 vs R-KV **at equal memory-time** | +1.1 [−1.4, +3.6] | −0.7 [−3.5, +1.9] |

The gate beats the fixed budget it starts from. It does **not** beat R-KV once both use the same memory-time.

## Contents

- `patches/rkv_6715468b_all_methods.patch`: every method we ran, as one patch against R-KV commit `6715468b`: the gate
  (`run_math.py`, `SpiralGate`), SR-KV and SR-KV-P, random eviction, prompt keeping, AvoKV-E (our implementation from the
  paper's equations), RecallKV, layer budgets, the simulated 4-bit cache, and the per-problem reset of R-KV's compression counter.
- `tools/`: scoring, statistics and figure scripts, unit tests (`test_*.py`) and smoke-test checkers (`check_*.py`).
- `tools/gpu_queue/`: the run queue files, with the decision rules written before the runs.
- `our_results/`: summary tables. The generated traces and per-sample scores are in the release file `our_results.tar.gz`.

User names, machine paths and other people's job names were removed from the queue files and logs. Nothing else in them was changed.

## Check the paper's numbers

```bash
curl -LO https://github.com/Prak-bhar/spiral-gate-kv/releases/download/v1.0/our_results.tar.gz
tar xzf our_results.tar.gz                  # 1.1 GB unpacked
pip install numpy
python3 tools/verify_paper_numbers.py       # recomputes accuracies, cap rates and intervals from the scored samples
python3 tools/adaptive_scorecard.py         # gated methods against fixed budgets, memory-time and the curve test
python3 tools/gate_targeting.py             # what the gate flags, and why it ties at equal memory-time
```

## Run the gate

```bash
git clone https://github.com/Zefan-Cai/R-KV && cd R-KV && git checkout 6715468b
git apply ../patches/rkv_6715468b_all_methods.patch
cd HuggingFace     # install as R-KV's README describes
K=4 PERSEED=1 N=250 BUDGET=512 OUT=../../our_results/my_run \
  RUN_EXTRA="--gate_budget 1024 --gate_wait_thresh 10 --gate_window 1024 --gate_warmup 1024 --gate_every 64" \
  bash ../../tools/srkv_run.sh gate_b512 0 0 1      # temperature 0 and no penalty: SR-KV's path is then exactly R-KV
```

`tools/gpu_queue/` holds the exact command of every run. We used one RTX 5000 Ada (32 GB), PyTorch 2.13.0 and transformers 4.55.4.

## Licence

Apache 2.0, as R-KV, whose code the patch modifies. MATH-500, AIME24 and GSM8K problems keep their own licences.
