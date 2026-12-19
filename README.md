# kv-transfer-repro

An independent, small-scale reproduction of cross-model KV cache transfer: a small model reads the prompt, a linear map
translates its KV cache, and a larger model of the same family answers from the translated cache without prefilling the prompt itself.

It is based on [arXiv 2608.03893](https://arxiv.org/abs/2608.03893) ("Cross-Model KV Cache Transfer in LLM Families: A Closed-Form
Linear Mapping for Prefill Reuse") and OneTriangle's public post on cache transfer. It is not affiliated with either, uses far
smaller samples, and does not claim to match or beat their results. AI tools helped build the code and this write-up.

**Short version:** transfer cuts time to first token, but it loses a lot of quality. On Qwen3-1.7B -> 14B, the plain 4-layer
ridge map scores *below simply using the 1.7B* on ARC and RACE. Planted-fact recall fades as the context grows.

## Method

- Pairs: Qwen3-0.6B -> 1.7B (Mac, MLX) and Qwen3-1.7B -> 14B (one NVIDIA A40, PyTorch).
- Remove RoPE from the source keys, predict each target layer's keys and values from the 4 nearest source layers with ridge
  regression, then reapply RoPE. Position 0 always comes from the target model itself.
- Calibration text is FineWeb-Edu: 300 documents on the Mac, 500 on the GPU.
- "21/28 layers" runs only the first 21 source layers. "SVD r" compresses the maps to rank r; "query SVD" weights that
  compression by what the target's attention reads. K512/V256 means rank 512 for keys and 256 for values.

## Results: Qwen3-1.7B -> 14B (A40)

Source: `gpu/run.log` and `gpu/results.json`. The +- values are 95% intervals.

Accuracy in %, n=500 per benchmark:

| | ARC-Challenge | RACE-high | HellaSwag |
|---|---:|---:|---:|
| native 14B | 92.2 | 88.8 | 63.2 |
| 1.7B alone | 72.6 | 72.6 | 45.2 |
| transfer, full map | 67.4 | 61.4 | 54.4 |
| transfer, query SVD 512 | 63.8 | 57.0 | 53.2 |
| transfer, 21/28 layers | 63.8 | 54.0 | 53.8 |
| transfer, 21/28 + query SVD 512 | 58.8 | 49.2 | 53.8 |
| full map minus 1.7B alone (pp) | -5.2 +- 3.7 | -11.2 +- 3.6 | +9.2 +- 3.6 |

Time to first token, median of 5 timed runs:

| context tokens | native 14B | full map | 21/28 + query SVD 512 |
|---:|---:|---:|---:|
| 1024 | 360.4 ms | 222.9 ms (1.62x) | 199.7 ms (1.80x) |
| 2048 | 655.2 ms | 332.5 ms (1.97x) | 276.9 ms (2.37x) |
| 4096 | 1297.8 ms | 547.0 ms (2.37x) | 454.3 ms (2.86x) |
| 8192 | 2665.9 ms | 992.7 ms (2.69x) | 794.3 ms (3.36x) |

16K and 32K contexts ran out of GPU memory. The faster column is also the less accurate one.

KL from native 14B on held-out web text (n=60 documents): 1.7B alone 0.615 +- 0.047, full map 0.227 +- 0.037,
21/28 layers 0.204 +- 0.036. Better KL than the 1.7B did not mean better ARC or RACE accuracy.

Planted-fact recall at 1024 tokens (n=50 codes, 50 words): native 14B and the 1.7B alone get 1.00 on both. The full map gets
**0.04 on 5-digit codes** and 0.84 on words. The log ends there, so there are no longer-context recall results for this pair.

## Results: Qwen3-0.6B -> 1.7B (Mac)

Source: `results/mac/bench.log` and `results/mac/bench_results.json`. Accuracy in %, n=300 per benchmark:

| | ARC-Challenge | RACE-high | HellaSwag |
|---|---:|---:|---:|
| native 1.7B | 70.3 | 76.0 | 43.7 |
| 0.6B alone | 49.7 | 57.7 | 41.3 |
| transfer, full | 55.3 | 61.7 | 38.0 |
| transfer, 21/28 layers | 55.0 | 64.3 | 41.0 |
| transfer, 21/28 + SVD 512 | 54.3 | 64.0 | 40.3 |

Planted-fact recall, n=25 codes and 25 words per length, shown as codes / words:

| context tokens | native 1.7B | 0.6B alone | transfer, full | transfer, 21/28 layers |
|---:|---:|---:|---:|---:|
| 1024 | 1.00 / 1.00 | 1.00 / 1.00 | 0.84 / 0.84 | 0.80 / 0.92 |
| 2048 | 1.00 / 1.00 | 1.00 / 1.00 | 0.52 / 0.60 | 0.72 / 0.72 |
| 4096 | 1.00 / 1.00 | 1.00 / 1.00 | 0.44 / 0.32 | 0.48 / 0.40 |
| 8192 | 1.00 / 1.00 | 1.00 / 1.00 | 0.16 / 0.16 | 0.24 / 0.20 |

Time to first token, median of 3 timed runs:

| context tokens | native 1.7B | transfer, full | transfer, 21/28 + SVD 512 |
|---:|---:|---:|---:|
| 1024 | 0.603 s | 0.411 s (1.47x) | 0.280 s (2.15x) |
| 4096 | 2.172 s | 1.650 s (1.32x) | 1.329 s (1.63x) |
| 8192 | 5.265 s | 4.355 s (1.21x) | 3.050 s (1.73x) |
| 16384 | 14.296 s | 13.536 s (1.06x) | 9.419 s (1.52x) |

## What went wrong

- **Recall fades with context length.** On the Mac pair, the full map falls from 0.84 at 1024 tokens to 0.16 at 8192 (n=25 per
  cell). Both models alone stay at 1.00, so the loss comes from the transfer.
- **The 4-layer ridge map loses to the 1.7B alone** on ARC (-5.2 +- 3.7 pp) and RACE (-11.2 +- 3.6 pp), n=500 each.
  Where that holds, transfer is worse than just using the small model.
- **A learning rate of 1e-3 diverged** in stage 2, which trains a low-rank correction on top of a 12-layer ridge map. Validation
  KL (24 documents) started at 0.1428, dipped to 0.1147 at step 20, then rose to 0.1690 at step 80 and was 0.1646 at step 100,
  where the log ends (`gpu/s2/run_lr1e-3.log`). `gpu/stage2.py` now uses 2e-4.
- **My first recall scoring was wrong.** It required a strict next-token match, which failed correct answers that were quoted.
  It gave the mapped cache 0.08 on words; looking for the answer in the first 12 generated tokens gives 0.87. Codes were 0.82
  both times (n=100 each; `recall_v1_strict_scoring.log` and `recall.log` in `results/mac/`).

**Stage 2 is unfinished.** The 2e-4 run was still training at the time of this commit, so its results are not reported here.

## Caveats

One model family, one run per setting, and small samples: at n=25, recall differences of 0.1 or 0.2 are mostly noise. Benchmarks use
the first 300 or 500 rows of each split with a simple scoring prompt, so absolute scores are not comparable to leaderboards.

## Running it

Mac (Apple Silicon), from the repo root. The order matters, because later scripts reuse maps saved by earlier ones:

```sh
python3 -m venv .venv && .venv/bin/pip install mlx-lm numpy
.venv/bin/python get_data.py && .venv/bin/python get_bench.py   # writes data/
.venv/bin/python kvmap.py        # fit, KL, latency (--smoke for a quick check)
.venv/bin/python recall.py       # saves the 4-layer maps
.venv/bin/python lowrank.py
.venv/bin/python early_exit.py   # saves the 21/28-layer maps
.venv/bin/python round2.py
.venv/bin/python bench.py        # the main Mac tables (--smoke for a quick check)
```

GPU (CUDA; the A40 run above hit memory limits beyond 8K tokens):

```sh
python gpu/get_data_gpu.py && python gpu/get_bench_gpu.py && python gpu/get_data3k.py
pip install "transformers==5.23.0" accelerate numpy              # plus a CUDA build of PyTorch
cd gpu
python kv14b.py --tiny           # small CPU smoke test with random weights
python kv14b.py                  # stage 1
python stage2.py                 # stage 2
```

`gpu/remote_run.sh`, `gpu/watch.sh` and the scripts in `gpu/s2/` are the wrappers I used on a rented Vast.ai machine. They
**destroy the instance** when they finish, and need an `ssh.sh` and `instance_id` that are deliberately not in this repo.
