# Full results and method

Every experiment, including the ones that failed, with sample sizes and error ranges. For the short version, start with the [README](README.md).

Terms: **transfer** means the 1.7B reads the text, a map translates its memory (KV cache), and the 14B answers from it. **Native** means the
model reads everything itself. **Rank** is how strongly the map is compressed. **KL** measures how far the output drifts from the native model (lower is
better). **+-** is a 95% interval.

## SVD: what you keep matters more than how much

The map that translates one model's memory into the other's is large: 1.01 billion numbers for 1.7B -> 14B. SVD can shrink it, but the
obvious way fails.

- **Ordinary SVD** keeps the directions with the biggest *weights*. It never looks at real text.
- **Data-aware SVD** (reduced-rank regression) runs real text through the map and keeps the directions that change its *output* most.

![Left: data-aware SVD at rank 256 finds 88% of codes while ordinary SVD finds none. Right: error against map size on the 14B pair](results/charts/svd.png)

On 0.6B -> 1.7B at rank 256, both versions are the same size, 31% of the full map. Ordinary SVD finds **0%** of hidden 5-digit codes,
data-aware SVD **88%**, and the full map 87% (n=60). On 1.7B -> 14B, data-aware rank 512 has 46% fewer numbers than the full map, for a
KL of 0.081 against 0.073, and still finds 100% of codes at 8K tokens (n=50).

The advantage also shows up on the trained 14B map. This is the share of the map's output that survives on 16 documents neither method
has seen (`gpu/svd_compare.py`):

| rank | ordinary, keys / values | data-aware, keys / values |
|---:|---:|---:|
| 128 | 50% / 33% | 90% / 70% |
| 256 | 72% / 56% | 96% / 84% |
| 512 | 91% / 81% | 99% / 94% |

That measures reconstruction, which is what data-aware SVD optimises, not answers. `gpu/stage6.py` is the test on real tasks; it has
not been run yet.

What SVD does *not* explain is most of the speed. On the 14B pair it gives 1.48x by itself, but 16-bit maths gives 3.03x by itself
and 3.22x with SVD:

![Time to first token at 8K tokens for each combination of SVD and 16-bit maths](results/charts/speed_breakdown.png)

Two limits. The 0% against 88% comparison is from the small pair; on an early, untrained 14B map at rank 256 the two kinds of SVD were
much closer and both did badly (`gpu/run.log`). And this is not a new idea: low-rank regression is a known technique, and
[RaReCache](https://arxiv.org/abs/2610.11358) uses it for cross-model cache maps too, and also reports a speedup from 16-bit maths.

## Results at a glance

![Accuracy by benchmark for the 1.7B alone, the transfer and the 14B alone](results/charts/quality.png)

Left: the rank-512 map, with the question read by the 14B. Right: an earlier, stricter test of the uncompressed map with the question
transferred too. It fails there: no better than the 1.7B alone on ARC, and worse on RACE.

![5-digit codes found by context length](results/charts/recall.png)

Bars are 95% intervals, n=50 per point. Training the map is what makes recall hold up at longer contexts. The rank-512 map was tested
at 8K and 16K only.

Charts are drawn from the result files by `results/plots.py`; the demo page by `demo/build.py`.

## Method

- Pairs: Qwen3-0.6B -> 1.7B (Mac, MLX) and Qwen3-1.7B -> 14B (one NVIDIA A40, PyTorch).
- Remove RoPE from the source keys, predict each target layer's keys and values from the 4 nearest source layers with ridge
  regression, then reapply RoPE. Position 0 always comes from the target model itself.
- Calibration text is FineWeb-Edu: 300 documents on the Mac, 500 on the GPU.
- "21/28 layers" runs only the first 21 source layers. "SVD r" compresses the maps to rank r; "query SVD" weights that
  compression by what the target's attention reads. K512/V256 means rank 512 for keys and 256 for values.

## Results: stage 8, the same tests and model pair as OneTriangle

OneTriangle publishes results for this exact pair, Qwen3-1.7B -> 14B ([transfer benchmarks](https://onetriangle.ai/blog/transfer-benchmarks),
n=500 per test). This runs the existing rank-512 map, with no new training, on QuALITY and on ARC-Challenge scored by the likelihood of each
answer's text (`gpu/stage8.py`, `gpu/s7/run.log`). "Gap closed" is (transfer - small) / (large - small).

| | 1.7B alone | transfer | 14B | gap closed |
|---|---:|---:|---:|---:|
| QuALITY, OneTriangle (n=500) | 54.0 | 63.5 | 79.0 | 38% |
| QuALITY, this repo (n=2,086, 115 articles) | 58.6 | 68.5 | 79.2 | 48% (95% interval 38 to 57) |
| ARC, OneTriangle (n=500) | 39.0 | 48.0 | 56.5 | 51% |
| ARC, this repo (first 500 test items) | 39.4 | 45.4 | 58.4 | 32% (12 to 49) |
| ARC, this repo (all 1,172) | 40.2 | 46.4 | 58.7 | 34% (21 to 46) |

![Accuracy on QuALITY and ARC for OneTriangle's published figures and this repo, same model pair](results/charts/onetriangle.png)

**Neither test shows who is better.** The rule set before the run was that "ahead" means our whole interval is above their figure. QuALITY
just misses it: the interval's lower end is a hair under 38%. ARC is lower than theirs. The intervals cover only our side; their own sampling
error at n=500 is large as well. It is also not a head-to-head: their question choice and prompts are not fully published.

On QuALITY the article is transferred and the 14B reads the question itself; with no article the 14B scores 45.4. On ARC everything but the
last prompt token is transferred. 345 of the QuALITY questions were already used in stages 4 and 5; on the other 1,741 the gap closed is 47%.

## Results: stage 4, compressed map

The trained 12-layer map is factored to rank 512 with an SVD of its outputs on calibration text (`gpu/compress_local.py`, runs on
a Mac) and applied in bf16. Time to first token on an A100 80GB PCIe at 300W, median of 7 timed runs (`gpu/s4/run.log`):

| context tokens | native 14B | rank 512 | rank 256 | stage 2 map, uncompressed |
|---:|---:|---:|---:|---:|
| 1024 | 206.6 ms | 135.3 ms (1.53x) | 134.8 ms (1.53x) | 0.91x |
| 8192 | 1363.3 ms | 424.8 ms (3.21x) | 406.8 ms (3.35x) | 1.02x |
| 32768 | 7048.4 ms | 1885.7 ms (3.74x) | 1812.3 ms (3.89x) | 1.27x |

The last column is from the separate stage 2 run; see the breakdown below for where the gain comes from. Validation KL is 0.081 at
rank 512 and 0.109 at rank 256, against 0.073 uncompressed. Targets set before the
run: at least 2x at 8K, 80% on RACE with the passage transferred, and 80% of codes at 8K. All three were met.

Accuracy with the passage transferred and the question read natively by the 14B. QuALITY (long articles) was not used for any
choice. +- is a 95% interval, clustered by passage:

| | RACE-high (n=500) | QuALITY (n=345, 115 articles) | QuALITY vs 1.7B alone |
|---|---:|---:|---:|
| native 14B | 89.0 | 80.0 | +22.0 +- 6.0 |
| rank 512 + KL retraining | 85.2 | 69.9 | +11.9 +- 6.2 |
| rank 512 | 84.0 | 69.6 | +11.6 +- 6.1 |
| rank 256 | 83.0 | 66.4 | +8.4 +- 6.4 |
| 1.7B alone | 72.8 | 58.0 | |
| 14B with no passage (control) | 67.0 | 47.2 | -10.7 +- 7.2 |

On long articles the transfer is still about 10 points below the native 14B. Retraining the factors gave no clear gain.

5-digit codes found (n=50): rank 512 gets 1.00 at 8K and 0.94 at 16K; rank 256 gets 0.98 and 0.88; native 14B 1.00 at both.

**Where the speed came from** (`gpu/ablate.py`, `gpu/s4/run6.log`; 8192 tokens, same code path, full map timed with random weights):

| | time | vs native 14B |
|---|---:|---:|
| native 14B | 1365 ms | 1.00x |
| full map, 32-bit | 1294 ms | 1.06x |
| rank 512, 32-bit | 920 ms | 1.48x |
| full map, 16-bit | 450 ms | 3.03x |
| rank 512, 16-bit | 424 ms | 3.22x |

In 16-bit, SVD adds about 6% speed and cuts the map from 1.01B to 0.55B numbers.

## Results: stage 5, what would close the gap on long articles

QuALITY, n=345, same questions as above (`gpu/stage5.py`, `gpu/s4/run5.log`). Arms were fixed before seeing scores. With this many
comparisons, treat small differences as suggestive at most.

| | accuracy | vs transfer | speedup at 8K |
|---|---:|---:|---:|
| transfer (rank 512) | 69.6 | | 3.21x |
| + last 512 tokens read natively | 71.3 | +1.7 +- 3.0 | 2.62x |
| + 512 tokens of excerpts read natively | 71.6 | +2.0 +- 4.1 | 2.42x |
| averaging with the 1.7B's vote | 62.3 | -7.2 +- 5.4 | |
| **14B with only the 512 excerpt tokens (control)** | 66.1 | -3.5 +- 5.6 | |
| diagnostic: mapped keys, native values | 72.8 | +3.2 +- 3.1 | not usable |
| diagnostic: native keys, mapped values | 74.2 | +4.6 +- 4.1 | not usable |

None of the usable fixes is a clear gain. The loss is split between keys and values. The excerpt control matters most: these
questions do not yet show that transfer beats simple keyword retrieval.

`gpu/s4/probe.log` has higher ratios (about 4x at 8K) from a card capped at 175W with random weights. Do not quote those.

## Results: stage 2, 12 source layers + KL training (1.7B -> 14B, A100 80GB)

Source: `gpu/s2/run.log`, `stage2.json`, `run3.log`, `stage3.json`. K was chosen by KL on web validation text, not on benchmarks.

**Passage transferred, question and options read natively by the 14B** (RACE-high, n=500, +- is a 95% interval):

| | accuracy | vs 1.7B alone |
|---|---:|---:|
| native 14B | 88.8 | +16.0 +- 3.9 |
| transfer, 12 layers + KL training | 84.8 | +12.0 +- 3.7 |
| transfer, 12-layer ridge | 80.8 | +8.0 +- 4.2 |
| 1.7B alone | 72.8 | |
| 14B with no passage (control) | 67.0 | -5.8 +- 5.0 |

This protocol was designed *after* the stricter one below failed, so read both.

**Everything transferred, including the question** (n=500 each; only "Answer:" is native). The pass mark set beforehand was to beat
the 1.7B alone on both ARC and RACE. **It was not met:**

| | ARC-Challenge | RACE-high | HellaSwag |
|---|---:|---:|---:|
| native 14B | 92.6 | 89.0 | 63.4 |
| 1.7B alone | 71.8 | 73.2 | 44.6 |
| ridge, 4 layers | 65.2 | 57.2 | 54.2 |
| ridge, 8 layers | 68.8 | 61.6 | 55.0 |
| ridge, 12 layers | 70.2 | 60.6 | 55.4 |
| 12 layers + KL training | 71.8 | 62.4 | 55.8 |

Planted-fact recall, codes / words (n=50 each; training prefixes were 128 to 2048 tokens). Both native models score 1.00 throughout:

| context tokens | ridge, 4 layers | ridge, 12 layers | 12 layers + KL training |
|---:|---:|---:|---:|
| 1024 | 0.04 / 0.86 | 0.56 / 1.00 | 0.98 / 1.00 |
| 4096 | 0.02 / 0.48 | 0.52 / 0.98 | 0.98 / 1.00 |
| 8192 | 0.00 / 0.16 | 0.28 / 0.82 | 0.90 / 1.00 |

Time to first token, 12 layers + KL training vs native 14B: 0.91x at 1K, 1.09x at 4K, 1.02x at 8K, 1.22x at 16K, 1.27x at 32K.

## Results: stage 1, 4 source layers (1.7B -> 14B, A40)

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
**0.04 on 5-digit codes** and 0.84 on words. I stopped that run there; stage 2 covers longer contexts.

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

**Re-reading the worst-mapped tokens: no clear gain.** RaReCache has the large model recompute the tokens the map handles worst. I tried it
on this pair's dev data, everything but "Answer:" transferred (`gpu/recompute_test.py`, `results/mac/recompute.log`; change against plain
transfer, +- is a 95% interval):

| | ARC validation (n=250) | RACE (n=150) |
|---|---:|---:|
| plain transfer | 55.6 | 58.7 |
| recompute 10%, rank disagreement | +3.2 +- 4.4 | +7.3 +- 7.0 |
| recompute 30%, rank disagreement | +3.6 +- 6.0 | +6.7 +- 7.8 |
| recompute 30%, random tokens | +3.6 +- 5.4 | +0.0 +- 6.9 |
| recompute 30%, last tokens | +6.4 +- 6.1 | +5.3 +- 8.9 |
| native 1.7B | +18.4 +- 6.7 | +15.3 +- 7.8 |

Of the 28 comparisons (14 settings on two tests), 5 just clear their interval, but two of those are the random and last-token controls, so the selector shows no
clear advantage. RaReCache calibrates on task-matched text and this map
saw only web text, so this is not evidence against their method. It was not run on the 14B.

## Results: mapped keys are too small, and resizing them restores recall (0.6B -> 1.7B, Mac)

Least squares predicts averages, so mapped keys keep only 76% of the spread of real ones. `manifold.py` resizes the keys after the map, with
no training. Settings were fixed on other documents first (`manifold_dev.log`); this is the held-out run (`results/mac/manifold_test.log`):

| | codes @ 4K (n=50) | codes @ 8K (n=30) | KL (n=36) | ARC (n=300) | RACE (n=300) |
|---|---:|---:|---:|---:|---:|
| plain map | 22% | 13% | 0.113 | 55.3 | 61.7 |
| scale: one number per head | 98% | 93% | 0.083 | 54.0 (-1.3 +- 2.6) | 65.0 (+3.3 +- 3.6) |
| sphere: each key resized to the length Qwen3's key normalisation gives | 100% | 100% | 0.075 | 53.0 (-2.3 +- 3.0) | 64.7 (+3.0 +- 3.7) |
| control: sphere factors given to the wrong tokens | 90% | 87% | 0.089 | 54.0 (-1.3 +- 3.3) | 62.0 (+0.3 +- 3.3) |

Recall is a large gain; ARC and RACE show no clear change. The control shows that most of it comes from the overall size, not the per-token
factor. Gaussian optimal transport between the two key distributions was tried on the development documents and broke the output (KL above 5).

**Not a new idea.** [KV-Lingo](https://arxiv.org/abs/2609.32610) (Apple) maps keys before the normalisation and then applies it, which has the
same effect, and [Plato's Key](https://arxiv.org/abs/2612.33762) reports the same shrinkage for single hidden states. This is a fix for maps that
were already fitted after the normalisation, like the ones here.

**Do not apply sphere to the 14B map as it is.** About 6 of 128 scale factors per layer are nearly zero, and they inflate the length about 36
times. On the other dimensions the trained map reads 0.965 (`gpu/norm_check.py`), so its keys may already be close to the right size.

## Targeted re-reading: the transferred memory as an index (stage 9)

The 14B looks at the transferred memory with the question. Its own attention picks 1,024 tokens, and it reads those itself, either on
top of the transferred memory ("reread own") or alone ("only own"). No new training. `gpu/stage9.py`, raw answers in `gpu/s9/stage9.json`.

| | MuSiQue 8K (n=200) | QuALITY, first 8 questions of 115 articles (n=920) | linked facts 8K (n=60) |
|---|---:|---:|---:|
| native 14B | 34.5 | 79.2 | 11.7 |
| **reread own** | **37.5** | **78.3** | 3.3 |
| only own | 34.5 | 77.3 | 28.3 |
| reread SP / only SP | 35.5 / 32.0 | 72.6 / 66.1 | 6.7 / 18.3 |
| reread keyword / only keyword | 30.0 / 26.5 | 74.8 / 70.5 | 3.3 / 10.0 |
| reread random | 18.5 | 72.0 | 6.7 |
| transfer / with resized keys | 17.5 / 19.5 | 66.6 / 70.3 | 5.0 / 5.0 |
| small 1.7B alone | 18.5 | 59.1 | 1.7 |
| 14B, no document | 3.5 | 44.9 | 0.0 |

"SP" is our version of speculative prefill (the 1.7B's attention picks), not its authors' code.

The two comparisons fixed before running:

- **M1, reread own beats transfer:** yes on MuSiQue (+20.0 +- 6.9) and QuALITY (+11.6 +- 2.6), no on linked facts (-1.7 +- 7.4).
- **M2, reread own beats the best "only" arm:** not shown on MuSiQue (+3.0 +- 6.0) or QuALITY (+1.0 +- 1.9), and it lost on linked facts
  (-25.0 +- 11.0). So the memory helps choose *where* to read; keeping it for the answer adds little or nothing we can show.

Against the native 14B, reread own is +3.0 +- 5.2 on MuSiQue and -1.0 +- 1.7 on QuALITY. The clock stopped QuALITY part 2 after 614 more
questions from 62 articles; over all 1,534, reread own is -0.8 +- 1.4 against native and +1.7 +- 1.5 against only own (exploratory).
Resized keys: QuALITY +3.7 +- 1.6, ARC +0.9 +- 1.3 (n=1172, no clear change).

Time to first word at 8,192 tokens (RTX 4090 48 GB, one request at a time): native 1887 ms, reread own 935 (2.0x), only SP 820, transfer 517,
small 307, only keyword 227 (8.3x). "Only own" was not timed.

Limits: one model pair and one run. The "own" picker had its heads chosen and a neutral question subtracted, while SP uses neither, so the gap between
them may come from that tuning and not from using the 14B (the next section tests this on the small pair: mostly tuning). Linked facts is a weak test: answers were cut at 24 tokens, often mid-sentence, and even
the native model scored 11.7. There is no text-retrieval baseline stronger than keyword overlap, and no batched-serving measurement.

## Fair picker test: most of the gain was tuning, not the transferred memory

Same head choice and neutral-question subtraction for both models, Qwen3-0.6B -> 1.7B, on the Mac (`picker.py`, `results/mac/picker.json`). Each
picker chooses 1,024 tokens.

| picker | supporting text found, MuSiQue 8K (n=200) | QuALITY answers, 1.7B reads only the picks (n=460, 115 articles) |
|---|---:|---:|
| 1.7B over transferred memory, tuned | 58.8 | 56.5 |
| **0.6B over its own memory, tuned** | 56.1 | **58.0** |
| 1.7B over its own memory, tuned | 62.1 | 57.8 |
| 0.6B, speculative prefill (untuned) | 43.1 | 48.5 |
| BM25 / keyword overlap | 47.4 / 44.9 | 52.8 / 52.0 |
| random | 11.3 | 43.5 |
| no document / reads everything | | 38.9 / 58.7 |

The rule fixed before the run needed transferred memory to beat the tuned small model on both. It did on text found (+2.6 +- 1.7) and did not on answers
(-1.5 +- 3.2), so **the claim that transferred memory is the better index is not supported**.

Tuning the small model's own attention, with no transfer, added +13.1 +- 3.0 text found and +9.6 +- 4.8 QuALITY over speculative prefill, +8.7 +- 3.3 and
+5.2 +- 4.0 over BM25, and was -0.7 +- 4.0 against reading everything. Only the comparison with speculative prefill was planned; the others were
computed afterwards. Limits: one small pair, our own version of speculative prefill, no speed measurement, and no neural retriever.
Written MuSiQue answers were dropped after a 2-question smoke test.

**The tuned picker is not new** (search on 2026-12-22). [QRHead](https://arxiv.org/abs/2506.09944) picks 16 heads from a small labelled set, subtracts a
null query and passes the top chunks to a reader; it also suggests small models as retrievers for larger ones.
[SkimPrefill](https://arxiv.org/abs/2611.24431) does small-picks-for-large with one head chosen on 50 synthetic documents.
[DAPC](https://arxiv.org/abs/2612.08622) subtracts a neutral query, with compressors from 0.5B feeding a 7B reader. The subtraction goes back to
[ICR](https://arxiv.org/abs/2410.02642). Ours is an independent re-test on another model pair, not a new method.

## Compared with OneTriangle's published results

Not a head-to-head: different GPUs, prompts and question sets. Their figures are from their
[post](https://onetriangle.ai/blog/cache-transfer), [benchmarks page](https://onetriangle.ai/blog/transfer-benchmarks) and site, read in December 2026; some of their latency figures are projections.

| | OneTriangle | this repo |
|---|---|---|
| Qwen3 1.7B -> 14B speedup | 3.0-4.0x (H100) | 3.2x at 8K, 3.7x at 32K (A100) |
| QuALITY, 1.7B -> 14B: small / transfer / large | 54.0 / 63.5 / 79.0 (n=500) | 58.6 / 68.5 / 79.2 (n=2,086) |
| ARC-Challenge, 1.7B -> 14B: small / transfer / large | 39.0 / 48.0 / 56.5 (n=500) | 39.4 / 45.4 / 58.4 (n=500) |
| maths, reasoning, code | reported | not tested |
| longest quality test | about 150K tokens | 16K tokens |

They state that their maps run in fp32. Here, bf16 gave the same validation KL as fp32 at rank 512 (0.0810 vs 0.0811) and cut total
time to first token at 8K from 920 ms to 424 ms. I have not tested whether that holds for their models or pipeline.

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

- **Better KL was not better accuracy.** KL training halved validation KL (0.143 to 0.073) but moved the everything-transferred
  ARC and RACE scores by under 2 points.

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
python stage2.py                 # stage 2 (80GB card)
python stage3.py                 # passage-only transfer, reuses stage 2's maps
cd .. && python gpu/get_stage7.py && python gpu/get_quality_all.py && cd gpu
python stage7.py --tiny          # linked facts, MuSiQue, MMLU, GSM8K: written and smoke-tested, never run on the real models
python stage8.py                 # OneTriangle's tests (40GB card); needs factors_r512.pt from compress_local.py here
```

`gpu/remote_run.sh`, `gpu/watch.sh` and the scripts in `gpu/s2/` are the wrappers I used on a rented Vast.ai machine. They
**destroy the instance** when they finish, and need an `ssh.sh` and `instance_id` that are deliberately not in this repo.
