# KV cache transfer: a small model reads, a big model answers

Big language models are slow to start on long documents, because they must read every word before they can reply.

This project tries a shortcut. A **small model reads the document**, its memory is **translated** into a form the big model
understands, and the **big model answers** without reading the document itself.

**[Try the interactive demo →](https://abhinavships.github.io/kv-transfer-repro/demo/)**

## The result

With Qwen3-1.7B reading and Qwen3-14B answering, the first word arrives **about 3x sooner** on long documents, and the 14B keeps
**86% of its score** on questions about long articles.

![Time to first word by document length: 1.5x faster at 1K tokens, 3.2x at 8K and 3.7x at 32K](results/charts/latency.png)

| Test | 1.7B alone | **Transfer** | 14B alone |
|---|---:|---:|---:|
| Long articles (QuALITY, 2,086 questions) | 58.6% | **68.5%** | 79.2% |
| Short passages (RACE, 500 questions) | 72.8% | **84.0%** | 89.0% |
| Find a hidden 5-digit code in 8K tokens (50 tries) | 100% | **100%** | 100% |

So transfer sits between the two models: clearly better than the small one, not as good as the big one.

## How it works

1. **Read.** The 1.7B reads the document. What it remembers is stored as numbers called a *KV cache*.
2. **Translate.** A learned map (a set of matrix multiplications) turns that memory into what the 14B would have stored.
3. **Answer.** The 14B reads only the question and answers from the translated memory.

Two things made it practical:

- **Training the map.** It first copies the 14B's memory, then is tuned so the 14B's *answers* match. This is what made exact details
  like codes survive.
- **Running the map in 16-bit.** This gave most of the speedup. Compressing the map (SVD) nearly halves its size for a small loss in quality.

## Compared with OneTriangle

[OneTriangle](https://onetriangle.ai/blog/transfer-benchmarks), a startup working on the same idea, publishes results for the same two models.
"Gap closed" is how far transfer gets from the small model's score towards the big model's.

![Accuracy on QuALITY and ARC for OneTriangle's published figures and this repo](results/charts/onetriangle.png)

| Test | OneTriangle | This repo |
|---|---:|---:|
| Long articles (QuALITY) | 38% of the gap closed | **48%** (likely range 38 to 57) |
| Short science questions (ARC) | **51%** of the gap closed | 32% (likely range 12 to 49) |

**Higher on one, lower on the other, and neither is proven.** These are their published numbers, not a side-by-side run, and their exact
questions and prompts may differ.

## What doesn't work yet

- **Simple search comes close.** Giving the 14B only 512 tokens picked by keyword scored 66.1%, against 69.6% for transfer on the same 345
  questions. That is within the margin of error.
- **Transferring the question is risky.** It works best when the 14B reads the question itself. With the question transferred too, transfer
  scored below the small model on RACE (62% against 73%).
- **Re-reading the hardest parts** with the bigger model showed no clear gain in a small test.
- **It is one pair of models**, with one training run. Other pairs may behave differently.

Every experiment, including the failures, is in **[RESULTS.md](RESULTS.md)**.

## Run it

On a Mac with Apple Silicon, using a smaller pair (Qwen3-0.6B → 1.7B):

```sh
python3 -m venv .venv && .venv/bin/pip install mlx-lm numpy
.venv/bin/python get_data.py && .venv/bin/python get_bench.py   # download the data
.venv/bin/python kvmap.py --smoke                               # quick check; drop --smoke for the full run
```

The 14B needs an NVIDIA GPU with 40GB or more. Those steps are in [RESULTS.md](RESULTS.md#running-it).

| Where | What |
|---|---|
| `*.py` | Mac experiments on the small pair |
| `gpu/` | 14B experiments, with logs and raw scores |
| `results/` | charts and Mac logs |
| `demo/` | the interactive page |

## Credits

An independent, small-scale reproduction of [NVIDIA's paper](https://arxiv.org/abs/2608.03893) and
[OneTriangle's post](https://onetriangle.ai/blog/cache-transfer), not affiliated with either. Compressing the map this way is not a new idea;
[RaReCache](https://arxiv.org/abs/2610.11358) does it too. AI tools helped build the code and this write-up.
