# 00 — Overview: What Is the NanoGPT Speedrun?

> **Who this series is for.** A university student with basic ML knowledge (you know what a
> neural network, a gradient, and a loss function are) and a CS background (you can read
> Python, and you know roughly what a GPU is). Everything else is built up from scratch.
>
> **The goal of this series.** By the end, you should understand *every* optimization in this
> repo — what it does, why it works, and how it was discovered — well enough to start hunting
> for your own world record.

---

## 1. The game

This repository hosts a competitive benchmark called the **NanoGPT speedrun**. The task:

> **Train a language model from scratch to ≤ 3.28 cross-entropy validation loss on the
> FineWeb dataset, using 8× NVIDIA H100 GPUs, as fast as possible.**

That's it. The dataset is fixed. The hardware is fixed. The target loss is fixed. The *only*
thing being measured is wall-clock time. Everything else — the model architecture, the
optimizer, the data ordering, the precision of the arithmetic, the CUDA kernels — is fair game.

The 3.28 target comes from Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c)
reproduction of GPT-2 (124M parameters), which reached that loss in **45 minutes** on the same
hardware. As of the current record, this repo reaches the same loss in **under 90 seconds** —
roughly a **30× speedup** — and uses under 400M training tokens instead of 10 billion
(a **~25× improvement in data efficiency**).

That improvement was not one big idea. It is the accumulated result of **83 world records**
set by dozens of contributors over ~2 years, each shaving off seconds (and lately,
milliseconds). This series of documents explains all of them.

## 2. Why a speedrun is a great benchmark

Machine learning papers constantly claim "our method trains 2× faster" — measured on a
benchmark nobody else uses, against a baseline nobody tuned. The speedrun fixes this by being:

1. **Competitive** — anyone can attempt a record; records are public and reproducible
   (every record's full training log, including the entire source code, is in `records/`).
2. **Holistic** — your trick only counts if it beats the *combined best of everything that
   came before it*. Many techniques that look good against weak baselines die here.
3. **End-to-end** — wall-clock time doesn't care whether your improvement is "ML" or
   "systems". A faster CUDA kernel and a better optimizer are equally valid.

In other words: the list of techniques in this repo is, in effect, a curated list of
**things that actually work** at this scale.

## 3. The one equation that organizes everything

Total training time factors like this:

```
wall-clock time = (number of steps) × (time per step)
```

and the number of steps you need is determined by:

```
number of steps ≈ (how much loss you must remove) / (loss removed per step)
```

So every single record in this repo improves one (or more) of three things:

| Lever | Question it answers | Example techniques |
|---|---|---|
| **A. Loss per step** ("sample efficiency") | Can each gradient step teach the model more? | Muon optimizer, better architecture, value embeddings, multi-token prediction |
| **B. Time per step** ("systems efficiency") | Can each step run faster on the GPU? | bf16/FP8 arithmetic, fused Triton kernels, overlapping communication with compute |
| **C. Work per step** ("FLOP efficiency") | Can we do *less arithmetic* per step without hurting learning? | Sliding-window attention, smaller batches early in training, shorter sequences early, dropping layers |

Keep this taxonomy in mind throughout. When you read about, say, the "batch size schedule"
(record #46), ask yourself: which lever is this pulling? (Answer: C — small batches early in
training get nearly the same loss reduction for less compute.)

There is also a meta-lever: **the target is a fixed loss, not a fixed step count**. This means
*anything that lets you cross 3.28 with fewer steps* is a win, even if it makes individual
steps slightly slower — and vice versa. Records constantly trade these against each other, and
many records are literally "this trick bought us 0.005 loss, which we cashed in for 20 fewer
steps."

## 4. What we're training, in one paragraph

The model is a **GPT-2-small-class decoder-only transformer**: ~124M parameters in the original,
now a heavily modified 11-layer network with model dimension 768, 6 attention heads of
dimension 128, and a vocabulary of 50,257 GPT-2 tokens (padded to 50,304). It reads sequences
of tokens from FineWeb (a cleaned web-text dataset) and is trained to predict the next token.
The loss is cross-entropy: the average negative log-probability the model assigns to the true
next token. Validation loss is measured on a fixed, held-out 10,485,760 tokens of FineWeb.
If you don't know what some of those words mean yet — that's what
[document 01](01_foundations.md) is for.

## 5. The rules (abridged)

From the README; these shape what kinds of optimizations are legal:

1. **Don't touch the token streams.** The train/val data pipelines must produce the same
   underlying token sequences. You *may* change batch size, sequence length, attention
   structure, how batches are cut from the stream, etc.
2. **Mean val loss ≤ 3.28, with statistical significance.** Run-to-run variance is real, so
   records must provide enough runs to show p < 0.01 that the true mean is ≤ 3.28.
   (Pure systems optimizations that provably don't change the math are exempt.)
3. **No extra `torch._inductor.config` / `torch.compile` flags** (they can save seconds but
   blow up compile times to 30+ minutes).
4. **Must beat the prior record on the same hardware.**

There are also softer norms: changes shouldn't disproportionately wreck readability (a 200-line
kernel for 300ms: fine; 500 convoluted lines for 50ms: probably rejected), and the record is
kept ~0.001–0.002 loss below 3.28 as a buffer.

## 6. Repo tour

```
modded-nanogpt/
├── train_gpt.py          # THE file. The entire current record: model, optimizer,
│                         #   data loader, schedules, training loop. ~2150 lines.
├── triton_kernels.py     # Hand-written GPU kernels used by train_gpt.py (~1000 lines).
├── train_gpt_medium.py   # The GPT-2 Medium track (target loss 2.92), a separate speedrun.
├── run.sh                # `torchrun --standalone --nproc_per_node=8 train_gpt.py`
├── data/                 # Script to download pre-tokenized FineWeb shards (.bin files).
├── records/
│   ├── track_1_short/    # Every world record for the main track: one folder per record,
│   │                     #   each containing the full training log (which embeds the
│   │                     #   complete source code used for that run!). This is the
│   │                     #   repo's fossil record — you can diff any two records.
│   ├── track_2_medium/   # Records for the GPT-2 Medium track.
│   └── track_3_optimization/  # A third track: minimize *steps* with fixed
│                              #   architecture/data/batch-size, unlimited wall-clock.
├── evals/                # HellaSwag etc. — sanity checks that the model is a real LM.
└── analysis/             # ← you are here
```

**The single most useful study habit for this repo:** pick two consecutive record folders in
`records/track_1_short/`, open the `.txt` logs (the entire source is printed at the top of
each log), and diff them. Every record is a small, self-contained lesson.

## 7. How a training run actually unfolds

So you can picture what "a run" means before we dive in (current record, ~1385 steps total):

1. **Setup (untimed).** 8 GPU processes launch via `torchrun`. The model is built, weights
   replicated to all GPUs. `torch.compile` and the custom kernels warm up on dummy steps
   (~7 min the first time, cached afterwards), then all state is reset — the clock only
   measures real training.
2. **Training (timed).** ~1385 steps. Each step: load a batch of token sequences → forward
   pass → backward pass → all 8 GPUs exchange gradients → optimizer update. Meanwhile,
   *schedules* are evolving in the background: the learning rate, the batch size
   (8→16→24 × 2048×8 tokens), the attention window sizes, the max sequence length
   (896→2048), the multi-token-prediction weights, and more all change over the run.
3. **Validation (timed, at the end).** The model evaluates loss on the fixed 10.49M-token
   validation set. The reported time includes everything from step 1 of training through
   the final validation.

## 8. Map of this series

Read in order; each document assumes the previous ones.

| Doc | Topic | One-line summary |
|---|---|---|
| [01 — Foundations](01_foundations.md) | The baseline | GPT-2, the transformer, cross-entropy, AdamW, and the llm.c starting point. Read this even if you "know transformers" — the notation here is used everywhere later. |
| [02 — Architecture](02_architecture.md) | Lever A | Every change to the *model itself*, in chronological order: RoPE, ReLU², QK-norm, value embeddings, skip connections, gates, bigram embeddings, MUDD, and more. |
| [03 — Optimizers](03_optimizers.md) | Lever A | The deepest single topic: from SGD to **Muon** (the speedrun's flagship invention) to Polar Express, NorMuon, cautious weight decay, and the fully distributed unified optimizer. |
| [04 — Attention & context](04_attention_and_context.md) | Levers A+C | How attention went from dense 1024-token windows to FlashAttention-3 with scheduled sliding windows, YaRN, paired heads, and key offsets. |
| [05 — Data & schedules](05_data_and_schedules.md) | Levers A+C | The data loader, document alignment, and the philosophy of *schedules*: batch size, LR, sequence length, MTP, momentum — everything that changes mid-run. |
| [06 — Systems & GPUs](06_systems_and_gpus.md) | Lever B | Where milliseconds actually go: precision (bf16/FP8), custom Triton/CUDA kernels, distributed communication, and `torch.compile`. |
| [07 — Record chronology](07_record_chronology.md) | All | All 83 records in order, each explained and cross-referenced to docs 02–06. The history of the speedrun as a story. |
| [08 — Your own record](08_your_own_record.md) | Practice | The playbook: how to run, measure, profile, validate significance, and where the remaining headroom probably is. |

## 9. A note on reading the code

Three stylistic things about `train_gpt.py` that confuse newcomers:

- **Everything is in one file** (plus `triton_kernels.py`). This is deliberate: each record's
  log embeds the full source, so the file *is* the reproducibility artifact.
- **Attribution comments.** Lines like `# @Grad62304977` credit the contributor who introduced
  that trick. The README's record table maps contributors to records.
- **It is aggressively co-optimized.** Hyperparameters, initialization constants, schedule
  boundaries, and even kernel block sizes have been tuned *jointly*. If a number looks
  arbitrary (`0.05`, `1.1**0.5`, `wd_mul: 150.`), assume it was empirically tuned against the
  whole system, not derived from theory. This also means: when you change one thing, nearby
  constants may no longer be optimal — a fact that both creates and destroys records.

Onward to [01 — Foundations](01_foundations.md).
