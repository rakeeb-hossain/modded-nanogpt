# 05 — Data & Schedules: Feeding the Model, and Changing Everything Mid-Run

Two themes share this document because they share a philosophy. The data pipeline determines
*what* the model sees; the schedules determine *under what training regime* it sees it. The
speedrun's discovery, repeated a dozen times: **almost no hyperparameter has a single best
value for the whole run** — the optimal batch size, sequence length, window size, learning
rate, momentum, MTP weighting, and even model topology (tied vs untied embeddings) all
*change* as training progresses. The modern trainer is therefore best understood as a
**state machine over training stages**.

---

## 1. The data: what's fixed and what's free

FineWeb tokens come pre-tokenized in `.bin` shards (~100M tokens each, downloaded by
`data/cached_fineweb10B.py`). Format: a 256-int32 header, then uint16 token ids. Documents
are separated by the BOS token (id 50256).

**Rule 1 of the speedrun:** the underlying token *streams* are sacred — you can't filter,
reorder across the stream, or re-tokenize. But *how you cut batches from the stream* is fair
game, and several records live exactly in that gap.

### 1.1 Loading without copies

Small but real: shard loading avoids every avoidable copy —

```1485:1495:train_gpt.py
def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    ...
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True) # avoid pin_memory copy by @YouJiacheng
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy by @YouJiacheng
```

`readinto` a pre-pinned buffer means: disk → pinned host RAM → GPU, with zero intermediate
copies, and the host→device transfer can be `non_blocking=True` (overlapped with compute).
Tokens stay uint16 on disk and in RAM (2 bytes), cast to int32 only at the end.

### 1.2 BOS alignment — record #26

llm.c cuts the stream into fixed-size slices, so most training sequences begin mid-document.
Record #26 changed batch construction so **every training sequence starts at a BOS token**:

- `Shard` indexes all BOS positions (the first 6M tokens synchronously; the rest on a
  background thread so step 1 isn't delayed — record #33's async indexing).
- `next_batch` walks the BOS index, assigning each GPU a run of whole documents until its
  per-GPU token quota (`num_tokens_local`) is filled; documents are truncated at
  `max_seq_len` (and at the quota boundary).
- The resulting per-GPU buffer is a packed concatenation of document prefixes, with
  `cu_lengths` boundaries handed to FlashAttention's varlen interface (doc 04 §6).

Why it's worth a record: a token's loss is systematically higher near the start of a
document (no context yet) and *much* higher right after an unrelated document's tail. With
mid-document cuts, a fraction of every batch is spent on degraded prefixes of *truncated
context that the model will never see in that form at eval*. BOS alignment makes every
sequence a real document prefix — matching the validation distribution. Note: tokens are
*skipped* (a sequence ends when the quota fills, and the next sequence starts at the next
BOS) — that's legal, since the stream itself is untouched; you're choosing batch boundaries.

A related eval-side note: validation is *not* BOS-aligned (it slices the fixed 10.49M val
tokens contiguously, `align_to_bos=False`) because the metric is defined over exactly those
tokens — but document boundaries within each slice still populate `cu_seqlens`, so attention
never crosses documents.

### 1.3 Max document length — records #29, #72

Documents are truncated to `max_seq_len`: 896 tokens in the first third of training, 2048
after. Three birds: bounds the cost of long documents, increases document *count* per batch
(diversity), and matches context length to what the young model can use. The very long tail
of FineWeb documents (some are 10k+ tokens) was costing attention compute that early
training couldn't convert into loss reduction.

## 2. Batch size schedule — records #21, #39, #46

History in three acts:
- **#21:** reduce the batch size, period (the model was below critical batch size — half the
  tokens per step, nearly the same loss per step, much faster).
- **#39:** "custom batching" — reduce further, and stop updating Adam params every step
  (doc 03 §7) so the smaller steps don't double optimizer overhead.
- **#46:** the full **schedule**: 8×2048×8 → 16×2048×8 → 24×2048×8 tokens per step across
  the three training stages (i.e. 131k → 262k → 393k).

The theory (critical batch size / gradient noise scale): early in training, the gradient
signal is huge relative to its noise — small batches capture most of the learning per token,
so big batches *waste tokens*. As the model converges, gradients shrink and noise dominates —
bigger batches keep the signal-to-noise ratio (and thus loss-per-step) up. A scheduled batch
size tracks the noise scale's growth and spends tokens where they buy the most.

**LR coupling:** bigger batches → less noisy gradients → you can step bigger. The stage LR
multipliers bake in a square-root-ish scaling rule:

```1762:1768:train_gpt.py
TRAINING_STAGES = [
    TrainingStage(duration=1/3, train_max_seq_len=896, batch_size=8 * 2048 * 8, window_sizes=(1, 3), lr_mul=1.0,
                  mtp_weights_start=[1.0, 0.5, 0.25], mtp_weights_end=[1.0, 0.5, 0.0]),
    TrainingStage(duration=1/3, train_max_seq_len=2048, batch_size=16 * 2048 * 8, window_sizes=(3, 7), lr_mul=1.52,  # (16/8)**0.6
                  mtp_weights_start=[1.0, 0.5], mtp_weights_end=[1.0, 0.0]),
    TrainingStage(duration=1/3, train_max_seq_len=2048, batch_size=24 * 2048 * 8, window_sizes=(5, 11), lr_mul=1.73,  # (24/8)**0.5
                  mtp_weights_start=[1.0], mtp_weights_end=[1.0]),
```

Read this table closely — it is the *constitution* of the modern run. Each stage jointly
sets: batch size, max seq len, attention windows, LR multiplier, and MTP weights. All five
co-move because they're all facets of the same underlying quantity: *how mature is the
model, and what granularity of signal can it absorb?*

## 3. The learning rate schedule — records #2, #19, #26, #72

Shape: **constant (per-stage multiplier) → linear cooldown over the last 60% → floor at
0.15×** (not 0!).

```1751:1759:train_gpt.py
    def get_lr(self, step: int) -> float:
        # learning rate schedule: tied to batch size schedule, with cooldown at the end
        stage, _ = self.lookup(step)
        lr = stage.lr_mul
        cd_start = int(self.scheduled_iterations * (1 - self.cooldown_frac))
        if step >= cd_start:
            t = min(1.0, (step - cd_start) / (self.scheduled_iterations - cd_start))
            lr = lr * (1 - t) + 0.15 * t
        return lr
```

Notable points:
- **No warmup.** Zero-init projections (doc 02 §2.3) and QK-norm make step 0 already
  well-conditioned; LR warmup — a fixture of transformer training — is simply unnecessary
  here. (Muon *momentum* warms up instead; see below.)
- **Linear-to-floor beats cosine-to-zero.** Found empirically (#19 set the floor at 0.1,
  later raised to 0.15 at #72): the final steps still teach the model things at lr=0.15×,
  whereas lr→0 wastes them. (The trapezoidal / warmup-stable-decay literature, e.g.
  arXiv:2405.18392, later confirmed this shape generalizes.)
- The cooldown fraction itself got tuned upward over time (0.45 → 0.60) — long, gentle
  cooldowns win at this scale.
- Weight decay is *tied to the LR schedule* (cautious WD, doc 03 §6.2), so regularization
  anneals consistently with step size.

## 4. The other schedules, unified

Everything that changes during the current 1385-step run:

| Quantity | Schedule | Why (one line) |
|---|---|---|
| Learning rate | per-stage multiplier; linear cooldown to 0.15× | last steps still learn; see §3 |
| Batch size | 131k → 262k → 393k tokens at 1/3 and 2/3 | track gradient noise scale |
| Max seq len | 896 → 2048 at 1/3 | young models can't use long context |
| Attention windows | (1,3) → (3,7) → (5,11) → (6,13) blocks; val at (6,20) | window warmup, doc 04 §4 |
| RoPE | YaRN re-fit at each window change | keep positions in-distribution, doc 04 §5 |
| MTP weights | [1, .5, .25→0] → [1, .5→0] → [1] | auxiliary targets help early, tax late |
| Muon momentum | 0.85 → 0.95 over 300 steps; back to 0.85 in last 50 | gradient stability grows, then final steps should be "fresh" |
| Embed/head tying | tied → untied at 2/3 (split step) | regularizer early, capacity late, doc 02 §15 |
| Adam cadence | every other step throughout | halve cost for noisy embedding grads |
| Scalar freezing | frozen for steps around each stage boundary | transition gradients are out-of-distribution |
| Weight decay | ∝ lr (Muon) or lr² (Adam) | anneal regularization with step size |

And the meta-schedule: after the 1375 "scheduled" steps, **10 extension steps** run at final
LR with the windows pushed to (6,13) — a cheap last-moment context expansion — before
validation runs with long windows extended to 20 blocks.

The general principle, stated once: **any knob whose optimal value differs between early and
late training should be scheduled, and the schedule's shape is usually worth a record on its
own.** Window warmup (#13), batch schedule (#46), MTP (#53), seq-len schedule (#72), and the
tie/untie split (#53) are all the same insight applied to different knobs.

## 5. Mechanics: how mid-run changes work without breaking `torch.compile`

Changing batch size and sequence length mid-run is operationally hairy: the data generator is
a Python generator that receives new parameters via `.send()`:

```1658:1663:train_gpt.py
        if new_params is not None:
            # makes it possible for generator to receive new (num_tokens, max_seq_len, grad_accum_steps) via .send()
            new_num_tokens, new_max_seq_len, new_grad_accum_steps = new_params
            assert new_num_tokens % (world_size * new_grad_accum_steps) == 0, "Num tokens must be divisible by world size"
            num_tokens = new_num_tokens // new_grad_accum_steps
            max_seq_len = new_max_seq_len
```

and each distinct shape triggers a fresh `torch.compile` graph. The warmup phase (doc 06 §5)
pre-runs steps sampled around *every* stage transition (`{s-2, s-1, s, s+1}` for each
boundary) precisely so all shape-variants compile *before* the clock starts. Scalar schedule
values (LR, momentum, WD) are passed as **0-D CPU tensors** so changing them doesn't
recompile anything.

The `TrainingManager` + `TrainingSchedule` classes orchestrate all of it: `advance_schedule`
(windows/YaRN/batch/MTP per step), `step_optimizers` (LR/momentum/do_adam per step),
`split_step` for the untie event. If you write a new record involving any schedule, this is
where it plugs in.

## 6. Validation-time configuration

A final collection of "free at eval" tricks, all justified by the valid-probability-model
rule:
- long windows extended (1664 → 2560 tokens) with one extra YaRN application (#33, #35);
- evaluation in larger batches (`val_batch_size = 4×64K×8`) since no backward pass is needed;
- softcapped logits computed in plain bf16/fp32 (the fused FP8 training kernel isn't needed);
- the val loop is **timed** — so even eval got optimized (BF16 cross-entropy at #37 was
  partly about the val pass too).

Next: [06 — Systems & GPUs](06_systems_and_gpus.md) — the milliseconds themselves.
