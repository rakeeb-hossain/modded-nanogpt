# 14 — Finer Schedule Granularity (3 Stages → 5–6, and Smarter Boundaries)

**Category:** Data & schedules · **Lever:** A+C · **Expected gain:** 0.5–1.5 s ·
**Effort:** Medium · **Risk:** Medium (compile-graph and co-tuning churn)

**One-line:** The run is quantized into three equal thirds for batch size, sequence
length, windows, LR multiplier, and MTP simultaneously; theory and the repo's own
trendline say the optimal profiles are smooth — more stages, staggered boundaries, and
a batch-size *warmup inside stage 1* are the obvious refinements.

---

## Current state

One table rules everything, with uniform thirds:

```1762:1772:train_gpt.py
TRAINING_STAGES = [
    TrainingStage(duration=1/3, train_max_seq_len=896, batch_size=8 * 2048 * 8, window_sizes=(1, 3), lr_mul=1.0, ...),
    TrainingStage(duration=1/3, train_max_seq_len=2048, batch_size=16 * 2048 * 8, window_sizes=(3, 7), lr_mul=1.52,  # (16/8)**0.6
    TrainingStage(duration=1/3, train_max_seq_len=2048, batch_size=24 * 2048 * 8, window_sizes=(5, 11), lr_mul=1.73,  # (24/8)**0.5
    # extension stage
    TrainingStage(train_max_seq_len=2048, batch_size=24 * 2048 * 8, window_sizes=(6, 13), lr_mul=1.0, ...),
```

Notable hard-coded choices: uniform 1/3 durations; all five knobs jump at the *same*
two steps; batch starts at 131k tokens from step 0; LR multipliers follow two
different ad-hoc exponents (0.6 then 0.5); stage transitions shock the optimizer hard
enough that scalar-freezing (#52) and warmup-sampling around boundaries (line 2053)
exist as countermeasures.

## The idea

1. **More stages.** Five or six stages tracking the same monotone profiles, e.g.
   batch 8→12→16→20→24 (×2048×8), windows (1,3)→(2,5)→(3,7)→(4,9)→(5,11), seq len
   896→1408→2048. Gradient-noise-scale theory (and the batch-ramp literature) predicts
   a smooth optimal batch curve ∝ remaining-loss dynamics; three stages is a coarse
   staircase around it. Each smaller jump also shrinks the transition shock that
   #52-style freezes patch over.
2. **Staggered boundaries.** Nothing forces batch, windows, and seq-len to jump
   *together* — that coupling was a simplification, and it concentrates
   distribution-shift into two violent steps. E.g. grow windows at 0.30, batch at
   0.36, seq len at 0.40. (#49's PR explicitly noted alignment of batch and window
   updates was being *fixed ad hoc* — "0.33 != 1/3" — i.e., boundary placement has
   never been a tuned quantity.)
3. **Batch warmup inside stage 1.** Start at 4×2048×8 for the first ~100 steps. Early
   steps are the cheapest (31 ms) but also the most numerous place where the model is
   far below critical batch size; llm.c-era lore and the #21/#39/#46 record line all
   point the same direction. At 8 GPUs with grad_accum=1, smaller global batch = less
   work per step *and* faster early loss-per-token.
4. **Duration retune.** Even keeping 3 stages, {0.28, 0.33, 0.39} vs uniform thirds is
   an unexplored 2-parameter knob (the comment trail shows durations have always been
   1/3 since #46).
5. **Smarter extension phase.** The 10 extension steps run at the LR floor with
   windows (6,13). Sweep length {5, 10, 20, 30} × window {(6,13), (6,16)} ×
   LR {floor, 0.5×floor}; the extension exists to absorb the final YaRN jump — its
   shape was set once and never swept (it interacts with doc 02's floor retune and
   doc 04's RRE window).

## Why it should work

- The records that *created* these schedules each beat a cruder quantization (#13:
  any-window → scheduled; #46: fixed batch → 3-stage; #72: fixed seq → 2-stage). The
  next quantization level is the natural continuation, and the cost is bounded:
  schedule changes cannot break the model, only the tuning.
- The LR-multiplier exponents (0.6, 0.5) bracket the theoretical √(batch) scaling —
  with 5 stages, fitting a single exponent across them is *simpler* than today's two
  magic numbers, and tunable.
- Transition shocks are real, measured costs (scalars freeze; warmup must sample ±2
  steps around boundaries; the data generator re-sends params). Halving jump sizes
  attacks the root cause.

## Implementation sketch

- The machinery is already general: `TrainingSchedule` takes any stage list with
  `duration` fractions (line 1729 builds boundaries by accumulation); the data
  generator accepts new (batch, seq, accum) via `.send` (line 1658); YaRN applies per
  window change (line 1897). A 5-stage table is *only* a table edit plus:
  - warmup coverage: `get_transition_steps` (line 1891) automatically picks up new
    boundaries; warmup time grows by ~2 compiles per extra stage (untimed, ~1 min
    each — acceptable);
  - `TRAIN_MAX_NUM_DOCS` (line 1498) needs entries for new per-GPU token counts
    (e.g. 12×2048 local = 24576 → pick ~80 by the same fineweb-distribution logic
    as #78);
  - stage lr_muls: set as `(B/8)^0.55` uniformly, then tune the exponent.
- Staggered boundaries: split `TrainingStage` into per-knob schedules (window_steps,
  batch_steps, seq_steps lists) — ~40 lines of refactor in `TrainingSchedule.lookup`
  and `advance_schedule`; keep MTP weights tied to batch stages (they were co-designed).
- Batch warmup: one more stage row with `duration=0.07, batch=4×2048×8` — note
  per-GPU 8192 tokens needs a `TRAIN_MAX_NUM_DOCS` entry (~40) and FA3 max_num_docs
  retune (#78 logic).

## Cost analysis

- Per-step: zero. Warmup: +2–6 untimed compile minutes. Risk budget: tuning time.
- The win is mixed lever C (early small batches do less work) + lever A (less
  transition shock, better-matched noise scale) — likely 10–30 steps equivalent.

## Cheap validation plan

1. Batch warmup (item 3) alone — single stage-row addition: 3 seeds vs baseline.
2. 5-stage table with shared exponent 0.55 (items 1+4): screening run, then 3 seeds.
3. Staggered boundaries (item 2) only if 1–2 shows transition-shock signatures
   (val-loss blips at boundaries in the 250-step probes / train-loss spikes).
4. Extension-phase sweep (item 5): piggyback on doc-04's offline tail-checkpoint
   instrumentation (same runs serve both).
5. Cash into steps; re-confirm momentum-warmup length (300) and scalar-freeze
   behavior, which were tuned to the 2-boundary world.

## Failure modes & mitigations

- **Compile-graph proliferation:** each (batch, seq) pair is a graph; 6 stages ≈ 6–8
  graphs (still bounded; the warmup ritual exists for this). Keep distinct
  *shapes* minimal by reusing seq-len across middle stages.
- **TRAIN_MAX_NUM_DOCS/FA3 bounds mismatches** at new shapes silently degrade kernel
  scheduling (#78's lesson) — recompute per shape from the shard's document-length
  distribution, don't guess.
- **The co-tuned mass:** MTP anneal endpoints, cooldown start (60% of *scheduled*
  steps), split step (2/3), and momentum schedule all reference run fractions; they
  shift meaning when durations change. Run doc-22's mini-sweep on `cooldown_frac` and
  `split_step` fraction alongside any duration change.
- Diminishing returns: the staircase→smooth refinement may be worth <0.001. The
  batch-warmup cell is the highest-prior item; if it nulls, deprioritize the rest.

## References

- Records #21, #39, #46 (batch), #13 (windows), #72 (seq len), #52 (transition
  freezes), #78 (max_num_docs), #49 (boundary-alignment note)
- Gradient noise scale: McCandlish et al. arXiv:1812.06162; batch-ramp practice in
  GPT-3/PaLM appendices
- Analysis docs: 05 §2–§5
