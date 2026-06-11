# 12 — Multi-Token Prediction Extensions

**Category:** Objective · **Lever:** A · **Expected gain:** 0.3–1 s · **Effort:** Low ·
**Risk:** Low–Medium

**One-line:** MTP arrived in one shot (#53) with a hand-picked weight schedule and has
only been touched once since; the schedule shape, horizon, and the medium-track's
"Smear-MTP" variant are all unexplored on the current 1385-step regime.

---

## Current state

Per-position loss is a weighted sum of CE against targets i+1, i+2, i+3, through the
*same* head, with weights annealed per stage and the auxiliary targets gone by the
final third (so validation semantics are unchanged):

```1762:1768:train_gpt.py
TRAINING_STAGES = [
    TrainingStage(duration=1/3, ..., mtp_weights_start=[1.0, 0.5, 0.25], mtp_weights_end=[1.0, 0.5, 0.0]),
    TrainingStage(duration=1/3, ..., mtp_weights_start=[1.0, 0.5], mtp_weights_end=[1.0, 0.0]),
    TrainingStage(duration=1/3, ..., mtp_weights_start=[1.0], mtp_weights_end=[1.0]),
```

Implementation lives inside the fused CE kernel (`triton_kernels.py`,
`ce_fwd_bwd_kernel` — `n_predict ≤ 3` targets share one pass over the 50304-wide
logits, so extra targets are nearly free: the logits read dominates).

## The idea

1. **Weight-shape retune.** The `[1, .5, .25]` geometric start and the per-stage
   linear anneal were chosen at ~1500 steps pre-bigram/MUDD/XSA. Sweep: initial
   weights `{[1,.5,.25], [1,.7,.4], [1,.3,.1]}` × anneal endpoint {mid-stage-2 (
   earlier), end-stage-2 (current), mid-stage-3 (later)}. Since extra targets cost
   ~nothing inside the kernel, the *only* question is the gradient mixture, making
   this a pure-ML constant sweep with 6–9 cells.
2. **Longer horizon early.** k=4 in stage 1 only (weights `[1,.5,.25,.125]`).
   The kernel loops `for k in range(n_predict)` over targets already staged in
   shared memory — extending to 4 is a constant change (`#pragma unroll 3` → 4 and
   the `n_predict ≤ 3` assumption at line ~879 of `triton_kernels.py`). Lookahead
   regularization plausibly matters most when windows are 128 tokens and the model is
   learning local structure.
3. **Smear-MTP transplant (medium-track record #16).** snimu's variant: rather than
   (or in addition to) weighting CE(logits_i, t_{i+2}), mix a smear-style shifted
   component into the *target-side* representation — concretely here, the cheap
   version is: add a second loss term using *smeared logits* (logits computed from
   `x_i + γ·x_{i−1}`). The medium-track implementation is in
   `records/track_2_medium/2025-11-02-Smear-MTP/`; port whichever exact formulation
   that log encodes (it was a record on a 5500-step regime; the mechanism — couple
   the lookahead objective with the lookback mixer — is regime-plausible here).
4. **Document-position weighting (micro).** MTP's auxiliary value concentrates where
   context is thin (early positions of documents); a positional down-weight of
   auxiliary terms deep into documents (weight ∝ 1/√pos or a 2-piece constant) is one
   multiply in the kernel against the already-available position-within-doc (derivable
   from `cu_seqlens`). Speculative; test last.

## Why it should work

- MTP was worth a record bundled at #53, with the schedule picked by hand under a
  different architecture and step count; the family has had exactly *one* shape
  iteration since (annealing endpoints when stages changed). Constants this young
  usually have slack (doc 07 pattern: tuning records follow feature records).
- The fused kernel makes the marginal cost of auxiliary targets ≈ 0 — an unusually
  pure "free gradient signal" lever. (Most repos pay a full extra head/loss pass for
  MTP; this one pays a few registers.)
- The medium track independently validated both "MTP helps this data" and the
  smear-coupled variant; the short track inherited plain MTP only.

## Implementation sketch

- (1) is pure `TRAINING_STAGES` table edits (weights are precomputed per step into
  device tensors at line 1737 — shapes per stage are static; changing values is free;
  changing the *number* of weights per stage changes `n_predict` per stage, which the
  warmup already covers since it samples each stage).
- (2): bump the kernel's target loop bound and the `threadIdx.x < n_predict` epilogue
  (line ~867 in `triton_kernels.py`); targets tensor already contains the full
  sequence — no data-path change. Check the `blockIdx.x + k < batch_size` guard
  handles k=3 at the buffer tail (it does — generic bound).
- (3): pull the exact formulation from the track-2 log (the full source is embedded in
  it), adapt tensor names; expect ~30 lines.
- (4): pass a per-position auxiliary scale tensor (computed once per batch from
  cu_seqlens on GPU) into the kernel; one extra fp32 load per row.

## Cost analysis

- (1)(2): zero step-time change (logits pass dominates; one more smem lookup per
  row). (3): one extra elementwise mix over (T,768) if done pre-head — ~20 µs.
  (4): negligible.
- All ML-risk, no systems risk.

## Cheap validation plan

1. Run the 6-cell weight sweep at 1-seed screening; 3 seeds on any cell ≥ −0.002.
2. k=4-in-stage-1: 3 seeds.
3. Smear-MTP port: 3 seeds.
4. Winner(s) → step cash-in → p<0.01. Watch specifically the *final-third* loss
   trajectory: MTP changes mid-run loss scale, so compare end-state only (mid-run val
   probes mislead here; the auxiliary terms inflate train loss readings).

## Failure modes & mitigations

- The anneal exists because auxiliary targets become a tax late — pushing weights up
  or out (later anneal) can backfire; the sweep covers both directions deliberately.
- k=4 shares the head across a 4-step horizon — at 128-token windows the i+4 signal
  may be pure noise; stage-1-only application bounds the blast radius.
- Smear-MTP's medium-track win was small (22.99 → 22.98 min); treat the port as a
  cheap lottery ticket, not a expected-positive.

## References

- Records #53 (MTP), #60/#75/#79 (the fused-CE kernel line); medium-track #16
  (Smear-MTP, `records/track_2_medium/2025-11-02-Smear-MTP/`)
- MTP: Gloeckle et al., arXiv:2404.19737; DeepSeek-V3 MTP (arXiv:2412.19437)
- Analysis docs: 02 §16, 06 §3.3
