# 05 — EMA Evaluation and Outer-Loop Smoothing (the Un-Ported Medium-Track Records)

**Category:** Optimizer · **Lever:** A · **Expected gain:** 0.5–2 s · **Effort:**
Low–Medium · **Risk:** Medium (regime-dependence)

**One-line:** The GPT-2 Medium track set three records with update smoothing — an EMA
wrapper on Muon (#13), the Snoo outer optimizer (#12), and their combination (#14) —
none of which were ever tried on the short track; weight averaging is also the cheapest
possible "longer cooldown without the steps".

---

## Current state

Track 1 evaluates the raw final iterate. The only smoothing anywhere is in *gradient*
space (momentum) and the Muon momentum cooldown over the last 50 steps
(`get_muon_momentum`, `train_gpt.py` line 1778). There is no weight-space averaging of
any kind.

Track 2 (medium, 2.92 target) record history:

| # | Record | Technique |
|---|---|---|
| 12 | 23.28 min | **Snoo** — outer optimizer (Lookahead/MuLoCo-style: every K inner steps, the weights are pulled toward a slow outer iterate with outer momentum) wrapped around Adam+Muon |
| 13 | 23.14 min | **EMA wrapper on Muon** ("update smoothing") |
| 14 | 23.08 min | Both combined |

Track 3 corroborates: result #13 wraps NorMuonH in *MuLoCo-style outer Nesterov SGD*
(outer_lr=0.7, outer_momentum=0.5, sync_interval=30) for a record at the time.

These were never transplanted to track 1 — plausibly because at 1385 steps the
intuition says "no time to average". That intuition deserves a test, because the
math says otherwise: averaging windows that *scale with the cooldown length* (last
~10–20% of steps) act like extending the cooldown for free.

## The idea

Three variants, cheapest first:

1. **Eval-time EMA (zero risk to training).** Maintain
   `W_ema ← (1−α)·W_ema + α·W` over the last ~150–300 steps only (start at cooldown
   tail), in bf16, shard-locally (each GPU EMAs only the shards it owns + its slice of
   Adam params). At the end: gather, validate on `W_ema` *and* on `W`; ship whichever
   is better as the model. Per-step cost: one fused lerp over owned shards ≈ 0.1 ms.
   Because the EMA'd model is just "a different valid probability model", this is
   identical in kind to the eval-window extension precedent (#33/#35).
2. **Snoo/MuLoCo outer loop.** Every K=20–40 steps:
   `W_slow ← W_slow + β·(W − W_slow)`; `W ← W_slow` (+ outer momentum). This *changes
   training*, trading some exploration for stability — on both other tracks it was
   worth a record. The natural placement: start the outer loop after momentum warmup
   (step 300), stop before the final 50-step momentum cooldown (they serve overlapping
   purposes; see failure modes).
3. **Schedule-free flavor:** SF-NorMuon (arXiv:2605.23061, May 2026) replaces the
   cooldown with interpolation between fast/slow iterates. A full switch is a big bet,
   but its core observation — evaluate at the *averaged* iterate while stepping at the
   fast one — is variant 1 with a principled α schedule (α_t = 1/t after cooldown
   start, i.e. uniform tail averaging — equivalent to LAWA from doc 04's fallback).

## Why it should work

- **Two adjacent tracks, three records, same family.** That is exactly the evidence
  pattern that preceded Muon/NorMuon/Polar-Express transplants.
- **Mechanism:** SGD-type iterates at a nonzero LR floor bounce around the attractor
  with variance ∝ lr·(gradient noise). Averaging removes the bounce without removing
  learning; at track 1's floor (0.15× of a large LR, batch only 393k tokens) the
  late-run iterate noise is *larger* relative to remaining loss than at bigger scales —
  there is plausibly *more* to gain here, not less.
- The 0.001–0.002 buffer below 3.28 that records must keep is exactly the size of a
  typical EMA gain — converting iterate noise into mean improvement also *reduces
  run-to-run σ*, easing the p<0.01 requirement (a secondary but real benefit: lower σ
  means fewer validation runs and a thinner safety buffer needed).

## Implementation sketch

- State: per-param shard `ema` buffer (bf16) — for Muon banks these are the
  rank-local `p_slice` views (line 888); for sharded Adam params the `chunk` slices;
  replicated small params EMA on rank 0 only.
- Update: one compiled `ema.lerp_(p_slice, alpha_t)` appended to each existing update
  kernel (`_cautious_wd_and_update_inplace`, `_adam_update_step`) behind an
  `ema_active` 0-D tensor gate; α as 0-D CPU tensor.
- Swap-in for validation: reuse the existing state-restore machinery (the warmup reset
  at lines 2073–2076 proves model-wide load_state_dict works); gather EMA shards with
  the optimizer's `_launch_gather`. For mid-run val probes (untimed), swap in/out to
  measure both losses without affecting training.
- Snoo: ~40 lines in `TrainingManager.step_optimizers` — every K steps, fused
  `p.lerp_(slow, 1−β); slow.copy_(p)` per shard.
- Mind the mantissa buffers: after any weight swap, mantissas must be reset to match
  (zero them and accept fp32→bf16 rounding, exactly like the warmup reset does).

## Cost analysis

- Memory: one bf16 copy of owned shards ≈ 35 MB/GPU (banks) + ~25 MB (embeds slice).
- Per-step: one extra elementwise lerp over owned shards (~0.05–0.1 ms) only during the
  EMA window.
- Engineering: variant 1 ≈ 80 lines; Snoo ≈ 40.

## Cheap validation plan

1. **Free offline test first:** instrument one baseline run to checkpoint every 10
   steps over the last 200; compute EMA/uniform averages offline for a grid of
   (window, α) and re-validate each. Zero training reruns for the first signal (same
   trick as doc 04 — share the instrumentation).
2. If the offline gain ≥ 0.0015: implement live shard-local EMA, 3 seeds.
3. Snoo separately: 3 seeds × K ∈ {25, 50}, outer β ∈ {0.5, 0.7}, starting at step 300.
4. Check interaction with doc-04 RRE (both exploit the same tail information —
   they likely don't stack; pick the winner).

## Failure modes & mitigations

- **1385 steps may be too short** for outer loops to engage — that is the regime
  question, answered cheaply by the offline test.
- **Redundancy with momentum cooldown:** the last-50-step momentum drop (#9-era,
  retuned since) exists to make final steps "fresh"; an EMA does the same job better in
  weight space. If EMA wins, *retune the momentum cooldown away* (possible double win;
  also simplifies code).
- **Untie split at 2/3:** EMA buffers for embed start existing only at the split (when
  embed becomes independent); start the EMA window after the split step to avoid
  special cases.
- **Snoo's hard reset (`W ← W_slow`) fights the batch-size schedule** if a sync lands
  on a stage boundary; snap sync steps away from boundaries (the warmup machinery
  already enumerates them, line 2053).

## References

- Track-2 records #12, #13, #14 (`records/track_2_medium/2025-09-16_Snoo/`,
  `2025-09-17_UpdateSmoothing/`, `2025-09-30_SmoothedSnooMedium/`)
- Track-3 result #13 (MuLoCo outer loop), MuLoCo: arXiv:2502.07314
- SF-NorMuon: arXiv:2605.23061; LAWA: arXiv:2306.03241; Lookahead: arXiv:1907.08610
- Analysis docs: 03 §6.4, 07 pattern #3 (regime-dependent reversals)
