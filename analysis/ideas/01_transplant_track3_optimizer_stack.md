# 01 — Transplant the Track-3 Optimizer Stack

**Category:** Optimizer · **Lever:** A · **Expected gain:** 1–4 s · **Effort:** Medium ·
**Risk:** Medium (regime mismatch)

**One-line:** The optimization track has pushed steps-to-3.28 from 3325 → 2925 (−12%)
with a stack of cheap optimizer techniques — Contra-Muon, Soft-Muon, u/w-floor,
hyperball — none of which have been tried on the wall-clock track.

---

## Current state

Track 1's matrix optimizer is NorMuon + Polar Express + cautious weight decay +
mantissa tracking (`NorMuonAndAdam`, analysis doc 03). Its update rule has been frozen
since records #41–#50 (Oct–Dec 2025), with `normuon_defaults`:

```1855:1860:train_gpt.py
        normuon_defaults = dict(
            lr=0.023,
            momentum=0.95,
            beta2=0.9,
            weight_decay=1.2,
```

Meanwhile **track 3** (`records/track_3_optimization/`) — same data, simplified
architecture, fixed batch size, unlimited wall-clock — has accumulated a frontier stack
(result #34, May 2026, 2925 steps vs. 3325 for tuned baseline Muon):

1. **u/w-floor** (Skylight-001, PR 274): replace weight decay with a clamp on the
   per-matrix update-to-weight ratio ‖u‖F/‖w‖F at ~0.35–0.38.
2. **Contra-Muon** (PR 275): early in training, *subtract* a fraction of the normalized
   raw momentum from the orthogonalized update —
   `u = NS(m) + c·(m/‖m‖)` with `c = −0.2`, renormalized — ramped linearly to `c = 0` by
   ~2/3 of training. Intuition: orthogonalization already boosts faint directions; the
   contra term additionally *suppresses* the few dominant directions early, when they
   are most prone to overshooting, i.e. extra exploration when gradients are least
   trustworthy.
3. **Soft-Muon** (PR 291): late in training, blend from σ→1 orthogonalization toward
   σ→σ^0.1 (a *softened* sign function), implemented as a fixed linear combination of
   Newton-Schulz iterates. Intuition: near convergence you want to trust the gradient's
   magnitude information again — full orthogonalization throws it away.
4. **Hyperball / MuonH** (PRs 267/272/273, by the Hyperball author): constrain each
   hidden matrix to a Frobenius ball (project ‖W‖F back to a fixed radius after each
   step), with per-module init std. Worked with Muon, NorMuon, KL-SOAP — it is the
   single most reused component on the track-3 leaderboard.
5. **Radial brake** (PR 294): dampen the component of the update pointing radially
   *outward* (along +W) before the u/w floor.
6. *(covered in separate docs: SOAP-on-MLP → doc 03; power-law/split cooldown → doc 02;
   SODA fade and RRE extrapolation → doc 04.)*

The full reference implementation is in
`records/track_3_optimization/train_gpt_contra_soft_soda_fade_official.py` (key
constants: `CONTRA_MUON_COEFF=-0.2`, `SOFT_MUON_P=0.1`, `TARGET_UW=0.3825`,
`CONTRA_TO_NORMAL_END_STEP≈2/3·T`, `NORMAL_TO_SOFT` over the last ~1/6).

## The idea

Port the cheap members of this stack — items 1, 2, 3, 5 above, plus hyperball as an
alternative to cautious WD — into `NorMuonAndAdam._normuon_update`, retuned for the
1385-step regime. All of them are O(1) extra elementwise work per matrix per step
(norms, scalar blends); none adds a matmul, so per-step cost is ~zero and the entire
gain lands as a step-count reduction.

## Why it should work

- **Same family, proven mechanism.** Muon → track 1 record; NorMuon → paper → track 1
  record #41; Polar Express → paper → record #38. The pipeline "proven on a
  cleaner benchmark, then transplanted" is the single most reliable record generator in
  this repo's history. Track 3 *is* that cleaner benchmark, run on the same data with
  the same loss target.
- **Effect size is large by speedrun standards.** On track 3 the stack is worth ~12% of
  steps over tuned Muon, and ~6–8% over plain NorMuon (3250 → 2925–2990). Even if only
  a third survives the regime transfer, that is ~25–40 steps ≈ 2–3 s.
- **The components are phase-targeted, which matches track 1's philosophy.** Contra
  early / standard mid / soft late is exactly the "schedule the transition" super-pattern
  (doc 02 §15) applied to the *update rule itself* — something track 1 has never done
  (its only update-rule schedule is momentum warmup/cooldown).

## Implementation sketch

Touchpoints, in increasing order of invasiveness:

1. **u/w floor replacing cautious WD on NorMuon params.** In `_normuon_update`
   (`train_gpt.py` ~line 862), after variance reduction compute
   `ratio = v_chunk.norm(dim=(-2,-1)) / p_slice_fp32.norm(dim=(-2,-1))` per matrix in
   the chunk, and scale `v_chunk` *up* where ratio < target (it is a *floor*: keep the
   relative update size from collapsing as gradients shrink late in training; this is
   what replaces the LR floor's job at the weight-norm level). Keep `eff_wd=0` for
   matrix params in this variant. Note the mantissa-tracking kernel
   (`_cautious_wd_and_update_inplace`, line 907) reconstructs fp32 weights — the norm
   should be computed from the reconstructed values, which are already materialized
   inside that kernel; fold the ratio computation in there to avoid an extra pass.
2. **Contra-Muon.** Inside `polar_express()` (line 169) the normalized momentum
   `X` (pre-iteration) is exactly `m/‖m‖F` — keep a reference, and after the iteration
   compute `u = X_final + c_t · X_initial`, then renormalize to `‖X_final‖`. `c_t` comes
   in as one more 0-D CPU tensor (same recompilation-avoidance trick as `momentum_t`),
   scheduled `−0.2 → 0` linearly over the first ~2/3 (≈ steps 0–900), tuned.
3. **Soft-Muon late blend.** Two options:
   - *Faithful:* maintain the list of Polar Express iterates and emit
     `Σ wᵢ·Xᵢ` with coefficients fit offline for σ^p over the PE polynomial basis (the
     track-3 script fits them over 12 NS iterates; refit for the 5 PE iterates — same
     least-squares procedure, one-time offline cost).
   - *Cheap approximation:* blend the final iterate with the (normalized) input:
     `u = (1−β_t)·X_final + β_t·X_initial`, β_t ramping 0 → ~0.2 over the cooldown.
     This is "partial orthogonalization" and captures most of the σ^p effect for small
     p. Start here; it's 3 lines.
4. **Radial brake.** Before the parameter update: decompose
   `proj = ⟨u, w⟩/⟨w, w⟩`; multiply the positive part of `proj·w` by (1−γ). One
   elementwise pass over each bank chunk; γ ≈ 0.2–0.4 from track 3.
5. **Hyperball (alternative to 1).** After the update, rescale each matrix to
   `min(1, R/‖W‖F)·W` with per-module radius R set from the tuned init std
   (`0.5·d^-0.5·√3` bounds, line 1222). Mutually exclusive with cautious WD on those
   params — pick whichever wins.

Schedules plug into `TrainingManager.step_optimizers` (line 1913) alongside the
momentum schedule; all scalars passed as 0-D CPU tensors.

## Cost analysis

- Per-step: a handful of per-matrix norms and scalar blends over tensors that are
  already resident — well under 0.1 ms. No new comms, no new state except one float per
  matrix (for hyperball radii, can be constants).
- Code: ~60–100 lines in the optimizer + ~20 in scheduling. Within the readability
  norms.

## Cheap validation plan

1. Implement items 1+2 only. Run 3 seeds at the current 1385 steps; compare mean val
   loss vs. 3-seed baseline. Decision threshold: −0.002.
2. Add 3 (cheap variant), re-run. Then 4, 5 as separate ablations.
3. Important regime check: track 3 runs 3000+ steps at fixed 524k-token batches; track 1
   runs 1385 steps with a batch ramp. The contra ramp endpoint and soft-blend start
   should be re-searched as *fractions* of the run ({0.5, 0.67, 0.8} × {cooldown start,
   2/3, 0.85}) — 6 short runs.
4. If loss clears −0.002: shave steps until just under 3.28 with the customary buffer,
   verify wall-clock, then run the doc-22 mini-sweep on `lr`, `weight_decay`/floor
   target, and momentum endpoints (the floor interacts with both).

## Failure modes & mitigations

- **Regime mismatch:** 1385 steps is 2.1× fewer than track 3's frontier, and the batch
  ramp changes gradient noise mid-run. Mitigate by scheduling in run-fractions and
  re-tuning ramp endpoints (above).
- **Interaction with NorMuon variance reduction:** contra/soft change the update's
  row-norm statistics that NorMuon's second-moment buffer tracks. If results are
  unstable, apply contra *before* variance reduction (on the PE output) — that is where
  track 3 applies it (their NorMuon-lite normalizes after the contra term).
- **Cautious-WD entanglement:** the wd_mul table (e.g. `wd_mul: 1.2` defaults on banks)
  was tuned with cautious WD present. The u/w-floor variant zeroes it; expect to re-tune
  `lr` ±20% jointly.
- **It may simply not transfer** — track 3's architecture lacks VEs/gates/MUDD, whose
  Adam-side params interact with matrix dynamics. This is why the validation plan
  front-loads the two cheapest components.

## References

- `records/track_3_optimization/README.md` results #5, #8, #9, #11, #20, #29, #30
- `records/track_3_optimization/train_gpt_contra_soft_soda_fade_official.py`
- Contra/Soft-Muon writeup: nilin.github.io/contra-muon-and-soft-muon
- Hyperball: "Fantastic Pretraining Optimizers and Where to Find Them 2.1" (Kaiyue Wen)
- Analysis docs: 03 (optimizers), 07 (chronology patterns #2 and #3)
