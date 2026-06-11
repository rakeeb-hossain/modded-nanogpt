# 04 — Terminal Weight Extrapolation (RRE) and a Fading Init Anchor (SODA)

**Category:** Optimizer · **Lever:** A · **Expected gain:** 0.5–2 s · **Effort:** Low ·
**Risk:** Low–Medium

**One-line:** Spend a few megabytes and microseconds to *extrapolate* the weight
trajectory at the very end of training — the current track-3 record's final ingredient
— plus its companion trick, an init-anchor that fades mid-run. Both are nearly free in
wall-clock terms.

---

## Current state

Track 1 ends with: LR cooldown to a 0.15 floor → 10 extension steps at the floor with
extended windows → final validation on the *last-step weights, verbatim*
(`train_gpt.py` lines 2092–2127). Nothing exploits the *trajectory* of the weights —
each run throws away the information contained in the path `W_{t-k}, …, W_t`.

Track-3's current record (#34, 2925 steps) is exactly this idea: take result #30's
setup and add "**late capped RRE vector extrapolation** from step 2820 to 2925 with
k=4, damping=.875, max relative update=.001" — i.e., reduced-rank/Richardson-style
extrapolation: fit the trailing weight iterates' differences and jump along the
predicted limit direction, with a cap so the jump can't exceed 0.1% relative change.
It bought ~35 steps on track 3 (2960-ish → 2925).

The companion (track-3 #32): **SODA-style anchor** — add a small correction pulling
hidden matrices toward their *initialization*, faded out with a cosine schedule over
the middle of the run (steps 2000→2750 of 3000). Worth ~30 steps there.

## The idea

1. **RRE at the end of track 1.** During the last ~40–60 steps, snapshot the Muon-bank
   (and optionally embed/head) weights every s steps (s≈8–16) into k=4 preallocated
   bf16 buffers. After the final training step — *before* validation — solve the tiny
   least-squares extrapolation per parameter (or per bank), apply the capped jump, and
   validate on the extrapolated weights. Total cost: k weight copies (≈300 MB of spare
   HBM; peak allocated is ~31 GB of 80 GB, so it fits trivially) + one elementwise pass
   at the end ≈ **a few ms, once**.
2. **SODA anchor mid-run.** Keep a frozen copy of the initial bank weights (the warmup
   ritual *already saves exactly this* — `initial_state` at line 2048; keep the bank
   slices on-device instead of discarding). Each NorMuon update adds
   `λ_t · (W_init − W)` with λ_t cosine-fading from a small value to 0 between ~45% and
   ~85% of the run. One fused elementwise op in the existing update kernel.
3. **(Variant of 1) Tail-averaging fallback:** if extrapolation is unstable, plain
   averaging of the last k snapshots ("latest weight averaging", LAWA) is the
   conservative cousin and is known to mimic a longer cooldown. The infrastructure is
   identical; only the combination weights differ. See doc 05 for the EMA relative.

## Why it should work

- **It is the current track-3 record's marginal ingredient** — the single most recent
  piece of evidence about what still works on this data at this loss target.
- **Mechanism:** at the LR floor, the iterates orbit a local attractor with a decaying
  bias along the cooldown direction; a low-rank extrapolation of the difference
  sequence estimates the orbit center better than the final point does. The cap
  (max relative update 0.001) bounds the harm when the assumption fails — it converts
  a risky jump into a strictly small perturbation, which is why track 3 could validate
  it across 8 seeds.
- **Wall-clock asymmetry:** unlike almost every lever-A idea, this one costs
  essentially *zero timed seconds* (no per-step overhead except snapshot copies of
  ~75 MB every ~10 steps — ~0.05 ms each on 3.35 TB/s HBM). Any loss gain converts
  to step cuts at full exchange rate.
- SODA's mechanism (counteracting overshoot of early high-LR training; a soft trust
  region around a known-decent manifold) complements cautious WD, which only shrinks
  toward 0, not toward init.

## Implementation sketch

- **Snapshots:** in the main loop (line 2093), if
  `step >= total_steps - rre_window and step % s == 0`: for each bank param, copy the
  *local shard* (each GPU owns 1/8 of each bank — snapshots can be shard-local!
  extrapolate shards independently, then all_gather once at the end, reusing
  `_launch_gather`). Shard-locality cuts memory and avoids any comms until the final
  gather.
- **Extrapolation:** with snapshots `W_0…W_k` (oldest→newest), form differences
  `D_i = W_{i+1} − W_i`, solve the k×k normal equations for RRE coefficients (on CPU,
  k=4 — trivial), apply `W* = W_k + damping · Σ c_i D_i`, clamp
  `‖ΔW‖/‖W‖ ≤ 0.001` per matrix. Mantissa buffers: recompute from the fp32 result
  (write both halves, same as `_cautious_wd_and_update_inplace`).
- **SODA:** thread `anchor` tensors into `_normuon_update`; add
  `v_chunk += λ_t · (anchor − p_precise)` inside the existing compiled update kernel
  (one more 0-D CPU tensor for λ_t).
- Keep both behind flags; RRE alone is ~80 lines, SODA ~30.

## Cost analysis

- RRE: ≤ 0.1 ms/step amortized during the window + ~10 ms once at the end. Memory
  ~40 MB/GPU for shard-local k=4 snapshots of the three banks.
- SODA: one extra fused multiply-add per bank chunk per step (~0.05 ms) + 170 MB/GPU
  for fp32 anchors (or bf16: 85 MB).

## Cheap validation plan

1. RRE first — it is *evaluable retroactively*: instrument a baseline run to dump the
   last-50-step snapshots, then offline, compute extrapolated weights and re-run
   validation for a grid over (k, s, damping, cap). **No training reruns needed** for
   the first signal. If best offline config gains ≥0.0015, do 3 live seeds.
2. SODA: 3 seeds at 1385 steps with λ₀ ∈ {1e-5, 3e-5} × fade window {(0.45,0.85)};
   compare means.
3. Cash into steps; re-verify p<0.01.

## Failure modes & mitigations

- **Track-1's tail is different**: momentum cooldown (0.95→0.85 over the last 50
  steps) plus the 10 extension steps with a window change perturb the late trajectory
  that RRE fits. Fit only over post-extension-stable steps, or move the window change
  earlier (doc 14); the offline-evaluation trick makes exploring this free.
- **Extrapolating through the untie/window/batch transitions** would be invalid —
  the window must sit entirely inside the final stage. It does (last 40 steps are
  stage 3 + extension), but assert it in code.
- **MTP/microbatch noise:** with grad_accum=1 and 393k-token batches the difference
  sequence is noisy; damping 0.8–0.9 and the cap handle this (that is precisely the
  track-3-tuned configuration).
- **SODA may be redundant with cautious WD** — if flat, drop it; it's the lower-EV half
  of this doc.

## References

- Track-3 results #32 (SODA fade), #34 (RRE extrapolation, current record)
- `records/track_3_optimization/results/20260520_rre_extrapolation_pr300_2925/`,
  `20260518_soda_fade_3000_n9/` (configs and logs)
- Reduced-rank extrapolation: Sidi, "Vector extrapolation methods"; Anderson
  acceleration literature
- Analysis docs: 03 §6.4 (momentum cooldown), 05 §4 (extension steps)
