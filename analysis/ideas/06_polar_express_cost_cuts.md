# 06 — Polar Express Cost Cuts

**Category:** Optimizer systems · **Lever:** B (+A) · **Expected gain:** 0.2–0.8 s ·
**Effort:** Low–Medium · **Risk:** Low (each cut is independently testable)

**One-line:** The orthogonalization pipeline still runs 5 fixed iterations in bf16 with
conservative safety margins; three independent cuts — fewer iterations, FP8 symmetric
matmuls, and finer-grained VO chunks — each trim its cost or improve its quality.

---

## Current state

Every step, each GPU orthogonalizes its shard of three banks via 5 Polar Express
iterations (15 matmul-equivalents per matrix), in bf16, with hardcoded coefficients
and a 2% safety factor:

```161:167:train_gpt.py
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    ...
]
```

Per-GPU per-step work (bf16 matmuls): qk_bank 8×(256×768), vo_bank 3×(768×768),
mlp_bank 3×(3072×768) — the mlp chunk dominates: ~5 iterations × ~3 matmuls ×
(2·3072·768·768) ≈ 50 GFLOP ≈ 100–200 µs, plus the smaller banks, plus NorMuon
normalization, plus kernel-launch and stream-sync choreography. The whole Muon-side
update is a few ms/step → ~3–5 s over the run, sitting *after* the reduce_scatter on
the critical path (work_order processes banks last; line 1838).

Record #80 (per-head-pair QK orthogonalization) showed granularity itself is an ML
lever: finer chunks → better-normalized updates → fewer steps.

## The idea

Three independent cuts:

1. **4 iterations with refit coefficients.** Polar Express's coefficient table is
   computed for (num_iters=5, safety 2e-2). Refit for num_iters=4 (the paper's
   procedure is open; the optimization is over minimax polynomials and runs in
   seconds). The first iteration's slope-8.16 polynomial does most of the work;
   iterations 4–5 polish σ's already in [0.68, 1.13]. NorMuon's row-rescaling then
   *re-normalizes row energy anyway*, absorbing part of the residual σ spread — the
   combination plausibly tolerates 4 iterations at ≤0.0005 loss cost. Saves ~20% of
   orthogonalization time.
2. **FP8 for the symmetric matmuls.** The `XXT`/`XTX`/`ba_plus_cAA` Triton kernels
   (`triton_kernels.py` lines 34–397) run in bf16. The *inputs* are spectrally
   normalized (‖X‖₂ ≤ 1 by construction after the Frobenius pre-scale), so the products
   are range-bounded — the friendliest possible setting for e4m3 with a static scale.
   H100 FP8 tensor cores double throughput; the iteration is famously tolerant
   (it already survives bf16 where Shampoo needs fp32). Apply to the first 2–3
   iterations only (where σ's are far from 1 and precision matters least), keep the
   last iteration bf16.
3. **Per-head-pair (or per-head) granularity for `vo_bank`** — finish what #80
   started. VO is still orthogonalized as whole 768×768 per-layer matrices
   (`reshape=(24, 768, 768)`, line 1218). Splitting V and O into 256×768 head-pair
   chunks (60 groups + padding, mirroring qk_bank's layout at line 1209) equalizes
   update norms *per head pair* and shards more evenly. #80's QK version bought a
   record on its own; O is the next most plausible (per-head output scales genuinely
   differ — the per-head gates prove the model wants per-head output control).
   This is lever A dressed as an optimizer-shape change.

## Why it should work

- (1) trades a quantity nobody fully consumes (orthogonalization precision beyond what
  NorMuon re-normalizes) for time — the same "relax the spec" logic as the original
  non-convergent Newton-Schulz coefficients (analysis doc 03 §3).
- (2) is precision-where-it-matters orthodoxy (doc 06 §1) applied to the one remaining
  bf16 compute hotspot outside FA3; the spectral pre-normalization makes static scaling
  trivially safe (values in [−1, 1] after the first product).
- (3) has a directly analogous accepted record (#80) and a mechanism (per-unit update
  normalization) that NorMuon's row-statistics independently validated.

## Implementation sketch

1. Refit coefficients offline (script in the Polar Express repo / paper appendix
   reproduces the table); swap the constant list; nothing else changes.
2. Add an FP8 path to `XXT`/`XTX`: quantize X once per iteration
   (`X_f8 = (X·448).to(e4m3)` since |X| ≤ 1), accumulate in fp32 via
   `tl.dot` on fp8 inputs (Triton supports e4m3 on Hopper), descale on store. Keep
   bf16 for `ba_plus_cAA`'s addend. Gate by iteration index.
3. Change `vo_bank` construction (line 1215): shape (per-head-pair) →
   `num_vo_groups = num_attn_layers * 2 * (num_heads // 2) = 60`, pad to 64,
   `reshape=(64, 256, 768)`; the forward already consumes `vo_bank` through
   `.view`/`.flatten` (line 1363) — update those views; per-matrix LR shape multiplier
   `max(1, √(m/n))` adjusts automatically in `_build_param_cfg` (line 503).
   Watch the O-matrix orientation: O is applied as (768→768) with output rows = model
   dims; chunking O by *input* head-pairs vs *output* slices are different choices —
   try input-side first (matches how heads write).

## Cost analysis

- (1): −20% orthogonalization time, ~0 engineering. Risk: small loss cost — measure.
- (2): up to −40% on the AAᵀ-type matmuls (≈ half the iteration FLOPs); ~60 lines of
  Triton changes.
- (3): slightly *more* launch overhead (more, smaller chunks — mitigate by keeping the
  batched bmm layout; 64 groups of 256×768 batch fine), small ML upside.

## Cheap validation plan

- (1): single-GPU unit test first: feed recorded momentum tensors, compare
  `‖UVᵀ − PE_k(M)‖` for k=4 vs 5; then 3 seeds end-to-end. If loss is flat → pure
  systems win, statistics requirement waived only if bitwise-defensible (it isn't —
  treat as ML change with seeds).
- (2): kernel benchmark vs bf16 (`triton.testing.do_bench`) on the three real shapes;
  then loss-neutrality over 3 seeds.
- (3): 3 seeds at fixed steps; this one is expected to *improve* loss — judge by mean
  delta, then cash into steps.

## Failure modes & mitigations

- 4-iteration σ spread interacts with NorMuon's `beta2=0.9` row statistics — if loss
  degrades, try 4 iterations *plus* NorMuon beta2 retune before giving up.
- FP8 quantization noise in early iterations could push σ's outside the polynomial's
  domain of attraction; the 2% safety factor exists for this — bump to 4% in the FP8
  path (costs one extra effective iteration's worth of convergence, still net-ahead).
- Finer VO chunks change effective per-matrix LR (shape multiplier √(768/256) vs 1):
  re-tune `vo` lr_mul ±30% as part of the test, exactly as #48 had to.

## References

- Records #38 (Polar Express), #80 (per-head-pair QK), #48 (reshape→LR retune)
- Polar Express: arXiv:2505.16932 (coefficient-fitting procedure)
- `triton_kernels.py` §1 (symmetric matmuls), analysis doc 06 §3.1
