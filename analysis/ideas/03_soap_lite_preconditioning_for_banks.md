# 03 — SOAP-Lite Preconditioning for the MLP Bank

**Category:** Optimizer · **Lever:** A · **Expected gain:** 0.5–2 s · **Effort:**
Medium–High · **Risk:** Medium (overhead must stay tiny)

**One-line:** Track 3's biggest single jumps came from adding SOAP/Shampoo-style
*accumulated* preconditioning in front of Muon's orthogonalization on the MLP weights;
a low-frequency, eigenbasis-cached version could fit in track 1's wall-clock budget.

---

## Current state

The Muon-family update is *memoryless* in curvature: Polar Express orthogonalizes the
momentum (`polar_express`, `train_gpt.py` line 169), and NorMuon adds only a rank-1
(row-wise) second-moment correction (line 927). There is no accumulated second-order
preconditioner anywhere — by design, because Shampoo-style eigendecompositions are
expensive.

But the evidence that accumulation helps *per step* is now strong:

- Track-3 #14: SOAP preconditioning **before Muon orthogonalization, MLP weights only**
  → 3225 → 3150 steps.
- Track-3 #16: + SOAP on attention with a trust gate → 3125.
- Track-3 #19/#25/#27: KL-SOAP / SOAP with hyperball → 3125 → 3040.
- Track-3 #21: even *vanilla Shampoo with power −1/4* reaches 3.28 in 4100 steps —
  and #15 (Newton-Muon: a single activation-covariance right-preconditioner refreshed
  every 64 steps) reaches 3275, beating baseline Muon with a far cheaper scheme.
- The frontier (#34, 2925 steps) carries `SOAP_PARAM_MODE="mlp_plus_v"`,
  `SOAP_PRECONDITION_FREQUENCY=10`, `SOAP_DENOM_POWER=0.5`.

## The idea

Add a **SOAP-lite** stage for the `mlp_bank` (and optionally V matrices in `vo_bank`)
in `_normuon_update`:

1. Maintain Kronecker covariance accumulators `L ← βL + m mᵀ` and `R ← βR + mᵀ m`
   per matrix (for the 3072×768 MLP matrices: L is 3072², R is 768² — but see "cheap
   variants" below before recoiling).
2. Every K steps (K ≈ 10–25), refresh eigenbases `Q_L, Q_R` of L and R.
3. Each step: rotate momentum into the eigenbasis, apply Adam-style per-coordinate
   normalization with power 0.5 (this is SOAP), rotate back — **then** hand the result
   to Polar Express as usual.

Cheap variants, in ascending fidelity:

- **(a) Newton-Muon only:** one-sided right preconditioner from *activation* second
  moments (`E[xxᵀ]` of the MLP input, 768×768), refreshed every 64 steps via
  eigh/inverse-sqrt on one GPU and broadcast. No per-step rotation cost beyond one
  768×768 matmul per matrix. This is the cheapest entry point and is independently
  validated (track-3 #15).
- **(b) One-sided SOAP:** only the 768-side covariance `R = mᵀm` (768×768 per matrix),
  skipping the 3072-side. Halves the memory and most of the eigh cost; SOAP's authors
  report one-sided versions retain most of the gain on rectangular matrices.
- **(c) Full SOAP on MLP only**, freq 10–25, eigh on bf16→fp32 promoted copies, sharded
  the same way the banks already are (each GPU owns 3 MLP matrices — eigh cost is
  per-owned-matrix, so it parallelizes for free across the 8 GPUs).

## Why it should work

- Per-step gains on track 3 are 2–7% of steps, and the mechanism (curvature direction
  memory complementing orthogonalization's direction equalization) is orthogonal to
  everything track 1 already has — NorMuon explicitly argues orthogonalization and
  adaptivity are complementary; SOAP extends the adaptivity from rank-1 to full
  eigenbasis.
- The wall-clock budget exists. The optimizer's visible cost is a few ms/step; each GPU
  owns 3 MLP matrices. A one-sided 768×768 eigh every 16 steps costs ~1–2 ms *on its
  owning step* (amortized ~0.1 ms/step) and the per-step extra matmuls are
  (3072×768)×(768×768) per owned matrix ≈ 3.6 GFLOP — ~10 µs on an H100. The math
  overhead is negligible; the engineering risk is in the plumbing.
- Shampoo-with-accumulation was the original record #1-era SOAP fork's premise
  (`modded-nanogpt-SOAP`), which fell short on *wall-clock* in 2024 because the whole
  optimizer ran dense and unsharded. The parameter-bank architecture (#36/#61) has
  since removed exactly that obstacle.

## Implementation sketch

- State: add `cov_R` (and optionally `cov_L`), `Q_R` (`Q_L`) to
  `NorMuonAndAdam._init_state` for `mlp_bank` only (key off `p_cfg.label`).
- In `_normuon_update` for mlp_bank: after the fp32 momentum update (inside
  `polar_express` — easiest is to split the fused momentum step out for this param, or
  accumulate covariance from `grad_chunk` directly, which SOAP permits), do
  `m ← m @ Q_R`, divide by `(diag-energy EMA)^0.5`, `m ← m @ Q_Rᵀ`, then run PE.
- Refresh: every K steps, `Q_R ← eigh(cov_R)` per owned matrix; fp32; under
  `torch.no_grad`. Keep it out of the compiled graphs (plain eager call on the owning
  rank — it's already sharded).
- Trust gate (track-3 #16) if attention V is included: blend preconditioned vs. plain
  momentum by the cosine between them, clamped to [floor, cap] — protects against a
  stale eigenbasis after schedule transitions (batch-size jumps!), which track 1 has
  and track 3 doesn't.
- Schedule hook: skip refreshes during the 2 steps around stage boundaries (scalars are
  already frozen there per record #52's rationale).

~120–180 lines. This is at the upper edge of the readability norm — keep it to MLP-only
variant (a) or (b) for the first PR.

## Cost analysis

- Memory: variant (b): 768×768 fp32 ×2 (cov+basis) ×3 owned matrices ≈ 14 MB/GPU. Free.
- Per-step compute: 2 extra (3072×768)@(768×768) matmuls per owned matrix ≈ 30 µs.
- Refresh: 3× eigh(768) every K steps ≈ 1–3 ms amortized to <0.2 ms/step.
- Net per-step cost target: < 0.3 ms (vs. ~57 ms step) — gain must come from ≥ ~10
  fewer steps to break even; track-3 numbers suggest 30–80.

## Cheap validation plan

1. Variant (a) (Newton-Muon right-preconditioner on MLP) — smallest diff. 3 seeds at
   1385 steps vs. baseline. Threshold −0.002.
2. If positive, try (b) with freq ∈ {10, 25}; if (a) is flat, try (b) anyway once —
   gradient-side covariance ≠ activation-side and track-3 evidence favors SOAP proper.
3. Watch the loss curve around stage boundaries specifically (batch jumps shift
   gradient covariance); if spikes appear, add the trust gate / refresh-skip.
4. Cash into steps; joint mini-retune of normuon `lr` (preconditioning changes the
   effective scale; track 3 needed `SOAP_DENOM_POWER=0.5` + retuned lr).

## Failure modes & mitigations

- **Batch-size schedule breaks stationarity** of the covariance EMA. Mitigate: reset or
  down-weight accumulators at stage boundaries; use shorter EMA horizon (β≈0.9).
- **bf16 gradients are noisy inputs** for covariance estimation — accumulate in fp32
  from the fp32 momentum buffer, not raw grads.
- **eigh on the critical path**: do refreshes asynchronously — compute `Q` for use
  starting *next* step (stale by one step, harmless), overlapping the eigh with the
  forward pass on a side stream.
- **Readability rejection risk**: keep scope to mlp_bank; the PR should be ~150 lines
  with the eigh isolated in one function.

## References

- Track-3 results #14, #15, #16, #19, #21, #25, #27, #34
- SOAP: arXiv:2409.11321 / ICLR 2025; SOAP-Muon note (nikhilvyas.github.io/SOAP_Muon.pdf)
- Newton-Muon: arXiv:2604.01472 (+ github.com/zhehangdu/Newton-Muon, which is already
  structured around this repo's `triton_kernels.py`)
- KL-SOAP: arXiv:2509.03378
- Analysis doc 03 §2 (Shampoo lineage of Muon)
