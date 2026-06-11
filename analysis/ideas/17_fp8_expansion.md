# 17 — FP8 Beyond the Head

**Category:** Systems / precision · **Lever:** B · **Expected gain:** 1–3 s ·
**Effort:** Medium–High · **Risk:** Medium (loss degradation; treat as Archetype A)

**One-line:** The LM head has run in FP8 since record #19 using a recipe (static
scales + range-bounding nonlinearity + asymmetric e4m3/e5m2) that is openly described
in doc 08 as "a template" — but the MLP (the FLOPs majority) and the attention
projections still run bf16.

---

## Current state

FP8 coverage today: head forward (e4m3 ×2, fast accum) + head backward (e5m2 grads),
with hard-coded static scales retuned once (#51), quantization fused (#67), and the
CE kernel emitting fp8-e5m2 gradients directly (#79):

```1163:1163:train_gpt.py
        self.lm_head = CastedLinearT(model_dim, self.vocab_size, use_fp8=use_fp8, x_s=100/448, w_s=1.6/448, grad_s=grad_scale * 0.75/448)
```

Everything else — QKV/O projections, both MLP matmuls (fused with ReLU² in
`linear_relu_square`, `triton_kernels.py` line 402), FA3 — is bf16. Rough per-step
FLOP shares at stage 3 (T≈49k/GPU): MLP ≈ 11×2×(T·768·3072)·3 passes ≈ 50%+ of
non-head matmul FLOPs; QKV/O ≈ 25%; attention ≈ 15–20%. H100 FP8 ≈ 2× bf16 matmul
throughput.

## The idea

Expand FP8, in order of expected (gain × success probability):

1. **MLP forward in FP8.** The fused kernel already stages tiles through registers;
   switch its `tl.dot` inputs to e4m3 with static per-tensor scales. The c_fc input is
   RMS-normed (‖x‖ statistics pinned — the same property that makes the head's static
   scaling safe); the c_proj input is `relu(·)²` — non-negative with a long right
   tail, the risky operand: measure its empirical max over a run (the softcap
   template: pick scale so p99.9 fills ~half the e4m3 range), and consider a *bounded*
   variant (relu²-with-softcap, e.g. `min(relu(z)², 64)`) if tails are wild — that
   is an ML change, but a tiny one with the head-softcap precedent behind it.
2. **MLP backward in FP8-e5m2** (grad operands), mirroring the head's asymmetric
   format choice. dW = actᵀ@grad and dx = grad@W are both 2× candidates; keep the
   final grad accumulation fp32/bf16 as today.
3. **QKV/O projections forward in FP8.** Inputs are norm-pinned (QKV reads norm(x);
   O reads gated head outputs bounded by the sigmoid gates ∈ (0,1)·y with y
   post-softmax convex combos of v — bounded by ‖v‖). Mechanically easy if routed
   through the existing `mm_t` custom op pattern (line 63) — but these matmuls are
   smaller (768×2304 / 768×768), so quantization overhead eats a larger fraction;
   only worth it fused (quantize in the producer's epilogue, as #67 did for the head).
4. **FA3 FP8 forward** (e4m3 q/k/v with descales): supported by the FA3 kernel family
   on Hopper for the forward pass. Backward stays bf16 (FA3 fp8 bwd isn't a thing) —
   so savings are ~1/3 of attention time ≈ 0.5–1% of step. Varlen+window+FP8
   support matrix must be checked in the vendored kernel
   (`kernels-community/flash-attn3`, line 1062); if unsupported, skip — don't fork FA3.

## Why it should work

- The head precedent is exactly this play and it took three records (#19, #67, #79)
  of refinement — the recipe (static scales from known activation stats; bound the
  operand range architecturally; e4m3 fwd / e5m2 bwd; fuse the quantization) is
  proven *in this codebase*.
- The MLP is the largest remaining bf16 matmul mass; a 2× on its forward+backward
  matmuls is a ceiling of ~15–20% step time; realistically (quantization overhead,
  epilogue costs, non-matmul fractions) 4–8% ≈ 2.5–5 ms/step ≈ 3.5–7 s — even a
  quarter of that is a record.
- Per-tensor *static* scaling sidesteps the amax-tracking machinery that makes
  generic FP8 training slow/fragile; this repo can hard-code because the
  architecture+data are frozen — the same regulatory arbitrage the head exploits.

## Implementation sketch

- Extend `linear_relu_square_kernel`: inputs as fp8 pointers + descale constants;
  `tl.dot(e4m3, e4m3, acc_fp32)` is supported on H100 Triton; epilogue unchanged
  (relu² in fp32 accumulators → store bf16 `post` for the bwd, plus optionally an
  fp8 copy of `post` for the dW matmul).
- Backward: `dW2 = postᵀ @ grad_out` and `dpre = grad_out @ W2` via `_scaled_mm`
  e5m2×e4m3 (head-pattern), `dW1 = dpreᵀ @ x_f8`, `dx = dpre @ W1`. The transposes
  needed for layout match the existing `transpose_copy` fp8 path (#79 already
  transposes e5m2 tensors — reuse).
- Scale calibration: instrument one baseline run to log per-tensor amax histograms
  for {x_fc, pre, post, grad_out, dpre} at steps {100, 460, 920, 1380} (stats shift
  across stages — pick scales for the worst stage or schedule two sets, switching at
  a boundary like the FP8 head's retune at #51 did when the regime changed).
- Keep a `DISABLE_FP8`-style env switch (exists, line 1162) for ablations.

## Cost analysis

- Win ceiling: MLP fwd+bwd matmuls ~2× faster ⇒ ~4–8% step time net of overheads.
- Risk cost: any loss degradation converts at ~20 steps/0.001 — a 0.002 hit erases
  ~2.5 s of a 4 s win; this is genuinely an Archetype-A change (stats requirement
  applies: p<0.01 over seeds).
- Engineering: Triton changes are contained to `triton_kernels.py` (+~100 lines);
  calibration tooling ~50 lines of throwaway.

## Cheap validation plan

1. Calibration-only run (no behavior change): collect amax stats. Decide formats.
2. MLP-forward-only FP8: 3 seeds at 1385 steps — isolate forward effects (backward
   noise tolerance is higher, forward errors compound through depth... but forward is
   also where the 11-layer shallow net + norms forgive most).
3. Add backward. 3 seeds. Then QKV/O only if 1–2 banked ≥2 ms/step.
4. Per-stage sanity: verify the per-stage step-time wins on *stage-1 shapes* too
   (small T → quantization overhead proportionally bigger; may want FP8 only in
   stages 2–3, which is one boolean in the schedule config away).

## Failure modes & mitigations

- **relu² right tail blows e4m3 range** → clip/softcap variant (ML change, small),
  or scale `post` down and fold the factor into W2 (exact, free).
- **Quantization overhead un-hidden at stage-1 sizes** → enable FP8 per-stage.
- **bf16→fp8 double rounding of weights:** bank weights are bf16 master + uint16
  mantissa (doc 03 §6.3); quantize from the bf16 view (cheap) — the mantissa
  precision lives in the optimizer, unaffected.
- **Loss regression that scales with depth** (11 fp8 MLPs compound): if seeds show
  drift, fall back to FP8 on stages 2–3 only or on layers 1–9 (keep first/last bf16
  — the standard mixed-depth recipe).

## References

- Records #19, #51, #67, #79 (head FP8 lineage); #10/#32/#37/#57 (precision
  philosophy)
- `triton_kernels.py` (`linear_relu_square`, CE kernel's e5m2 output);
  `train_gpt.py` `mm_t` (lines 63–155)
- Analysis docs: 06 §1–§2, 08 §5 ("FP8 in more places... is a template")
- Triton fp8 `tl.dot` on Hopper: Triton docs; `torch._scaled_mm` semantics
