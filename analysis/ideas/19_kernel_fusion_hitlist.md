# 19 — Kernel Fusion Hit-List and the Re-Autotune Dividend

**Category:** Systems / kernels · **Lever:** B · **Expected gain:** 0.5–1.5 s
(cumulative) · **Effort:** Medium · **Risk:** Low (each item independently verifiable)

**One-line:** Roughly half of recent records were kernels; the remaining elementwise
chains over (T, 768)-class tensors — the embedding-side chain, the XSA correction, the
VE gather+gate, rotary, and MUDD — plus a periodic re-autotune of existing kernels,
form a concrete shopping list.

---

## Current state

Custom kernels exist for: symmetric matmuls (Muon), fused linear+ReLU² (MLP), fused
softcapped MTP CE fwd+bwd, tiled transposes. `torch.compile` (fullgraph) handles the
rest — well, but not optimally: it won't restructure algorithms, fuse across
custom-op boundaries, or pick non-default layouts. Known-hot remaining chains, all in
the per-layer loop (× ~10 layers × 1385 steps):

1. **Embedding-side chain** (once per step): embed gather → smear gate (12-dim
   linear + sigmoid + shifted FMA) → `torch.cat` → norm → bigram sign gather +
   sign-multiply + 192-channel injection → x0 snapshot (lines 1370–1401). Each op
   reads/writes (T, 768)·bf16 ≈ 75 MB at stage 3; the cat alone is a full copy.
2. **VE gather + gate** per VE layer: `value_embeds.view(...)[:, input_seq]` (5×
   gathered up front at line 1380 — including layers whose VE is consumed much later)
   → per-layer gate (cat of two 6-dim slices, linear, sigmoid, broadcast multiply).
3. **XSA epilogue** on 6 layers: normalize(v) → dot → broadcast FMA (lines
   1127–1131) — 4 passes over (T, 768).
4. **Rotary** on q and k per layer: flip-view multiply-add (line 995) — compiler
   fuses the arithmetic but the `.flip(-1).view(...)` forces an awkward access
   pattern; a dedicated kernel (or layout change to interleaved pairs) reads each
   element once.
5. **MUDD coefficient application** at layer 10 + post-loop: ~8 small broadcast FMAs
   over (T, 768) each (lines 1418–1427, 1466–1469).
6. **Attention output gate** (line 1132): 12-dim linear + sigmoid + per-head
   broadcast multiply — small, but fusable into the O-projection's producer side.

Plus the standing dividend: hardcoded Triton block configs were autotuned for shapes
that have since changed twice (#69, #76 were partly "re-autotune"; nothing since
Feb 2026, and #80/#81/#82/#83 all changed shapes/op mixes).

## The idea

1. **One fused "embedding prologue" kernel**: token gather + smear + bigram
   sign-gather/inject + RMS-norm in a single pass (inputs: token ids, bigram ids,
   sign ids, embed table, bigram table, sign table, gate weights; outputs: x0 and the
   layer-0 stream). Saves ~4–6 full (T,768) round-trips → ~0.3–0.5 ms/step at stage
   3. The pattern (gather + elementwise + norm, fp32 accumulation for the norm) is
   Triton-friendly; document-boundary handling for smear (doc 08 item 3) drops in
   free here.
2. **Lazy per-layer VE gathers fused with the gate**: gather VE rows and apply the
   sigmoid gate in one kernel at the layer that consumes them (registers instead of a
   second materialized (T,768) tensor), or — cheaper engineering — keep the up-front
   gather but write gated output directly (gate inputs only need 6 channels of x and
   6 of VE: the kernel reads 12 channels + the row, writes once).
3. **Fuse XSA into the attention-gate epilogue**: one kernel computing
   `y ← (y − α·⟨y, v̂⟩·v̂) · σ(gate)` — 1 read of y, v, 1 write. ~3 passes saved × 6
   layers.
4. **Re-autotune everything** against current shapes (stage-1 *and* stage-3 — config
   may differ; pick per-shape configs, the kernels already branch on K at e.g.
   `triton_kernels.py` line 114). Include `num_warps/num_stages` for the CE kernel's
   `__launch_bounds__` and the transpose tiles (#76 found 0.5 s here once already).
5. **Eval-path CE chunking** (small, bundled): the eval branch materializes full
   logits + an fp32 upcast (line 1477–1480) — ~80 GB of traffic per val pass that a
   chunked loop or the existing fused-CE-without-grad path would cut ~3×. Note val is
   currently *untimed* (doc 16) — this item matters only if the timing convention
   changes or for dev iteration speed; keep it last.

## Why it should work

- This is the highest-base-rate record category of the last six months (#59, #60,
  #67, #74, #75, #76, #79 — seven kernel records in four months, ~0.3–1.5 s each),
  and the listed chains are precisely the "elementwise ops over big tensors adjacent
  to matmuls" the analysis series flags as fusion candidates (doc 08 §5 names the
  smear/cat, paired-head reshapes, and XSA chain explicitly).
- The arithmetic is trivial; all value is in memory-pass elimination — H100 HBM at
  3.35 TB/s means each avoided (T,768)·bf16 pass at stage 3 ≈ 75 MB ≈ 22 µs; the
  hit-list sums to ~15–25 avoidable passes per step ≈ 0.4–0.6 ms/step ≈ 0.6–0.9 s.

## Implementation sketch

- Profile first (doc 08 §4 workflow): one stage-1 trace, one stage-3 trace; rank
  non-matmul, non-FA3, non-NCCL kernels by total time; map to the six chains above.
  Attack in measured order, not list order.
- Each fusion = one Triton kernel + a `torch.library.custom_op` wrapper with a fake
  impl (pattern established by `mm_t`, line 63) so `fullgraph` compilation is
  preserved; backward where needed via `register_autograd` (XSA/gate fusion needs a
  custom backward — the chain is short; derive by hand like the MLP kernel did).
- Re-autotune: a standalone script sweeping block configs per kernel per shape with
  `triton.testing.do_bench`, committing winners as the existing hardcoded branches.
  (Keep the no-autotune-at-runtime discipline — rule 3 bans inductor flags, and
  runtime autotuning blows compile time.)
- Numerics: all fusions are math-preserving except reduction-order details in the
  norm — keep fp32 accumulation, document equivalence for the Archetype-B waiver.

## Cost analysis

- Each kernel: 50–150 lines (the readability rule prices ~200 lines per 300 ms — the
  embedding prologue and XSA fusions clear that bar comfortably if the profile
  confirms their weight).
- Dev cost is the real cost: budget a day per kernel including the unit tests
  (compare against eager reference on random tensors, both dtypes, both stages'
  shapes, odd T values near doc boundaries).

## Cheap validation plan

1. Trace; build the top-20 non-matmul kernel table (per stage). Anything ≥ 0.15
   ms/step is a target; sum the targets — if < 0.5 ms total, stop (the well is dry,
   spend elsewhere).
2. Implement in measured-weight order; after each: 50-step loss-identity check
   (Archetype B) + step-time delta at both stages.
3. Re-autotune sweep last (it benefits from the new kernel set).

## Failure modes & mitigations

- **torch.compile already fused more than expected** — possible for chains 3/5/6;
  the trace settles it before any code is written (this is why the plan's step 1 is
  non-negotiable).
- **Custom-op boundaries can *block* inductor fusions** that currently happen around
  the chain — measure end-to-end step time, not kernel-local time.
- **Backward bugs in hand-derived gradients** — the XSA backward touches attention
  outputs; gradcheck in fp64 on small shapes before any training run.
- **Maintenance drag**: every new kernel is a future co-tuning constraint (#76's
  lesson cuts both ways) — prefer fusing *stable* chains (the embedding prologue has
  been architecturally stable for ~10 records; XSA is newer, higher churn risk).

## References

- Records #59, #60, #67, #69, #74, #75, #76, #79; Profiling 101
  (blog.underfit.ai/profiling-101-nanogpt)
- Analysis docs: 06 §3, 08 §4–5
- `triton_kernels.py` patterns; `train_gpt.py` `mm_t` custom-op template (line 63)
