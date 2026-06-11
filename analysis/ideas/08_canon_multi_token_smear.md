# 08 — Canon-Style Multi-Token Smear

**Category:** Architecture · **Lever:** A · **Expected gain:** 0.5–1.5 s · **Effort:**
Low · **Risk:** Low

**One-line:** Smear (#34) is a 1-token causal lookback at the embedding; the "Canon
layers" line of work shows short causal convolutions (2–4 token kernels), placed at
multiple points in the network, buy outsized gains in exactly this
shallow-model/short-window regime — for the price of an elementwise op.

---

## Current state

A single gated 1-token smear at the embedding, and nothing else of its kind:

```1385:1388:train_gpt.py
        # smear token embed forward 1 position @classiclarryd
        smear_gate_out = smear_lambda * torch.sigmoid(self.smear_gate(x[1:, :self.smear_gate.weight.size(-1)]))
        x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0 = norm(x[None])
```

The model learns ≈ `token + 0.07·prev_token` (per the WR retrospective). Mechanism:
previous-token heads are a waste of attention; do the copy with an elementwise op
(analysis doc 02 §12). Related neighbors already in the network: partial key offset
(1-token shift of key halves, #49) and the bigram table (orders ≤ 2).

## The idea

Generalize smear from kernel-size-1 to a **short gated causal convolution**, and try it
at more sites:

1. **Width-3 embedding smear.** `x_i += g1(x)·x_{i−1} + g2(x)·x_{i−2} (+ g3·x_{i−3})`
   with independent gates (the existing 12-dim-input sigmoid pattern, one output per
   tap). Cost: two more shifted adds over (T, 768) — trivially fused by the compiler,
   or folded into the doc-19 embedding-chain kernel.
2. **Per-branch micro-convs (true Canon).** The Canon-layers study (Physics of
   Language Models Part 4.1) inserts depthwise causal convs (kernel 2–4, residual,
   diagonal weights) at up to four sites per block: before attention, on Q/K/V, before
   MLP, inside MLP. The highest-value placements per their ablations: **on the V path**
   and **before the MLP**. On the V path it composes with what key-offset does for K —
   V_j gaining a component of V_{j−1} lets a single attention hop retrieve a 2-token
   *phrase*, complementing 1-layer induction.
3. **Document-boundary correctness:** unlike RoPE/windows, plain shifts leak across
   document boundaries (smear today leaks too — only position 0 of the *batch* is
   special-cased, not BOS positions; with BOS-aligned batches each GPU's first token is
   BOS but interior document starts also exist within the packed buffer!).
   A boundary mask from `cu_seqlens` is one `torch.where` — worth testing even for the
   *existing* smear as a micro-fix (it may be a tiny free win on its own, or may not
   matter; the bigram hash deliberately ignores the same boundary and masking it
   "showed no improvement", line 1572).

## Why it should work

- Smear itself was a record at 1-token width; the question "does tap 2 help?" was
  never published as tried. The bigram table answers token-*identity* statistics, but
  smear taps operate on the *residual stream* (post-embedding, including bigram and
  position-mixed info) — different information, demonstrated complementary at width 1.
- Canon's reported effect sizes in the small-model regime are large (multi-point
  insertions recovering depth-equivalent performance), and its mechanism — "give every
  layer free access to a few-token local mix so attention capacity is spent on
  long-range" — is exactly the speedrun's own smear/bigram/VE design philosophy.
- This model is unusually shallow (11 layers, 6 heads) with tiny early windows (128
  tokens in stage 1): local-mixing capacity is plausibly still a binding constraint
  early in training, where most steps happen at small windows.

## Implementation sketch

- Width-3 smear: extend `smear_gate` from `Linear(12, 1)` to `Linear(12, 2 or 3)`
  (one logit per tap); update line 1385-1387 to
  `x = cat([x[:k], x[k:] + Σ_j g_j·x_shifted_j])`. Keep `smear_lambda` as the global
  scale. Param-table entry unchanged (same label).
- V-path conv at layer ℓ: inside `CausalSelfAttention.forward` after the QKV split
  (line 1085): `v[:, 1:] += γ_ℓ · v[:, :-1]` with γ a per-head learned scalar
  (zero-init → fades in; the house style). For paired layers mind the interleaved
  reshape — apply the shift *before* the paired reshape (line 1107).
- Boundary mask: build once per batch from `cu_seqlens` (`doc_start[t] = t ∈ starts`),
  multiply shifted terms by `~doc_start`. Reuse across all smear/conv sites and pass
  via `ForwardScheduleConfig`/args (avoid recompute per layer).
- All changes live inside the compiled graph; no shape changes, no new comms; new
  params are a handful of scalars/rows in existing Adam banks.

## Cost analysis

- Embedding smear width 3: +2 shifted multiply-adds over (T,768) bf16 ≈ 0.4 MB·4 reads
  at stage 3 — ~5 µs. Nothing.
- V-conv per layer: +1 shifted FMA over (T,768) per applied layer (~10 layers → ~50
  µs/step worst case, less if only on 2–4 layers).
- Params: +2 gate rows + ~10 scalars. Engineering: ~30–50 lines.

## Cheap validation plan

1. Width-2 embedding smear (one extra tap), 3 seeds at 1385 steps; threshold −0.0015
   (cheap enough to accept smaller wins — cost is ~zero).
2. Independently: V-shift scalar on the two long-window layers only (3, 10) — these do
   induction (#49) and benefit most from phrase-valued copies. 3 seeds.
3. Boundary-mask micro-fix on existing smear: 3 seeds (expect ~0; drop if flat —
   the bigram precedent says boundary noise may be immaterial).
4. Winning combination → step-count cash-in → doc-22 mini-retune of `smear_gate`
   lr_mul (0.01! — currently the most down-throttled param in the table; extra taps
   may want it raised).

## Failure modes & mitigations

- **Redundancy:** bigram (identity statistics) + smear-1 + key offset may have already
  absorbed local-mixing value; tap 2's marginal info is genuinely smaller. This is the
  cheapest test in this folder — accept the null quickly.
- **Smear-gate LR pathology:** record #52 noted the smear gate needed 0.01× LR to
  behave; more taps = more chances for gate oscillation. Initialize new taps' gate rows
  to −2.0 bias-equivalent (σ≈0.12) rather than 0 (σ=0.5) so they start nearly off.
  (The current gate has no bias — emulate via init of the weight row given the
  channel-0 statistics, or just rely on smear_lambda=0 init as today.)
- **Paired-layer reshape bugs** for V-shifts — unit-test the interleaving (compare
  against a reference einops implementation on random tensors) before any training run.

## References

- Records #34 (smear), #49 (partial key offset), #52 (smear gate LR)
- Canon layers: "Physics of Language Models, Part 4.1: Architecture Design and the
  Magic of Canon Layers" (Allen-Zhu, 2025) — kernel-size-2–4 causal convs at multiple
  block sites
- Analysis docs: 02 §12, 04 §8
