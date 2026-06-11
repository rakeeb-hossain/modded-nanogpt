# 09 — Subtractive Attention Extensions (XSA-Paired, DIFF-Lite, Negative Values)

**Category:** Architecture · **Lever:** A · **Expected gain:** 0.2–0.8 s · **Effort:**
Medium · **Risk:** Medium-High (small effect sizes)

**One-line:** The two most recent attention records (#82 XSA, #58 paired heads) both
exploit *structured subtraction/competition* in attention outputs; three unexplored
neighbors in that direction are cheap enough to test.

---

## Current state

- **XSA (#82):** on the 6 non-paired attention layers, subtract the learned per-head
  fraction of the output aligned with the token's own value vector:

```1127:1131:train_gpt.py
        if attn_args.xsa_alpha is not None and not self.paired:
            vn = F.normalize(v, dim=-1, eps=1e-4)
            proj = (y * vn).sum(-1, keepdim=True)
            alpha = torch.tanh(attn_args.xsa_alpha).type_as(y).view(1, 1, self.num_heads, 1)
            y = y - alpha * proj * vn
```

- **Paired heads (#58):** layers {0,2,5,9} share softmax over interleaved streams.
- The XSA exclusion of paired layers is purely mechanical: "v shape doesn't line up
  for paired layers" (comment at line 1126).

## The idea

1. **XSA on paired layers.** The blocker is bookkeeping, not math: for paired layers,
   `v` was reshaped to (B, 2T, H/2, d) while `y` returns interleaved per-stream
   outputs. Subtracting the self-aligned component per *stream* requires using the
   pre-interleave `v` view aligned with `y` rows — a `view`/`gather` exercise, no new
   FLOPs beyond the same normalize-project-subtract. 4 more layers × the measured XSA
   gain. Since #82 cleared the record bar with 6 layers, the marginal 4 plausibly add
   a fraction of that.
2. **DIFF-lite via head pairing.** Differential attention (DIFF Transformer) computes
   `softmax(q₁k₁) − λ·softmax(q₂k₂)` to cancel attention noise. The full version
   doubles softmax cost — a nonstarter. But the paired-head machinery already computes
   two interleaved streams under *one* softmax; a DIFF-flavored variant falls out
   almost free: give the two streams of each pair a learned signed mixing
   `y_pair = y_even − λ_h·y_odd` (λ zero-init) *after* attention, before the O
   projection. This is not the paper's exact operator (single shared softmax instead
   of two), but it captures the "common-mode noise cancellation between two views"
   mechanism at ~zero cost, in the same spirit as XSA's cheap self-cancellation.
3. **Allow negative value gates.** All output gates are `σ(·) ∈ (0,1)` (attention
   gate, line 1132) or `2σ(·) ∈ (0,2)` (VE gates). Subtraction keeps winning (backout
   #40, XSA #82, MUDD's learned negative coefficients — `bs_init[1,1] = −0.5`). Try
   centered gates `2σ(·) − 1 ∈ (−1, 1)` (init bias to land at the current positive
   defaults) on the attention output gate, letting heads write *negatively* per token
   without the optimizer having to flip W_O rows globally.

## Why it should work

- The subtraction family has produced three accepted records in six months (#40
  backout, #81 MUDD's negative mixing, #82 XSA). The design space "let components
  remove stale/self/noise mass from the bus" is demonstrably under-explored relative to
  the additive space (which has ~20 records against it).
- Mechanism for (1): the self-component contamination XSA corrects is *worse* on
  paired layers — interleaving doubles the chance the dominant key is "your own pair
  position" since windows are halved per stream.
- Mechanism for (2): DIFF Transformer's reported wins concentrate in sharpening
  retrieval and reducing attention-noise — this model's long-window layers do
  exactly retrieval (induction via key offset), and they overlap with paired layers
  {9} and neighbors.
- (3) is a 1-line change with a clean fade-in-from-current-behavior init, the
  pattern that has never produced a regression-record in this repo.

## Implementation sketch

1. XSA-paired: in `CausalSelfAttention.forward`, paired branch — keep a reference to
   the (B, 2T, H/2, d) `v` *post*-interleave (it already is, line 1107); `y` from FA3
   is (2T, H/2, d) — shapes actually align stream-wise; the real work is reshaping
   back to (B, T, H, d) consistently for the per-head alphas (paired layers have H/2
   "super-heads"; give each its own alpha → `xsa_alphas` already sized
   (num_layers, num_heads), use the first H/2 entries). Then enable layers {0,2,5,9}
   in the `xsa_alphas` selector (line 1359).
2. DIFF-lite: after `y = y.view(B, T*2, H/2, d)` returns, de-interleave
   `y_even, y_odd = y[:, 0::2], y[:, 1::2]`; output
   `y_even' = y_even − λ⊙y_odd` and `y_odd' = y_odd − λ'⊙y_even` (or share λ);
   re-interleave. λ as new rows in the scalar bank, zero-init. ~15 lines; verify
   against the paired-rotary position bookkeeping with a unit test.
3. Centered gates: change line 1132's `torch.sigmoid(...)` to
   `2*torch.sigmoid(...) - 1` *with* attn_gate bias init shifted so initial gate value
   matches today's σ(0)=0.5 → need init logit ≈ 0.55 → bake into `attn_gate_bank`
   init (line 1197, currently zeros → would start at gate −0; instead init to
   `+1.1` so 2σ(1.1)−1 ≈ 0.5). One constant.

## Cost analysis

All three: elementwise ops over (T, 768)-ish tensors, ≤ 30 µs/step each; zero new
matmuls; a few dozen new scalars. Engineering: (3) trivial, (1) and (2) need careful
reshape unit tests (the paired layout has bitten before).

## Cheap validation plan

- Each variant independently, 3 seeds, 1385 steps, threshold −0.0015.
- (1) first (direct extension of an accepted record), then (3) (one line), then (2).
- If any wins: combined run, then cash into steps. Watch `xsa_alphas`' learned values —
  if paired-layer alphas train to ~0, the mechanism is genuinely not needed there and
  the result is a clean null.

## Failure modes & mitigations

- **Effect sizes here are ~0.001-loss scale** — at the edge of 3-seed resolution. Use
  5 seeds before declaring a winner; or bundle two winners into one PR (the
  community accepts multi-tweak records, e.g. #20, #57).
- **Paired-layer reshape errors produce silently-wrong attention** (it will still
  train!). Unit-test stream alignment by checking that disabling λ/α reproduces
  baseline logits bitwise.
- **DIFF-lite may fight the pairing's purpose** (pattern diversity at half cost) — if
  λ trains negative-large, it's re-merging the streams; cap |λ| ≤ 0.5 via tanh.

## References

- Records #40, #58, #81, #82; PR #264 (XSA)
- XSA: arXiv:2603.09078; DIFF Transformer: arXiv:2410.05258
- Analysis docs: 04 §7 (paired heads), 04 §9 (XSA), 02 §13 (backout)
