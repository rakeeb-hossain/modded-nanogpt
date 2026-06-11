# 07 — Multi-Order Hashed N-Gram Memory (Engram-ify the Bigram Table)

**Category:** Architecture · **Lever:** A · **Expected gain:** 1–4 s · **Effort:**
Medium · **Risk:** Medium (diminishing returns)

**One-line:** The bigram hash embedding was the biggest jump of the modern era (#62,
−5.7 s) and its sign-trick refinement is the *current* record (#83); DeepSeek's
Engram paper (Jan 2026) independently validated the exact same mechanism at 27B scale
and provides a recipe for the next steps: higher orders (trigrams), multi-head
hashing, and contextualized gating.

---

## Current state

One hashed bigram table, one hash head, injected into the first 192 channels of the
residual stream with per-layer scalars:

```1574:1581:train_gpt.py
    rand_int_1 = 36313
    rand_int_2 = 27191
    mod = args.bigram_vocab_size-1
    x = x.to(torch.int32)
    out = torch.empty_like(x, pin_memory=True)
    out.copy_(x)
    out[0] = mod
    out[1:] = torch.bitwise_xor(rand_int_1 * out[1:], rand_int_2 * out[:-1]) % mod
```

- Table: `50304×15 ≈ 754k` rows × 192 dims (`args.bigram_vocab_size`, line 1690),
  Adam with lr_mul 75, sparse gradient comms (#71).
- Collisions decorrelated by a ±1 sign table indexed by a *second* hash
  (`(prev ^ cur) % 8192`, line 1374) — record #83.
- Injection: `x[..., :192] += bigram_lambdas[i] · x0_bigram` per layer (lines
  1391/1396/1456), with a fixed scalar per layer (no input-dependent gate).

History of this family: #62 (bigram, −5.7 s) → #68 (GPU hash) → #71 (sparse comms) →
#83 (sign trick, −1.3 s). Each refinement kept paying.

## The idea

Extend along the three axes that the Engram paper (arXiv:2601.07372, "Conditional
Memory via Scalable Lookup") found necessary at scale — all of which are *also* the
natural next moves given this repo's history:

1. **Add a trigram order.** A second table indexed by
   `hash(t_{i−2}, t_{i−1}, t_i)`, with its own sign table. Trigram statistics are the
   next-cheapest context feature after bigrams, and the loss target (3.28 ≈ 3.8% mean
   p(true token)) is still deep in the regime where raw n-gram statistics carry weight
   (classic Kneser-Ney trigram models alone reach ~5.x CE on web text). Sizing: start
   with rows ≈ 50304×15 (same as bigram — collision rate for trigrams is higher, but
   the sign trick + gating tolerates it; Engram's U-shaped allocation law suggests
   biasing capacity *toward* memory at fixed FLOPs), dim 96–192.
2. **Multi-head hashing (K=2) for the existing bigram.** Engram's ablation: two
   independent hash heads per order, each with its own (half-size) table, summed —
   collisions become "noise from one head + signal from the other" instead of pure
   contamination. The sign trick is a cheap 1.5-head version of this; true two-head
   indexing is strictly stronger at equal parameters. Implementation is two
   multiplicative-XOR hashes with different constants → two gathers → add.
3. **Contextualized gating.** The bigram injection currently uses static per-layer
   scalars (`bigram_lambdas`), unlike VEs which got input-dependent gates at #55/#70
   (worth records both times). Gate the n-gram injection per token:
   `g = σ(w·[x[..., :6], ngram[..., :6]])` — 12→1 linear, the house pattern
   (`ve_gates`, line 1430). Rationale: hash collisions make some lookups garbage;
   a gate that sees both the stream and the looked-up vector can mute exactly those.
   (Engram: "contextualized gating" was one of their four required adaptations.)

## Why it should work

- **In-repo precedent:** every extension of this family so far has been a record
  (#62/#68/#71/#83). The marginal trick (sign decorrelation) is *the current record* —
  the family is demonstrably not exhausted.
- **External replication at scale:** Engram-27B shows hashed n-gram memory (orders
  2 *and* 3, multi-head hashing, gating) improves a strong MoE under iso-FLOPs, and
  mechanistically does so by *relieving early layers of static pattern reconstruction*
  — precisely the role VEs/bigrams/smear play here (analysis doc 02 §17's "offload the
  easy statistics" story). The speedrun discovered this independently; the paper
  de-risks the unexplored axes.
- **Sample efficiency bias:** at <400M training tokens, lookup parameters are nearly
  free at runtime (gathers, not matmuls) and learn from single exposures (lr_mul 75,
  high-β2 Adam). More of the loss budget sits in "memorizable" mass than at scale.

## Implementation sketch

- **Data path:** extend `get_bigram_hash` (line 1567) to also emit a trigram hash
  (`xor(a·t_i, b·t_{i−1}, c·t_{i−2}) % mod3`; positions 0–1 → reserved row). It already
  runs on the int32 CPU tensor with pinned output (or see #68's GPU path);
  trigram adds one vectorized op. Ship both index tensors to GPU (the loader yield at
  line 1650 grows by one tensor; warmup shapes unchanged).
- **Model:** second `nn.Embedding(mod3, trigram_dim)`; second sign table
  (`(t_{i−2}·p1 ^ t_{i−1}·p2 ^ t_i) % 8192`); add into channels — either the same
  first-192 block (summed with bigram; cheapest, tests pure capacity) or channels
  192–288 (separate subspace; cleaner attribution). New `trigram_lambdas` mirroring
  `bigram_lambdas` (line 1260).
- **Optimizer:** clone the `bigram_embed` param_table row (line 1819) —
  `sharded_sparse` comms (#71's machinery is parameterized by the param, reusable),
  betas (0.75, 0.95), lr_mul 75, wd_mul 5. The sparse-comms index path
  (`sparse_index_update`, line 1954) needs a second `row_update_mask` — ~20 lines.
- **Gating:** one `ngram_gate_bank` shaped like `ve_gate_bank` (line 1198); apply at
  injection sites. Note layer-0 injection happens pre-loop (line 1391) — gate there
  reads `x0` channels.
- Multi-head bigram (axis 2) is a pure reshuffle: split the table into 2×377k rows, two
  hash constants, two gathers, sum. No new comms machinery (same parameter).

## Cost analysis

- Memory: trigram table 754k×192 bf16 ≈ 290 MB + Adam state (fp32 ×2 sharded → ~72
  MB/GPU). Fine at 31 GB peak.
- Step time: +1 gather (~T×192 bf16 reads ≈ 19 MB at stage 3 — ~10 µs), +1 sparse
  all_to_all per Adam step (existing machinery, overlapped), CPU hash +1 op. Budget
  ≤ 0.3 ms/step — needs ≥ ~5 steps of gain to break even; #62 bought ~100.
- Engineering: ~120 lines, mostly mechanical duplication.

## Cheap validation plan

1. **Trigram first, no gating, summed into the same 192 channels** — smallest diff.
   3 seeds at 1385 steps. Threshold −0.002 (this idea's prior suggests −0.003 to
   −0.008 if the family's trend holds).
2. Ablate: separate channels vs summed; dim 96 vs 192; rows ×7 vs ×15.
3. Add gating; add bigram multi-head. Each as its own 3-seed comparison.
4. Cash into steps. Then re-tune `bigram_lambdas` init (0.05) and the VE layout
   (#70-style) since the n-gram subsystem changed.

## Failure modes & mitigations

- **Trigram sparsity:** unique trigrams ≫ unique bigrams; most rows train on a handful
  of occurrences in 400M tokens. The high-lr/high-β2 Adam recipe exists for exactly
  this, but if it's flat, try *fewer rows* (more collisions + sign decorrelation may
  beat sparser cleaner rows — counterintuitive but this is what #83 demonstrated).
- **Overlap with key-offset induction & smear:** one-layer induction (#49) and smear
  (#34) already capture some bigram-adjacent structure; the marginal trigram value
  could be small. The 3-seed test settles it for ~$30 of compute.
- **CPU hash on the critical path:** trigram hash adds CPU work in the loader thread's
  hot path; if visible, move both hashes fully to GPU (#68 did this once already).
- **Engram's gains concentrated in knowledge tasks** — FineWeb CE may already have its
  memorizable mass largely absorbed by the bigram. Mitigation: the row-count ablation
  (more bigram rows vs adding trigram order) directly measures which axis is saturated.

## References

- Records #62, #68, #71, #83 (+ PR #299's writeup of the sign trick)
- Engram: arXiv:2601.07372 (DeepSeek, Jan 2026), github.com/deepseek-ai/Engram —
  multi-head hashing, gating, U-shaped allocation
- Hash embeddings: Tito Svenstrup et al., NeurIPS 2017
- Analysis docs: 02 §17, 06 §3.5
