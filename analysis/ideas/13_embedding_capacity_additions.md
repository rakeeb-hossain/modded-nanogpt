# 13 — Embedding-Side Capacity Additions

**Category:** Architecture · **Lever:** A · **Expected gain:** 0.3–1.5 s · **Effort:**
Low–Medium · **Risk:** Medium (Adam/comms cost per table)

**One-line:** Lookup parameters are the speedrun's cheapest capacity (gathers, not
matmuls) and the VE/bigram families keep paying; three specific additions are
untested at the current regime: a 6th value embedding, a bigram-indexed VE, and the
medium-track's "second input embedding".

---

## Current state

Embedding-type capacity today:

- token embedding (tied to head until 2/3, then untied) — 50304×768;
- **5 value embeddings** fused in one parameter, layout `[None, 0, 1, None×5, 2, 3, 4]`
  (layers 1,2 and 8,9,10), gated per token/head:

```1380:1382:train_gpt.py
        ve = self.value_embeds.view(5, self.vocab_size, -1)[:, input_seq]
        # Shifted .01 ... 234 structure on token value embeddings by @photomz
        ve = [None, ve[0], ve[1], *self.gate_filler_nones, ve[2], ve[3], ve[4]]
```

- bigram hash table 754k×192 + sign table (doc 07 covers extending *orders*);
- x0 injection: the *same* normalized embedding re-injected per layer with scalars.

History: VEs at #14/#15/#16/#17/#63/#65/#70 — six profitable iterations, last touched
Feb 2026 (#70 tuned layout+gates). The medium track additionally holds a record for a
**second input embedding** (#10, snimu): an independent table whose output joins the
x0-style injections — never tried on the short track.

## The idea

1. **6th VE (or 7th), placed by ablation.** The layout search at #70 chose 5 tables
   under *that* architecture (pre-MUDD, pre-XSA, pre-sign-trick). The marginal VE is
   a known-shape experiment: add `ve[3]` (layer 3 — the long-window/induction layer
   currently VE-less) or `ve[7]`. Layer 3 is the most interesting hole: induction
   copies *values* — giving the induction layer a raw-token value channel directly
   feeds "what token followed the match" with unprocessed identity.
2. **Bigram-indexed value embedding (cross of #62 and #14).** A VE indexed by the
   *bigram hash* instead of the token id, added to V at one or two layers (long-window
   layers first). Attention would then copy "what tends to follow this *pair*" —
   one step beyond what token-VEs provide, and a different read of the same table
   infrastructure (own table, ~754k×768 is too big; use 754k×128-per-head-dim or a
   192-dim slice like the bigram stream injection). Sparse-comms machinery reusable.
3. **Second input embedding (port of medium #10).** Independent 50304×d₂ table
   (d₂=768 or smaller), normalized and injected with per-layer scalars *alongside* x0
   — i.e., untie the "re-read the raw token" channel from the head-tied embedding.
   Rationale: while embed is tied to lm_head (first 2/3 of training), x0 injections
   are constrained to live in head-space; a free table decouples "useful input
   feature" from "output logit direction". The medium track measured this worth a
   record; the tie/untie schedule (#53) makes it *more* relevant here, not less —
   the constraint it relaxes binds exactly during the tied phase.

## Why it should work

- The capacity-per-microsecond of embedding tables is unmatched: a (T,768) gather is
  ~50 µs at stage 3 vs. a 768×768 matmul every token. Five separate records attest
  the model can convert raw-identity side-channels into loss.
- Each proposal targets a *specific* identified gap (induction-layer V path; pair-level
  V statistics; tied-phase feature/logit entanglement) rather than generic "more
  params".
- Adam cost concerns that killed early VE expansion (#16/#17 sparsified them) were
  later reversed (#63 untied them again) when comms/optimizer machinery improved —
  the sparse-comms + every-other-step Adam + fused-parameter infrastructure has
  improved further since.

## Implementation sketch

1. 6th VE: grow `value_embeds` to `6*vocab` rows (line 1194), extend the layout list
   and `ve_gate_bank` (5→6 gates, line 1198); param_table untouched (same labels).
   Warmup shapes unchanged.
2. Bigram-VE: new parameter `bigram_ve` (rows = bigram_vocab, dim = 768 — *if* memory
   allows: 754k×768 bf16 ≈ 1.16 GB + sharded Adam state ≈ ok at 31 GB peak; else dim
   192 lifted to 768 by a shared 192→768 linear, one small matmul). Index with the
   existing `bigram_input_seq`; multiply by `bigram_signs` (same decorrelation);
   gate with the ve-gate pattern; add into `aux_v` at chosen layers (line 1433).
   Comms: clone the `sharded_sparse` row.
3. Second input embedding: new `nn.Embedding(50304, 768)` zero-init, label
   `embed2`, param_table row copying `embed`'s (betas (0.5,0.95), sharded); add
   `norm(embed2(seq))` into the x0-injection sum with per-layer lambdas (extend
   `x0_lambdas` to a second column). ~40 lines. Start zero-init so it fades in.

## Cost analysis

- Gathers: each addition ≈ +1 gather over (T, d) — tens of µs.
- Optimizer/comms: the real cost. A 50304×768 table = +77 MB bf16 + Adam state; with
  every-other-step Adam and sharded comms ≈ +0.2–0.4 ms/step amortized. A bigram-VE
  at 754k×768 doubles the sparse-comms volume on Adam steps (rows touched ~50–100k ×
  768 dims × 2 B ≈ 100–150 MB exchanged — overlapped, but watch the all_to_all).
- Engineering: (1) ~20 lines; (3) ~40; (2) ~80.

## Cheap validation plan

1. (1) first — pure table-edit. 3 seeds, threshold −0.0015. Try layer 3, then 7.
2. (3) — 3 seeds; watch *first-third* loss specifically (its mechanism lives in the
   tied phase; if mid-run loss at step ~460 isn't better, abort early).
3. (2) last (most plumbing): 1-seed feasibility (memory/step-time), then 3 seeds.
4. Winners → step cash-in → re-run #70-style layout/gate tuning once, since the VE
   subsystem changed.

## Failure modes & mitigations

- **Diminishing returns:** #70's tuning found "first layer none, middle none" — the
  model may simply not want more VEs. The per-addition tests are cheap and
  independent.
- **Memory pressure at stage 3 + val:** peak is ~31 GB allocated but val materializes
  full logits (doc 16 sidebar); check peak with `save_checkpoint`-style probes before
  long runs (a bigram-VE at 768 wide is the only risky one).
- **Sparse-comms volume:** if the bigram-VE all_to_all stops hiding under compute,
  fall back to dim 192 + shared up-projection.
- **Tied-phase interference (idea 3):** embed2 changes what x0-lambdas absorb; expect
  to re-tune `x0_lambdas` LR multiplier (currently 1.0 with betas (0.9, 0.95),
  line 1821).

## References

- Records #14–#17, #63, #65, #70 (VE family); #62/#71/#83 (bigram family); #53
  (tie/untie); medium-track #9/#10 (two VEs; second input embedding —
  snimu.github.io writeups)
- Analysis docs: 02 §7, 02 §17
