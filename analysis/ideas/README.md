# Ideas for the Next World Record

This folder contains fully-developed candidate ideas for beating the current record
(**#83, ~79.7s / 1385 steps**, `2026-05-20_BigramsSignTrick`). Each idea gets its own
document with: the current state of the code, the proposed change, the mechanism and
evidence for why it should work, a concrete implementation sketch with code touchpoints,
cost analysis, a cheap validation plan, and failure modes.

These build directly on the analysis series (`analysis/00–08`); read those first.
Conventions used throughout:

- **Lever A** = more loss removed per step (sample efficiency).
  **Lever B** = less wall-clock per step (systems).
  **Lever C** = less work per step without hurting learning (FLOP efficiency).
- **The exchange rate.** Late-run steps cost ~82 ms, mid-run ~56 ms, early ~31 ms
  (measured from record #83's log). Empirically ~0.001 val loss ≈ 15–25 terminal steps,
  so **0.001 loss ≈ 1.2–2.0 s** of wall-clock when cashed in as a step-count reduction.
  An idea is worth pursuing if its expected value clears ~0.3 s (one decent systems
  record) or ~0.002 loss (one decent ML record).
- **Validation discipline.** Run-to-run σ ≈ 0.0010–0.0015. Nothing under ±0.002 from a
  single run means anything. See `08_your_own_record.md` §3 for the p<0.01 protocol.

## The portfolio, ranked by expected value

EV = (rough probability it works) × (gain if it works), judged against effort.
"Gain" in seconds uses the exchange rate above. These are estimates, not promises —
the whole point of the speedrun is that the only arbiter is the clock.

| Tier | Doc | Idea | Lever | Est. gain | Effort | Key risk |
|---|---|---|---|---|---|---|
| S | [22](22_coordinated_retune_sweep.md) | Coordinated hyperparameter retune sweep | A | 0.5–2.5 s | Low | Boredom; local optima |
| S | [01](01_transplant_track3_optimizer_stack.md) | Transplant the track-3 optimizer stack (Contra/Soft-Muon, u/w floor, hyperball) | A | 1–4 s | Med | Regime mismatch (1385 vs 3000 steps) |
| S | [02](02_split_cooldown_and_lr_shape.md) | Split cooldown fractions + power-law LR shape | A | 0.5–1.5 s | Low | Interacts with everything |
| S | [07](07_multi_order_hashed_ngram_memory.md) | Trigram / multi-head hashed n-gram memory (Engram-style) | A | 1–4 s | Med | Diminishing returns over bigrams |
| S | [16](16_eval_time_probability_model.md) | Eval-time probability-model upgrades (config ensemble, EMA eval) | A | 1–6 s | Low–Med | **Rules interpretation** |
| A | [04](04_terminal_weight_extrapolation.md) | Terminal weight extrapolation (RRE) + SODA anchor | A | 0.5–2 s | Low | Track-1 regime may differ |
| A | [05](05_ema_and_outer_loop_smoothing.md) | EMA / outer-loop smoothing (medium-track records, never ported) | A | 0.5–2 s | Low–Med | Was profitable at 5500 steps, unproven at 1385 |
| A | [19](19_kernel_fusion_hitlist.md) | Kernel fusion hit-list (embedding chain, XSA, gather epilogues) + re-autotune | B | 0.5–1.5 s | Med | Each item small; sum matters |
| A | [17](17_fp8_expansion.md) | FP8 beyond the head (MLP, QKV/O, attention fwd) | B | 1–3 s | Med–High | Loss degradation; static-scale fragility |
| A | [08](08_canon_multi_token_smear.md) | Canon-style multi-token smear (2–4 token causal conv) | A | 0.5–1.5 s | Low | Overlap with bigram/smear |
| A | [14](14_finer_schedule_granularity.md) | Finer batch/seq/window schedule granularity (3 stages → 5–6) | A+C | 0.5–1.5 s | Med | Compile-graph proliferation |
| A | [11](11_attention_window_and_offset_retune.md) | Window pattern, key-offset extensions, per-layer window retune | A+C | 0.3–1.5 s | Low–Med | Heavily pre-tuned already |
| B | [03](03_soap_lite_preconditioning_for_banks.md) | SOAP-lite / Newton-Muon preconditioning on MLP bank | A | 0.5–2 s | Med–High | Wall-clock overhead eats the gain |
| B | [12](12_mtp_extensions.md) | MTP shape retune + smear-MTP transplant | A | 0.3–1 s | Low | Already annealed well |
| B | [13](13_embedding_capacity_additions.md) | Embedding-side capacity (6th VE, bigram-VE, second x0 table) | A | 0.3–1.5 s | Low–Med | Adam/comms cost of new tables |
| B | [18](18_comms_next_steps.md) | Symmetric-memory collectives, NCCL tuning, finer gather overlap | B | 0.3–1 s | Med | Plumbing fragility |
| B | [21](21_optimizer_cadence_and_pipelining.md) | Optimizer cadence (Adam every 3rd step late) + bank-update pipelining | B(+A) | 0.3–1 s | Med | Stale-weight semantics |
| B | [06](06_polar_express_cost_cuts.md) | Polar Express cost cuts (4 iterations, fp8 matmuls, finer VO chunks) | B(+A) | 0.2–0.8 s | Low–Med | Orthogonalization quality |
| B | [20](20_cuda_graphs_and_launch_overhead.md) | CUDA-graph the step / kill launch gaps | B | 0.3–1 s | High | NCCL capture complexity |
| C | [10](10_progressive_depth_growth.md) | Progressive depth growth (8→11 layers mid-run) | C | 1–3 s | High | Growth shock; compile complexity |
| C | [09](09_subtractive_attention_extensions.md) | Subtractive attention extensions (XSA on paired layers, DIFF-lite) | A | 0.2–0.8 s | Med | Small effect sizes |
| C | [15](15_data_composition_within_rules.md) | Data composition within the rules (doc-length curriculum) | A | 0.3–1.5 s | Low–Med | **Rules interpretation** |

Two structural observations that motivated this portfolio:

1. **The optimization track (track 3) is ~15% ahead of the wall-clock track's optimizer
   and almost none of it has been transplanted.** Track 3 went from 3325 steps (Muon
   baseline) to 2925 steps (#34) between April and May 2026 using a stack of techniques
   — Contra→Soft-Muon, u/w-floor, hyperball, SOAP-on-MLP, power-law cooldown, split
   cooldowns, SODA fade, RRE extrapolation — whose *cheap* members have never been tried
   on track 1. Docs 01–05 mine this seam. Historical precedent: every big optimizer idea
   (Muon itself, NorMuon, Polar Express) became a track-1 record shortly after being
   proven elsewhere.
2. **The "schedule everything" and "free at eval" patterns are not exhausted.** The
   repo's most renewable record classes — retunes after the regime shifted (doc 22),
   finer schedules (doc 14), and eval-time configuration (doc 16) — all have concrete,
   currently-unexploited candidates, including a literal `# TODO - Confirm.` in the
   source next to `cooldown_frac`.

## How to use this folder

1. Pick a doc, read its validation plan, and run the cheap test first — most ideas here
   are falsifiable in ≤ 3 GPU-hours.
2. Change one thing at a time; the system is co-tuned (doc 00 §9). When an idea wins,
   immediately re-run the doc-22 mini-sweep on the constants it disturbs.
3. Log everything. If an idea fails, append a short post-mortem to its doc — failed-idea
   lists are how this community avoids re-digging empty holes.

## Index by category

**Optimizer (lever A):**
[01 track-3 transplant](01_transplant_track3_optimizer_stack.md) ·
[02 split cooldown / LR shape](02_split_cooldown_and_lr_shape.md) ·
[03 SOAP-lite preconditioning](03_soap_lite_preconditioning_for_banks.md) ·
[04 terminal extrapolation](04_terminal_weight_extrapolation.md) ·
[05 EMA & outer loops](05_ema_and_outer_loop_smoothing.md) ·
[06 Polar Express cost cuts](06_polar_express_cost_cuts.md)

**Architecture (lever A):**
[07 n-gram memory](07_multi_order_hashed_ngram_memory.md) ·
[08 canon smear](08_canon_multi_token_smear.md) ·
[09 subtractive attention](09_subtractive_attention_extensions.md) ·
[10 depth growth](10_progressive_depth_growth.md) ·
[11 windows & offsets](11_attention_window_and_offset_retune.md) ·
[12 MTP extensions](12_mtp_extensions.md) ·
[13 embedding capacity](13_embedding_capacity_additions.md)

**Data, schedules & evaluation (levers A+C):**
[14 schedule granularity](14_finer_schedule_granularity.md) ·
[15 data composition](15_data_composition_within_rules.md) ·
[16 eval-time probability model](16_eval_time_probability_model.md)

**Systems (lever B):**
[17 FP8 expansion](17_fp8_expansion.md) ·
[18 comms](18_comms_next_steps.md) ·
[19 kernel fusion hit-list](19_kernel_fusion_hitlist.md) ·
[20 CUDA graphs](20_cuda_graphs_and_launch_overhead.md) ·
[21 cadence & pipelining](21_optimizer_cadence_and_pipelining.md)

**Meta:**
[22 coordinated retune sweep](22_coordinated_retune_sweep.md)
