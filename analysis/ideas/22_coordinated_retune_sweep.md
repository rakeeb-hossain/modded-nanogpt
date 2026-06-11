# 22 — The Coordinated Retune Sweep (Renewable Record Mining)

**Category:** Meta / tuning · **Lever:** A · **Expected gain:** 0.5–2.5 s ·
**Effort:** Low (per cell) · **Risk:** Low

**One-line:** Five records since #80 changed the optimizer geometry, the skip
topology, attention internals, and the embedding system — but the constants tuned
under older regimes (betas, lr_muls, momentum schedule, softcap, FP8 scales, init
scales, attn_scale) have not had a coordinated pass since; history says a post-shift
retune almost always finds 0.001–0.003.

---

## Current state — the constants and when they were last tuned

The `param_table` and its neighbors are the densest deposit:

```1809:1827:train_gpt.py
        self.param_table = {
            "qk_bank":        {"optim": "normuon", "comms": "sharded",    "adam_betas": None},
            ...
            "scalars":        {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99], "lr_mul": 5.0,  "wd_mul": 0.0},
            "smear_gate":     {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99], "lr_mul": 0.01, "wd_mul": 0.0},
            ...
            "lm_head":        {"optim": "adam",    "comms": "sharded",    "adam_betas": [0.5,  0.95], "wd_mul": 150.},
            "bigram_embed":   {"optim": "adam",    "comms": "sharded_sparse", "adam_betas": [0.75, 0.95], "lr_mul": 75.,  "wd_mul": 5.0},
            ...
```

A non-exhaustive ledger (constant → last meaningfully tuned → what changed since):

| Constant | Value | Last tuned | Shifted since by |
|---|---|---|---|
| `cooldown_frac` | 0.60 (`# TODO - Confirm.`) | ~#72 era | MUDD, XSA, sign-trick, paired-QK Muon |
| normuon lr / wd | 0.023 / 1.2 | #48/#50 | NorMuon axis change, per-pair QK (#80) |
| Muon momentum warmup/cooldown | 300 / 50 steps, 0.85↔0.95 | #9-era shape, endpoints later | total steps fell ~25%; batch schedule |
| Adam betas per class | (0.5–0.9, 0.95–0.99) | #57 | bigram table + sign trick added |
| lr_muls (VE/bigram 75, scalars 5, smear 0.01) | — | #52/#62-era | VE layout retune (#70), sign trick (#83) |
| stage lr_muls | 1.52 / 1.73 (exponents 0.6/0.5) | #46 | seq-len schedule, MTP changes |
| softcap (A,B,C) = (23, 5, 7.5) | — | #54 | FP8 scale retune (#51) predates; CE kernel rewrites |
| FP8 scales (100, 1.6, 0.75)/448 | — | #51 | untie schedule (#53), logits stats drift |
| attn_scale 0.1 (+YaRN log-corrections) | — | #20-era | paired heads, key offset, XSA |
| V/O init `0.5·d^-0.5` uniform | — | #64 | MUDD value mixing (#81) |
| MUDD lr_mul 0.25 / `_mudd_scale` 0.1 / mudd_dim 64 | — | #81 (initial) | XSA (#82), sign trick (#83) |
| `bigram_dim` 192, vocab ×15, sign rows 8192 | — | #62/#83 | (fresh, but ×15 and 192 were single-sweep choices) |
| momentum_min/max (0.85, 0.95) | — | early-2025 | everything |
| Polar Express safety 2e-2, NorMuon β₂ 0.9 | — | #38/#41 | per-pair chunking (#80) |

History of "just retune it" records: #2 (LR), #18 (one constant), #40, #42, #48,
#51, #64, #70, #72, #78 — roughly one in five records is primarily a retune, and
several followed within 2–4 records of a structural change. Four structural changes
have landed since the last tuning-flavored record (#78, March).

## The idea

Run a *structured*, budgeted sweep — not a blind grid:

1. **Sensitivity screen (1 seed per cell, ~25 cells).** Perturb each constant from
   the table above ±(10–30)% one-at-a-time at the current step count. Rank by
   |Δloss|/Δ. The screen costs ~25 × 90 s of compute ≈ an evening on one node.
2. **Joint refinement on the top 4–6.** Coordinate descent (the speedrun's
   historical workhorse) or a small CMA-ES/Bayesian loop on the sensitive subset,
   3 seeds per candidate, ~30–50 runs.
3. **Cash & buffer.** Convert mean-loss surplus into a step cut, keeping the
   0.001–0.002 buffer.
4. **Institutionalize:** keep the screen as a script; re-run after every structural
   record (this is what makes it *renewable* — the next architecture record
   re-detunes some neighborhood, and whoever runs the screen first collects).

Specific high-prior cells, from the ledger and recent structural changes:

- `cooldown_frac` 0.60 vs 0.55 vs 0.65 (the literal TODO) — pairs with doc 02.
- Muon momentum endpoints + warmup length: 300 steps was tuned when total ≈ 1770+;
  at 1385 it is 22% of the run.
- `mlp c_proj` 2× per-matrix LR (line 507): tuned at #48 *before* per-pair QK
  orthogonalization changed relative update scales (#80).
- FP8 scales + softcap constants: logit statistics shifted with MUDD/XSA/sign-trick;
  the asymmetric-rescale record (#54) showed this family carries ~0.002-class wins.
- `bigram` lr_mul 75 / betas (0.75, 0.95) / wd_mul 5: set for the *pre-sign-trick*
  collision regime; the sign trick changed effective row utilization (#83's PR notes
  collision behavior changed qualitatively).
- NorMuon β₂ under per-pair chunks: row-statistics granularity changed at #80; 0.9
  was chosen at #41/#42 granularity.
- Warm-start check on `num_extension_iterations=10` and `ws_post_yarn_ext=20`
  (overlaps doc 11/16 — coordinate).

## Why it should work

Co-tuning decay is the most empirically reliable phenomenon in this repo (doc 00 §9,
doc 07's pattern list, doc 08 §5 names this as "low effort, proven renewable"). The
current gap since the last coordinated pass is the longest of 2026.

## Implementation sketch

- A sweep driver script: env-var or argv overrides for each constant (most already
  live in one of three dicts/tables — `param_table`, `TRAINING_STAGES`,
  `Hyperparameters`; thread overrides via `os.environ` reads next to
  `DATA_PATH`'s existing pattern, line 1671), auto-logging means/σ per cell.
- Use ~3.5-minute dev runs? No — **full-length runs only** (90 s each!): the regime
  dependence that motivates the sweep also invalidates short-run proxies; at 90 s a
  full run *is* the cheap proxy. (This is the unique luxury of this speedrun —
  exploit it.)
- Track every cell in a shared CSV; negative results are the community's map.

## Cost analysis

~60–80 full runs ≈ 2–3 node-hours total for screen+refine. The cheapest
expected-positive idea in this folder per unit of compute.

## Cheap validation plan

It *is* the validation plan. Guardrails: 1-seed screening only ranks; nothing under
0.002 advances without 3 seeds; final claim follows the p<0.01 protocol; never tune
on the validation set beyond the final-loss readout that defines the benchmark
(standard practice here — but resist per-cell val_loss_every spam, it invites
p-hacking; track-3's rules forbid exactly that pattern).

## Failure modes & mitigations

- **Local-optimum trap:** coordinate descent inherits the current basin — accept;
  basin-hopping is what the other 21 docs are for.
- **Noise-chasing:** σ ≈ 0.0013 swallows most 1-seed deltas; the screen only *ranks*,
  refinement re-measures.
- **Stale sweep after the next record lands:** that's the feature — re-run it.

## References

- Records #2, #18, #40, #42, #48, #51, #54, #64, #70, #72, #78 (the retune lineage)
- Analysis docs: 00 §9, 07 "reading the history quantitatively", 08 §5
- Track-3 rules §5 (val-spam/p-hacking guardrails worth importing)
