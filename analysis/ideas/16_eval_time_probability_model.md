# 16 — Eval-Time Probability-Model Upgrades

**Category:** Evaluation / rules-frontier · **Lever:** A (free) · **Expected gain:**
1–6 s · **Effort:** Low–Medium · **Risk:** **High on rules interpretation, low
technically**

**One-line:** The target is defined as "a valid probability model assigning ≥
e^(−3.28·10485760) to the val tokens", final validation runs outside the timed region,
and the precedent set (#33/#35: eval windows ≠ train windows; TTT rejection: "no
untimed *backward* passes") leaves a measurable amount of free probability on the
table — config ensembles, EMA-weight evaluation, and calibration.

---

## Current state — what is actually timed and allowed

The clock stops *before* the final validation and the reported `train_time` excludes
it (`train_gpt.py` lines 2097–2119: `training_time_ms` accumulates, val runs, print,
clock restarts). The rules' own definition (README "Comment on the target metric"):

> the goal of the speedrun is to obtain a probability model of language which assigns
> a probability of at least `math.exp(-3.28 * 10485760)` to the first 10,485,760
> tokens of the FineWeb valset. Hence, e.g., we allow evaluation at any sequence
> length, so long as we still have a valid probability model.

Already-accepted eval-time divergences from training: extended long windows + extra
YaRN (#33, #35, every record since), different batch size, no FP8 path at eval, no
fused kernel at eval. Explicitly rejected: test-time training (#PR 205) — "while
technically a valid probability model, we are not allowing untimed backward passes."

So the boundary as currently drawn: **untimed forward passes in eval configuration =
fine; untimed backward passes = not fine.**

## The idea

Four proposals, ordered by likely acceptability:

1. **Val-config sweep (clearly inside precedent).** The eval configuration has
   exactly one tuned knob today (`ws_post_yarn_ext = 20`). Retroactively sweep, on
   finished checkpoints: short-window extension (doc 11 item 1), long ext ∈ {18, 20,
   24}, YaRN α/β at the final application, attn_scale correction, eval `max_len`
   semantics. Zero training changes; any gain cashes as step cuts. This is
   "more of #33/#35" and uncontroversial.
2. **EMA-weights evaluation (doc 05's variant 1).** Evaluating a tail-average of the
   training trajectory is "a different final model", not extra eval compute at all —
   by the time validation runs, the weights are just weights. Needs the (timed,
   ~0.1 ms/step) EMA maintenance; no rules exposure beyond any other training change.
   Listed here because its *justification* is eval-side: it changes only which point
   of the trajectory becomes "the model".
3. **Two-config ensemble (the frontier case).** Define the model as the *mixture*
   p = ½·p(window=13-config) + ½·p(window=20-config) — or final-weights ⊕
   EMA-weights. A mixture of two valid probability models is a valid probability
   model; mixtures strictly help when the components err differently (Jensen: mixture
   log-loss ≤ mixture of log-losses... the inequality direction needs the components
   to disagree usefully — empirically, config ensembles on LMs reliably gain
   0.005–0.02 nats). Cost: 2× *untimed* forward passes at eval. Under the stated
   metric definition and the forward-only precedent, this is legal-as-written. It is
   also obviously against the spirit for some readers — hence: **propose it in a
   discussion first**, with the measurement in hand. Even a "no" sharpens the rules
   (and the measurement quantifies exactly how much the current record could buy if
   the answer were yes; expect 0.003–0.010 nats ≈ 50–150 steps ≈ 3–9 s — large).
4. **Output calibration learned during timed training (safe cousin of 3).** A single
   temperature/affine on logits (2 scalars) fitted on *training* batches during the
   last ~20 timed steps (closed-form or a few Adam steps on the scalars only —
   timed, costing ~nothing), applied at eval. No untimed learning, no ensemble;
   bounded upside (~0.001–0.003 — CE is sensitive to calibration drift after
   cooldown, and the softcap constants were tuned mid-history at #54 under a
   different terminal LR/momentum regime).

## Why it should work

- (1): every previous loosening of the train/eval symmetry paid (#33, #35, the
  val-only YaRN application, bf16-at-eval). The eval config has *one* tuned constant
  against ~10 training-side schedule constants — it is the least-swept surface in the
  repo per unit of legality-clarity.
- (2)+(3): the val-loss buffer requirement (keep mean ~0.0015 under 3.28) makes
  *variance reduction* worth almost as much as mean improvement; both EMA-eval and
  ensembling cut run-to-run σ mechanically.
- (4): the softcap 23·σ((z+5)/7.5) bakes in a fixed output entropy profile; terminal
  calibration is the 2-parameter correction the schedule can't express, and it's
  free-as-in-timed-but-negligible.

## Implementation sketch

- (1): a standalone script loading `save_checkpoint=True` outputs, re-running the val
  loop (lines 2104–2114) under config grids. No training code touched.
- (2): see doc 05.
- (3): run the val loop twice with different `ForwardScheduleConfig`/weights;
  `p_mix = logsumexp(log_p1 − log2, log_p2 − log2)` per token — work in
  log-space on the per-token CE values already produced (loss_per_token at line
  1480); 5 extra lines in the val loop plus the second pass.
- (4): after the last training step, one closed-form pass: collect (logit_true,
  lse) stats on ~2 training batches, fit temperature by Newton on the scalar CE
  objective (3 iterations), fold into the softcap constants at eval. ~40 lines, all
  timed (≈ 2 extra forward passes ≈ 160 ms — must beat that in loss, i.e. ≥ ~0.0002;
  plausible).

## Cost analysis

All variants: zero or near-zero timed cost; (3) doubles untimed val time (~seconds).
Engineering is trivial. The entire cost is social/rules risk for (3).

## Cheap validation plan

1. (1) today, on existing checkpoints — an afternoon, possibly a free record.
2. (4) offline first: fit temperature on training batches, evaluate on val — if the
   gain is <0.001, drop it before writing the timed-path code.
3. (3) measured offline on two existing checkpoints (different seeds work too — a
   2-seed weight-ensemble is *also* a probability model, though it doubly stretches
   the spirit); take the number to a GitHub discussion with the TTT precedent cited
   and let the community draw the line.
4. (2) follows doc 05's plan.

## Failure modes & mitigations

- **Rules rejection of (3):** likely outcome ~50%; the discussion-first approach
  converts a rejected PR into a clarified rule at zero reputational cost. (1)/(2)/(4)
  are unaffected by that outcome.
- **(4) overfits the last batches' distribution:** fit on ≥2 full batches (≈800k
  tokens) — temperature has 1 dof; overfitting is implausible, but verify the gain on
  *train-held-out* shards before trusting val.
- **(1) finds nothing:** possible — `ws_post_yarn_ext=20` may already be optimal; the
  sweep is cheap enough to be worth the certainty either way.
- **Validation-loop memory:** the eval path materializes full fp32 logits per
  sub-batch (line 1477–1480; ~26+53 GB transient at 262k local tokens) — already near
  peak; ensemble variants should reuse the per-token-loss pathway, not hold two logit
  tensors (work sequentially, store only per-token log-probs: 262k × 4 B = 1 MB).

## References

- README "Comment on the target metric"; records #33, #35; PR #205 (TTT rejection
  wording); record #54 (softcap constants)
- Analysis docs: 04 §4 (val-window history), 05 §6 ("free at eval"), 08 §5
- Ensembles/calibration: Guo et al. arXiv:1706.04599 (temperature scaling);
  checkpoint-ensemble lore (Izmailov et al. SWA, arXiv:1803.05407)
