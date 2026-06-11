# 02 — Split Cooldown Fractions and a Better LR Shape

**Category:** Optimizer / schedules · **Lever:** A · **Expected gain:** 0.5–1.5 s ·
**Effort:** Low · **Risk:** Low–Medium (touches everything)

**One-line:** The single global `cooldown_frac=0.60` is marked `# TODO - Confirm.` in
the source; track 3 found that Adam-class and Muon-class parameters want *very
different* cooldown lengths (0.4 vs 0.8), and that a power-law tail beats linear.

---

## Current state

One LR schedule rules every parameter: per-stage multiplier, then a single linear
cooldown to a 0.15 floor over the last 60% of scheduled steps:

```1751:1759:train_gpt.py
    def get_lr(self, step: int) -> float:
        # learning rate schedule: tied to batch size schedule, with cooldown at the end
        stage, _ = self.lookup(step)
        lr = stage.lr_mul
        cd_start = int(self.scheduled_iterations * (1 - self.cooldown_frac))
        if step >= cd_start:
            t = min(1.0, (step - cd_start) / (self.scheduled_iterations - cd_start))
            lr = lr * (1 - t) + 0.15 * t
        return lr
```

And the literal invitation:

```1774:1776:train_gpt.py
# TODO - Confirm.
training_schedule = TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations, cooldown_frac=0.60)
#training_schedule = TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations, cooldown_frac=0.55)
```

Every parameter class — Muon banks, embeddings (lr_mul up to 75×), gates, scalars —
shares this one shape, scaled only by static `lr_mul`s in the `param_table`
(line 1809).

## The idea

Three independent upgrades, in order of confidence:

1. **Split cooldown fraction by optimizer class.** Give NorMuon (matrix) params and
   Adam (embedding/gate/scalar) params separate `cooldown_frac` values. Track-3 result
   #24 (PR 292) found `aux(Adam)=0.4, matrix(Muon)=0.8` beat a shared value — Adam
   params (sparse, noisy, high-lr_mul embedding tables) benefit from staying hot
   longer and then cooling fast; matrices want a long gentle descent.
2. **Power-law tail instead of linear.** Track-3's frontier runs replaced linear
   cooldown with `lr(t) = min(lr_flat, c·(T_end − t)^1.2)` ("PowerCool", PR 287, also
   adopted by results #20, #25, #30, #34). A power law spends more time at moderate LR
   and dives harder at the very end — empirically worth ~1–2% of steps there. The floor
   (0.15) stays: clamp the power law at the floor.
3. **Per-class floors.** The 0.15 floor was tuned globally (#72). Embedding-type params
   with 75× lr_mul may want a *lower* relative floor (their absolute late-run step is
   enormous), while bank matrices may want a higher one. Three floats:
   {banks, embeds/head, gates/scalars}.

## Why it should work

- The cooldown fraction is among the most empirically productive constants in speedrun
  history (0.45 → #26, 0.55 → later tunes, 0.60 → current, each worth real seconds),
  and it has never been *split by parameter class* on track 1 despite the param_table
  already splitting everything else (betas, lr_mul, wd_mul, comms, cadence).
- Track 3 evidence is direct and recent (May 2026), on the same data and loss target.
- Mechanistic story: the model's embedding-like parameters see sparse, heavy-tailed
  gradients (each vocab row updated rarely) — their effective per-row step count is
  ~100× lower than the matrices', so they are effectively "earlier in training" at any
  wall-clock point and want the schedule shifted right. The matrices, orthogonalized
  and dense, are the ones that need the long taper.

## Implementation sketch

- `TrainingSchedule.get_lr(step)` → `get_lr(step, kind)` where
  `kind ∈ {"normuon", "adam_embed", "adam_small"}`; store
  `cooldown_frac: dict[str, float]` and `floor: dict[str, float]`.
- `TrainingManager.step_optimizers` (line 1913) already loops over `param_cfgs` setting
  `p_cfg.lr = p_cfg.initial_lr * step_lr` — look up the class from `p_cfg.optim` (and
  label for the embed split) and apply the right schedule. Zero new tensors, zero
  recompiles (LR is already a 0-D CPU tensor downstream).
- Power law: replace the linear interpolation with
  `lr = max(floor, min(stage.lr_mul, c · (T − step)**1.2))` where `c` is set so the
  curve passes through `stage.lr_mul` at the desired cooldown start. One constant per
  class.
- Keep weight-decay tying semantics: cautious WD scales with `lr` (Muon) and `lr²`
  (Adam) — these inherit the split automatically since they read `p_cfg.lr`. This is a
  feature: the split also splits the regularization schedule, which is what track 3
  observed to matter.

~25 lines total. No interaction with `torch.compile`.

## Cost analysis

Zero per-step cost. The only cost is search: 3 new scalars (two cooldown fracs + power
exponent) × short tuning runs.

## Cheap validation plan

1. Grid over `(cd_adam, cd_muon) ∈ {0.4, 0.5, 0.6} × {0.6, 0.7, 0.8}` at current step
   count, 1 seed each (9 runs, ~12 min each on 8×H100): look for a ≥0.002 mean
   improvement region, then 3 seeds on the argmax.
2. Add power-law tail on the winner with exponent ∈ {1.0 (=linear), 1.2, 1.5}.
3. Cash into steps; re-confirm with 3+ seeds and the p<0.01 protocol.
4. Run jointly with doc-22's momentum-cooldown retune (the Muon momentum cooldown over
   the last 50 steps overlaps this region and was tuned under the old shape).

## Failure modes & mitigations

- **Everything is downstream of LR.** Stage lr_muls (`1.0/1.52/1.73`), MTP anneal
  endpoints, and the split-step (untie at 2/3) were all tuned under the current shape.
  Expect the first grid to be noisy; judge regions, not points.
- **The extension steps** (10 steps at "final lr" — which is the floor) implicitly
  assume the floor value; if floors change per class, re-check that the extension still
  helps (doc 14 discusses making the extension phase smarter).
- **Power law can underperform at this short horizon** if the flat phase becomes too
  short; constrain cooldown start to ≥ step 400 so stage-1 dynamics are untouched.

## References

- Track-3 results #24 (split cooldown), #20/#25/#30/#34 (power-law cooldown)
- Records #19 (LR floor 0.1), #26 (cooldown 0.45), #72 (floor 0.15)
- Hägele et al., arXiv:2405.18392 (warmup-stable-decay shapes)
- Analysis docs: 05 §3, 08 §5
