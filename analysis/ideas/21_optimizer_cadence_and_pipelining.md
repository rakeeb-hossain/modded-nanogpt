# 21 — Optimizer Cadence and Update Pipelining

**Category:** Systems/optimizer hybrid · **Lever:** B (+A) · **Expected gain:**
0.3–1 s · **Effort:** Medium · **Risk:** Medium (stale-weight semantics)

**One-line:** "Adam every other step" (#39) proved that update cadence is a tunable —
the idea generalizes in three directions: rarer embedding updates late in training,
splitting the Muon banks across alternating steps, and pipelining bank updates into
the next step's forward.

---

## Current state

- Adam-class params update on odd steps only, with gradients accumulated across the
  pair (`_is_adam_step`, line 1887; grads not cleared on even steps, line 813–816).
  Muon banks update every step.
- The whole optimizer (reduce_scatter → update math → all_gather) runs strictly
  between `loss.backward()` and the next step's forward (line 2130–2137); the banks
  process last in `work_order` to overlap their comms with small-param math, but the
  *final gathers* still gate the next forward.
- Per-step optimizer-side cost: a few ms (PE math + comms tails), paid 1385 times.

## The idea

1. **Cadence schedule for Adam params.** #39's "every 2nd step" was a single global
   choice. Late in training, embedding-type gradients get sparser *relative to
   curvature needs* (LR is at the floor; rows move tiny amounts) — every-3rd or
   every-4th step in the final third halves the remaining Adam comms+math cost
   during the most expensive steps (82 ms each). The gradient-accumulation semantics
   already exist; the schedule hook is one predicate change
   (`step % k == k-1` with k from the stage table). Conversely, *every* step in the
   first ~100 steps may help loss (embeddings learn fastest early — the current 2×
   accumulation was tuned at a mid-2025 regime); the cadence becomes one more
   scheduled quantity.
2. **Alternating bank updates (flagged ML change).** Update `qk_bank` and
   `vo_bank+mlp_bank` on alternating steps with momentum-accumulated gradients
   (Muon's momentum buffer *is* the accumulator — skipping a step means the next
   update consumes a 2-step momentum, which Nesterov handles gracefully). Halves PE
   math + bank comms per step. This trades update freshness for time exactly like
   #39 did, on the other optimizer family. Risk: Muon updates matter more per-step
   than Adam's (they carry the loss); test cheaply before investing.
3. **Pipelined bank updates ("one-step-stale banks", flagged ML change).** Launch
   bank reduce_scatters as today, but *defer the PE+update+gather to overlap with the
   next step's forward*, double-buffering the bank weights: forward for step t+1
   reads the *pre-update* banks for layers whose gather hasn't landed (or all layers
   — clean one-step-delay semantics, like async SGD with staleness 1). The forward
   never waits on the optimizer; the optimizer's compute hides entirely under the
   next forward's matmuls (different SM-resource profiles — PE is small-matmul-bound,
   forward is big-matmul/TC-bound; they coexist well with a CTAs cap, doc 18).
   Delayed updates of staleness 1 are a known-benign perturbation at small LR (and
   the momentum warmup phase keeps early LR-equivalents modest); but it *is* an ML
   change requiring the seed protocol.
4. **Asymmetric variant of 3 (safer):** pipeline only the *gathers* (doc 18 item 3)
   and the *NorMuon/PE math for layers ≥ 4*, waiting only on layers 0–3 before the
   forward. Bounded staleness, most of the overlap.

## Why it should work

- #39 + #56 + #61 (cadence, compiled Adam, unified ordering) are all prior art that
  cadence/scheduling of the *optimizer itself* is a record vein; the remaining
  serial region (bank update tail → next forward) is visible in any trace today.
- The asymmetry argument for (1) is the mirror image of the one that justified #39
  originally — and the regime has since shifted twice (batch schedule, 1385 steps),
  so the optimal k has plausibly moved.
- (3) is the standard trick from large-scale pipelined training (overlapped
  optimizers in ZeRO/FSDP stacks; "optimizer in backward" patterns) that simply has
  not been tried here because the step loop is so clean.

## Implementation sketch

- (1): `do_adam` becomes `do_adam(step, stage)` driven by the stage table; ensure
  the split-step (line 1734: forced odd) and the warmup's sampled steps cover the new
  cadence patterns (warmup samples need a step where each cadence value fires —
  extend `warmup_steps` accordingly).
- (2): partition `work_order`'s bank tail by step parity; momentum semantics need no
  change (skipped step ⇒ no lerp; next step's lerp sees the 2-step gradient — decide
  between "accumulate grads like Adam does" vs "lerp twice"; the former is one
  `if` in `_launch_reduce` reuse).
- (3): restructure `step_optimizers` into `launch_bank_updates()` (called after
  backward) + `finish_bank_updates()` (called *after* the next `loss.backward()`
  starts? No — after the next forward *launches*; in practice: call finish at the
  *top* of the next iteration before `backward`, since grads for banks aren't needed
  until backward's end). Double-buffer: banks are nn.Parameters consumed inside the
  compiled graph — swapping buffers under a compiled graph needs the update to write
  in-place into the live parameter *after* the forward has consumed it… with
  fullgraph the forward is one launch-burst: enqueue update kernels on a
  lower-priority side stream after recording an event post-forward-launch. This is
  stream choreography, not new math — but it is the fiddly part; prototype on a
  2-layer toy first.
- All variants keep the comms volume identical — only *when* things run changes.

## Cost analysis

- (1): saves ~0.5–1 ms on ~2/3 of late steps (Adam math + reduce/gather for
  embed/head/VEs/bigram are the dominant Adam-side costs) ≈ 0.3–0.5 s, plus possible
  small loss effect either direction.
- (2): saves ~1–2 ms/step of PE+comms ≈ 1.5–3 s gross — the big prize, gated
  entirely on the loss test.
- (3)/(4): hides the bank-update tail (~1–2 ms/step) ≈ 1.5–3 s gross, ML-risk
  smaller than (2) (staleness vs skipped updates).
- Engineering: (1) trivial; (2) small; (3) the hard one (~150 lines + stream
  discipline).

## Cheap validation plan

1. (1): 3 seeds with k=3 in stage 3 only; check both loss and step-time deltas.
2. (2): 3 seeds at unchanged step count — if mean loss degrades >0.003, kill it; if
   ≤0.001, the time win likely nets positive: cash and re-verify.
3. (4) before (3): pipeline gathers + late-layer math only; bitwise-unchanged
   *semantics* variant first (wait before first use), then measure.
4. Trace each variant: confirm the optimizer tail actually left the critical path
   (the win is structural, visible as removed serial time, not guessed).

## Failure modes & mitigations

- **Warmup/compile coverage** for new cadences — extend the warmup step set; cheap.
- **(2)'s loss cost**: Muon updates are the engine of this run's sample efficiency;
  halving their freshness may cost more than 0.003 — hence the kill-fast gate.
- **(3)'s stream hazards**: a forward reading half-updated banks ⇒ silent corruption;
  guard with event asserts in a debug mode and bitwise A/B for the
  staleness-0 configuration before enabling staleness-1.
- **Interaction with EMA/RRE (docs 04/05)**: stale or skipped updates change the
  tail trajectory those methods consume — re-run their offline fits if combined.

## References

- Records #39 (Adam cadence), #56 (compiled Adam), #61 (work_order architecture),
  #24 (sharded optimizer)
- WR retrospective "Heterogenous Batch Sizes" (the cadence-as-batch-size framing)
- Analysis docs: 03 §7, 06 §4
