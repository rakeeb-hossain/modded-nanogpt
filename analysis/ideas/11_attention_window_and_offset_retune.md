# 11 — Window Pattern, Key-Offset Extensions, and Per-Layer Window Retune

**Category:** Attention · **Lever:** A+C · **Expected gain:** 0.3–1.5 s · **Effort:**
Low–Medium · **Risk:** Low

**One-line:** The window machinery has been retuned profitably about once a quarter
(#13 → #20 → #29 → #31 → #33 → #35 → #72); the current pattern still has untested
degrees of freedom — long-layer placement, a third window class, offset variants, and
val-time short-window extension.

---

## Current state

```1339:1341:train_gpt.py
        bm_sizes = [ws_short, ws_short, ws_short, ws_long, ws_short, ws_short, None, ws_short, ws_short, ws_short, ws_long]
        assert len(bm_sizes) == self.num_layers
        key_offset = [b==ws_long for b in bm_sizes] # apply partial key offset to long windows
```

- Two window classes: short {1,3,5,6 blocks} / long {3,7,11,13 blocks} over the
  stages; long layers at {3, 10}; key offset only on long layers; at validation, long
  windows extend to 20 blocks (2560) with one more YaRN application (`ws_post_yarn_ext`,
  line 1724), shorts stay at 6.
- Paired-head layers {0,2,5,9} effectively halve their per-stream window.
- The WR retrospective notes long windows "primarily attend to the stationary
  dimensions" and showed "much more flexibility with window extensions".

## The idea

A basket of cheap, independently-testable window/offset experiments:

1. **Val-time short-window extension.** Longs go 13→20 blocks at val; shorts stay
   at 6. The same YaRN machinery supports extending shorts (e.g. 6→9). Free loss if it
   helps; one constant + one `yarn.apply` call. (The asymmetry today is a choice, not
   a finding published anywhere in the records.)
2. **A third window class ("medium").** Give 2–3 of the eight short layers a medium
   window (e.g. 2× short). FA3 takes `window_size` per call — per-layer sizes are free.
   Motivation: with stacked 128-token windows, reach grows by 128/layer; a medium tier
   at layers ~{4, 8} smooths the reach profile where the long layers are far apart.
3. **Long-layer placement sweep.** {3, 10} was inherited from the 12-layer era and
   survived multiple architecture changes (layer deletion at 6, paired heads, MUDD)
   without a re-sweep being recorded. Try {2, 10}, {3, 9}, {4, 10}, {3, 7, 10}-with-
   smaller-long, etc. Each variant is a one-line change to `bm_sizes`.
4. **Key-offset extensions** (cheap variants of #49):
   - offset on **medium/short layers** with offset distance 1 (cost: zero — it's a
     slice-shift; #49 found "every layer" best for loss but kept it long-only for
     cost:speed reasons that may no longer bind);
   - **offset distance 2** on one long layer (two-token-back induction: matches
     "skip-bigram" patterns; trivially expressible: shift stationary key dims by 2);
   - **value offset** on long layers (PR #169's discussion flagged "I'd shift v too";
     the splicing concern applies to K, not V — a 1-token V shift composes with key
     offset to retrieve the token *after* the match, which is literally the induction
     target).
5. **Window-schedule shape:** the medium-track record #8 used a *cubic* window growth
   schedule; track 1 uses stage-constant jumps. A smooth (per-~50-steps) window ramp
   with YaRN at each change is now cheap since YaRN re-fit is a buffer rewrite
   (line 1030). Smoother growth = less transition shock = the scalar-freezing
   workaround (#52) becomes less load-bearing.

## Why it should work

- This exact family has yielded ~6 records, and its tunables were last *jointly* swept
  before MUDD/XSA/paired-Muon changed the model. The co-tuning principle (doc 00 §9)
  says stale joint-optima leak loss.
- (1) follows the precise precedent of #33/#35 (val-window extension records), on the
  remaining 8/10 layers nobody extended.
- (4)'s offset-everywhere variant was *measured better for loss* by the #49 author and
  rejected only on cost grounds — but the cost of a key-shift is a tensor slice, near
  zero in the current FA3 path; the actual cost driver was window growth, not the
  shift. Re-evaluating that trade at today's step prices is low-hanging.

## Implementation sketch

- (1): add `ws_short_post_yarn_ext` to `TrainingSchedule` (line 1718); in
  `apply_final_ws_ext` (line 1876) extend shorts too with a `yarn.apply(old_short,
  new_short)` — note shorts and longs share one `Yarn` module per (paired, non-paired)
  class; YaRN re-fit is per-module, so extending shorts re-rotates longs' tables too —
  check the interpolation-weight math handles two sequential applies (it did for the
  long extension; symmetric reasoning applies, but verify numerically).
- (2)/(3): edit `bm_sizes` construction; thread a third size through
  `ForwardScheduleConfig` (line 1144) and the stage table (line 1762).
- (4): generalize line 1093's shift to `k[:, d:, :, half:] = k[:, :-d, :, half:]` and
  the layer mask; value offset is the same pattern on `v`.
- (5): make `advance_schedule` (line 1894) interpolate window sizes every K steps;
  guard: each distinct `bm_size` int is a new FA3 launch config but *not* a new
  compiled graph (it's passed as a Python int into the FA3 call inside the compiled
  region — confirm no recompile; if it recompiles, quantize the ramp to ~6 values and
  add them to warmup).

## Cost analysis

- (1) zero training cost; (3)(4) zero; (2) slightly more attention FLOPs on promoted
  layers (medium windows), bounded and measurable; (5) zero per-step, more warmup.
- All changes are a few lines each; the cost is experiment count.

## Cheap validation plan

1. (1) is *retroactively* testable on a finished checkpoint: load final weights, run
   validation with short-ext ∈ {6, 8, 10}; no training. Do this first — it's an
   afternoon and could be a free ~0.5–1 s record by itself (cash as step cut).
2. (4) value-offset and offset-distance variants: 3 seeds each at 1385 steps.
3. (3) placement sweep at 1-seed screening resolution (differences here are usually
   > 0.003 when real), 3 seeds on the winner.
4. (2)/(5) last — they interact with the stage table; run after doc-14's schedule
   experiments settle.

## Failure modes & mitigations

- The pattern is *heavily* pre-tuned; most variants will be null. The plan front-loads
  the two cells with either zero cost ((1), retroactive) or a known
  positive-loss-signal precedent ((4), from PR #169's own ablation note).
- YaRN double-extension math on shared modules — validate the rotary tables against a
  from-scratch construction for the target window before trusting any val number.
- Smooth window ramps churn FA3's internal scheduling (different `window_size` per
  call may select different kernel configs and could even slow some shapes) — bench a
  few sizes in isolation first.

## References

- Records #13, #16, #20, #29, #31, #33, #35, #49, #72; medium-track #8 (cubic window
  schedule); PR #169 discussion (offset-everywhere loss finding, v-shift note)
- WR retrospective ("Dynamic Attention Window" section: stationary-dim observation)
- Analysis docs: 04 §§3–5, 04 §8
