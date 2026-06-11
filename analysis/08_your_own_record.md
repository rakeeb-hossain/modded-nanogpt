# 08 — Writing Your Own World Record: The Playbook

You've now seen every technique in the repo. This document is the practical guide: how to
run experiments, how to validate a record, where the remaining headroom plausibly is, and
how past contributors actually found theirs.

---

## 1. Operational basics

### Running the current record

```bash
pip install -r requirements.txt
python data/cached_fineweb10B.py 9   # first 900M training tokens — plenty
./run.sh                              # = torchrun --standalone --nproc_per_node=8 train_gpt.py
```

- First run pays ~7 minutes of `torch.compile` warmup (cached afterwards).
- Official timings use 8×H100 (PrimeIntellect nodes for validation runs). For development,
  any 8-GPU H100 node works; `run.sh` with a different `--nproc_per_node` works for fewer
  GPUs (gradient accumulation keeps the math identical, but timing won't be comparable).
- Logs land in `logs/<run_id>.txt` and include the full source, environment info, per-step
  times, and val losses. The Docker path in the README standardizes CUDA/NCCL for timing.

### The numbers that matter

At the end of a run you get `val_loss` and `train_time_ms`. A record claim needs:
1. **Mean val loss ≤ 3.28 at p < 0.01** across enough runs (see §3).
2. **Faster wall-clock than the prior record on the same hardware** — always re-baseline
   the current record on *your* node; node-to-node variance is real.

### Development hygiene

- **Cheap experiments first.** Most ML-side ideas show their effect at reduced step counts.
  A common pattern: test at ~the current step count but judge by *val loss delta*, then
  decide how many steps the improvement buys (the README rule: a loss improvement must beat
  "just training less" at equivalent loss).
- **Change one thing.** The system is co-tuned (doc 00 §9); your change probably disturbs a
  neighbor's optimum. The strongest records pair an idea with a retune of what it disturbed
  (#40, #48, #51 all did this explicitly).
- **Mind the seeds.** Run-to-run val loss std is roughly ~0.001–0.002. A single run showing
  −0.001 is *noise*. Get 3+ runs before believing anything small.

## 2. The two record archetypes (and how to pick)

### Archetype A: the ML record (improves loss-per-step or work-per-step)

Your improvement shows up as: same steps → lower loss, which you cash in as fewer steps.
Process:
1. Implement the idea with everything else fixed.
2. Run N seeds at the current step count; compare mean val loss to the baseline's.
3. If better by ≥ ~0.002: reduce `num_scheduled_iterations` until mean loss is just under
   3.28 (keeping the customary 0.001–0.002 buffer), and verify total time beats the record.
4. Watch for schedule interactions — fewer steps moves every schedule boundary (they're
   fractions of the total), so an idea that helps at 1375 steps must still help when the
   run shrinks.

### Archetype B: the systems record (improves time-per-step)

Pure-systems records are *exempt from the statistics requirement* if the math is provably
unchanged — bitwise-identical or formally equivalent computation. Process:
1. Profile (see §4) and find a bubble or a memory-bound op.
2. Fix it; verify per-step time drops across the whole run (some costs only appear at the
   stage-2/3 batch sizes!).
3. Verify loss trajectory is unchanged (a handful of steps with matching losses, or exact
   determinism if you can claim it).

If your change is "systems-flavored but changes the math" (precision changes, kernel
reorderings that alter floating-point summation order materially, etc.), treat it as
Archetype A for validation purposes.

## 3. Statistical validation, concretely

The community's standard (introduced with record #18; example code in
`records/track_1_short/2025-01-04_SoftCap/`): treat your runs' final val losses as samples,
and test H₀: "true mean > 3.28" with a one-sided t-test:

```python
import scipy.stats as stats
import numpy as np

losses = np.array([3.2782, 3.2791, 3.2775, 3.2786, ...])  # your runs
t, p = stats.ttest_1samp(losses, 3.28, alternative="less")
print(f"mean={losses.mean():.4f}, p={p:.4g}")   # need p < 0.01
```

Practical implication: the further your mean is below 3.28, the fewer runs you need. At
std ≈ 0.0015: a mean of 3.278 needs ~6–10 runs; a mean of 3.2795 might need dozens. This is
why records deliberately land ~0.001–0.002 under the target — and why "consuming the
buffer" is frowned upon (your successor inherits the variance problem).

## 4. Profiling: the systems prospector's toolkit

Read the "Profiling 101" post linked at record #44 (`blog.underfit.ai/profiling-101-nanogpt`)
— it is the canonical guide for this exact codebase. Core workflow:

1. **Capture a trace** of a few steady-state steps with `torch.profiler` (activities: CPU +
   CUDA) and open it in Perfetto / chrome://tracing.
2. **Look for the three sins:**
   - *Gaps* on the GPU timeline (CPU-bound launches, sync points, data stalls);
   - *Serialized comms* (NCCL kernels not overlapping compute — check the separate stream);
   - *Fat memory-bound kernels* (elementwise ops over big tensors adjacent to matmuls —
     fusion candidates).
3. **Attribute, then attack.** Every kernel in the trace maps to a line of `train_gpt.py`
   or `triton_kernels.py`. The big fixed costs per step today: attention fwd/bwd, the two
   MLP matmul pairs, the LM-head/CE path, Polar Express, and the reduce_scatter/all_gather
   pair. Anything else that shows up large is a bug or an opportunity.

For Triton work: `triton_kernels.py`'s hardcoded block configs were autotuned on H100 —
re-autotuning after *any* shape-affecting change elsewhere is the lowest-effort record
class that exists (#69, #76 were partly this).

## 5. Where the headroom plausibly is

Informed speculation, ordered roughly by (evidence of remaining slack) × (effort):

**Tuning & schedules (low effort, proven renewable)**
- Any constant in `param_table` (betas, lr_mul, wd_mul), the stage boundaries (currently
  uniform thirds — why?), cooldown_frac (0.60), momentum warmup length (300), the LR floor
  (0.15), MTP weight shapes, window schedule, the `(16/8)**0.6` vs `**0.5` LR-scaling
  exponents. Each was tuned under conditions several records old. A coordinated retune
  after any big record almost always finds crumbs.
- The note `# TODO - Confirm.` next to `cooldown_frac=0.60` in the current source is a
  literal invitation.

**Kernels & systems (medium effort, ~half of recent records)**
- Anything still using a generic PyTorch op in the hot loop (search the trace, not the
  code). Examples visible in the source: the smear/gate `torch.cat` patterns, the
  paired-head reshapes, the XSA normalize-project-subtract chain — all elementwise chains
  over (T, 768)+ tensors that could fuse.
- Attention itself: FA3 is called with default behavior; per-layer window/document
  structure might admit a leaner custom path (the `max_num_docs` record, #78, suggests more
  slack of that kind).
- Comms: the work_order is hand-scheduled; an actually-measured schedule (or splitting the
  big banks' gathers more finely against the next forward) may still have bubbles.
- FP8 in more places (attention projections? MLP c_fc?) — the head's recipe (static scales
  + range-bounding nonlinearity) is a template.

**ML ideas (high variance, high glory)**
- The literature-transplant pipeline is alive: NorMuon, Polar Express, MUDD, XSA all went
  paper → record within months. Monitor optimizer and architecture papers; the speedrun is
  the fastest falsification machine in the field. Candidates people discuss: better
  orthogonalization schemes, attention variants with cheaper long-range (e.g. selective or
  compressive KV), more aggressive MTP/auxiliary losses, smarter init beyond #64.
- Regime-dependent reversals (doc 07 pattern #3): every previously-rejected idea deserves a
  retest at 1385 steps. Things rejected at 5000 steps may now win (and vice versa — things
  that barely won then may now be removable, which is *also* a record if it's faster).
- The "free at eval" frontier: anything that improves the *probability model* at validation
  time without (timed) training cost — eval-time window/config changes have won repeatedly
  (#33, #35); the test-time-training attempt (README "notable attempts") was ruled out, but
  legal variants of "spend untimed cleverness at eval" may remain.
- Data-order exploitation within the rules: batch construction is free (BOS alignment, #26;
  seq-len schedule, #72). Curriculum-ish choices about *which* documents fill early batches
  (subject to "don't change the streams") are under-explored.

**Meta-strategy**
- Diff the last ~10 records and read their PR discussions (`gh pr view <n>` on the linked
  PRs) — failed-idea lists are public and save you weeks.
- Small PRs win. The acceptance norms favor focused changes with clean logs over grand
  rewrites (README "discretionary reasons").
- Coordinate: the contributor community is active on X/GitHub; current record-holders
  (@classiclarryd, @varunneal, @ChrisJMcCormick et al.) review PRs quickly.

## 6. A worked plan for your first attempt

A concrete, low-risk first project, start to finish:

1. **Reproduce.** Run the current record 3× on your hardware; record mean/std of val loss
   and time. (You now have the baseline *and* trust in your setup.)
2. **Profile.** One trace at stage 1 and one at stage 3 (batch size changes the picture).
   Make a table of the top-20 kernels by total time. Mark each as
   matmul / attention / comms / elementwise / other.
3. **Pick one** elementwise cluster or visible bubble. Estimate its per-step cost × 1385 —
   if < 0.5 s total, pick a bigger one.
4. **Fix it** (fuse, reorder, re-autotune, or eliminate). Verify identical losses for 50
   steps (systems) or run the seed protocol (ML).
5. **Full runs.** 3+ complete runs: confirm time delta and p < 0.01 (if applicable).
6. **Submit.** PR with logs, following the format of recent accepted PRs (look at #299's
   structure: motivation, method, ablation, timing table, logs attached).

Then, with a record under your belt and the profiler still warm, go after something in §5
with real ambition. The 30× so far was found by people doing exactly this loop — there is
no reason to believe it's the last 30×... but every reason to believe the next factor is
hiding in smaller and stranger places. Go find one.

— *End of series. Back to [00 — Overview](00_overview.md).*
