# 20 — CUDA Graphs and the Launch-Overhead Floor

**Category:** Systems · **Lever:** B · **Expected gain:** 0.3–1 s · **Effort:** High ·
**Risk:** Medium-High (capture complexity vs. NCCL and eager glue)

**One-line:** At 31 ms (stage 1) per step with hundreds of kernels plus eager-mode
optimizer glue, CPU dispatch and launch gaps plausibly account for ~1–3% of the run;
CUDA graphs — applied surgically to the stable sub-regions, not the whole step — can
reclaim most of it without tripping the banned-flags rule.

---

## Current state

- The model fwd+bwd is one `torch.compile(dynamic=False, fullgraph=True)` artifact —
  minimal Python overhead, but inductor still *launches* each kernel individually
  (CUDA-graph wrapping inside inductor is part of `mode="reduce-overhead"`, which the
  code does not use; enabling inductor's cudagraphs via config flags sits in banned
  territory per rule 3's spirit — but *manual* `torch.cuda.CUDAGraph` capture is
  plain PyTorch API, not an inductor/compile flag).
- The optimizer step is a long *eager* choreography: per-param Python loop, compiled
  micro-kernels (`_adam_update_step` per param!), NCCL future waits, sparse-comms CPU
  work (lines 716–817). Stage-1 steps are short (31 ms) — fixed overheads matter most
  exactly where steps are cheapest and most numerous (~460 of them).
- Known CPU-side per-step work: `advance_schedule` (Python, dataclass churn),
  `train_loader.send` (index walking, `torch.cat` of ~doc-count slices, pinned-copy,
  `.to(non_blocking)`), `sparse_index_update` (numpy flatnonzero over 754k mask),
  logging f-strings, `get_forward_args` allocation.

## The idea

1. **Graph-capture the Adam-side update sweep.** The small-param update math is ~15
   compiled micro-kernel launches + waits, identical shapes every Adam step. Capture
   the *post-reduce* compute region (all `_adam_update_step` calls on replicated
   params) into one CUDA graph replayed on odd steps; LR/WD enter as 0-D *GPU* tensors
   updated by a tiny copy before replay (the current 0-D CPU-tensor trick is
   graph-compatible if moved to device — same recompile-avoidance, graph-replayable).
   NCCL ops stay *outside* the graph (their futures gate the replay) — this sidesteps
   the hairiest capture problem entirely.
2. **Graph-capture the NorMuon bank update** (momentum+PE+variance+update for the 3
   chunks): a fixed ~60-kernel sequence per step, no comms inside (reduce_scatter
   completes before; all_gather launches after). One replay per step replaces ~60
   launches ≈ 0.3–0.6 ms CPU-side, plus removes inter-kernel gaps on short kernels
   (the 8×(256×768) qk chunks are launch-bound).
3. **CPU-side step slimming** (no graphs needed): preallocate/reuse the loader's
   concatenation buffer (`torch.cat` allocates a fresh pinned-size tensor per
   microbatch — `torch.empty` once + `index_copy`/loop-copy into it); replace
   `np.flatnonzero(self.row_update_mask)` (754k scan per Adam step) with collecting
   touched indices incrementally; hoist `get_forward_args` dataclass creation out of
   the loop (mutate one instance); precompute `mtp_weights` *device* tensors per step
   index (already done, line 1737 — good) but also pre-resolve the per-step
   ws_short/ws_long ints into a list to skip `lookup()` arithmetic.
4. **Measure-first guardrail:** all of this is contingent on a trace showing ≥0.3
   ms/step of CPU-bound gaps at stage 1 (look for: GPU idle gaps between kernels with
   the CPU thread busy in Python/dispatch; kernel launch density > ~50/ms).

## Why it should work

- The repo has never had a launch-overhead-focused record, yet its step count is high
  and its per-kernel times keep shrinking (every kernel record makes launch overhead
  a *larger* fraction). Comparable dense-step trainers report 0.5–2 ms/step of
  dispatch+gap recovery from graphing the optimizer region alone.
- The structure is unusually graph-friendly: shapes are static per stage by
  construction (the whole codebase is organized around it), and the riskiest parts
  (NCCL) are already cleanly separated by the work_order architecture.
- Rule 3 bans `torch._inductor.config`/`torch.compile` *flags* — manual
  `torch.cuda.CUDAGraph` usage with explicit capture is library API, the same
  category as the custom Triton kernels. (Confirm reading with maintainers in the PR;
  the rationale behind rule 3 — compile-time blowup — doesn't apply: manual capture
  costs milliseconds at warmup.)

## Implementation sketch

- (1)/(2): standard capture pattern — allocate static input/output buffers, warm up
  (the existing warmup ritual is the natural host: capture after the sampled steps,
  before the state reset), `g = torch.cuda.CUDAGraph(); with torch.cuda.graph(g): ...`,
  then replace the Python loops with `copy_ into static buffers; g.replay()`.
  Caveats: the compiled micro-kernels must be invoked once before capture (compiled
  artifacts are capture-safe post-warmup); momentum/LR scalars become device
  tensors; the per-matrix `per_matrix_lr_mul` loop (line 893) unrolls into the
  capture naturally.
- Memory-pool discipline: graphs pin their allocations; capture once per (stage)
  shape where shapes differ (Adam region shapes don't differ across stages — single
  graph; NorMuon region likewise — gradients are bank-shaped regardless of batch).
- (3): three small mechanical PRs' worth; verify with `py-spy`/profiler that the
  loader thread + main thread are off the critical path at stage 1.

## Cost analysis

- Win: 0.3–1.0 ms/step at stage 1 (launch+gap recovery), less at stage 3 (longer
  kernels hide dispatch) → ~0.3–0.9 s/run.
- Effort: capture debugging is notoriously fiddly (illegal ops during capture,
  allocator interactions with `expandable_segments` — *known* sharp edge: CUDA graphs
  + expandable segments had incompatibilities in some torch versions; test early).
- Complexity budget: ~150 lines + warmup-section changes; justify with the measured
  number or don't submit.

## Cheap validation plan

1. Trace stage-1 steps; quantify GPU idle-with-CPU-busy time and launch counts. Gate:
   ≥0.3 ms/step or stop.
2. Item (3) first (no-graph CPU slimming) — cheapest, zero risk, measurable alone.
3. Graph the NorMuon region (2); bitwise-compare 20 steps of weights vs. baseline
   (pure systems claim), measure.
4. Graph the Adam region (1); same checks. Submit whichever subset pays.

## Failure modes & mitigations

- **Allocator conflicts** (`expandable_segments:True`, line 22) — if capture fails or
  fragments, scope a dedicated `MemPool` for graph regions (torch ≥2.5 supports
  pool-scoped capture) or drop expandable segments for those allocations.
- **Hidden syncs inside the update path** (the `.item()`-like patterns — e.g. sparse
  comms `recv_counts.sum().item()` at line 287) are capture-illegal — they're already
  outside the proposed capture regions; keep them there.
- **Replay-stale scalars:** momentum/LR device tensors must be written before each
  replay — a missed copy silently trains with stale LR; add an assert-on-probe debug
  mode comparing against eager for N steps.
- **Gain evaporates at stage 3** (long kernels already hide launches) — fine; the
  win is stage-1-weighted, where 1/3 of all steps live.

## References

- PyTorch CUDA Graphs API + MemPool docs; `expandable_segments` interaction notes
- Records #56 (compiled Adam — the precedent for optimizer-region optimization),
  #74 (launch-pattern sensitivity), #52 (batched small all_reduces)
- Analysis docs: 06 §5, 08 §4
