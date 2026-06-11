# 18 — Communication: Symmetric Memory, SM Budgets, and Finer Overlap

**Category:** Systems / distributed · **Lever:** B · **Expected gain:** 0.3–1 s ·
**Effort:** Medium · **Risk:** Low–Medium (plumbing)

**One-line:** The collective schedule was hand-tuned through #61 and has been static
since; three NVLink-era tools remain unused — symmetric-memory kernels for the small
collectives, explicit SM budgeting for NCCL/compute coexistence, and splitting the
big banks' gathers to overlap the next step's forward.

---

## Current state

All collectives are NCCL via `torch.distributed`, async futures, hand-ordered:

```1838:1847:train_gpt.py
        self.work_order = [
            "scalars", "smear_gate", "skip_gate", "attn_gate_bank", "ve_gate_bank", "mudd_b2", "xsa_alphas",
            "post_lambdas", "x0_lambdas", "bigram_lambdas", "resid_lambdas",  # Small, fast
        ] + [
            "mudd_w2",
            "value_embeds", "bigram_embed",  # Medium
            "mudd_w1",
            "lm_head", "embed",   # lm_head must complete before embed sync (when tied)
            "qk_bank", "vo_bank", "mlp_bank",  # Large, polar express - process last to maximize overlap
        ]
```

Structure of one step: ~11 *tiny* all_reduces (scalars/gates — most under 4 KB),
2 medium sharded reduce_scatters + the sparse bigram all_to_alls, 3 large bank
reduce_scatters → update math → all_gathers. The transpose-kernel record (#74/#76)
already demonstrated that *SM contention between compute kernels and NCCL* is a real,
record-worthy failure mode in this code.

## The idea

1. **Symmetric-memory one-shot collectives for the small params.** PyTorch ≥2.8
   ships `torch.distributed._symmetric_memory` (one-shot/two-shot all_reduce,
   multimem ops) for intra-node NVLink groups: for KB-scale messages they cut latency
   ~2–5× vs NCCL ring and run as plain device kernels (no NCCL channel SMs, capture-
   friendly). The ~11 tiny all_reduces (already batched once at #52) are pure latency;
   converting them removes both their latency and their NCCL-SM footprint. Also a
   candidate: the `recv_counts` all_to_all_single in the sparse path (line 281) — a
   64-byte exchange on the critical setup path of every Adam step.
2. **NCCL SM budgeting.** `NCCL_MAX_CTAS` (or `ncclCommInitRankConfig`) caps how many
   SMs NCCL kernels occupy. The big bank reduce_scatters currently race the backward's
   tail and the small-param update kernels for SMs. Sweeping max CTAs ∈ {8, 12, 16, 24,
   32} is a config-only experiment (env var, allowed — the banned-flags rule covers
   only `torch._inductor.config`/`torch.compile` flags) that has historically yielded
   1–3% step time in comparable setups. Pair with `NCCL_NTHREADS`/protocol pins
   (`NCCL_PROTO=LL128` often wins for medium intra-node messages).
3. **Split the bank all_gathers against the next forward.** `mlp_bank`'s gather
   (24×3072×768 bf16 ≈ 113 MB) completes before the step returns; the *next* forward
   needs layer 0's weights first but mlp_bank rows for layer i aren't needed until
   layer i runs (~ms later). Splitting each bank gather into 2–4 chunked gathers
   (layers 0–3 first) lets the next forward launch earlier, hiding the gather tail.
   This requires moving the wait into the forward path (per-chunk events or
   per-chunk `.wait()` before first use — simplest: wait on chunk 0 at step start,
   chunk k before layer 4k). The structure (banks unbind per layer at line 1362-1367)
   already exposes per-layer views.
4. **FP8/bf16 mixed-precision gradient comms for banks (flagged ML change).**
   Reduce_scatter in bf16 is 2 B/param; e5m2 with a static scale halves wire bytes.
   NCCL sums in the wire dtype (precision loss across 8 ranks); mitigate with
   pre-scaling and fp32 accumulation... which NCCL doesn't expose — so this variant
   needs a hand-rolled reduction (all_to_all + local sum, which symmetric memory
   makes cheap intra-node). Park unless (1)–(3) come up short; it changes math
   (Archetype A).

## Why it should work

- The comms lineage (#22–#24, #36, #44, #52, #61, #71, #74/#76) averaged ~1% per
  record and was *never* informed by symmetric memory (which matured in PyTorch
  after #61 landed) — the toolbox simply got bigger since the last comms pass.
- The profiling-first culture (doc 08 §4: "comms: the work_order is hand-scheduled;
  an actually-measured schedule... may still have bubbles") explicitly flags this
  area as un-mined.
- (2) is nearly free to test and composes with everything.

## Implementation sketch

- (1): allocate persistent symmetric buffers for the concatenated small-param grads
  (one flat bf16 buffer, already-batched layout from #52), `symm_mem.one_shot_all_reduce`
  on it, scatter back views. ~60 lines incl. fallback to NCCL when
  `world_size != 8` / capability missing.
- (2): export in `run.sh`; sweep. Document the winning config in the PR (it's
  hardware-profile-specific; PrimeIntellect H100 nodes are the canonical target).
- (3): change `_launch_gather` (line 623) to chunked gathers stashing per-chunk
  futures on the optimizer; add `wait_bank_chunk(layer_idx)` calls in `GPT.forward`
  — the invasive part; alternatively pre-wait chunk k at microbatch start using
  CUDA events recorded on the comm stream (no forward-code change if the event wait
  is enqueued on the compute stream before launch — but with `fullgraph=True` the
  wait must live *outside* the compiled region: enqueue waits between
  `loader.send()` and `model(...)` in the step loop, line 2130).
- Validate overlap with a trace before/after (the #44 Profiling-101 workflow).

## Cost analysis

- (1): saves ~10–20 µs × N small collectives × 2 (launch+latency) ≈ 0.2–0.5 ms/step
  on Adam steps; (2): 0–1.5 ms/step depending on current contention; (3): up to the
  gather tail (~0.5–1 ms/step at stage 3).
- Engineering: (2) trivial; (1) contained; (3) touches the hot loop's
  compile boundary — the risky one.

## Cheap validation plan

1. Trace a current run (stage 1 and stage 3) — measure: NCCL kernel SM occupancy
   concurrent with compute, small-collective latency sum, gather-tail exposure.
   (Without this trace, do nothing else in this doc.)
2. (2) env sweep — pure timing, no stats requirement (math unchanged).
3. (1) — verify bitwise-identical reductions (one-shot all_reduce in bf16 sums in a
   different order; the math-unchanged claim needs `AVG` emulation care: scale then
   sum — if not bitwise, it's still "formally equivalent" territory; document).
4. (3) — loss-bitwise check at 50 steps (weights identical ⇒ pure systems), then
   timing across all three stages.

## Failure modes & mitigations

- Symmetric memory requires NVLink peer access + recent torch — gate carefully;
  the speedrun pins torch 2.10 (requirements.txt), which has the API.
- (3)'s event choreography can deadlock under `fullgraph` if a wait lands inside the
  graph — keep waits in eager glue only; abort the variant if it forces graph breaks
  (graph breaks cost more than the gather tail).
- Reordered reductions change float summation order — if maintainers read rule 2
  strictly for (1), fall back to Archetype-A stats (cheap: it's loss-neutral in
  expectation).

## References

- Records #22–#24, #36, #44 (+Profiling 101 post), #52, #61, #71, #74, #76
- PyTorch symmetric memory: `torch.distributed._symmetric_memory` docs/blog (2.8+)
- NCCL env tuning: NCCL docs (`NCCL_MAX_CTAS`, `NCCL_PROTO`)
- Analysis docs: 06 §4, 08 §4–5
