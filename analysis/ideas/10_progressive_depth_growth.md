# 10 — Progressive Depth Growth (Schedule the Architecture Itself)

**Category:** Architecture / schedules · **Lever:** C · **Expected gain:** 1–3 s ·
**Effort:** High · **Risk:** High

**One-line:** Every other capacity knob is scheduled — batch, sequence length, windows,
MTP, embedding tying — except depth; zero-init projections make growing the network
mid-run (8→11 layers) nearly seamless, and early training demonstrably doesn't need
full depth.

---

## Current state

11 layers run from step 0 to step 1385. Yet the repo's own history says early training
under-uses capacity:

- Window warmup (#13): early training can't use long context → schedule it.
- Batch schedule (#46): early training can't use big batches → schedule it.
- Seq-len schedule (#72): early training can't use long documents → schedule it.
- Layer drops (#17, #30, #35): the marginal early layer is worth little even at *the
  end*; record #35 deleted one attention sublayer outright.
- Zero/small-init projections (#5, #64): every block fades in from the identity anyway
  — the network *chooses* to be shallow at initialization.

Stage-1 steps cost ~31 ms and there are ~460 of them; roughly 60% of that is the
9-or-so sublayer pairs' fwd+bwd. Running, say, 7 of 11 layers for the first third
would save ~3.5–4 s of raw compute if loss-per-step were unaffected — the question is
how much of that survives the loss penalty.

## The idea

**Grow depth at the stage-1→2 boundary (and optionally again at 2→3).**

- Phase 1 (steps 0–~460): run layers {0,1,2,3,6,9,10} — keep both long-window layers
  (3, 10), the attention-free layer 6, and the first/last blocks; skip {4,5,7,8}
  (mid-stack short-window layers — the most redundant class per the layer-drop
  records).
- Phase 2: insert the skipped layers with their *as-initialized* weights (small-uniform
  QK/V/O + zero-ish c_proj ⇒ each inserted block is ≈ identity on the bus), or
  **stack-initialize** them as copies of their nearest kept neighbor (literature says
  copying converges faster than fresh-init for mid-run growth).
- The optimizer already supports this shape: banks are *full-size from step 0*; skipped
  layers simply receive zero gradient and their NorMuon momentum stays zero. No bank
  resharding, no param_table changes. (Cautious WD's mask also naturally no-ops on
  zero-update params; verify WD isn't applied to non-updated layers — gradient-gated
  masking means it isn't.)

Variants:
- **(a) Hard insertion** at a boundary (simplest; pairs with the existing
  scalar-freeze-at-transition practice).
- **(b) Gated fade-in:** new layers' `post_lambdas` start at 0 (they already would by
  zero-init MLP c_proj; attention V/O init is small-nonzero since #64 — set the
  inserted layers' `sa_lambdas[1]`/`post_lambdas` rows to 0 explicitly) and learn their
  way in. This makes insertion mathematically smooth — the inserted block contributes
  *nothing* at the insertion step.

## Why it should work

- It is the same trade as windows/batch/seq-len: stage-1 gradient signal is dominated
  by token-frequency/local-syntax learning that shallow nets capture; the deep stack's
  marginal loss-per-step early is small, while its cost is the same every step.
- Growth-based pretraining acceleration has repeated external validation (Net2Net;
  "Stacking your transformers", NeurIPS 2024 — depth-stacking giving ~1.2–1.5×
  pretraining speedups at small scale; MSG/LiGO line of work), and the failure mode
  they all warn about (growth shock) is precisely what this codebase's zero-init +
  scalar-freeze machinery neutralizes.
- The skip topology is *already built for absence*: layer 6 has no attention; the
  x0-injection and MUDD recombination give every layer direct access to inputs, so a
  temporarily-shallower net is not information-starved.

## Implementation sketch

- `bm_sizes`/topology are constructed per-forward from the schedule config (line
  1339); add `active_layers: tuple[int, ...]` to `ForwardScheduleConfig` (line 1144)
  and skip inactive indices in the loop (`for i in range(self.num_layers): if i not in
  active: continue`). Static per stage ⇒ each stage's graph compiles once — the warmup
  ritual already samples every stage boundary (line 2053), so compile coverage is
  automatic.
- Cache layers {3, 7} and MUDD inputs reference fixed indices: layer 7 is skipped in
  phase 1 under the proposed set — remap `cache[7] → cache[3]` for phase 1 (MUDD
  biases were initialized against specific cache semantics; simplest is to also gate
  the MUDD/backout coefficients to phase ≥ 2, i.e. activate the post-loop MUDD only
  when its inputs exist; ~20 lines of plumbing and the fade-in init already makes MUDD
  ≈ static behavior at activation).
- Stack-init variant: at the boundary (an untimed-warmup-covered step), copy
  `qk/vo/mlp` rows of neighbor layers into the inserted layers' bank rows on all ranks
  (banks are replicated post-gather, so a plain `copy_` is consistent), zero their
  momentum.
- LR interaction: inserted layers are "young"; give them a 2–3× LR multiplier decaying
  to 1× over ~100 steps (per-matrix lr_mul machinery exists — `per_matrix_lr_mul`,
  line 507).

## Cost analysis

- Savings: phase 1 with 7/11 layers ≈ 35% fewer layer-FLOPs for ~1/3 of steps ≈
  3.5–4.5 s of raw step time at stage-1 prices.
- New costs: none per-step in later phases; one-time copy at growth; extra compiled
  graphs (covered by warmup, untimed).
- Engineering: 150–250 lines and real bookkeeping risk (cache/MUDD/VE index maps).
  This is the highest-effort idea in the folder.

## Cheap validation plan

1. **Loss-only feasibility probe (no growth code):** train the *static* 7-layer subset
   for 460 steps; compare its loss at step 460 vs. the full model's at step 460. If
   the gap is > ~0.04 nats, growth must recover too much — abort early. (Cheap: two
   30-minute-equivalent partial runs.)
2. Implement variant (b); run 3 seeds full-length at unchanged 1385 steps. Success =
   mean loss within 0.002 of baseline (then the stage-1 speedup is pure profit), or
   better.
3. Tune: which layers to skip ({4,5,7,8} vs {2,4,5,8}), growth at 1/3 vs growth twice
   (e.g. 7→9→11 at the two boundaries), stack-copy vs fresh-init.
4. Cash the time directly (this is a lever-C idea: the win shows up as lower
   wall-clock at equal steps, plus whatever loss is left over for step cuts).

## Failure modes & mitigations

- **Growth shock:** mitigated by fade-in init + freezing scalars at the transition
  (existing practice) + temporary LR boost for new layers.
- **Schedule double-shock:** the 1/3 boundary already changes batch/seq/window/YaRN.
  Stagger: grow at step ~380, ahead of the stage boundary at ~460.
- **MUDD/cache topology fragility:** keep phase-1 MUDD disabled (it was tuned for the
  full topology); accept that phase 1 runs a slightly simpler net.
- **Compile-graph blowup:** 2 extra stage graphs ≈ +1–2 min untimed warmup; fine.
- **It may genuinely lose** — depth might matter early *for this architecture* because
  x0/bigram injections make early layers cheap-but-load-bearing. The step-460 probe
  (test 1) kills the idea for ~$10 if so.

## References

- Records #13/#46/#72 (schedule precedents), #17/#30/#35 (layer redundancy), #5/#64
  (init), #52 (transition freezing)
- "Stacking Your Transformers" (arXiv:2405.15319); Net2Net (arXiv:1511.05641); LiGO
  (arXiv:2303.00980)
- Analysis docs: 02 §10, 05 §4
