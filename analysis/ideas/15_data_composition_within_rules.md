# 15 — Data Composition Within the Rules

**Category:** Data · **Lever:** A · **Expected gain:** 0.3–1.5 s · **Effort:**
Low–Medium · **Risk:** Medium-High (**rules interpretation**)

**One-line:** Rule 1 fixes the token *streams* but leaves batch construction free —
BOS alignment (#26) and max-doc-length truncation (#29/#72) already discard tokens by
choice; the unexplored frontier is *which* documents fill early batches and what
happens to the discarded remainders.

---

## Current state

Batch construction (`Shard.next_batch`, `train_gpt.py` line 1525) walks the BOS index
in stream order, assigning each GPU consecutive whole-document *prefixes*:

```1537:1544:train_gpt.py
                cur = self.bos_idx[idx]
                starts[r].append(cur)
                idx += 1
                end = min(self.bos_idx[idx] if idx < n else self.size,
                          cur + max_seq_len,
                          cur + num_tokens_local - cur_len + 1)
                ends[r].append(end)
```

Already-sanctioned choices that discard or reshape data:
- every sequence starts at BOS; tokens between a quota boundary and the next BOS are
  **skipped** (#26);
- documents are truncated at `max_seq_len` (896 in stage 1!) and the **remainder is
  skipped** (#29, #72);
- validation reads the fixed 10.49M tokens contiguously (untouchable).

So the precedent is established: *skipping* tokens via batch construction is legal;
*reordering across the stream* or filtering by content is not (rule 1; the
TokenMonster run was ruled outside the rules for changing tokens).

## The idea

Three escalating proposals — each needs a maintainer sanity-check before investing
(this doc's main deliverable is that the *first one looks clearly legal and free*):

1. **Length-aware early batching (skip-don't-truncate).** In stage 1, a >896-token
   document contributes only its first 896 tokens, and the model still spends its
   tiny windows on that single document's style. Alternative: during stage 1 *skip
   documents longer than ~2×max_seq_len entirely* (consume the BOS index past them),
   keeping short documents — more unique documents per batch, more diverse gradients,
   zero truncated tails out-of-distribution relative to validation's document mix...
   while the *stream order of what is used* is preserved. This is the same class of
   move as #26 (skip to BOS): a deterministic, content-blind rule applied while
   walking the stream. Legality: medium-high confidence (content-blind, order
   preserving, skip-based); still worth a discussion comment before a PR.
2. **Remainder recycling (use-don't-skip).** Opposite direction: the skipped
   remainders (post-896 truncation) are *valid stream tokens being thrown away*.
   Recycle them as additional sequences in the *same* batch (they start mid-document
   — exactly what #26 abolished). Almost certainly loss-negative per the #26 logic;
   include only as the control arm of experiment 1 (it cleanly measures how much
   "BOS-alignment purity" is worth vs "more tokens").
3. **Noise-scale-aware GPU assignment (micro).** `next_batch` fills GPU 0's quota,
   then GPU 1's, etc., so GPU r's documents are stream-adjacent — gradients are
   averaged across GPUs anyway, so this only matters through *per-GPU sequence
   packing* effects (how documents get truncated at quota boundaries: 8 quota
   boundaries per step = 8 truncated docs per step). Round-robin assignment
   (deal documents to GPUs alternately) halves nothing big but costs nothing;
   bundled micro-test.

## Why it should work

- Mechanism for (1): doc-diversity per batch is a real gradient-variance lever (the WR
  retrospective's Document Alignment section explicitly credits "each gradient
  informed by ≥128 documents" as a benefit). In stage 1 at 16384 local tokens, one
  ≥896-token doc eats 5.5% of a GPU's quota; FineWeb's length distribution has a long
  tail, so a meaningful share of stage-1 tokens are tails-of-long-docs that
  the 128-token windows can barely use. Skipping them buys diversity at zero
  wall-clock cost.
- The data pipeline is the *least* re-tuned subsystem relative to its record yield
  (#26, #29, #33, #72, #78 — five records, all from one contributor lineage, none
  since Feb 2026 while the architecture changed substantially).
- (1) interacts positively with doc 14's batch-size warmup (both push early batches
  toward many-small-documents).

## Implementation sketch

- (1): in `next_batch`, while filling: `if self.bos_idx[idx+1] - self.bos_idx[idx] >
  skip_threshold and stage == 0: idx += 1; continue` — plus carry the stage/threshold
  in via the generator's `.send` params (already plumbed for (num_tokens, max_seq_len,
  accum); add a field). ~15 lines. The async full-index thread (line 1515) is
  unaffected (pure index arithmetic).
- (2): when a document is truncated, push `(end, next_bos)` onto a remainder list;
  drain remainders into the quota *after* fresh documents, marking their sequences
  in `cu_seqlens` as their own documents (they are — attention already won't cross).
  ~30 lines.
- (3): interleave the `for r in range(world_size)` and `while cur_len` loops. ~10
  lines.
- None of this touches GPU code or compiled graphs (shapes unchanged — quotas still
  filled exactly).

## Cost analysis

- Zero step-time cost (CPU index arithmetic on a background-indexed array).
- Data consumption rises slightly for (1) (skipped tokens still advance the stream) —
  the run currently uses <400M of 900M downloaded tokens; headroom is ~2.2×. Verify
  the shard-exhaustion path still never triggers mid-run.

## Cheap validation plan

1. (1) with threshold ∈ {1792, 3584} in stage 1 only: 3 seeds, threshold −0.002.
2. (2) as the control arm (expect worse or flat; if *better*, that's its own record
   and a surprising finding about BOS-alignment's true value at 128-token windows).
3. (3) bundled with whichever wins.
4. Before PR: post the batch-construction diff in a discussion for a legality read —
   precedent (#26 review thread) suggests content-blind skip rules are fine, but the
   maintainers' line between "batch construction" and "data filtering" should be
   probed explicitly. A rejected-as-illegal result still produces the measurement.

## Failure modes & mitigations

- **Legality rejection:** the central risk; mitigated by asking first and by keeping
  the rule content-blind, deterministic, and stream-order-preserving (all properties
  #26 shares).
- **Distribution shift vs validation:** validation contains long documents (sliced
  contiguously); training that never sees long-document interiors in stage 1 must
  still handle them later — stages 2–3 (max 2048) restore them, same as today's
  truncation regime, but verify stage-2 loss doesn't blip.
- **Skip-threshold is yet another constant** — keep it coarse ({∞ today, 2×, 4× max
  seq}) to avoid overfitting the tuning budget.

## References

- Records #26 (BOS align), #29/#72 (max-doc-len), #33 (async indexing), #78
  (doc-count distribution); WR retrospective "Document Alignment"
- Rule 1 + clarifications thread (README "Rules", discussion #23)
- Analysis docs: 05 §1, 08 §5 ("data-order exploitation within the rules")
