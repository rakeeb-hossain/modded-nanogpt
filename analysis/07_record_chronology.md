# 07 — The Record Chronology: All 83 Records, Explained

The complete history of the main track ("train to 3.28 val loss on 8×H100"), each record
explained and cross-referenced to the concept docs. Format:
**#N (time) — name** · *date* · explanation · `→ doc reference`.

Logs for every record live in `records/track_1_short/`; each log file embeds the complete
source code of that run. Diffing consecutive records is the best way to study any of these.

---

## Era 1: Low-hanging fruit and the birth of Muon (45 → 13 min, mid-to-late 2024)

**#1 (45.0 min) — llm.c baseline** · 05/2024 · Karpathy's GPT-2 (124M) reproduction:
12-layer GPT-2, AdamW, dense 1024-token attention, 10B tokens. The starting line. `→ 01`

**#2 (31.4 min) — Tuned LR & rotary embeddings** · 06/2024 · Properly tuning AdamW's
learning rate, plus replacing learned position embeddings with RoPE. A 30% gain from
hyperparameters and one standard technique — a lesson about untuned baselines that the
speedrun exists to correct. `→ 02 §1`

**#3 (24.9 min) — The Muon optimizer** · 10/2024 · Orthogonalize the momentum of every
hidden matrix via Newton-Schulz iteration; ~1.5× sample efficiency over AdamW at <2%
overhead. The speedrun's signature invention. `→ 03 §2–3`

**#4 (22.3 min) — Muon improvements** · 10/2024 · Tuned NS coefficients (the non-convergent
quintic), bf16 iteration, momentum tweaks. `→ 03 §3`

**#5 (15.2 min) — "Modern architecture"** · 10/2024 · The biggest single record: ReLU² MLP,
QK-norm, zero-init projections, padded vocab (50304). Stability → higher LR → speed. `→ 02 §2`

**#6 (13.1 min) — Distributed Muon** · 10/2024 · Shard the orthogonalization across the 8
GPUs instead of duplicating it. `→ 03 §5`

**#7 (12.0 min) — PyTorch 2.5.0** · 10/2024 · Version bump; free upstream speed. `→ 06 §6`

## Era 2: Architectural blossoming (12 → 5 min, late 2024)

**#8 (10.8 min) — Untied embedding/head** · 11/2024 · Let input and output embeddings
specialize. (Watch this decision get reversed and re-reversed at #51/#53.) `→ 02 §3`

**#9 (8.2 min) — Value/embedding skips, momentum warmup, logit softcap** · 11/2024 ·
Three-for-one: re-inject x0 at every layer; mix layer-1 values into later attention; cap
logits with tanh; warm up Muon momentum. `→ 02 §4, 03 §6.4`

**#10 (7.8 min) — bf16 activations** · 11/2024 · Halve activation memory traffic. `→ 06 §1`

**#11 (7.2 min) — U-net skips & double LR** · 11/2024 · Early→late layer connections; the
better-conditioned net tolerates 2× LR. `→ 02 §6`

**#12 (5.03 min) — FlexAttention** · 11/2024 · 1024-token dense slices → 64K-token
document-masked block-sparse attention. Largest relative jump in speedrun history (−37%).
`→ 04 §2`

## Era 3: Attention and embeddings mature (5 → 3 min, late 2024 – early 2025)

**#13 (4.66 min) — Window warmup** · 11/2024 · Grow the attention window over training;
early training doesn't need context. The first "schedule everything" record. `→ 04 §4`

**#14 (4.41 min) — Value embeddings** · 12/2024 · Dedicated token→vector tables added
directly to attention values. `→ 02 §7`

**#15 (3.95 min) — U-net value embeddings + code optimizations** · 12/2024 · Share VEs in a
mirrored pattern; assorted systems cleanup. `→ 02 §7`

**#16 (3.80 min) — Split VEs, block sliding window, separate block masks** · 12/2024 ·
Long-short window pattern begins; finer-grained masks per layer group. `→ 04 §3`

**#17 (3.57 min) — Sparsify VEs, improve RoPE, drop an attention layer** · 12/2024 ·
VEs only where they pay; half-truncated RoPE with tuned base; first layer-surgery record.
`→ 02 §1, §7, §10`

**#18 (3.4 min) — Softcap 30 → 15** · 01/2025 · One constant, statistically validated. The
record that introduced the p-value significance methodology. `→ 02 §4.3, 08 §3`

**#19 (3.142 min) — FP8 head, offset logits, LR floor 0.1** · 01/2025 · The big head matmul
in 8-bit; decay LR to a floor instead of zero. `→ 06 §2, 05 §3`

**#20 (2.992 min) — Merged QKV, long-short attention, attention scale, lower Adam ε,
batched Muon** · 01/2025 · The sub-3-minute collaboration: cost-structure cleanup across
attention and both optimizers. `→ 04 §3, 03 §5`

**#21 (2.933 min) — Reduced batch size** · 01/2025 · Below critical batch size, fewer
tokens per step ≈ same loss per step. (Re-timed to 2.997 under post-#21 rules: explicit
untimed warmup, no inductor tuning flags.) `→ 05 §2`

## Era 4: The systems grind (2.99 → 2.35 min, mid-to-late 2025)

**#22 (2.990 min) — Faster gradient all-reduce** · 05/2025 · Bucketed, scheduled comms.
`→ 06 §4`

**#23 (2.979 min) — Overlap compute and gradient communication** · 05/2025 · Reduce each
bucket as backward produces it. `→ 06 §4`

**#24 (2.966 min) — reduce_scatter replaces all_reduce** · 05/2025 · ZeRO-style sharded
optimizer: half the comms, 1/8 the update math per GPU. `→ 06 §4`

**#25 (2.896 min) — PyTorch 2.9 nightly** · 07/2025 · Version bump. `→ 06 §6`

**#26 (2.863 min) — BOS-aligned batches, cooldown 0.45** · 07/2025 · Every training
sequence starts at a document boundary; longer LR cooldown. `→ 05 §1.2, §3`

**#27 (2.817 min) — Symmetric-matmul Triton kernel for Muon** · 07/2025 · XX^T computes
only the upper triangle + mirror; transposed MLP storage. `→ 06 §3.1`

**#28 (2.812 min) — Sparse attention gate** · 08/2025 · Per-head sigmoid output gates
reading 12 channels. `→ 02 §11`

**#29 (2.731 min) — FlashAttention-3, max_doc_len 2048, ws schedule update** · 09/2025 ·
FlexAttention → FA3 varlen; cap document length. `→ 04 §6`

**#30 (2.717 min) — Drop first MLP** · 09/2025 · Layer surgery, part 2. `→ 02 §10`

**#31 (2.656 min) — Dynamic YaRN** · 09/2025 · Re-fit RoPE at every window transition and
for validation extension. `→ 04 §5`

**#32 (2.625 min) — Distributed/gating/bf16 polish** · 09/2025 · First AI-system-assisted
record (hiverge.ai): vectorized sigmoid gates, systematic bf16 boundary sweep. `→ 06 §1`

**#33 (2.565 min) — Async data fetch & indexing; extend final-layer val window** · 09/2025 ·
Background-thread shard loading and BOS scanning; free eval-time context. `→ 05 §1, 04 §4`

**#34 (2.547 min) — Smear** · 09/2025 · Gated one-token lookback at the embedding. `→ 02 §12`

**#35 (2.527 min) — Drop first attention layer; extend all long windows at val** · 09/2025 ·
Layer surgery, part 3; more free eval context. `→ 02 §10, 04 §4`

**#36 (2.495 min) — Muon custom sizing; shared reduce_scatter** · 09/2025 · Parameter banks:
attention + MLP grads in one collective. `→ 03 §5, 06 §4`

**#37 (2.483 min) — bf16 cross-entropy (training)** · 09/2025 · Loss noise ≪ run variance.
`→ 06 §1`

**#38 (2.476 min) — Polar Express** · 09/2025 · Per-iteration optimal polynomial
coefficients replace fixed Newton-Schulz. `→ 03 §4`

**#39 (2.447 min) — Adam every other step; smaller batch** · 09/2025 · Halve optimizer +
comms cost for embedding-type params. `→ 03 §7`

**#40 (2.358 min) — Backout, hyperparameter tuning, lambda padding** · 10/2025 · Subtract a
stale mid-network activation before the head; retune what the change disturbed. `→ 02 §13`

## Era 5: Optimizer renaissance (2.35 → 2.0 min, late 2025)

**#41 (2.345 min) — NorMuon** · 10/2025 · Adafactor-style row-wise second moments on top of
Muon. `→ 03 §6.1`

**#42 (2.313 min) — NorMuon LR/step-logic fixes** · 10/2025 · Integration tuning. `→ 03 §6.1`

**#43 (2.284 min) — Cautious weight decay with schedule** · 11/2025 · Decay only where
gradient agrees; strength tied to LR. `→ 03 §6.2`

**#44 (2.269 min) — Backward hooks on Adam (+ Profiling 101)** · 11/2025 · Comms scheduling
for Adam params; the accompanying blog post taught the community to profile. `→ 06 §4`

**#45 (2.248 min) — Refined skip architecture; exponential residual decay init** · 11/2025 ·
Learnable resid_lambdas at √1.1 per sublayer; cleaner skip topology. `→ 02 §13`

**#46 (2.203 min) — Batch size schedule** · 11/2025 · 8→16→24 ×2048×8 tokens across thirds,
LR coupled. `→ 05 §2`

**#47 (2.193 min) — Lambdas onto weights; warmup fix** · 12/2025 · Multiply scalars into
weight matrices instead of activations: same math, fewer tensor passes. `→ 02 §14`

**#48 (2.170 min) — Muon speedups, pre-multiplied lambdas, reshapes, LR & NorMuon-axis
updates** · 12/2025 · A basket of optimizer-shape micro-records, incl. 2× LR for c_proj.
`→ 03 §5, §6.1`

**#49 (2.146 min) — Partial key offset** · 12/2025 · Shift stationary key dims +1 on
long-window layers: one-layer induction. `→ 04 §8`

**#50 (2.128 min) — Cautious WD on Adam params** · 12/2025 · Extend #43 to embeddings/head.
`→ 03 §6.2`

**#51 (2.075 min) — Retie embed/lm_head; retune FP8 scales** · 12/2025 · Undo #8: at 1500
steps, parameter sharing beats specialization. `→ 02 §15`

**#52 (2.037 min) — Smoothed scalars; freeze at transitions; batched Adam all_reduce** ·
12/2025 · Higher β for scalar params; don't let transition shocks move them. `→ 03 §6.4`

**#53 (1.988 min) — Multi-token prediction; untie at 2/3; LR & CWD tweaks** · 12/2025 ·
Sub-2-minutes: MTP with annealed weights, and the tie/untie schedule resolving the #8/#51
tension. `→ 02 §15–16`

## Era 6: The kernel age (2.0 → 1.33 min, 2026)

**#54 (1.940 min) — Asymmetric logit rescale** · 12/2025 · Softcap becomes
23·σ((z+5)/7.5). `→ 02 §4.3`

**#55 (1.918 min) — Gates on value embeds and skip** · 12/2025 · The gating design language
completes. `→ 02 §14`

**#56 (1.894 min) — Compiled Adam, higher-precision buffers, gates to Adam banks** ·
12/2025 · Optimizer step itself becomes compiled kernels. `→ 03 §7`

**#57 (1.878 min) — bf16 weights + mantissa tracking; mixed-precision Muon; interleaved
optimizers; finer Adam β** · 01/2026 · The precision endgame: 2-byte weights with uint16
side-buffer restoring fp32 updates. `→ 03 §6.3, 06 §1`

**#58 (1.820 min) — Paired-head attention** · 01/2026 · Adjacent heads share softmax over
interleaved streams on 4 layers. `→ 04 §7`

**#59 (1.781 min) — Fused linear-ReLU² kernel** · 01/2026 · relu² in the matmul epilogue;
both directions. `→ 06 §3.2`

**#60 (1.765 min) — Fused softcapped MTP cross-entropy** · 01/2026 · The 50304-wide loss
path in one kernel (AI system Locus contributed). `→ 06 §3.3`

**#61 (1.748 min) — Unified optimizer; transposed LM head** · 01/2026 · One
`NorMuonAndAdam` with explicit scatter/work orders; (in, out) head storage. `→ 03 §7, 06 §2`

**#62 (1.655 min) — Bigram hash embedding** · 01/2026 · Hashed (prev, curr) token-pair
table injected into the first 192 channels. Biggest jump of the modern era. `→ 02 §17`

**#63 (1.650 min) — Untie value embeddings** · 01/2026 · VE sharing rolled back; capacity
won. `→ 02 §7`

**#64 (1.630 min) — Tuned nonzero V/O init** · 01/2026 · Zero-init refined: small uniform
beats exact zero for attention V/O. `→ 02 §2.3`

**#65 (1.613 min) — Group VEs into one parameter** · 01/2026 · One tensor, one collective,
one Adam state. `→ 02 §7, 06 §4`

**#66 (1.595 min) — Torch 2.10** · 01/2026 · Version bump. `→ 06 §6`

**#67 (1.540 min) — Tuned softcap kernels; fused FP8 quantization in head** · 01/2026 ·
Quantize-on-the-fly. `→ 06 §2, §3.3`

**#68 (1.535 min) — Bigram hash on GPU** · 01/2026 · Remove the CPU from the bigram hot
path. `→ 06 §3.5`

**#69 (1.528 min) — Kernel optimizations** · 02/2026 · Block-size/launch tuning across the
kernel zoo (AI system Aster). `→ 06 §6`

**#70 (1.521 min) — Tune VE layout and gates** · 02/2026 · The .01...234 shifted VE
assignment; gate reads 6+6 channels of x and VE. `→ 02 §7, §14`

**#71 (1.516 min) — Sparse bigram gradient comms; CPU loading optimizations** · 02/2026 ·
all_to_all only the touched rows of the 754k-row table. `→ 06 §3.5`

**#72 (1.496 min) — Higher LR floor; max_seq_len schedule** · 02/2026 · Floor 0.15; docs
truncated to 896 for the first third (AI system Station). `→ 05 §1.3, §3`

**#73 (1.485 min) — Partitioned hyperconnections** · 02/2026 · Multiple parallel residual
streams with learned mixing — later simplified away (#77). `→ 02 §19`

**#74 (1.468 min) — Flattened forward; post-attn lambdas removed; transpose kernels** ·
02/2026 · Forward-pass plumbing: fewer kernels per layer; coalesced tied-embedding sync.
`→ 06 §3.4`

**#75 (1.453 min) — Cross-entropy kernel optimizations** · 02/2026 · Raw CUDA CE kernel:
vectorized loads, smem staging, warp reductions. `→ 06 §3.3`

**#76 (1.446 min) — Reuse and tune backward transpose kernel** · 02/2026 · One good kernel,
two call sites. `→ 06 §3.4`

**#77 (1.435 min) — Replace hyperconnections with single saved activation** · 03/2026 ·
#73's win re-achieved with one cached tensor (`cache[7]` feeding the last layer's input) —
simpler *and* faster. A lesson in revisiting complexity. `→ 02 §19`

**#78 (1.426 min) — Tighter FA3 max_num_docs bounds** · 03/2026 · Match kernel scheduling
bounds to FineWeb's actual document-count distribution. `→ 04 §6`

**#79 (1.411 min) — Fused CE forward+backward** · 04/2026 · Compute the loss gradient
during the forward pass; never touch the logits twice. `→ 06 §3.3`

**#80 (1.406 min) — Per-head-pair Muon orthogonalization for Q/K** · 04/2026 ·
Orthogonalize 60 small (256×768) chunks instead of 10 big ones. `→ 03 §5`

**#81 (1.363 min) — MUDD skip connections** · 04/2026 · Per-token dynamic skip mixtures
from a tiny MLP, at two trimmed sites. `→ 02 §19`

**#82 (1.353 min) — Learnable XSA** · 04/2026 · Subtract each head's self-aligned output
component, per-head learnable. `→ 04 §9`

**#83 (1.328 min) — Sign trick on bigram embeddings** · 05/2026 · Random ±1 vectors
decorrelate hash collisions. Current record: **~79.7 seconds**. `→ 02 §17`

---

## Reading the history quantitatively

A few patterns worth extracting (all approximate):

1. **The curve is a power law in effort.** Halvings took: 1 record (#5–#12 era moves), then
   ~10 records (3→1.5 min), and the current pace is ~1%/record. Each new record requires
   beating an ever-stronger combined baseline.
2. **Idea classes arrive in waves.** Optimizer (3–6, 38–53), architecture (8–20, 49–65),
   attention/data (12–17, 26–35), kernels (59–79). When a wave exhausts, the next one opens
   — usually unlocked by a tool (FlexAttention, FA3, profiling culture, Triton fluency).
3. **Reversals are normal.** Tied→untied→retied→scheduled (8/51/53); VEs
   everywhere→sparse→untied→regrouped (14/17/63/65); hyperconnections in→out (73/77).
   Optimal choices are *regime-dependent*, and the regime (steps, batch, data scale) keeps
   shrinking. Old discarded ideas are worth re-testing in new regimes.
4. **Roughly half of all wall-clock gains since 2025 are systems**, not ML. If you can
   profile and write Triton, the kernel age is still open.
5. **AI systems are now contributors** (#32 hiverge, #60 Locus, #69 Aster, #72 Station) —
   mostly finding tuning/kernel records, i.e. the searchable part of the space.

Next: [08 — Your own record](08_your_own_record.md).
