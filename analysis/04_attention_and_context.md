# 04 — Attention & Context: Windows, Schedules, and Head Tricks

Attention is the model's only mechanism for moving information *between positions*, and it's
also the only \(O(T^2)\) computation in the network. This document covers how the speedrun
restructured both *what attention computes* and *what it costs* — a story of getting longer
effective context for *less* compute than the original dense 1024-token attention.

---

## 1. The starting point and its two problems

llm.c trains on fixed 1024-token slices with dense causal attention: every token attends to
every earlier token in its slice. Two distinct problems:

1. **Cost.** Dense attention costs \(\propto T^2\) per sequence. Long context the naive way
   is quadratically expensive.
2. **Data hygiene.** Fixed 1024-token slices are cut from the token stream at arbitrary
   points, so a "sequence" routinely contains the tail of one document and the head of
   another. Tokens then attend across document boundaries — pure noise (your news article
   doesn't help predict the recipe that happens to follow it in the shard).

## 2. FlexAttention: block-sparse masks — record #12 (5.03 min, −37%!)

PyTorch's **FlexAttention** lets you specify an arbitrary boolean mask over (query, key)
*blocks* (128×128 tiles) and skips computing masked blocks entirely. Record #12 used it to
jump from 1024-token dense slices to **64K-token sequences** where each token attends only
(a) causally, (b) within its own document, and (c) within a limited distance. Cost now scales
\(\propto T \times W\) (window size), not \(T^2\) — long sequences became *affordable*, and
document-boundary attention noise disappeared.

This single record cut the time by more than a third — the largest relative jump in speedrun
history. Worth pausing on why: it improved **lever A** (no cross-document noise, more
coherent long-range signal) and **lever C** (less attention compute per token) at once.

## 3. Sliding windows, long-short patterns — records #13, #16, #20

A **sliding window** of size \(W\): token \(i\) attends to tokens \(i-W \dots i\). Stacked
layers compound reach — with 11 layers of window \(W\), information can hop ~\(11W\) tokens
through the residual stream — so per-layer windows can be small.

**Long-short pattern (#20, Gemma-2-inspired):** most layers get a *short* window; a couple
of designated layers get a *long* window. Local syntax is handled everywhere cheaply, while
two layers serve as long-range information buses. Current assignment (layer → window type):

```1339:1341:train_gpt.py
        bm_sizes = [ws_short, ws_short, ws_short, ws_long, ws_short, ws_short, None, ws_short, ws_short, ws_short, ws_long]
        assert len(bm_sizes) == self.num_layers
        key_offset = [b==ws_long for b in bm_sizes] # apply partial key offset to long windows
```

Layers 3 and 10 are the long-window layers (layer 6 has no attention at all — doc 02 §10).

## 4. Window warmup — record #13, refined ever since

The key insight: **early training doesn't need long context.** A freshly-initialized model is
busy learning token frequencies and local syntax; tokens 2000 positions back are irrelevant
to it. So *schedule* the window: start tiny, grow over training. You save enormous attention
compute in the early phase and the loss curve barely notices.

Current schedule (in 128-token blocks, so `(1,3)` = 128/384 tokens):

| Phase of training | (short, long) window | max seq len | batch size |
|---|---|---|---|
| 0 – 1/3 | (1, 3) = 128 / 384 | 896 | 8×2048×8 |
| 1/3 – 2/3 | (3, 7) = 384 / 896 | 2048 | 16×2048×8 |
| 2/3 – end | (5, 11) = 640 / 1408 | 2048 | 24×2048×8 |
| final extension steps | (6, 13) = 768 / 1664 | 2048 | 24×2048×8 |
| **validation only** | long extended to 20 = 2560 | — | — |

Note the last row: **at validation, the long windows are extended beyond anything used in
training** (#33, #35). Remember from doc 01 — the target only requires a valid probability
model, and a longer window at eval time is still one. More context at eval = free loss
reduction… *if* the model can handle positions it never trained on. Which brings us to YaRN.

## 5. YaRN: changing the window without breaking RoPE — record #31

Problem: RoPE frequencies are calibrated to the offsets seen in training. If you suddenly
double the window, queries and keys meet at *relative offsets whose rotation angles the
model has never experienced* — attention scores go out of distribution and loss spikes.

**YaRN** rescales the RoPE frequency spectrum when the context length changes,
interpolating: low frequencies (which encode coarse, long-range position) get compressed to
cover the new range, while high frequencies (fine-grained local order, already well within
range) are left untouched. The interpolation weight is a ramp in "number of rotations":

```1030:1048:train_gpt.py
    def apply(self, old_window: int, new_window: int, alpha: int=1, beta: int=32):
        rotations = old_window * self.angular_freq / (2 * torch.pi)
        scaling_factor = old_window / new_window
        interpolation_weight = torch.clamp((rotations - alpha) / (beta - alpha), 0, 1)
        self.angular_freq *= scaling_factor + interpolation_weight * (1 - scaling_factor)
        ...
        self.attn_scale *= 0.2 * math.log(new_window / old_window) + 1
```

(The last line is YaRN's temperature correction: longer windows mean more keys competing in
each softmax, so the attention scale is nudged up logarithmically.)

The speedrun's twist (#31): YaRN isn't a fine-tuning patch applied once — it's invoked
**dynamically at every window-schedule transition during training**, and once more for the
final validation extension. The model surfs a moving context length its whole life, and the
position encoding is re-fitted at each transition so each jump is smooth.

## 6. FlashAttention-3 and variable-length attention — records #29, #78

FlexAttention made block-sparsity *expressible*; **FlashAttention-3** (Hopper-optimized:
warp specialization, TMA async copies, FP8-aware pipelines) made attention *fast*. Record
#29 switched to FA3's `flash_attn_varlen_func`, which natively supports:

- **varlen layout:** the batch is one packed array of tokens plus a `cu_seqlens` tensor of
  document boundaries — no padding, attention never crosses a boundary (this replaces the
  FlexAttention document mask);
- **window_size:** the sliding window, passed directly as `(left, right) = (bm_size, 0)`.

```1121:1123:train_gpt.py
        y = flash_attn_interface.flash_attn_varlen_func(q[0], k[0], v[0], cu_seqlens_q=seqlens, cu_seqlens_k=seqlens,
                                                        max_seqlen_q=max_len, max_seqlen_k=max_len,
                                                        causal=True, softmax_scale=yarn.attn_scale, window_size=(bm_size, 0))
```

The same record capped documents at 2048 tokens (`max_doc_len`), which bounds the worst-case
attention cost per document; #78 later tightened the static `max_num_docs` bounds passed to
FA3 to match FineWeb's actual document-length distribution (kernel scheduling is better when
shapes are tight). Data-side details (BOS alignment etc.) in doc 05.

## 7. Paired-head attention — record #58

Standard multi-head: 6 independent heads, 6 independent softmaxes. **Paired heads:** for
designated layers ({0, 2, 5, 9}), adjacent heads are fused so that *each query can attend to
both its own head's keys and its partner head's keys*, implemented by a clever reshape:
concatenate the two heads' q (and k) into one double-width head over an interleaved
double-length sequence:

```1100:1118:train_gpt.py
        else:
            # Paired heads: adjacent heads' queries attend to each other's keys.
            # Two copies of the input stream are interleaved to achieve this, which:
            # - doubles the length of each sequence
            # - halves the effective window size
            q = q.view(B, T, self.num_heads // 2, self.head_dim * 2)
            k = k.view(B, T, self.num_heads // 2, self.head_dim * 2)
            v = v.reshape(B, T * 2, self.num_heads // 2, self.head_dim)
            ...
            seqlens = 2 * seqlens
            max_len = 2 * max_len
```

Effect: 3 "super-heads" whose attention patterns draw on twice the key diversity, at roughly
the same cost (sequence doubles but heads halve; the interleaving also halves the effective
window per stream). A paired `Yarn` module supplies rotary factors for the interleaved
(even/odd) position pattern. Why it helps: head pairs can implement *compare two subspaces
under one softmax* patterns that independent heads can't, and softmax normalization over the
union of two heads' keys is itself a richer competition. Found, like most things here, by
trying it.

## 8. Partial key offset — record #49

On long-window layers only, the **stationary** (non-rotated — remember half-truncated RoPE,
doc 02 §1) half of each key is shifted one position forward:

```1093:1095:train_gpt.py
            if key_offset:
                # shift keys forward for the stationary head dims. Enables 1-layer induction.
                k[:, 1:, :, self.head_dim // 2:] = k[:, :-1, :, self.head_dim // 2:]
```

Why this is brilliant: the classic **induction head** circuit ("we're at token A; last time A
appeared, what came after it?") normally needs *two* layers — one to copy each token's
predecessor identity into its key, one to match against it. Shifting the content half of the
key by one position bakes step one into the architecture: position \(j\)'s key now
advertises "token \(j-1\) was X" on its stationary dims, so a single layer can match
"current token = X" → attend to \(j\) → copy \(v_j\) (what followed X). One-layer induction,
zero extra FLOPs. (Long-window layers only, because induction needs reach.)

## 9. Learnable XSA — record #82

After computing the attention output \(y\), subtract a learned per-head fraction of its
component along the (normalized) value direction \(\hat v\):

```1127:1131:train_gpt.py
        if attn_args.xsa_alpha is not None and not self.paired:
            vn = F.normalize(v, dim=-1, eps=1e-4)
            proj = (y * vn).sum(-1, keepdim=True)
            alpha = torch.tanh(attn_args.xsa_alpha).type_as(y).view(1, 1, self.num_heads, 1)
            y = y - alpha * proj * vn
```

Causal attention always includes the current position among its keys, so \(y\) is
contaminated by a "copy of myself" component (the diagonal of the attention matrix). XSA
("cross-token subtraction attention", arXiv:2603.09078) lets each head learn to cancel the
part of its output aligned with its *own* value — sharpening the output toward genuinely
*other-token* information. `tanh(0) = 0` at init: another fade-in-from-identity component
(zero-init principle, doc 02 §2.3). Applied only on the 6 non-paired attention layers.

## 10. Max-seq-len schedule and the data connection — records #26, #72

Two attention-relevant data facts (full treatment in doc 05):
- Batches are built from **whole documents** (each sequence starts at a BOS token, #26), so
  `cu_seqlens` reflects real document boundaries.
- Documents are truncated to a **max_seq_len that is itself scheduled**: 896 tokens for the
  first third of training, 2048 after (#72). Same logic as window warmup — early training
  can't use long documents, so don't pay attention costs (or lose batch diversity) for them.

## 11. Where attention compute stands now

Tally of what this document did to the original "dense 1024" attention:

| Dimension | llm.c | Now |
|---|---|---|
| Sequence semantics | arbitrary 1024-token slices | whole documents, ≤896→2048, packed varlen |
| Visibility | everything before you (within slice) | sliding window, 128→1664 tokens (2560 at val), short for 8 layers / long for 2 |
| Kernel | dense SDPA | FlashAttention-3 varlen with window support |
| Heads | 12 × 64-dim, independent | 6 × 128-dim; paired on 4 layers; gated; XSA-corrected |
| Positions | learned absolute | half-truncated RoPE + scheduled YaRN |
| Layers with attention | 12 | 10 (layer 6 deleted, layer 0's job absorbed by smear/bigrams) |
| Special structure | — | key offset (1-layer induction) on long layers |

Per-token attention FLOPs are a small fraction of the original, while *effective* context
went from 1024 to 2560. That's the speedrun in miniature: spend where it matters, schedule
everything, and let eval-time configuration differ from training wherever the rules allow.

Next: [05 — Data & schedules](05_data_and_schedules.md).
