# 02 — Architecture: Every Change to the Model Itself

This document walks through every modification to the *network* in roughly the order it
entered the speedrun. Two organizing principles to carry with you:

1. **The residual stream is a bus** (doc 01 §2.2). Most tricks here are about giving layers
   better *read* access (skip connections, value embeddings, bigrams) or better-calibrated
   *write* access (zero-init, lambdas, gates) to that bus.
2. **A 124M model trained on <0.4B tokens is data-starved.** Anything that makes raw token
   identity more directly available, or makes early training better-conditioned, pays off
   disproportionately. Many of these tricks (softcap, key offset, smear) impose *structure*
   that might not help — might even hurt — at large scale. That's fine; this is a speedrun.

Attention-internal changes (windows, RoPE scheduling, paired heads) are detailed in
[doc 04](04_attention_and_context.md); the optimizer in [doc 03](03_optimizers.md).

---

## 1. Rotary position embeddings (RoPE) — record #2

**Replaced:** learned position embedding table.

Instead of *adding* a position vector to the token embedding, RoPE *rotates* each
query/key vector by an angle proportional to its position. Pair up the dimensions of
\(q\) into 2D coordinates \((q^{(1)}, q^{(2)})\) and rotate pair \(m\) at position \(t\)
by angle \(t\,\omega_m\), where the frequencies \(\omega_m\) span from fast to slow.

Why this is better than added position vectors:
- The attention score \(q_i \cdot k_j\) then depends on positions only through the
  **relative offset** \(i - j\) (rotating both vectors by the same angle preserves their dot
  product). Relative position is what language actually cares about.
- It consumes **zero residual-stream capacity** — position lives in the q/k geometry, not on
  the bus.
- It removes a learned parameter table (less for the optimizer to do).

The speedrun's RoPE has two extra tweaks (both record #17, @YouJiacheng):
- **Half-truncated RoPE:** only half the head dimensions get rotated; the rest are left
  position-independent. Some attention work is positional ("the previous token"), some is
  purely content-based ("any mention of Paris") — giving each its own subspace helps both.
  In code, the frequency vector is literally zero-padded for the second half:

```998:1002:train_gpt.py
    def reset(self):
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=self.head_dim//4, dtype=torch.float32, device=device)
        angular_freq = angular_freq.repeat_interleave(2)
        # half-truncate RoPE by @YouJiacheng (w/ base freq tuning)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(self.head_dim//2)])
```

- **Tuned base frequency** (1/1024 rather than the conventional 1/10000): with short
  attention windows, you want the rotation spectrum matched to the actual range of offsets.

RoPE later becomes *dynamic* via YaRN when attention windows grow mid-training — doc 04 §5.

## 2. The "modern architecture" record — #5 (15.2 min, the biggest single jump)

Four changes landed together and cut 10 minutes:

### 2.1 ReLU² activation

GELU → \(\phi(z) = \max(0, z)^2\) in the MLP, worth ~1–2% (arXiv:2109.08668). Intuition:
squaring gives a sharper, sparser nonlinearity (exactly zero for half its inputs, superlinear
growth for positive ones) which appears to be a slightly better fit for the "key-value
memory" role of the MLP. It's also dirt cheap, and later gets its own fused kernel (doc 06).

### 2.2 QK-norm

Apply RMSNorm to queries and keys, per head, before computing attention scores:

```1088:1088:train_gpt.py
        q, k = norm(q), norm(k) # QK norm @Grad62304977
```

Without it, nothing stops \(\|q\|\|k\|\) from drifting; large dot products → saturated
softmax (≈ one-hot) → vanishing gradients through attention → instability, especially with
high learning rates. QK-norm pins the score scale, which *lets you train much more
aggressively*. This is a recurring speedrun meta-pattern: **stability tricks are speed
tricks**, because the binding constraint on the learning rate is always "the run blows up."
(With both vectors normalized to length \(\sqrt{d_h}\), the softmax scale becomes a free
parameter — the speedrun sets `attn_scale = 0.1`, tuned, instead of \(1/\sqrt{d_h}\).)

### 2.3 Zero-initialized projections

Every "write to the bus" matrix — attention output projection \(W_O\), MLP second layer
\(W_2\), and the LM head — is initialized to **zero**:

```1240:1242:train_gpt.py
        with torch.no_grad():
            self.mlp_bank[:, 0, :, :].uniform_(-bound, bound)  # c_fc
            self.mlp_bank[:, 1, :, :].zero_()  # c_proj - zero init suggested by @Grad62304977
```

At initialization the model is then *exactly* the identity on the residual stream: every
block writes nothing, and the network starts as "embedding → norm → head". Layers fade in
gradually as their output projections grow. This removes the random garbage that randomly
initialized deep networks inject into early training (the muP-inspired view: the correct
initialization scale for these projections in the infinite-width limit is ~0 anyway).
Later refined by record #64: V and O get small *nonzero* tuned inits (`0.5 * d^-0.5`
uniform), which turned out slightly better than exactly zero for attention.

### 2.4 Padded vocabulary

50,257 → 50,304 (next multiple of 128). The extra 47 token slots are never used; they exist
so the LM-head matmul dimensions are multiples of the GPU's tile sizes. A pure systems win
bundled into an architecture record. (Lesson: ugly numbers waste tensor cores.)

## 3. Untied embedding and head — record #8

Tied weights force one matrix to serve two very different jobs: "token id → useful input
vector" and "final hidden state → token scores". Untying them costs 38M parameters
(memory, optimizer state) but lets each specialize, and was worth 1.4 minutes at the time.
The story continues in §15 (retie-then-split, records #51/#53).

## 4. Value/embedding skips, momentum warmup, logit softcap — record #9

Three ideas in one record:

### 4.1 Embedding skip connections ("x0 injection")

Save the normalized initial embedding \(x_0\) and re-inject it at every layer with a learned
per-layer coefficient. In the modern code this is the `x0_lambdas` path:

```1395:1396:train_gpt.py
        x0_inject = tuple(x0 * x0_lambdas[i] for i in range(self.num_layers))
        bg_inject = (None,) + tuple(x0_bigram * bigram_lambdas[i] for i in range(1, self.num_layers))
```

Why: in a residual network, by layer 8 the original token identity is buried under everything
the previous layers wrote. Deep layers often still need it ("what literal token am I?"). A
direct, learned-strength wire from \(x_0\) to every layer makes that information free,
instead of forcing the network to spend capacity preserving it.

### 4.2 Value residual / value embeddings (precursor)

Mix some of the *first layer's* value vectors into every later attention layer's values
(Zhou et al. 2024, "value residual learning"). This evolved into full value embeddings (§7).

### 4.3 Logit softcap

Squash the logits with a bounded function before the softmax+loss. Originally (Gemma-2 style)
\(z \mapsto 30\tanh(z/30)\), then 15 (#18), then shifted/asymmetric forms; today:

```1477:1478:train_gpt.py
            logits = self.lm_head(x)
            logits = 23 * torch.sigmoid((logits + 5) / 7.5)
```

i.e. logits are squashed into the *asymmetric* range \((0, 23)\) (record #54: the shift +5
and asymmetric range beat the symmetric version; cross-entropy cares more about resolution
near the top of the range than the bottom). Why capping helps at all: it bounds the loss's
sensitivity to any single logit, preventing extreme-confidence blowups and (crucially)
keeping the gradient magnitudes flowing into the LM head in a tight, predictable range —
which is also what makes the **FP8** head matmul (doc 06 §2) viable. Note the rules-lawyering
beauty: the softcap is part of the *model*, so the probability model stays valid.

Also in record #9: **momentum warmup** for Muon (doc 03 §6.4) — schedules begin to spread.

## 5. Bfloat16 activations — record #10

Cast nearly all activations (and later weights) to bf16, fp32 only where precision is load-
bearing (norms' accumulations, optimizer state, loss). Halves memory traffic for every
memory-bound op. Details and the precision philosophy: doc 06 §1.

## 6. U-net skip connections & "double LR" — record #11

Connect early layers to late layers directly (encoder-decoder style: layer \(i\)'s output is
added, with a learned weight, into layer \(n-i\)'s input). The motif survives today in
specific, heavily-tuned forms:

- the **layer 3 → layer 6** gated skip (layer 6 is also where attention is deleted — see §10):

```1411:1412:train_gpt.py
            if i == 6:
                x = x + skip_gate_out * cache[3]
```

- the cached snapshots `cache[0]`, `cache[3]`, `cache[7]`, `cache[9]` that feed MUDD (§19)
  and the final-layer recombination — these are the descendants of the U-net idea, refined
  through records #45 ("refine skip arch"), #73 (partitioned hyperconnections) and #77
  (simplified back to a single saved activation).

Why skips help a shallow-ish net: they shorten the gradient path to early layers and let late
layers consult less-processed representations. "Double LR" was an early observation that with
better-conditioned architecture, the stable learning rate doubles — stability → speed again.

## 7. Value embeddings — records #14, #15, #16, #17, #63, #65, #70

The single most "speedrun-flavored" architecture family. A **value embedding (VE)** is an
extra learned table mapping token id → vector, whose output is added not to the residual
stream but **directly to the value vectors inside attention**:

```1379:1382:train_gpt.py
        ve = self.value_embeds.view(5, self.vocab_size, -1)[:, input_seq]
        # Shifted .01 ... 234 structure on token value embeddings by @photomz
        ve = [None, ve[0], ve[1], *self.gate_filler_nones, ve[2], ve[3], ve[4]]
```

So when head \(h\) at position \(i\) attends to position \(j\), what it copies is
\(v_j + \text{VE}(t_j)\) — partly computed context, partly **raw token identity**. Think of
it as giving attention a clean, unprocessed copy of "what token is actually at position j",
bypassing all intermediate layers.

Why it's so effective *here*: with very few training tokens, token-level statistics are the
easiest thing to learn, and VEs give them a dedicated, high-bandwidth path (50304×768 params
each — but embedding parameters are nearly free at runtime, since only T rows are touched per
step; a 768×768 matrix costs a matmul *every token*, an embedding costs a lookup).

The family's evolution is a case study in tuning:
- #14: VEs added to every layer.
- #15: U-net pattern (first layers share VEs with mirrored last layers).
- #16/#17: *fewer* VEs (sharing, then sparsifying — middle layers don't need them).
- #63: untie the shared ones (capacity was worth it again at the shorter regime).
- #65: store all 5 as one fused parameter (optimizer/comms efficiency).
- #70: final layout `[None, 0, 1, None×5, 2, 3, 4]` — first layer none, layers 1–2 and the
  last three get their own. Early layers want raw tokens; the middle wants none.
- Each VE addition is **gated** (§14) — a tiny learned network decides per-token, per-head
  how much VE to mix in (record #55, refined #70).

## 8. FlexAttention and the long-context jump — record #12 (5.03 min)

Architecture-adjacent but transformative: replacing dense 1024-token attention with block-
sparse attention over much longer sequences. Full story in doc 04. Mentioned here because it
changed what "the model" is: from this point the model sees *documents* (up to 64K context
then, 2048 now) rather than arbitrary 1024-token chunks.

## 9. FP8 head + offset logits — record #19

Run the LM head matmul (the single biggest matmul in the model: \(T \times 768 \times 50304\))
in 8-bit floating point. Plus a subtle trick: decay the LR to 0.1× instead of 0.0 at the end
of training (a model still learning at the end beats one parked at lr≈0). FP8 mechanics in
doc 06 §2.

## 10. Layer surgery: dropping attention and MLP — records #17, #30, #35

The speedrun repeatedly found that **not all sublayers earn their cost**:
- #17 dropped an attention layer (12 attn → 11) with negligible loss impact.
- #30 dropped the first MLP.
- #35 dropped the first attention layer entirely; the model now has **11 layers, and layer 6
  has no attention** (replaced by the gated layer-3 skip, §6).

Why this works: adjacent transformer layers are partially redundant; the marginal layer adds
less than its FLOP cost near the loss target. Also note the asymmetry — *early* layers proved
most droppable, consistent with the "early layers mostly need raw token info" picture (which
VEs and bigrams supply more cheaply).

## 11. Sparse attention gate — record #28

Each attention layer gets a per-head **output gate**: a sigmoid of a linear function of (a
12-dim slice of) the layer input, multiplying the head's output:

```1132:1132:train_gpt.py
        y = y * torch.sigmoid(F.linear(x[..., :12], attn_gate_w)).view(B, T, self.num_heads, 1)
```

Why "sparse": the gate reads only the first 12 of 768 channels — enough signal to decide
"should this head fire on this token?", at ~1/64 the cost, and those 12 channels specialize
into gate-control channels. The gate gives heads a way to cleanly switch off for tokens where
they'd otherwise write noise (softmax always outputs *something*, even when nothing upstream
is relevant — gating fixes that). Variants of this idea now gate VEs and the skip connection
too (§14). See also "attention sinks" literature — gates serve a similar role to letting
heads attend to nothing.

## 12. Smear — record #34

Mix a little of token \(i-1\)'s embedding into token \(i\)'s, with a learned gate:

```1385:1387:train_gpt.py
        # smear token embed forward 1 position @classiclarryd
        smear_gate_out = smear_lambda * torch.sigmoid(self.smear_gate(x[1:, :self.smear_gate.weight.size(-1)]))
        x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
```

This is a one-token lookback for free — a huge fraction of attention layer 0's job in small
models is literally "copy the previous token" (that's why induction heads matter), so doing
it with an elementwise op saves attention capacity for harder things. (It also pairs with
dropping early attention, §10 — smear replaces part of what those layers did.)

## 13. Backout & exponential residual decay — records #40, #45

Two tweaks to the bus dynamics:
- **Backout (#40):** at the end of the network, *subtract* a portion of an intermediate
  activation — the final layers' job is refinement, and removing a stale mid-network
  component sharpens the head's input. Today this lives as the `-0.5` coefficient on
  `cache[7]` absorbed into the post-loop MUDD bias init (`bs_init[1, 1] = -0.5/scale`).
- **Exponential decay of residual stream (#45):** each sublayer scales the bus slightly
  *up* before adding its contribution — `resid_lambdas` initialized to \(\sqrt{1.1}\) per
  sublayer (≈1.1× per layer), learnable, Adam-managed. Equivalently: older writes to the bus
  decay geometrically relative to newer ones. Recency-weighting the bus turns out to be the
  right prior, and making it learnable lets layers deviate where needed.

## 14. Gates everywhere — records #28, #32, #55, #70

By late 2025 the design language is consistent: **every optional write to the bus gets a
cheap, learned, input-dependent gate**, almost always of the form
`σ(Linear(first-few-channels))`:

| Gate | What it modulates | Code |
|---|---|---|
| `attn_gate_bank` | each attention head's output | §11 |
| `ve_gate_bank` | value-embedding mix-in, per head (reads 6 channels of x *and* 6 of the VE) | `2*sigmoid(...)` so it can amplify up to 2× |
| `smear_gate` | previous-token smear | §12 |
| `skip_gate` | layer 3→6 skip | §6 |
| `sa_lambdas` / `post_lambdas` / `resid_lambdas` / `x0_lambdas` / `bigram_lambdas` | plain learned scalars (not input-dependent) scaling QKV input, attention/MLP outputs, bus decay, x0/bigram injections | §4.1, §13 |

Two engineering notes that became records of their own: scalars learn better with **higher
Adam β (smoothing)** and **freezing during schedule transitions** (#52), and multiplying
lambdas into the *weights* rather than activations (#47, #48) saves a kernel launch and a
read-modify-write over the whole activation tensor — same math, less memory traffic.

## 15. The embedding-tying saga — records #51, #53

- #51: **Re-tie** embed and LM head (undoing #8!) — at 1500-ish steps, halving those
  parameters beat the specialization win, especially since the optimizer state and gradient
  comms for a 50304×768 matrix are expensive.
- #53: **Tie, then untie at 2/3 of training.** Early on, tying is a good regularizer and
  saves work; late in training, specialization wins. So the optimizer literally copies the
  LM head's Adam state into the embedding at the split step and they diverge from there:

```1871:1872:train_gpt.py
        # Split embed from lm_head at 2/3 of training (on an odd step so Adam updates)
        self.split_step = training_schedule.split_step
```

This is the purest example of a speedrun super-pattern: **when two configurations each win in
a different phase of training, schedule the transition** (see also: batch size, windows,
seq length, MTP — doc 05).

## 16. Multi-token prediction (MTP) — record #53

Instead of predicting only token \(i+1\) at position \(i\), also predict \(i+2\) (and
initially \(i+3\)) with down-weighted losses, *through the same output head* — the per-
position loss becomes \(\sum_k w_k \cdot \text{CE}(\text{logits}_i, t_{i+k})\). The weights
follow a schedule `[1, 0.5, 0.25→0] → [1, 0.5→0] → [1]`: auxiliary targets help early
(richer gradient signal per token, a denoising/lookahead regularizer), but become a tax late,
so they're annealed away. By the final third, the model is a pure next-token predictor again
(so validation is unaffected). Implemented inside the fused cross-entropy kernel (doc 06 §3).

## 17. Bigram hash embeddings — records #62, #68, #71, #83

The biggest single jump of the modern era (#62 cut 5.7 seconds). Add an embedding indexed by
a **hash of the (previous, current) token pair**:

```1574:1581:train_gpt.py
    rand_int_1 = 36313
    rand_int_2 = 27191
    mod = args.bigram_vocab_size-1
    x = x.to(torch.int32)
    out = torch.empty_like(x, pin_memory=True)
    out.copy_(x)
    out[0] = mod
    out[1:] = torch.bitwise_xor(rand_int_1 * out[1:], rand_int_2 * out[:-1]) % mod
```

- The table has ~754k rows (`50304 × 15`) of dimension **192** (= a quarter of model_dim),
  injected into the first 192 channels of the bus with per-layer learned `bigram_lambdas`.
- Hashing means collisions: ~2.5B possible bigrams → 754k rows. That's fine — frequent
  bigrams dominate gradients and effectively own their rows; rare ones get noise, and the
  network learns to rely on the signal only where it's reliable.
- **Sign trick (#83, current record):** multiply each row by a *fixed random ±1 vector*
  selected by a second hash (XOR-based) of the bigram:

```1374:1377:train_gpt.py
        sign_idx = torch.zeros_like(input_seq)
        sign_idx[1:] = (input_seq[:-1] ^ input_seq[1:]) % self.bigram_sign_table.shape[0]  # (8192,)
        bigram_signs = self.bigram_sign_table[sign_idx]                                    # (seq, bigram_dim)
        x0_bigram = (self.bigram_embed(bigram_input_seq) * bigram_signs)[None]             # (1, seq, bigram_dim)
```

  Two different bigrams that collide in the main hash almost surely get *different* sign
  vectors, so their contributions are decorrelated (random-feature / sketching idea: the
  same trick that makes count-sketch work). Collisions go from "shared row = shared meaning"
  to "shared row = orthogonal-ish noise", which the model tolerates much better.

Why bigrams at all? A bigram is the cheapest possible context feature — and a shocking amount
of next-token prediction is captured by "what were the last two tokens". Like VEs, this
offloads the easy statistics to a lookup table so the transformer proper can spend its depth
on actual reasoning. Systems notes (GPU-side hashing #68, sparse gradient comms #71) in
doc 06.

## 18. Paired-head attention, partial key offset, XSA — records #58, #49, #82

Attention-internal architecture; full detail in doc 04 §§6–8. One-liners:
- **Paired heads (#58):** adjacent heads share an attention pattern over interleaved streams
  — heads get pattern-diversity at half the softmax cost.
- **Partial key offset (#49):** shift the *non-rotary half* of keys forward one position in
  long-window layers → single-layer induction capability.
- **Learnable XSA (#82):** subtract a learned per-head fraction of the attention output's
  component along the value direction — a cheap "don't just copy yourself" correction.

## 19. MUDD: dynamic skip connections — record #81

The capstone of the skip-connection lineage. **MU**ltiway **D**ynamic **D**ense connections
(arXiv:2502.12170): instead of *fixed learned scalars* weighting skip sources, a tiny MLP
computes the mixture weights **per token** from the current activation:

```1326:1330:train_gpt.py
    def forward_mudd(self, x, id, num_coef):
        """Returns `num_coef` per-token MUDD coefficients from block `id` (0 or 1)."""
        x = F.gelu(F.linear(x, self.mudd_w1[id]))
        x = (F.linear(x, self.mudd_w2[id, :num_coef]) + self.mudd_b2[id, :num_coef]) * self._mudd_scale
        return x.split(1, dim=-1)
```

The speedrun's trimmed version runs MUDD at just two places:
1. **Start of the last layer** — 14 coefficients that dynamically mix `{x0, cache[7], x}`
   into both the residual stream *and* the attention values, and also *replace* that layer's
   static lambdas/gates with dynamic ones.
2. **After the loop** — 5 coefficients recombining `{cache[0], cache[7], cache[9],
   ve_bank0, cache[3]}` into the final pre-head state.

The biases are initialized so that at step 0, MUDD exactly reproduces the previous static
behavior (e.g. `bs_init[1,1] = -0.5/scale` is the old backout) — the dynamic-mixing
capability fades in from a known-good starting point. Zero-init `mudd_w2` = the same
"fade in from identity" principle as §2.3.

Progression worth internalizing: fixed skip (U-net, #11) → learned scalar per skip (#45) →
input-dependent gate per skip (#55) → full per-token learned mixtures (#81). Each step adds
expressivity exactly where the previous version was leaving loss on the table.

## 20. The current forward pass, end to end

Putting it all together — `GPT.forward` today (slightly stylized):

```
input tokens ──► embed (tied to lm_head until 2/3) ──► smear ──► norm ──► x = x0
bigram hash  ──► bigram_embed × sign_table ──► inject into x[..., :192]

for i in 0..10:                                   # 11 layers
    (layer 6: no attention — gated skip from cache[3] instead)
    attn_in = norm(cache[7] if i==10's source else x)
    v_extra = gated value-embedding (layers 1,2,8,9,10) [+ MUDD v-mix at layer 10]
    y = Attention(attn_in):  paired heads at {0,2,5,9}; sliding window
        (short or long per bm_sizes); QK-norm; RoPE+YaRN; key offset on
        long-window layers; XSA subtraction; per-head sigmoid gate
    x = resid_λ·x + post_λ·y + x0_λ·x0  (+ bigram injection)   [MUDD-dynamic at layer 10]
    x = resid_λ·x + post_λ·ReLU²MLP(norm(x))                    [MUDD-dynamic at layer 10]
    snapshot x into cache at layers {3, 7} (and 9's input)

post-loop MUDD: x += per-token mix of {cache[0], cache[7], cache[9], ve0, cache[3]}
x = norm(x)
logits = FP8 lm_head(x);  softcap 23·σ((logits+5)/7.5)
loss = Σ_k mtp_w[k] · CE(logits_i, target_{i+k})      (fused kernel during training)
```

Count the deviations from the doc-01 skeleton — there are about twenty, and every one of
them is a record. Next: the other half of "loss per step" —
[03 — Optimizers](03_optimizers.md).
