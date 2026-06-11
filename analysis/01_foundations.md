# 01 — Foundations: The Model and Training Loop We Started From

This document builds the baseline that every later optimization modifies. If you understand
this document fully, every other document in the series becomes a sequence of "we changed
*this one piece* of the picture, and here's why."

---

## 1. The task: language modeling

A **language model** assigns probabilities to text. We chop text into **tokens** — common
character chunks, not words. GPT-2's tokenizer (BPE, *byte-pair encoding*) has **50,257**
tokens; e.g. `" the"` is one token, `"transformer"` might be two (`"transform"`, `"er"`).

The model is **autoregressive**: given tokens \(t_1, \dots, t_n\), it outputs a probability
distribution over the 50,257 possible next tokens:

\[
p_\theta(t_{n+1} \mid t_1, \dots, t_n)
\]

Training data: **FineWeb**, a heavily-filtered crawl of web text, pre-tokenized into `.bin`
shards of ~100M tokens each. A special token, `<|endoftext|>` (id 50256, called **BOS/EOS**
interchangeably here), separates documents in the stream.

### The loss

Training minimizes **cross-entropy**: for each position, the negative log of the probability
the model gave the *actual* next token, averaged over all positions:

\[
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log p_\theta(t_{i+1} \mid t_1,\dots,t_i)
\]

Interpretation: loss 3.28 means the model assigns the true next token an average probability
of \(e^{-3.28} \approx 3.8\%\) — which sounds low until you remember there are 50k choices and
language is genuinely uncertain. (For reference: random guessing gives loss
\(\ln 50257 \approx 10.8\); the best huge models get below 2 on data like this.)

The speedrun's target is **validation loss**: cross-entropy on 10,485,760 held-out FineWeb
tokens the model never trains on. This measures generalization, not memorization.

> Subtle but important: the rules define the target as "assign total probability at least
> \(e^{-3.28 \times 10485760}\) to the validation tokens." So any *valid probability model*
> counts — you may evaluate with different sequence lengths or attention windows than you
> trained with (and the speedrun does exactly that; see doc 04).

## 2. The transformer, bottom-up

Here is the original GPT-2 architecture, the starting point of the speedrun. The current
model has mutated nearly every box in this diagram, but the skeleton survives.

```
tokens (integers)                              shape: (T,)
   │
   ▼
Token Embedding  +  Position Embedding         (T, 768)
   │
   ▼
┌──────────────────────────────┐
│  Transformer Block  × 12     │
│                              │
│  x = x + Attention(LN(x))    │   ← "residual stream" + attention sub-layer
│  x = x + MLP(LN(x))          │   ← residual stream + MLP sub-layer
└──────────────────────────────┘
   │
   ▼
LayerNorm                                      (T, 768)
   │
   ▼
LM Head: Linear(768 → 50257)   → "logits"      (T, 50257)
   │
   ▼
softmax → probabilities → cross-entropy loss
```

Sizes for GPT-2 small: 12 layers, model dimension \(d = 768\), 12 heads of dimension 64,
~124M parameters. (The speedrun's current model: 11 layers, \(d = 768\), 6 heads of
dimension 128 — wider heads, fewer of them, one layer removed, plus many extra components.)

### 2.1 Embeddings

A learned table `embed` of shape `(50257, 768)`: token id → vector. GPT-2 adds a second
learned table for *positions* (position 0 gets vector \(p_0\), etc.) so the model knows token
order. **The speedrun deleted learned position embeddings almost immediately** in favor of
rotary embeddings (doc 02, §1) — keep that in mind.

GPT-2 also **ties** the embedding table and the final LM head (they share the same matrix,
used as `(vocab, d)` on the way in and `(d, vocab)` on the way out). The speedrun's
relationship with tying is a saga: untied (record #8), retied (#51), then *tied for the first
2/3 of training and untied for the final 1/3* (#53) — getting the best of both.

### 2.2 The residual stream — the most important mental model

Notice the pattern `x = x + f(x)`. The vector `x` flowing down the network — the **residual
stream** — is best understood as a **shared communication bus** of width 768. Each sub-layer
*reads* from the bus (via its LayerNorm'd input), computes something, and *writes back* by
addition. Nothing is overwritten; information is only added.

This view explains a huge fraction of the speedrun's architecture tricks:
- *Skip connections from the embedding to every block* = "let every layer re-read the
  original token, in case intermediate layers garbled it."
- *Value embeddings* = "give attention layers a side-channel read of the raw token identity."
- *Gates and lambdas* (learned scalars multiplying each write) = "let the model learn how
  loudly each component writes to the bus."
- *Norms everywhere* = "keep the bus signal at a consistent magnitude so reads are stable."

### 2.3 Attention

For each position, attention answers: *which earlier positions are relevant to me, and what
should I copy from them?* Each **head** \(h\) computes, from the (normalized) residual
stream \(x\):

\[
q_i = W_Q x_i,\quad k_i = W_K x_i,\quad v_i = W_V x_i
\]

- \(q_i\) ("query"): what position \(i\) is looking for.
- \(k_j\) ("key"): what position \(j\) advertises about itself.
- \(v_j\) ("value"): what position \(j\) will hand over if selected.

The head output at position \(i\) is an average of values, weighted by query-key match:

\[
\text{Attn}(x)_i = \sum_{j \le i} \text{softmax}_j\!\left(\frac{q_i \cdot k_j}{\sqrt{d_h}}\right) v_j
\]

The \(j \le i\) constraint is **causal masking**: you can't look at the future (that would be
cheating at next-token prediction). The per-head outputs are concatenated and passed through
an output projection \(W_O\). Cost: computing all \(q_i\cdot k_j\) pairs is \(O(T^2)\) in
sequence length \(T\) — this quadratic cost is why doc 04 (attention windows) exists.

Things to tag for later, because the speedrun changes each one:
- the **scale** \(1/\sqrt{d_h}\) → becomes a learned/tuned constant (0.1, adjusted by YaRN);
- \(q, k\) magnitudes → **QK-norm** normalizes them (training stability);
- positions enter via **rotating** \(q, k\) (RoPE) instead of position embeddings;
- \(v\) gets extra additive inputs (**value embeddings**, MUDD);
- which \(j\) are visible → **sliding windows** instead of "everything before me";
- the head output gets **gated** (multiplied by a learned, input-dependent scalar).

### 2.4 The MLP

The other sub-layer is a per-position two-layer network:

\[
\text{MLP}(x) = W_2\, \phi(W_1 x), \qquad W_1: 768 \to 3072,\; W_2: 3072 \to 768
\]

with nonlinearity \(\phi = \text{GELU}\) in GPT-2 (the speedrun uses **ReLU²**, i.e.
\(\max(0,z)^2\) — doc 02 §2). The MLP is where most of the parameters and FLOPs live; it's
commonly interpreted as the network's key-value memory ("if the context looks like X, write
Y to the bus").

### 2.5 LayerNorm → RMSNorm

GPT-2 uses LayerNorm (subtract mean, divide by std, then scale+shift with learned parameters).
The speedrun uses the simpler **RMSNorm with no learnable parameters**:

\[
\text{norm}(x) = \frac{x}{\sqrt{\text{mean}(x^2)}}
\]

```945:946:train_gpt.py
def norm(x: Tensor):
    return F.rms_norm(x, (x.size(-1),))
```

Why this matters more than it looks: it makes every read from the residual stream
*scale-invariant* and removes a learned parameter that the optimizer would otherwise have to
manage. Cheap, stable, fewer moving parts.

## 3. Training: how the weights actually change

### 3.1 The loop

```python
for step in range(num_steps):
    inputs, targets = next(data_loader)        # a batch of token sequences
    loss = model(inputs, targets)              # forward pass
    loss.backward()                            # backward pass: compute ∂loss/∂θ for all θ
    optimizer.step()                           # update weights using gradients
    optimizer.zero_grad()
```

- **Forward pass:** run the model, compute loss. Activations (intermediate results) are kept
  in memory for the backward pass.
- **Backward pass (backpropagation):** the chain rule, applied mechanically from loss back to
  every parameter, producing a gradient tensor `θ.grad` the same shape as each parameter.
  Costs roughly **2×** the forward pass FLOPs.
- **Optimizer step:** move each parameter a little in the direction that reduces loss.

### 3.2 Batches

One step processes a **batch** of many sequences — in llm.c, 524,288 tokens (0.5M) per step;
in the current record, a *schedule* from 131,072 up to 393,216. Why batch at all? (a) GPUs
need lots of parallel work to be efficient; (b) averaging gradients over more tokens gives a
less noisy gradient estimate. But there are diminishing returns: beyond a "critical batch
size", doubling the batch barely improves the gradient while doubling the compute per step.
This tension is *the* driver of the batch-size schedule (doc 05).

### 3.3 SGD, momentum, Adam — the 60-second version

(Doc 03 redoes this carefully; here is just enough to define the baseline.)

- **SGD:** \(\theta \leftarrow \theta - \eta g\). Just follow the gradient with learning rate η.
- **Momentum:** keep a running average of gradients \(m \leftarrow \beta m + g\) and step along
  \(m\). Smooths noise, accelerates consistent directions.
- **Adam:** additionally tracks a running average of *squared* gradients \(v\), and steps
  \(\theta \leftarrow \theta - \eta\, m / (\sqrt{v} + \epsilon)\). Effect: every coordinate
  gets a step of roughly the same size, regardless of its typical gradient magnitude. This
  per-coordinate normalization made Adam the default for transformers for years.
- **AdamW:** Adam plus **decoupled weight decay** — each step also shrinks weights by
  \(\eta \lambda \theta\), a regularizer applied separately from the gradient.

The llm.c baseline uses AdamW with a warmup-then-cosine-decay learning-rate schedule. The
speedrun's first record was literally "tune the AdamW learning rate properly" (45 → 31 min —
let that sink in: the cheapest record ever was *hyperparameter tuning*).

### 3.4 Why "fewer steps at the same loss" is possible at all

Cross-entropy training of a 124M-parameter model is nowhere near any information-theoretic
limit at this scale. The gradient signal is noisy, the optimizer is crude, the architecture
wastes capacity, and the data is processed in an arbitrary order. Every record exploits one
of these slack resources. The speedrun's empirical answer to "how much slack was there?" is:
*at least 30× worth*.

## 4. The hardware: what an H100 wants

You cannot understand the systems half of the speedrun without three facts about GPUs:

1. **GPUs are throughput machines.** An H100 does ~1000 TFLOP/s of bf16 matrix math
   (~2000 with FP8) but only ~3.35 TB/s of memory bandwidth. A kernel that does little math
   per byte moved is **memory-bound** — most elementwise ops are. Big matrix multiplies are
   **compute-bound** and run near peak. Rule of thumb: matmuls are nearly free *per byte*;
   everything else is plumbing. This is why "fuse three elementwise ops into one kernel"
   (doc 06) is worth real milliseconds — it's about trips to memory, not arithmetic.
2. **Lower precision = faster.** fp32 (4 bytes) → bf16 (2 bytes) → FP8 (1 byte): each halving
   doubles both matmul throughput (more tensor-core ops) and effective memory bandwidth. The
   challenge is keeping the *training math* stable with fewer bits — a recurring theme
   (bf16 activations, FP8 LM head, uint16 "mantissa tracking" in the optimizer).
3. **8 GPUs must talk.** Training is **data-parallel**: each GPU holds a full model copy and
   processes 1/8 of each batch; gradients must then be **averaged across GPUs** (over NVLink)
   every step. That communication is pure overhead unless you hide it under computation —
   the subject of several records (doc 06 §4).

Also relevant: **`torch.compile`** traces the Python model into one optimized graph
(fusing ops, generating kernels). The whole training script is built around keeping that
graph static — dynamic shapes or data-dependent control flow force recompilation, which is
why you'll see odd-looking patterns like 0-D CPU tensors for schedule values (doc 06 §5).

## 5. The llm.c baseline, concretely

The starting line (May 2024), so you can appreciate the deltas:

| Component | llm.c baseline (45 min) | Current record (~80 s) |
|---|---|---|
| Layers | 12 (each: attention + MLP) | 11, with attention deleted from layer 6, plus many extra modules |
| Positions | Learned position embeddings | Rotary (RoPE) + YaRN, half-truncated |
| Nonlinearity | GELU | ReLU² (fused Triton kernel) |
| Norms | LayerNorm (learned) | Parameter-free RMSNorm, plus QK-norm |
| Attention | Dense causal, 1024-token sequences | FlashAttention-3, variable-length docs up to 2048, scheduled sliding windows (128–2560 tokens), paired heads, gates, key offset |
| Embedding/head | Tied | Tied for 2/3 of training, then untied; FP8 head with softcap; separate *value* embeddings, *bigram hash* embeddings, *smear* |
| Optimizer | AdamW, one for everything | Muon-family (NorMuon + Polar Express) for matrices, custom Adam for the rest, fully sharded across GPUs, alternating-step Adam, cautious weight decay |
| Precision | Mostly fp32/bf16 mixed | bf16 weights/activations, FP8 head matmuls, fp32 only where it matters |
| Schedules | LR warmup + cosine | Joint schedules over LR, batch size, seq length, attention windows, MTP weights, momentum, weight decay, embed-tying |
| Data order | Fixed-length 1024-token slices | Document-aligned variable-length batches (BOS-aligned, max-len capped) |
| Tokens consumed | ~10B | < 0.4B |
| Steps | ~19k | 1385 |

Every cell of that right-hand column is explained somewhere in docs 02–06.

## 6. Vocabulary checklist

Before moving on, make sure these all mean something to you (each is used freely later):

token · BOS/EOS · cross-entropy · logits · softmax · residual stream · attention head ·
query/key/value · causal mask · MLP / FFN · RMSNorm · embedding tying · forward/backward
pass · gradient · batch / batch size · learning rate · momentum · Adam · weight decay ·
data-parallel · all-reduce (= average a tensor across GPUs) · bf16 · memory-bound vs
compute-bound · `torch.compile`

Next: [02 — Architecture](02_architecture.md), where we mutate this skeleton ~25 times.
