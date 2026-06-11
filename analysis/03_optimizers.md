# 03 — Optimizers: From SGD to Muon, Polar Express, and NorMuon

This is the speedrun's deepest technical thread, and its most influential export: the **Muon
optimizer**, invented here (record #3), is now used far beyond this repo. We build it from
first principles, then trace every refinement up to the current `NorMuonAndAdam`.

---

## 1. What an optimizer is actually choosing

Every first-order optimizer has the same skeleton:

\[
\theta \leftarrow \theta - \eta \cdot \text{update}(g, \text{state})
\]

where \(g = \nabla_\theta \mathcal{L}\). The design space is: *how do you transform the raw
gradient into an update?* Three classical answers:

- **SGD:** \(\text{update} = g\). Follow the slope.
- **SGD + momentum:** \(m \leftarrow \beta m + g\); \(\text{update} = m\). A leaky running sum:
  noise (which flips sign step to step) cancels, persistent directions accumulate.
  **Nesterov** momentum evaluates slightly "ahead": \(\text{update} = g + \beta m\) — a small
  but consistently-helpful variant the speedrun uses.
- **Adam:** also track second moments \(v \leftarrow \beta_2 v + (1-\beta_2) g^2\), and use
  \(\text{update} = \hat m / (\sqrt{\hat v} + \epsilon)\) (hats = bias correction). Each
  *coordinate* is normalized by its own typical gradient scale, so all coordinates move at
  roughly equal speed.

Adam's per-coordinate view is its weakness too: it treats a 768×3072 weight **matrix** as
2.4M unrelated scalars. But a weight matrix isn't a bag of scalars — it's a *linear map*,
and what matters to the network is how it transforms vectors.

## 2. Why matrices want a different update: the spectral view

Take any matrix update \(\Delta W\) and look at its **singular value decomposition (SVD)**,
\(\Delta W = U \Sigma V^\top\): a rotation, a per-direction stretch \(\Sigma\), another
rotation. The singular values \(\sigma_1 \ge \sigma_2 \ge \dots\) tell you how strongly the
update acts in each direction.

Empirical fact about transformer gradients: the gradient (and momentum) matrices for the
hidden linear layers are **extremely low-rank-ish** — a few large singular values dominate.
SGD/Adam therefore push hard in a handful of directions and barely move the rest. The few
dominant directions get learned fast then *over*-driven, while the long tail of useful-but-
faint directions crawls.

**Muon's core move:** take the momentum matrix \(M\) and replace it with its *orthogonalized*
version

\[
\text{NewtonSchulz}(M) \approx UV^\top \quad\text{where } M = U\Sigma V^\top
\]

i.e. **set all singular values to 1** while keeping the singular directions. Every direction
the gradient cares about now moves at the same rate.

Two complementary ways to understand why this is principled, not a hack:

1. **Steepest descent in the right norm.** Vanilla SGD is steepest descent under the
   Euclidean norm — "biggest loss decrease per unit of \(\|\Delta W\|_F\)". But what we
   should constrain is how much the layer's *function* changes: \(\|\Delta W x\|\) for
   typical inputs \(x\), which is governed by the **spectral norm** (largest singular value).
   Solving "maximize \(\langle G, \Delta W\rangle\) subject to \(\|\Delta W\|_2 \le 1\)"
   gives exactly \(\Delta W = UV^\top\). So Muon = steepest descent where distance is
   measured by how much the layer's behavior changes (Bernstein & Newhouse, 2024). It's
   also Shampoo-without-accumulation: the classic second-order preconditioner, degenerated
   to its memoryless case, lands on the same \(UV^\top\).
2. **Balanced feature learning.** Orthogonalizing is the maximal preconditioner that keeps
   the update's direction information: it equalizes learning across all the subspaces the
   gradient identifies, instead of letting the top few singular directions hog the step.

The measured result that made it a record: **~1.5× better sample efficiency than tuned AdamW**
(actually +35% on first contact, ~1.35×→1.5× with tuning), at <2% wallclock overhead and with
*less* memory than Adam (one momentum buffer; no second-moment buffer for matrices).

### What Muon is *not* for

Embeddings (rows are independent lookup entries, not a linear map on the bus), the LM head,
scalars, gate vectors — none of these has the "linear operator" structure. They keep Adam.
The split is explicit in the code: `optim: "normuon"` for `qk_bank/vo_bank/mlp_bank`,
`optim: "adam"` for everything else.

## 3. Newton–Schulz: orthogonalizing without an SVD

An SVD per matrix per step would be hopelessly slow (and GPU-unfriendly). Instead, Muon uses
a fixed-point iteration built entirely from **matmuls** — the one thing GPUs are great at.

The quintic Newton–Schulz iteration: normalize \(X_0 = M / \|M\|_F\), then repeat 5×:

\[
X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k
\]

Why this works: if \(M = U\Sigma V^\top\), every iterate stays of the form
\(U f(\Sigma) V^\top\) — the iteration acts *only on the singular values*, applying the
scalar polynomial \(p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5\) to each. Choose \(a,b,c\)
so that repeated application of \(p\) drives every \(\sigma \in (0, 1]\) toward 1, and you've
computed \(UV^\top\) with 15 matmuls.

The speedrun's signature refinements (found via CIFAR-10 speedrunning, of all places):

- **Non-convergent coefficients.** The textbook choice converges \(\sigma \to 1\) precisely
  but slowly. The tuned coefficients \((3.4445, -4.7750, 2.0315)\) maximize \(p'(0)\) —
  i.e. they slam the *tiny* singular values upward as fast as possible — at the cost of
  oscillating in \([0.68, 1.13]\) instead of converging to 1. **The variance doesn't
  matter**: an update direction whose singular values wobble ±30% around 1 is empirically
  just as good, and you save iterations. Classic speedrun thinking — relax the part of the
  spec nobody actually needs.
- **bfloat16 stability.** Newton–Schulz tolerates half precision (Shampoo-style inverse
  p-th roots don't), so the whole orthogonalization runs in bf16 on tensor cores.
- **Transpose if wide.** For a \(m \times n\) matrix with \(m > n\), do the iteration on
  \(X^\top X\) (\(n \times n\)) rather than \(X X^\top\) (\(m \times m\)) — same result,
  smaller intermediate. (Today: custom `XXT`/`XTX` Triton kernels exploit the symmetry of
  these products to skip nearly half the work — doc 06 §3.)

## 4. Polar Express — record #38

Newton–Schulz uses the *same* polynomial every iteration. **Polar Express**
(arXiv:2505.16932) optimizes a *different* \((a_k, b_k, c_k)\) per iteration, chosen to be
minimax-optimal for the range of singular values expected *at that iteration*. Look at the
actual coefficients:

```161:167:train_gpt.py
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323)
]
```

The first iteration is wildly aggressive (slope 8.16 at zero — it can afford to be, since
after Frobenius normalization all σ are tiny), then later iterations get progressively
gentler as the σ's approach 1. Same 5 iterations, strictly better approximation of
\(UV^\top\) ⇒ slightly better loss per step ⇒ record. The input is pre-scaled by
\(1/(\|X\|_F(1+\epsilon))\) with a 2% safety factor so the σ's stay inside the polynomial's
domain of attraction.

Also fused here (in `polar_express()`): the Nesterov momentum update runs in fp32 *inside
the same compiled graph*, then casts to bf16 for the iteration — no fp32 momentum tensor
ever hits main memory between the two stages.

## 5. Distributing Muon — records #6, #21*, #24, #36, #48, #61, #80

Orthogonalization is per-matrix and not free; with 8 GPUs you don't want all 8 doing
identical work. The evolution:

1. **#6 (DistributedMuon):** round-robin — each GPU orthogonalizes 1/8 of the matrices,
   then all-gathers results.
2. **reduce_scatter instead of all_reduce (#24):** the gradient averaging itself is split —
   each GPU receives only the *slice* of summed gradients it will process
   (`reduce_scatter`), updates its slice, then `all_gather`s updated parameters. Halves
   communication volume vs all_reduce + broadcast and parallelizes the optimizer math.
3. **Parameter banks (#36, #61):** to make slicing even, all attention QKVO matrices live in
   two big stacked tensors (`qk_bank`, `vo_bank`), all MLP matrices in `mlp_bank`, padded so
   the leading dimension divides by 8. One reduce_scatter per bank instead of dozens of
   small ones (large NCCL messages are far more efficient), and the Polar Express iteration
   runs **batched** (`bmm`) over each GPU's stack of matrices.
4. **Per-head-pair orthogonalization (#80):** Q and K weights are orthogonalized in
   *pairs-of-heads* chunks (60 groups of shape 256×768) rather than as whole 6-head
   matrices. Finer granularity = each head-pair's update is independently normalized —
   empirically better, and it shards more evenly. (`vo_bank` stays per-layer:
   768×768 chunks.)

The current layout, from the code:

```1209:1219:train_gpt.py
        num_qk_groups = num_attn_layers * 2 * (num_heads // 2)  # 10 * 2 * 3 = 60
        self._num_qk_groups = num_qk_groups
        num_qk_padded = next_multiple_of_n(num_qk_groups, n=world_size)  # 64
        self.qk_bank = nn.Parameter(torch.empty(num_qk_padded, head_dim * 2, model_dim))
        self.qk_bank.reshape = (num_qk_padded, head_dim * 2, model_dim)

        # VO bank: per-layer Muon groups for V and O weights
        num_vo_real = num_attn_layers * 2  # 20
        num_vo_padded = next_multiple_of_n(num_vo_real, n=world_size)  # 24
        self.vo_bank = nn.Parameter(torch.empty(num_vo_padded, hdim, hdim))
```

A detail with a story: Muon's learning rate is scaled per matrix shape,
\(\text{lr} \times \max(1, \sqrt{m/n})\) — an orthogonal update has Frobenius norm
\(\sqrt{\min(m,n)}\) regardless of \(m\), so tall matrices need proportionally bigger steps
to move each row the same amount. MLP `c_proj` matrices additionally get a hand-tuned 2× LR
(record #48: when stored transposed for systems reasons, their effective scale changed and
had to be re-tuned — co-tuning strikes again).

## 6. NorMuon and friends: the modern update rule

### 6.1 NorMuon — records #41, #42, #48

Muon makes all *directions within a matrix* equal, but says nothing about how the update
should be scaled *row-by-row over time*. **NorMuon** (arXiv:2510.05491) adds an
Adafactor-style low-rank second moment: keep a running average of the *per-row* (or
per-column — whichever dimension is larger) mean-square of the orthogonalized update, and
normalize rows by its square root, then rescale so the overall update norm is unchanged:

```927:940:train_gpt.py
    @staticmethod
    @torch.compile(dynamic=False, fullgraph=True)
    def _apply_normuon_variance_reduction(v_chunk, second_momentum_buffer, beta2, red_dim):
        """NorMuon variance reduction. Algebraically fuses the normalization steps to minimize memory ops."""
        v_mean = v_chunk.float().square().mean(dim=red_dim, keepdim=True)
        red_dim_size = v_chunk.size(red_dim)
        v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True).mul_(red_dim_size)
        v_norm = v_norm_sq.sqrt_()
        second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
        step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt_()
        scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
        v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt_()
        final_scale = step_size * (v_norm / v_norm_new.clamp_min_(1e-10))
        return v_chunk.mul_(final_scale.type_as(v_chunk))
```

Think of it as "Adam's variance adaptation, but at row granularity instead of scalar
granularity, so it doesn't destroy the orthogonalized structure" — and the extra state is a
single vector per matrix, not a full matrix. Rows whose updates have been persistently large
get damped; quiet rows get boosted.

### 6.2 Cautious weight decay — records #43, #50

Standard decoupled weight decay shrinks every weight every step. **Cautious WD** applies
decay *only where the gradient agrees with the shrink direction*, i.e. only on coordinates
where update and weight have the same sign:

```853:857:train_gpt.py
        update = exp_avg.div(exp_avg_sq.sqrt().add_(eps)).mul_(step_size_t)
        # Cautious weight decay
        mask = (update * p_slice) > 0
        update.addcmul_(p_slice, mask, value=eff_wd_t)
        p_slice.add_(other=update, alpha=-1.0)
```

If the optimizer is actively trying to grow a weight, decaying it just fights the gradient;
masked decay regularizes without that tug-of-war. The decay strength is tied to the LR
schedule (`wd ∝ lr²` for Adam params here, `wd ∝ lr` for Muon params), so regularization
fades in proportion as the run cools down. First on Muon params (#43), extended to Adam
params (#50). Note the absurd-looking per-param multipliers (`wd_mul: 150` for the
embeddings/head!) — with masking and lr-tying, the *effective* decay is much smaller than
the nominal number; the numbers are tuned, not derived.

### 6.3 Mantissa tracking — record #57

The parameters are stored in bf16 (doc 06 §1), which has only 8 mantissa bits. Late in
training, updates become smaller than bf16's resolution — a naive `p += update` would round
to *no change at all* and learning would stall. Fix: keep the **extra 16 low bits** of each
parameter in a side buffer of `uint16`, and do the update in reconstructed fp32:

```916:925:train_gpt.py
        assert p.dtype == mantissa.dtype == torch.uint16
        grad = grad.float()
        wd_factor = wd_tensor.to(torch.float32)
        lr_factor = lr_tensor.to(torch.float32)
        p_precise_raw = (p.to(torch.uint32) << 16) | mantissa.to(torch.uint32)
        p_precise = p_precise_raw.view(torch.float32)
        mask = (grad * p_precise) >= 0
        p_precise.copy_(p_precise - (p_precise * mask * wd_factor * lr_factor) - (grad * lr_factor))
        p.copy_((p_precise_raw >> 16).to(torch.uint16))
        mantissa.copy_(p_precise_raw.to(torch.uint16))
```

This works because a bf16 number *is* the top 16 bits of the corresponding fp32 number —
so `(bf16 << 16) | mantissa` literally reassembles full fp32 precision. You get fp32-quality
optimization while the forward/backward pass (which is precision-tolerant) reads compact
bf16 weights. The fp32 "master copy" of mixed-precision training, stored as two uint16
halves, one of which doubles as the live weight.

### 6.4 Momentum & beta schedules — records #9, #52, #57

- Muon momentum **warms up** 0.85→0.95 over 300 steps (early gradients change fast — a long
  memory hurts; later they stabilize — a long memory helps), and **cools back down** to 0.85
  in the last 50 steps (end-of-run gradients should act on the final weights, not on
  600-step-old history).
- Scalars/gates get **higher betas** (0.9, 0.99) than the giant embeddings (0.5–0.75, 0.95):
  a single scalar's gradient is incredibly noisy, so smooth it hard; embedding rows are hit
  rarely but with strong signal, so respond fast (#52, #57).
- Scalars are **frozen during schedule transitions** (#52): when batch size/windows jump,
  gradients are momentarily out-of-distribution; don't let the sensitive scalars chase them.

## 7. Adam's half of the system

The non-matrix parameters (embeds, LM head, VEs, bigram table, all gates/lambdas) use a
hand-rolled compiled Adam with the same comms machinery. Notable speedrun-isms:

- **Adam every other step (#39, #56).** Adam params are updated only on odd steps, with
  gradients *accumulated* across the pair (`param.grad` isn't cleared on even steps).
  Embedding-type gradients are sparse and noisy; halving update frequency halves optimizer
  + comms cost for those tensors with no loss penalty. Muon params still update every step.
- **One unified optimizer object (#61).** Earlier: separate Muon and Adam optimizers with
  backward hooks. Now: a single `NorMuonAndAdam` with two explicit orderings —
  `scatter_order` (launch gradient reductions, biggest comms first) and `work_order`
  (do update math: small/fast params first while big reductions are still in flight, the
  three Muon banks last). Deterministic, hook-free overlap of communication and computation.
  Details in doc 06 §4.
- **Per-parameter everything.** Look at the `param_table` (`train_gpt.py` ~line 1809):
  every parameter has its own optimizer type, comms strategy (`replicated` all_reduce vs
  `sharded` reduce_scatter vs `sharded_sparse` for the bigram table), betas, LR multiplier
  (from 0.01× for `smear_gate` to 75× for the VE/bigram tables!), and WD multiplier. This
  table is the speedrun's empirical answer to "what does each parameter type actually want?"
  — and it's a goldmine if you're hunting for your own record, because every entry is a
  hyperparameter that was tuned under *past* conditions.

## 8. Recap: the full update path for one MLP matrix

Tracing everything above for one concrete tensor (`mlp_bank`, on GPU \(r\) of 8):

1. Backward pass produces `mlp_bank.grad` (bf16, shape (12,2,3072,768) viewed as (24,3072,768)).
2. `reduce_scatter` averages gradients across GPUs; GPU \(r\) receives rows \(3r..3r+2\)
   (its 3 matrices). Launched early (scatter_order), overlapped with other work.
3. Fp32 Nesterov momentum update, fused into…
4. …Polar Express: 5 batched iterations of \((a_k X + (b_k A + c_k A^2)X)\) with symmetric-
   matmul Triton kernels, in bf16 → orthogonalized update \(UV^\top\) per matrix.
5. NorMuon row-wise variance normalization (running row-RMS, renormalized).
6. Cautious weight decay mask + LR (with shape multiplier, and 2× for c_proj) applied in
   fp32 reconstructed from bf16-weight + uint16-mantissa; both halves written back.
7. `all_gather` broadcasts the 3 updated matrices to all GPUs.

Steps 2 and 7 hide under steps other parameters are doing; the visible cost of the whole
optimizer is a few ms per step.

Next: [04 — Attention & context](04_attention_and_context.md) — what the model is allowed
to look at, and when.
