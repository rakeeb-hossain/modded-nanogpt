# 06 — Systems & GPUs: Where the Milliseconds Actually Go

At 1385 steps and ~80 seconds total, **one step costs ~58 ms**, and a record needs to find
~1 ms somewhere. This document covers the systems half of the speedrun: precision, custom
kernels, distributed communication, and the `torch.compile` discipline that holds it all
together. The mental model from doc 01 §4 (compute-bound vs memory-bound; comms as overhead
to hide) does all the heavy lifting here.

---

## 1. Precision: the bf16 regime — records #10, #32, #37, #57

Number formats in play:

| Format | Bytes | Exponent bits | Mantissa bits | Used for |
|---|---|---|---|---|
| fp32 | 4 | 8 | 23 | optimizer math, momentum buffers, norms' accumulations, loss |
| bf16 | 2 | 8 | 7 | nearly all weights & activations |
| fp8 e4m3 | 1 | 4 | 3 | LM-head forward operands |
| fp8 e5m2 | 1 | 5 | 2 | LM-head backward gradients (more range, less precision) |
| uint16 | 2 | — | — | the "lost" low half of fp32 weights (mantissa tracking, doc 03 §6.3) |

The strategy crystallized over several records:

- **#10**: activations to bf16. Halves the bytes moved by every memory-bound op. bf16's
  trick is keeping fp32's full *exponent* range (no overflow/underflow surprises) while
  sacrificing mantissa — and SGD-like training is remarkably tolerant of mantissa noise,
  because the gradient noise floor is far above bf16's rounding error *early* in training.
- **#32**: be systematic — sweep the boundary cases, keep fp32 only where it changes loss.
- **#37**: even **cross-entropy** in bf16 during training. The loss value itself is noisy
  across runs anyway; bf16 CE noise is far below run-to-run variance.
- **#57**: weights themselves to bf16, with the uint16 mantissa side-buffer restoring fp32
  fidelity inside the optimizer only (doc 03 §6.3). Forward/backward read 2-byte weights;
  the update math stays exact.

The pattern to internalize: **precision is a per-tensor, per-phase decision**, and the
correct resolution is usually "as low as won't measurably hurt the *final* loss" — not "as
low as looks safe locally."

## 2. The FP8 LM head — records #19, #51, #67

The LM head matmul is the single biggest in the model: (T × 768) @ (768 × 50304). H100
tensor cores run FP8 at 2× bf16 throughput, so this one matmul is worth special-casing.

Mechanics (custom op `nanogpt::mm_t`):

```71:86:train_gpt.py
        x_f8 = x.div(x_s).to(torch.float8_e4m3fn)
        w_f8 = w.div(w_s).to(torch.float8_e4m3fn)

        # _scaled_mm requires column-major B. w_f8 is row-major (in, out).
        # .T.contiguous().T creates a column-major view without changing logical shape.
        w_f8_col_major = w_f8.T.contiguous().T

        out = torch._scaled_mm(
            x_f8,
            w_f8_col_major,
            out_dtype=torch.bfloat16,
            scale_a=x.new_tensor(x_s, dtype=torch.float32),
            scale_b=x.new_tensor(w_s, dtype=torch.float32),
            use_fast_accum=True,
        )
```

Key ideas:
- **Static scales.** FP8 has tiny range, so operands are divided by constants
  (`x_s=100/448`, `w_s=1.6/448`, `grad_s≈0.75/448`) chosen so typical values fill the
  representable range. Production FP8 systems compute scales dynamically per tensor; the
  speedrun *hard-codes* them — legal because the activation statistics of this exact model
  on this exact data are known and stable (retuned at #51 when the head was retied). Note
  the synergy: the **logit softcap** (doc 02 §4.3) is what keeps head gradients
  range-bounded enough for static-scale FP8-e5m2 to work.
- **Asymmetric formats.** Forward operands use e4m3 (more mantissa); backward gradients use
  e5m2 (more exponent range — gradients have wilder dynamic range than activations).
- **Transposed weight storage** (`CastedLinearT`, #61): the head weight lives as
  (in, out) = (768, 50304) so that the backward's `grad_w = x.T @ grad` lands directly in
  storage layout — no transpose in the hot path, and gradient accumulation over microbatches
  hits a fast kernel.
- #67 fused the FP8 *quantization* step into the surrounding kernels (quantize-on-the-fly
  rather than materializing `x_f8` separately).

## 3. Custom kernels: `triton_kernels.py` tour

Why hand-write kernels at all, when `torch.compile` exists? Because the compiler can't
(a) exploit *mathematical* structure (symmetry of \(XX^\top\)), (b) restructure algorithms
(fusing a softmax's forward with its backward), or (c) control memory access patterns
(coalesced transposes). Each kernel below earned a record.

### 3.1 Symmetric matmuls for Polar Express — `XXT`, `XTX`, `ba_plus_cAA` (#27)

The Polar Express iteration computes \(A = XX^\top\) (or \(X^\top X\)) — a **symmetric**
result. A generic matmul computes all \(M^2\) output tiles; these kernels compute only the
upper triangle and mirror each tile across the diagonal on store — ~2× saved on the most
matmul-heavy part of the optimizer. `ba_plus_cAA` additionally fuses the polynomial's
\(bA + cA^2\) into one kernel (the add of \(bA\) rides along with the \(A^2\) matmul for
free). The Muon iteration's other matmul, \(aX + BX\), uses `addmm/baddbmm` — or splits into
two kernels for large matrices, where referencing `X` twice forced PyTorch into a defensive
copy (`split_baddbmm`, #69-era tuning).

### 3.2 Fused ReLU² MLP — `FusedLinearReLUSquareFunction` (#59)

The MLP forward is `relu(x @ W1)² @ W2`. Naively: matmul → elementwise relu² (a full
read+write of the (T, 3072) tensor) → matmul. The fused kernel applies relu² **in the matmul
epilogue** — while the (T, 3072) tile is still in registers — and writes both the
pre-activation (needed for backward) and the activated value in one pass. The backward
similarly fuses `2 · grad · relu(pre)` into the epilogue of its matmul
(`linear_relu_square(grad, W2, aux=pre)`). Eliminates two full passes over the largest
activation tensor in the model. Uses Triton's TMA `TensorDescriptor` API (Hopper's async
bulk-copy hardware) and a persistent-kernel grid (one CTA per SM, looping over tiles).

### 3.3 Fused softcapped cross-entropy — `FusedSoftcappedCrossEntropy` (#60, #67, #75, #79)

The loss path — logits (T × 50304!) → softcap sigmoid → log-softmax → CE over up to 3 MTP
targets → gradient — is brutally memory-bound: the logits tensor is ~3.7 GB per step at peak
batch. The evolution:
- #60: fuse softcap + MTP-weighted CE into one Triton kernel.
- #75: tighten (vectorized 8-wide loads, shared-memory staging of the sigmoid'd logits,
  warp-shuffle reductions — it's now a raw CUDA kernel compiled via
  `torch.cuda._compile_kernel`).
- **#79: fuse forward and backward.** The insight: CE's backward needs
  `softmax(z) - onehot(target)`, and everything required (the sigmoid outputs, the
  log-sum-exp) is already in shared memory during the forward. So the kernel computes **the
  gradient during the forward pass** and stashes it (in fp8-e5m2!) for the backward to
  return directly — the 50304-wide tensor is read *once* per step instead of twice, and the
  expensive sigmoid is never recomputed.

This is the single best example in the repo of "the autograd boundary is not sacred": if
forward and backward share work, restructure across them.

### 3.4 Coalesced transposes — `transpose_copy`, `transpose_add` (#74, #76)

While embed and lm_head are tied, the optimizer needs `embed.grad.T` added into
`lm_head.grad`, and `lm_head.dataᵀ` copied back to `embed.data` — (50304 × 768)
transposes, every step. PyTorch's generic elementwise kernel for `x.add_(y.T)` makes
non-coalesced (strided) reads — and, worse, its 75k-block launch **saturates all SMs and
blocks NCCL communication kernels** from running concurrently. The tiled Triton versions
read and write in coalesced tiles (load a 64×128 tile, `tl.trans` in registers, store) at
near-memory-bandwidth, in a launch small enough to coexist with comms. Note the second-order
effect: the kernel was worth a record partly because of *what it unblocked* (overlap), not
just its own runtime.

### 3.5 Bigram hashing on the right device — #68, #71

- #68: the bigram hash (doc 02 §17) moved to GPU-side computation on the int32 input stream
  (then back to CPU pinned memory only for the sparse-comms index work).
- #71: **sparse gradient comms.** The bigram table has 754k rows but each step touches only
  ~50–100k unique rows. Instead of reduce_scattering the full (754k × 192) gradient, ranks
  exchange only the *touched rows*: an `all_to_all` of row indices (with counts negotiated
  asynchronously during the forward pass!), then an `all_to_all` of just those gradient
  rows, merged with `index_add_`. Look at the choreography in the step loop — index
  collection starts *before* the backward pass:

```2130:2135:train_gpt.py
    for idx in range(grad_accum_steps):
        inputs, targets, cum_seqlens, bigram_inputs, bigram_cpu = train_loader.send(training_manager.train_loader_send_args)
        training_manager.sparse_index_update(step, bigram_cpu)
        loss = model(inputs, targets, cum_seqlens, bigram_inputs, training_manager.get_forward_args()).sum() * grad_scale
        training_manager.sparse_index_share(step)
        loss.backward()
```

## 4. Distributed training: the communication story — records #22, #23, #24, #36, #44, #52, #61

Data-parallel over 8 GPUs means every step must average every gradient across GPUs. The
arc of optimization:

1. **Baseline:** one big `all_reduce` of all gradients after `backward()` completes.
   Communication sits *in series* with compute. (Cost model: all_reduce moves ~2 bytes/param
   × 2 passes around the NVLink ring.)
2. **#22–#23:** bucket gradients and all_reduce each bucket **as soon as its backward
   produces it** (backward hooks) — comms hide under the rest of the backward pass.
3. **#24:** replace all_reduce with **reduce_scatter + all_gather** around a *sharded*
   optimizer: each GPU receives only the gradient shard it will update (half the traffic of
   all_reduce), does 1/8 of the optimizer math, and broadcasts its updated shard. This is
   ZeRO-style sharding, hand-rolled.
4. **#36, #61:** parameter banks (doc 03 §5) turn dozens of small messages into a few big
   ones, and the unified optimizer replaces hooks with **explicit orderings**:
   `scatter_order` (launch reduces — defined by `param_table` order) and `work_order`
   (small, fast params' update math runs first, *while* the big banks' reductions are still
   in flight; the three Muon banks process last):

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

5. **#44:** even Adam's reductions got backward-hook scheduling (later absorbed into the
   unified ordering); **#52** batched the small scalar all_reduces.
6. All collectives are **async** (`async_op=True` futures); waits happen as late as
   possible. The whole optimizer step is a hand-scheduled dataflow graph.

A meta-lesson: every comms record was found by **profiling** (see record #44's "Profiling
101" writeup, linked in the README) — staring at traces of what the SMs and NCCL streams
were doing concurrently, then rearranging until there were no bubbles.

## 5. `torch.compile` discipline and the warmup ritual

`torch.compile(model, dynamic=False, fullgraph=True)` compiles the *entire* model into
static-shape kernels with no graph breaks — maximum fusion, zero Python overhead in the hot
loop. The costs of that choice ripple through the whole codebase:

- **Every distinct shape is a separate compile.** Hence: batch sizes and seq lens come from
  a fixed stage table (doc 05 §5), vocab padded to multiples of 128, parameter banks padded
  to multiples of 8 — and the **warmup ritual** runs untimed steps at every shape the run
  will ever see (sampling `{s-2, s-1, s, s+1}` around each stage transition), then resets
  model+optimizer state to the saved initial state so warmup isn't "free training":

```2054:2056:train_gpt.py
transition_steps = training_manager.get_transition_steps()
# first and last pair of steps in each transition
warmup_steps = sorted({0, 1} | {s + offset for s in transition_steps for offset in [-2, -1, 0, 1] if s + offset >= 2})
```

- **Scalars that change every step** (LR, momentum, WD, step size) are passed as **0-D CPU
  tensors** mutated in place (`self._step_size_t.fill_(...)`) — tensor *values* don't
  trigger recompilation, Python floats would.
- **No banned flags:** `coordinate_descent_tuning` is prohibited (30-min compiles); the
  speedrun instead hard-codes autotuned block sizes in its Triton kernels.
- Odd-looking idioms usually have a compile story: `.T.contiguous().T` (column-major view),
  `unbind(0)` of parameter stacks before the loop (avoids `select_backward` kernels),
  `dynamo.config.recompile_limit = 64`.

And the timing rules shape it all (README, post-#21): warmup is untimed but uses dummy
state-reset data; the clock runs from the first real training step through final validation;
`torch.cuda.synchronize()` brackets every timed segment.

## 6. Odds and ends that won records anyway

- **PyTorch version bumps** (#7, #25, #66): free speed from upstream kernel/compiler
  improvements. Boring, real, ~1–3% each.
- **Gradient accumulation layout** (#39, #56): Adam params updated every other step with
  graceful gradient carry-over; `grad_scale = 1/grad_accum_steps` keeps magnitudes
  device-count-invariant.
- **Memory allocator**: `PYTORCH_ALLOC_CONF=expandable_segments:True` (fewer fragmentation
  stalls when batch size changes mid-run).
- **Async everything in the data path** (#33): shard loading and BOS indexing on background
  threads; H2D copies on side streams via pinned memory (doc 05 §1).
- **Kernel micro-tuning** (#69, #76): block sizes, `num_warps`/`num_stages`, reusing one
  transpose kernel in a second site. At 1.5 minutes total, re-autotuning *existing* kernels
  is a renewable source of records.

The unifying picture: a training step is a **~58 ms dataflow program** spanning 8 GPUs, NCCL
streams, CPU threads, and pinned-memory transfers — and the systems records are all forms of
the same three moves: *move fewer bytes* (precision, fusion, sparsity, symmetry), *overlap
independent work* (async comms, work ordering, background threads), and *keep the hardware's
fast paths fed* (static shapes, aligned sizes, coalesced access, tensor cores).

Next: [07 — Record chronology](07_record_chronology.md) — the whole story in order.
