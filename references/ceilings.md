# Computing theoretical ceilings

Measure the hardware; don't trust the spec sheet. A device-to-device copy of a large buffer gives realistic bandwidth. A large square FP16/BF16 GEMM (4096³ and 8192³) gives realistic compute; the larger one shows thermal and clock drop. Practical ceilings below assume about 100% of *measured* bandwidth and about 50% of measured peak FLOPs.

## Decode (memory bound)

Bytes read per target forward at short context:

```
B_target = dense_weight_bytes                    # attention / linear-attention, shared experts, router, norms
         + expert_bytes × (top_k / n_experts)    # MoE: only routed experts are read
         + lm_head_bytes                         # often 10–25% of the total on large vocabularies!
         + kv_bytes_per_token × context          # grows with context; dominates at long context
         + recurrent_state_bytes × 2             # SSM / GDN state read + write, if hybrid
```

Use the checkpoint's tensor sizes, which already include quantization. Don't use parameter count × bits.

With speculative decoding (k drafts, accepted length `a` tokens per step):

```
verify_bytes ≈ dense + lm_head + expert_bytes × (1 − (1 − top_k/n_experts)^(k+1))   # union of routed experts
draft_bytes  ≈ k × (draft_layer_bytes + draft_lm_head_bytes)                         # prune the draft head!
bytes_per_emitted_token = (verify_bytes + draft_bytes) / a
c1_ceiling = measured_bandwidth / bytes_per_emitted_token
```

For a concurrency of N, dense weights are read once per step for all streams; experts follow the union of all rows' routing; KV is per stream. The aggregate ceiling therefore grows almost linearly with N until the expert union and per-stream KV dominate the bytes.

## Prefill (compute or PCIe all-reduce bound)

```
flops_per_token ≈ 2 × active_linear_params
                + 4 × n_full_attn_layers × n_heads × head_dim × position   (causal: average position = L/2)
                + linear-attention / SSM terms
prefill_ceiling(L) ≈ 0.5 × measured_peak_flops / mean_flops_per_token(L)
```

Int8/FP8 tensor cores double the peak for the parts that use them. For MoE, small per-expert row counts at a given chunk size lower GEMM efficiency; that is usually the biggest gap.

## Heterogeneous Multi-GPU & Narrow PCIe Ceilings

Before splitting across GPUs, always check single-GPU fit: `total_footprint = weights + draft_weights + kv_bytes + mmproj + runtime_overhead <= usable_vram(GPU0)`.

When multi-GPU is required (`scripts/ceiling.py` with `"gpus"` array):

1. **Pipeline / layer split (`-sm layer`) & selective cold expert offload (`-ot`):**
   ```
   t_verify = sum_i (bytes_gpu_i / measured_bw_i)
            + boundary_hops × (verify_rows × hidden_dim × dtype_bytes / interconnect_bw + hop_latency)
   decode_ceiling = accepted_tokens / (t_verify + t_draft)
   ```
   Because activation traffic is only tens of KB per step, PP and selective `-ot` preserve both decode and prefill (`>900–1,300 tok/s`) even over a PCIe Gen4 x1 (`1.65 GB/s`) host-bounce link without P2P.

2. **Asymmetric Tensor Parallelism (`-sm tensor -ts ...` + internal all-reduce + MTP):**
   ```
   t_mem = max_i (bytes_gpu_i / measured_bw_i)          # GPUs read weights in parallel
   t_ar  = 2 × n_layers × (verify_rows × hidden_dim × dtype_bytes × ar_factor / interconnect_bw + ar_latency)
   decode_ceiling = accepted_tokens / (t_mem + t_ar)
   ```
   On a dense 27B model over RTX 5060 Ti (`398 GB/s`) + RTX 3060 (`295 GB/s`, PCIe Gen4 x1, `ar_factor=2` host-bounce), pooling memory bandwidth with MTP `d2` (`accepted ≈ 2.4`) lifts c1 decode from `37.2 tok/s` (PP) to **`51.9 tok/s`**.
   However, every prefill token must traverse `2 × n_layers` all-reduces across the slowest link, imposing a hard **PCIe-bound prefill ceiling**:
   ```
   prefill_pcie_ceiling = interconnect_bw / (2 × n_layers × ar_factor × hidden_dim × dtype_bytes)
   ```
   On PCIe Gen4 x1 (`1.65 GB/s`, 64 layers, `hidden=5120`, FP16 host-bounce `ar_factor=2`, `~2.62 MB/tok` per direction / `~5.0 MB/tok` R+W), `prefill_pcie_ceiling ≈ 330 tok/s`, matching the measured **`332 tok/s`**.

## TTFT, startup, KV

- **Short-prompt TTFT floor:** one forward pass (bytes ÷ bandwidth) plus tokenize and schedule. That is typically 30–60 ms on a laptop and a few ms on datacenter GPUs.
- **Startup floor:** weight bytes ÷ disk or page-cache speed, plus allocation. That is about 10 s when kernel JIT, autotune and graph-capture caches persist.
- **KV:** `bytes/token = n_kv_layers × 2 × n_kv_heads × head_dim × bytes_per_elem` (+ the draft layer's own KV). Then `max_full_length_streams = (memory_cap − weights − state − runtime) / (bytes/token × context)`.

## Worked example: Ornith-1.5-35B-A3B (Qwen3.5-MoE hybrid), EXL3 4 bpw, Intel Arc B390 iGPU

**Hardware (measured):**
- 115 GB/s copy bandwidth on 64 GB of LPDDR5X (153.6 GB/s spec).
- 35.8 TFLOPS FP16 at 4096³, dropping to 20 at 8192³.

**Model:** 40 layers: 30 GDN linear-attention plus 10 full-attention. 256 experts, top-8.

| Component | GB / target token |
|---|---:|
| Routed experts: 16.26 GB × 8/256 | 0.508 |
| Dense: GDN 0.515 + full attention 0.137 + shared expert 0.064 + router 0.042 | 0.758 |
| LM head (6-bit, 248K vocab) | 0.382 |
| **Total** | **1.648** |

**Single-user decode ceilings (practical, at 115 GB/s):**

| Mode | GB per emitted token | Ceiling |
|---|---:|---:|
| No speculation | 1.68 | 68 tok/s |
| 1 MTP draft, full draft head, a = 1.85 | 1.38 | 83 tok/s |
| 1 draft, pruned 32K-token draft head | 1.19 | 97 tok/s |
| 2 drafts, a ≈ 2.5 | 1.11 | ~103 tok/s |

The pruned draft head, about 8× fewer head bytes, was worth more than an extra draft.

**What happened in practice:**

- **c1 decode:** it reached ~53 tok/s, about 55% of the ceiling. The model's MTP head accepted only ~14% at depth 2, so the 2-draft row was unreachable. The remaining gap was the quantized GEMV kernels, at ~76 GB/s effective in the verify graph.
- **Prefill:** about 670 tok/s practical at 256K versus 628 achieved. Long-context prefill was close to its ceiling.
- **KV cache:** FP8 KV is 10,240 B/token, so 2.7 GB per 256K stream. Four full-length streams fit in about 11 GB under a 46 GiB cap.

`scripts/ceiling.py` does this arithmetic from a small JSON of component sizes.
