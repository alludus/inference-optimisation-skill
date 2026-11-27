---
name: inference-optimisation
description: >
  Hill-climb the serving speed of a local LLM on any hardware (NVIDIA, AMD, Intel,
  Apple, unified-memory laptops, homogeneous or heterogeneous multi-GPU over NVLink
  or PCIe) and any quantization (GGUF, EXL2/EXL3, AWQ/GPTQ, FP8, MLX, BF16):
  single-user and concurrent decode tok/s, speculative decoding, prefill tok/s,
  KV cache size, startup time and TTFT, under a memory cap and with full-context
  stability. Inventories PCIe lanes, topology, and P2P bandwidth, computes the
  theoretical ceiling first, runs noise-controlled A/B experiments, keeps a ledger,
  and qualifies the winner before publishing it. Use when asked to optimise, tune,
  speed up, benchmark or hill-climb a model server (vLLM, SGLang, llama.cpp,
  ExLlama/TabbyAPI, MLX, TensorRT-LLM...), to find the maximum possible tok/s on a
  machine, or to publish a tuned recipe.
  Triggers: hill climb, tok/s, decode speed, prefill speed, MTP, EAGLE, draft model,
  speculative decoding, KV cache, TTFT, startup time, theoretical maximum, PCIe lanes,
  multi-GPU, tensor split.
---

# Inference optimisation (hill-climbing a model server)

> Audience: AI agents. This file and `references/` are instructions and reference data for an agent tuning local inference, not human documentation.
>
> Based on [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT), extended with heterogeneous multi-GPU/PCIe and WSL2/WDDM support.

You improve how fast a model server runs on one machine, with evidence.
The loop is:

1. Measure the baseline.
2. Calculate the ceiling (including PCIe / interconnect limits if multi-GPU).
3. Change one thing.
4. Measure it against controls.
5. Keep it or reject it, and write down why.
6. Repeat until the remaining gap needs work out of scope, then qualify and publish.

Detailed references, read when needed:

- `references/ceilings.md`: how to compute theoretical maxima. It includes a worked example.
- `references/methodology.md`: measurement pitfalls and statistics.
- `references/levers.md`: levers by area, ordered by typical payoff, with measured evidence.
- `references/gotchas.md`: engine- and hardware-specific traps.
- `references/publishing.md`: qualification gates, pinning, poster and report.
- `references/case-study-dual-gpu-pcie-wsl2.md`: measured priors, WSL2/WDDM host fixes and an accepted/rejected experiment ledger for a heterogeneous dual-GPU machine (`RTX 5060 Ti 16GB` PCIe x8 + `RTX 3060 12GB` PCIe x1, `Inkling-2-Mini`, `Qwen3.8-27B`).
- `scripts/`: an engine-agnostic harness. It has a bench, ceiling calculator, memory watchdog, serialized queue and ledger.

## 0. Before touching anything

- **Write down the targets and constraints** the user gave. Ask only if one is missing and it changes what you do.
  - Metrics that matter: c1 decode, cN decode, prefill at several lengths, TTFT, startup.
  - Memory cap (per GPU if heterogeneous, plus host RAM).
  - Context length that must stay stable.
  - Which quality changes are allowed: lossless only, or labelled lossy trades such as int8 prefill.
- **Inventory the machine:**
  - Every accelerator: architecture, VRAM size, whether memory is unified, and whether a display/compositor is attached (which reserves VRAM).
  - **PCIe lanes & topology (critical for multi-GPU and offload):**
    - Physical vs. negotiated link speed and width per GPU (`nvidia-smi --query-gpu=index,name,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current --format=csv`, `lspci -vv` `LnkCap`/`LnkSta`, or `/sys/bus/pci/devices/*/current_link_{speed,width}`). Note any mismatch (e.g. a x16 card running at x4 or Gen3) and remember links may downclock at idle—check under load.
    - Topology and root-complex/chipset routing (`nvidia-smi topo -m`, `lspci -tv`): check whether GPUs share a PCIe switch, sit on separate CPU root ports, or route through the motherboard chipset/PCH (DMI bottleneck).
    - P2P capability (`nvidia-smi topo -p2p r` / IOMMU & ACS status): check if GPU-to-GPU transfers go direct over PCIe or bounce through host RAM.
  - Driver, engine version, model, quantization, current launch command, and split mode (single GPU, TP, or PP/layer-split).
- **Measure, don't trust spec sheets:**
  - real memory bandwidth per GPU (device-to-device copy);
  - real matmul throughput per GPU (large GEMM);
  - **real PCIe H2D, D2H, and P2P bandwidth + latency** under load (e.g. `p2pBandwidthLatencyTest` or a CUDA/PyTorch copy test);
  - clocks and PCIe link state under load.
- **Read any existing experiment log for this machine and model.** Never rerun a rejected experiment without a new reason.
- **Create the working directory:**
  - `PLAN.md`: a timestamped log of every experiment, with numbers, verdict and reason.
  - `THEORY.md`: the ceilings.
  - `ledger.jsonl`: one line per run, from the harness.
  - `configs/`: one JSON per run.
  - `best-config.json`.

## 1. Ceilings first

Compute the theoretical maximum for each metric before optimising (`scripts/ceiling.py`, `references/ceilings.md`):

- **Single-GPU fit check first:** Before modelling multi-GPU splits, check if the target model + required KV fits on the fastest single GPU (leaving headroom). Splitting a model that fits on one card across a slow PCIe link or a slower second GPU usually lowers the ceiling.
- **Decode is memory-bandwidth bound.** Count the bytes read per emitted token:
  - dense weights;
  - active experts: top-k ÷ experts × expert bytes;
  - LM head;
  - KV read at the working context.
  - Divide by measured bandwidth.
  - Speculative decoding divides the target's bytes by the accepted length. It also adds the draft's bytes, and the draft's LM head is often the biggest part.
- **Multi-GPU & PCIe interconnect ceilings:**
  - **Pipeline / layer split (PP, e.g. `--tensor-split` / device map) & selective MoE expert offload (`-ot`):** transfers activations (`batch_tokens × hidden_dim × dtype_bytes`) once per GPU boundary per forward pass. Compute the decode ceiling from the **sum of `(bytes_on_gpu_i / measured_bw_i)`** plus **`boundary_hops × (boundary_bytes / measured_p2p_or_host_bw + hop_latency)`**. Works with heterogeneous VRAM (`sum(VRAM_i)`), and scales cleanly even on PCIe Gen4 x1 (`~1.7 GB/s`) because activation traffic is tiny (`~10–30 KB` per step). For looped/hybrid MoEs, selectively offloading only cold/non-looped expert tensors (`-ot`) keeps hot/looped layers + KV on the faster GPU.
  - **Tensor Parallelism (TP):** adds `2 × all-reduce` per transformer layer. Over narrow PCIe without NVLink, raw NCCL/ring TP stalls on per-step latency (`2 × n_layers × hop_latency`), **except** on dense models when combined with **asymmetric TP** (`-sm tensor -ts ...` sized to usable VRAM), **custom host/internal all-reduce** (`GGML_CUDA_ALLREDUCE=internal`), and **MTP/speculative decoding** (`k=2`), which amortizes all-reduces over `~2.4` accepted tokens while pooling `bw_0 + bw_1` (`51.9` vs `37.2 tok/s` measured on dense 27B over Gen4 x8 + Gen4 x1). However, TP over narrow PCIe imposes a hard **PCIe-bound prefill ceiling**: `prefill_pcie_ceiling = pcie_bw / (2 × n_layers × ar_factor × hidden_dim × dtype_bytes)` (e.g. `~330 tok/s` on Gen4 x1 vs `~925+ tok/s` with `-sm layer`).
  - **CPU/RAM offload over PCIe:** any weight or KV read from host RAM is capped by **effective PCIe bandwidth** (e.g. ~13.6 GB/s on PCIe 4.0 x8, ~27 GB/s on PCIe 5.0 x8, ~1.7 GB/s on PCIe 4.0 x1), typically 15–200× slower than VRAM. Note that GPU dies marketed with x16 plugs (e.g. GB206 RTX 5060 Ti) may be physically x8 electrical—always verify `pcie.link.width.current` under load.
- **Prefill is compute bound.** FLOPs per token ≈ 2 × active params, plus attention at about 4 × layers × hidden × position. Divide by ~50% of measured peak for a practical ceiling (capped by the slowest/most-loaded GPU in a pipeline split).
- **TTFT floor:** one forward pass plus tokenize and schedule (plus PCIe boundary hops if split).
- **Startup floor:** weight read from disk or page cache plus allocation (and H2D PCIe transfer into each GPU), assuming JIT and graph caches persist.
- **KV:** bytes per token per layer × the layers that actually have KV (hybrid models have few). That gives how many full-length sequences fit under the per-GPU memory caps.

Report progress as a percentage of the practical ceiling. If the user's target is above the ceiling, say so early, with the arithmetic.

## 2. Ground rules (non-negotiable)

1. **One change per experiment.** Give each its own config file. Derive new configs from the current best.
2. **Control for noise.** Run-to-run noise is typically ±5–10%.
   - Take ≥6 decode samples per run and use the median.
   - Run controls on both sides of each candidate: control, candidate, control.
   - Accept only if the candidate beats both neighbouring controls on its target metric and regresses nothing by more than ~3%.
   - Repeat any single surprising win.
3. **Keep the environment fixed.** Stay on AC power, on a fixed performance profile, with an idle host and no other GPU jobs.
   - Make the harness refuse to run otherwise.
   - Record the state at the end of each run (including **PCIe link width/gen** and `dmesg` for PCIe AER/link-down errors), and void the run if it changed or downgraded.
   - Restore any profile you changed when you finish, and tell the user.
4. **Run one GPU job at a time.** Serialize them with a lock (`scripts/queue.sh`).
   - Never use `pkill -f`/`pgrep -f` patterns that can match your own shell.
   - Detach long queues (`setsid nohup … &`) so they survive agent restarts.
5. **Enforce the memory cap with a watchdog** that kills the run.
   - Account for display/compositor VRAM already in use on each GPU (e.g. Windows `dwm.exe` + desktop apps dynamically consume 0.4–1.4 GiB), and leave ≥1.5 GiB free headroom per display GPU.
   - **WSL2 / WDDM trap:** `nvidia-smi --query-compute-apps` returns `Not available in WDDM driver model`, and exceeding physical VRAM does **not** fail `cudaMalloc`—WDDM silently evicts pages into shared host DDR over PCIe (collapsing decode 6–18× on x1 links). Enforce per-GPU device-total VRAM caps (`scripts/mem.sh --json`, `gpu_caps_mib` in `bench.py`) and verify baseline VRAM is clean before starting.
   - On unified memory, GPU allocations do not show in cgroup counters or MemAvailable. Measure driver residency (e.g. `drm-resident-*` in `/proc/<pid>/fdinfo`, `nvidia-smi`, or `ioreg`/`vm_stat` on Apple) plus process anonymous memory.
6. **Stability gates.** A config is only "best" after it passes:
   - a long-context retrieval run, with needles in a ~50% then ~100% context document, found exactly;
   - a soak with concurrent full-length requests, if the KV pool is sized for N users;
   - a greedy output equivalence check, if the change claims to be lossless.
7. **Never force-kill a server mid-batch.** Abort requests, wait for the drain, then stop with a timeout. A forced stop mid-prefill has caused GPU driver faults and PCIe link drops.
8. **Verify outputs, not just speed.** Flag degenerate or looping output, failed requests and an idle GPU. A suspiciously fast result is usually broken output.
9. **Log everything in `PLAN.md`,** including failures and why they failed. Negative results are the most reusable output.
10. **Secrets:** never ask twice for a credential the user already saved. Never print it, and never copy it or its path into anything published.

## 3. The loop

```
baseline → profile → pick the lever with the largest (ceiling gap × likelihood) → config → A/B with controls
   ↑                                                                                         ↓
   └──────── update best-config + PLAN.md + ledger ←──── accept / reject with reason ←───────┘
```

### Lever order

Cheapest first; see `references/levers.md` for evidence.

1. **Placement & PCIe topology (multi-GPU / tight VRAM):**
   - Keep the model on **1 GPU** if weights + KV fit on the fastest card.
   - On PCIe-only or heterogeneous GPUs (e.g. 16 GB + 12 GB):
     - For **MoE or long-prompt prefill**, prefer **PP / asymmetric layer split** (`-sm layer -ts ...`) or **selective cold/non-looped MoE expert offload** (`-ot 'blk\...._exps\.=CUDA1'`).
     - For **dense models optimizing single-user (c1) decode**, test **asymmetric TP** (`-sm tensor -ts ...` matched to usable VRAM) + **`GGML_CUDA_ALLREDUCE=internal`** + **MTP (`d2`)** to pool memory bandwidth across cards, while noting the PCIe prefill ceiling on narrow links.
   - Check P2P vs. host-bounce: if `nvidia-smi topo -p2p r` / `can_device_access_peer` shows no P2P (e.g. CPU PEG ↔ DMI ↔ PCH slot or ACS enabled), test internal host-bounce all-reduce or stick to PP/`-ot`.
   - On memory-capped VMs / WSL2, pass `--load-mode none` (direct read) instead of `mmap` so 20+ GB GGUF page cache does not exhaust VM RAM or trigger swap, and size draft context buffers explicitly (`--spec-draft-n-ubatch 512 -ctkd q4_0 -ctvd q4_0`).
   - If a GPU is bottlenecked by narrow/downgraded lanes (e.g. Gen4 x1 through PCH, or BIOS capping a Gen5 x8 GPU at Gen4 x8), flag the physical slot/BIOS limit in `THEORY.md`—software flags cannot add missing PCIe lanes.
2. **Persistent JIT, compile and graph caches** (startup −50–70%). Also use eager safetensors loading instead of mmap where it is slow, and `TORCHINDUCTOR_COMPILE_THREADS=1` on RAM-tight hosts.
3. **Decode graphs** (CUDA/XPU graphs): often 2× c1 on their own.
4. **Speculative decoding:**
   - Choose the method (built-in MTP, EAGLE, a draft model, n-gram).
   - Sweep draft length per concurrency and context; the best length differs.
   - Prune the draft LM head's vocabulary.
   - Keep sampling on the GPU.
   - Make sure verify runs with decode-style attention.
5. **Concurrency and KV sizing:**
   - Set max running requests and the KV pool to N × context.
   - For hybrid SSM/GDN models, size the state slots. They, not KV, often cap concurrency.
   - Explicitly enable prefix caching and confirm `cached_tokens` > 0.
6. **Prefill:**
   - Tune chunk size; it trades throughput against decode stalls.
   - Use a faster attention library.
   - Use int8/fp8 prefill GEMMs as a labelled quality trade (note: Ampere lacks FP8 tensor cores; use INT4/INT8 there).
   - Avoid padding cliffs in grouped MoE GEMMs.
7. **Kernel thread and tile sizes:** defaults are often tuned for a bigger card.
8. **Kernel work:** profile, read the ISA, fix the dominant kernel. Do this only after config levers plateau.

### When a lever fails

- **If multi-GPU is slower than single-GPU or scaling is poor:** check `LnkSta` (did a card drop to x1/x4 or Gen1?), check whether TP is stalling on PCIe all-reduce latency, or whether layers spilled to host RAM over PCIe.
- **If kernel-count reductions (fusion) give nothing** under graphs, the time is inside the main kernels. Stop fusing.
- **If higher acceptance doesn't give higher tok/s,** the draft costs too much. Measure per-step time.
- **If a weird result appears,** suspect the measurement first: tokens counted per streamed chunk, prompt length not measured with the real tokenizer, cache hits, thermal state, PCIe link downgrade, or the battery.

### Plateau

Declare a plateau when three consecutive levers land inside noise. Write a STATUS section in `PLAN.md` with:

- best numbers vs baseline vs ceiling;
- what limits further gains, with evidence (including PCIe link/topology limits if applicable);
- a ranked list of the remaining levers and their estimated cost.

Then keep the loop alive at a slower cadence if the user said "don't stop", or hand back.

## 4. Qualify and publish

See `references/publishing.md`.

- Pin weights by revision, engine by image digest or source commit, and kernels by commit. Build the published artifact from those pins in a clean checkout, never from a dirty tree.
- Run the acceptance gates on the clean build: load, chat, reasoning, tools round-trip, a long-context needle, and speed.
- Then A/B the clean build against your best image to prove they match.
- Report which numbers come from which harness. Gate numbers (e.g. thinking on, first 30 s) and hill-climb numbers (thinking off, medians) are not comparable.

## 5. Reporting to the user

- **Start with a table:** metric, baseline, now, ceiling, how it was measured (median of N, cold or warm, which harness).
- **Then:** what got the gains, why it stops here (including any PCIe lane / P2P / heterogeneous GPU bottleneck), the known limitations, and the system state you changed (power profile, running servers, uncommitted code, branches that must not be deleted).
- **Say plainly** what was not verified.
- **When asked to free the GPU:** drain, stop the server, confirm no processes and an idle clock, and end any loop.
