# Engine and hardware gotchas

These were found the hard way. Versions matter; re-check on newer releases.

## General

- **A second engine on the same GPU,** or a stray benchmark still running, silently halves results or crashes both. Lock the GPU (`scripts/queue.sh`).
- **Correlate "device lost" crashes with the kernel log before blaming code.** Arc Pro B70 crashes turned out to be PCIe link drops: AER replay timeouts, then link down, 8 times in 3 days. They also spread to other devices on the same root complex.
- **Forced container stops during a long prefill** caused an Intel xe GPU page fault. Always abort, drain, then stop with a timeout.
- **Very large images can crash vision encoders.** Cap the longest edge.
- **Gateway or proxy timeouts** (often 600 s) cut off long-context tests. Test against the engine directly. Retry only on dropped connections, never on timeouts.
- **Shells and agents:** `pkill -f pattern` can kill the shell that runs it, and `pgrep -f` can wait on itself. Kill by PID.
- **Agent restarts** kill child processes. Detach long jobs (`setsid nohup … & disown`) and make them resumable.

## vLLM

- Prefix caching may be off by default for hybrid (SSM/GDN) models. Enable it and check `cached_tokens`.
- On Intel XPU, only `FULL_DECODE_ONLY` graphs worked. Piecewise capture failed with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, and so did dynamic per-batch draft length, which forces piecewise graphs.
- With MTP, streaming sends several tokens per chunk. Use usage stats for token counts.
- mmap loading can be very slow; use `--safetensors-load-strategy eager`.
- On unified memory, `gpu_memory_utilization` is compared against free host RAM, and values near 0.985 are refused.

## SGLang

- **Speculative-decoding acceptance counters** update only when a request finishes.
- **Hybrid models need `--max-mamba-cache-size`** large enough for N requests plus speculative state. Otherwise concurrency silently stays at 1. A value of 4 was too small for even one request with speculation.
- **The XPU backend (0.5.x) had several bugs, patched in a plugin:**
  - verify was greedy-only at any temperature;
  - a stale GDN wrapper;
  - CUDA-only guards on mamba scatter;
  - missing fp8 descale in extend;
  - an fp8 Q cast in decode.
  - Prefill graphs are not supported by the XPU attention backend.
- **`--num-continuous-decode-steps` had no effect** with speculative decoding on.
- **Shared-expert fusion** is only enabled for some backends.
- **Large prefill-graph captures (2,048 tokens) used 6.3 GB and crashed;** capture up to 256–512.

## llama.cpp / GGML

- Quantized KV (q8_0) can be much slower on some models with few KV layers, **or** +55–117% faster than q4_0 when `head_dim=256` FlashAttention dequantization penalizes q4_0 (e.g. Qwen3.6-35B-A3B at 234K: 24.9 vs 11.5 tok/s) or when Hadamard Q/K/V rotation makes q8_0 lossless while q4_0 degrades coding accuracy. Always A/B both speed and quality.
- **Default draft context ubatch & KV bloat (MTP vs DSpark/DFlash):**
  - **MTP (`draft-mtp`)** defaults `draft n_ubatch` to main `-b` (`2048`) and F16 KV, silently adding ~1.3 GiB of VRAM; pass `--spec-draft-n-ubatch 512 -ctkd q4_0 -ctvd q4_0`.
  - **DSpark / DFlash (`draft-dspark`)** auto-sizes `draft n_ubatch = 64` (`block 8`), so passing `--spec-draft-n-ubatch 512` **inflates** the draft compute buffer 8× (`157 → 1,325 MiB`) and causes OOM! For DSpark, omit `--spec-draft-n-ubatch` and pass `-ctkd q8_0 -ctvd q8_0` (or `q4_0`) to save ~650–1,000 MiB of 3-layer draft KV cache.
- **`mmap` vs `--load-mode none` on RAM-tight hosts / VMs:** Default `mmap` maps the entire 17–20 GB GGUF into the guest OS page cache. On memory-capped VMs (e.g. WSL2 `memory=26GB` with `vm.swappiness=60`), this evicts anonymous process heaps to swap or exhausts host commit. Use `--load-mode none` when weights fit in VRAM.
- **Hybrid GDN / recurrent models (Qwen3.6, Qwen3.8, Inkling):** Prefix caching requires recurrent state checkpoints (`--ctx-checkpoints 96 --cache-ram 6000`), otherwise multi-turn prompts re-prefill from scratch.
- MTP/draft support can fall below the no-draft baseline on hard prompts.
- Check work-group sizes in backend kernels: a work-group of 1 in a SYCL copy kernel cost 7.8×.

## WSL2 & Windows WDDM

- **Per-process VRAM is invisible:** `nvidia-smi --query-compute-apps=pid,used_memory` prints `Not available in WDDM driver model`. Naive watchdogs parse that as `0` bytes and never trip. Query device-total `nvidia-smi --query-gpu=memory.used` instead (`scripts/mem.sh --json`).
- **Silent WDDM shared-VRAM spill cliff:** When GPU allocations + Windows desktop (`dwm.exe`, browsers, IDEs: dynamically 0.4–1.4 GiB) exceed physical VRAM by even 100–300 MiB, WDDM does **not** return OOM from `cudaMalloc`. It silently migrates pages into host DDR over PCIe, collapsing decode 6–18× (`51 → 2.8 tok/s` and `49 → 7.7 tok/s` measured on a PCIe Gen4 x1 display GPU). Enforce a hard per-GPU cap leaving ≥1.5 GiB free on any display-attached GPU.
- **Idle background CUDA contexts:** Services like `ComfyUI` (`--reserve-vram`) or TTS daemons hold 250–1,500 MiB of VRAM across GPUs even when idle, pushing long-context runs over the WDDM spill cliff mid-benchmark. Verify baseline GPU VRAM is clean before running.
- **`.wslconfig` host-RAM starvation, SATA swap & VHDX compaction:** Setting `.wslconfig` `memory=30GB` on a 32 GB Windows 11 host starves Windows + WDDM kernel page tables + NVMe Host Memory Buffer (HMB), ballooning `C:\pagefile.sys` to 40+ GB. Leave ≥5–6 GB for Windows (`memory=26GB`), place `swapFile` on Gen4 NVMe rather than a secondary SATA SSD, and set `vm.swappiness=10` inside WSL2. After deleting large models inside WSL2, `sudo fstrim -v -a` marks blocks free inside ext4 **but does not shrink `ext4.vhdx` on Windows NTFS** until you run `wsl --shutdown` followed by `Optimize-VHD -Path <ext4.vhdx> -Mode Full` (or `diskpart compact vdisk`) from an elevated Administrator PowerShell.
- **Windows `Balanced` power plan & PCIe ASPM:** Downclocks GPUs to PCIe Gen 1 at idle (`pcie.link.gen.current = 1`) and parks hybrid P-cores. On marginal x1 slots/risers, repeated `Gen 1 ↔ Gen 4` transitions accumulate PCIe link-layer `Replays Since Reset` (`>2,500` observed) and add token-step jitter; `dmesg` inside WSL2 does not show Windows PCIe AER events—check `Microsoft-Windows-WHEA-Logger` and `nvidia-smi -q` (`Replays Since Reset`) on the host. Use Windows `High performance` during benchmarks.
- **Hybrid CPU thread count under Hyper-V:** Intel P+E CPUs (e.g. i5-13400F 6P+4E) appear inside WSL2 as uniform SMT cores (`8c × 2t`). CPU-heavy inference threads exceeding the physical P-core count (`-t 10` vs `-t 6`) cross onto E-cores/SMT and regress throughput.

## ExLlama / TabbyAPI

- On ROCm, HIP graphs leaked until crash. Disabling them was stable at 115.6 tok/s.
- A busy host CPU costs GPU decode on laptops: 107 → 75 tok/s.

## Hardware

- **Intel Xe (Arc), PyTorch XPU:**
  - `torch.topk` segfaulted on wide inputs (above about 2–8K). Use staged top-k or Gumbel-max with `multinomial`.
  - Split-K partial stores need uncached stores plus a clean fence on Xe3.
  - `UR_RESULT_ERROR_OUT_OF_RESOURCES` means too-large or piecewise graphs.
- **Intel integrated GPUs and other unified-memory devices:** GPU memory is invisible to cgroups; see `methodology.md`. Battery and power profiles move results 8–10%.
- **Apple silicon:** bandwidth-poor chips (base M-series) lose with deep speculation. The GPU wired-memory limit (`iogpu.wired_limit_mb`) caps usable memory.
- **NVIDIA Ampere has no FP8 units;** INT4 (AWQ/GPTQ/EXL) wins when bandwidth-bound.
- **Hybrid GDN/SSM state dtype:** fp16 state produced `!!!` garbage on one SGLang XPU build, while another engine stored it in fp16 without issue. Verify output after changing the state dtype.
