# Inference Optimisation Skill (`inference-optimisation-skill`)

> **Based on [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill)** (MIT). This fork extends the original skill with heterogeneous multi-GPU / narrow-PCIe ceiling modelling, WSL2/WDDM traps and guards, and a real-world dual-GPU case study.

An agent skill and zero-dependency harness for **scientifically hill-climbing local LLM serving throughput** (decode `tok/s`, cold prefill `tok/s`, TTFT, KV capacity, and speculative decoding) on **any hardware**—from clean datacenter nodes and unified-memory laptops to heterogeneous **"Frankenstein" multi-GPU PCs over narrow PCIe links and WSL2**.

Works with any OpenAI-compatible model server: **`llama.cpp` (`llama-server`), vLLM, SGLang, ExLlamaV2/V3 (TabbyAPI), MLX-LM, TensorRT-LLM, Ollama**, and more.

---

## Why This Skill Exists

Most local LLM "tuning" fails for three reasons:
1. **Guessing flags without knowing the hardware ceiling** (e.g., trying to fix a `1.65 GB/s` PCIe Gen 4 x1 all-reduce bottleneck with sampler flags, or splitting a model across two GPUs when it fits on one).
2. **Silent environment traps**—especially on **Windows 11 + WSL2 (WDDM)**, where `nvidia-smi --query-compute-apps` reports `Not available`, exceeding VRAM on a display GPU **silently** spills into system DDR over PCIe instead of failing `cudaMalloc` (collapsing `51 tok/s → 2.8 tok/s`), and `Balanced` power plans downclock PCIe links to Gen 1 at idle.
3. **Run-to-run noise (±5–10%)** masquerading as wins or regressions when runs aren't interleaved (`control → candidate → control`) or when streamed SSE chunks are counted instead of server token usage.

This skill enforces a disciplined 6-step engineering loop:

```text
1. Inventory real topology (GPUs, PCIe gen/width, P2P vs. host-bounce, display VRAM, WSL2/RAM)
2. Measure real bandwidth & FLOPs -> compute theoretical ceilings (`scripts/ceiling.py`)
3. Change ONE lever at a time
4. Benchmark with interleaved controls (`ctl -> cand -> ctl`) & WDDM/VRAM guards (`scripts/bench.py`)
5. Verify NIAH long-context retrieval + non-degenerate output -> keep or reject in ledger
6. Qualify & publish pinned config
```

---

## Repository Structure

```text
inference-optimisation-skill/
├── SKILL.md                                                # Main agent instructions (Claude Code, Antigravity, Cursor, Codex)
├── scripts/
│   ├── ceiling.py                                          # Single-GPU, unified-memory & heterogeneous multi-GPU/PCIe ceiling calculator
│   ├── bench.py                                            # Stdlib-only OpenAI benchmark harness (t_last-t_first, llama.cpp timings, NIAH, PCIe/WDDM guards)
│   ├── mem.sh                                              # Memory probe supporting Docker, PIDs, TCP ports, Linux DRM & WSL2/WDDM fallback
│   └── queue.sh                                            # flock-serialized GPU benchmark queue
├── references/
│   ├── ceilings.md                                         # Decode, prefill, speculative & PCIe all-reduce ceiling formulas
│   ├── levers.md                                           # Ranked optimization levers with measured evidence
│   ├── gotchas.md                                          # Engine, GPU, PCIe & WSL2/WDDM traps (MTP vs. DSpark, silent VRAM spill, VHDX trim)
│   ├── methodology.md                                      # Noise control, token counting & long-context NIAH verification
│   ├── publishing.md                                       # Qualification gates & reproducible pinning
│   └── case-study-frankenstein-5060ti-3060-wsl2.md         # Full real-world dual-GPU (Blackwell + Ampere over PCIe x8 + x1) WSL2 hill-climb
└── examples/
    ├── ceiling-inkling2mini-5060ti-3060.json               # Looped MoE + DSpark ceiling model on RTX 5060 Ti + RTX 3060
    ├── ceiling-qwen38-5060ti-3060.json                     # Hybrid dense/GDN 27B + MTP ceiling model (TP vs. PP over PCIe x1)
    ├── ceiling-ornith-b390.json                            # Unified-memory Intel Arc iGPU ceiling example
    ├── config-existing-server.json                         # Minimal bench.py config for a running server
    ├── config-sglang-docker.json                           # Full bench.py config with launch/stop & memory watchdog
    └── test_image.png                                      # Synthetic vision NIAH smoke-test asset ("COBALT-4826" + geometric shapes)
```

---

## Installation

Clone this repository into your AI coding agent's skills directory:

```bash
# Antigravity / Gemini CLI
git clone https://github.com/alludus/inference-optimisation-skill.git ~/.gemini/config/skills/inference-optimisation

# Claude Code
git clone https://github.com/alludus/inference-optimisation-skill.git ~/.claude/skills/inference-optimisation
```

---

## Quick Start (Standalone CLI)

All scripts use **Python 3 standard library only** + `bash`:

### 1. Compute Theoretical Ceilings (Single-GPU or Heterogeneous Multi-GPU)
```bash
python3 scripts/ceiling.py examples/ceiling-qwen38-5060ti-3060.json
python3 scripts/ceiling.py examples/ceiling-inkling2mini-5060ti-3060.json
```

### 2. Probe GPU / Host Memory & WDDM State
```bash
bash scripts/mem.sh --json gpus
bash scripts/mem.sh port:8080
```

### 3. Run Interleaved A/B Benchmarks (`ctl-a → candidate → ctl-b`)
```bash
BENCH_FLAGS="--long 65536 --skip-cN" bash scripts/queue.sh ctl-a candidate ctl-b
python3 scripts/bench.py show ledger.jsonl
```

---

## Real-World Case Study: "Frankenstein" Dual-GPU WSL2 Rig

See [`references/case-study-frankenstein-5060ti-3060-wsl2.md`](references/case-study-frankenstein-5060ti-3060-wsl2.md) for a complete walkthrough on an **Intel Core i5-13400F + 32 GB DDR5 + RTX 5060 Ti 16 GB (PCIe Gen4 x8) + RTX 3060 12 GB (PCH PCIe Gen4 x1, Windows Display ON, No P2P)** running `Ubuntu-24.04` on WSL2:
- **+14–17% prefill throughput** (`332 → 388 tok/s`) from fixing Windows PCIe Gen 1 idle ASPM transitions + `.wslconfig` / NVMe swap tuning (**132.5 GB** disk reclaimed via `fstrim` + `Optimize-VHD -Mode Full`).
- **+8–13% faster MoE + Vision decode** (`53.2 tok/s` greedy, `60.2 tok/s` @ 4k, `~1,210 tok/s` prefill at `96k` ctx) on **Inkling-2-Mini UD-Q4_K_XL** via selective non-looped expert offload (`-ot`) + Markov DSpark `d2` (while catching why `--spec-draft-n-ubatch 512` inflates DSpark buffers 8×).
- **55–58 tok/s dense 27B + GPU Vision at 128k context** on **Qwen3.8-27B UD3.1 Q4_K_M** via asymmetric TP (`-sm tensor -ts 28,13`), `GGML_CUDA_ALLREDUCE=internal`, and embedded MTP `d2` with `>2.1 GiB` safe WDDM display headroom.

---

## Credits & License

This project is a fork of and based on **[sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill)** by the Sybil Solutions contributors — the original methodology (ceiling-first hill-climbing, interleaved controls, ledger, qualification gates) and harness come from there. Additions in this fork: heterogeneous multi-GPU/PCIe ceilings, WSL2/WDDM memory and PCIe guards, extra engine gotchas, and the Frankenstein 5060 Ti + 3060 case study.

Released under the [MIT License](LICENSE); the original copyright notice is retained.
