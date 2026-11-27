# inference-optimisation-skill

> **This repository is written for AI agents, not for human reading.** `SKILL.md` and `references/` are instructions and reference data that a coding agent (Claude Code, Gemini CLI, Codex, Cursor…) loads to tune local LLM inference. Its only purpose is improving inference speed on local hardware. This README is the human-facing summary.

Based on [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT). This fork adds heterogeneous multi-GPU / narrow-PCIe ceiling modelling, WSL2/WDDM traps and guards, and measured data from a dual-GPU machine.

## What it does

The agent tunes a local OpenAI-compatible model server (`llama.cpp`, vLLM, SGLang, ExLlama/TabbyAPI, MLX-LM, TensorRT-LLM, Ollama) for decode tok/s, prefill tok/s, TTFT, KV capacity and speculative decoding. It follows a fixed loop:

1. Inventory the hardware: GPUs, PCIe generation and width, P2P vs host bounce, display VRAM, WSL2 RAM.
2. Measure bandwidth and FLOPs, then compute the theoretical ceiling (`scripts/ceiling.py`).
3. Change one setting at a time.
4. Benchmark against controls on both sides (`control → candidate → control`) with VRAM and PCIe guards (`scripts/bench.py`).
5. Check long-context retrieval and output quality, then keep or reject the change in a ledger.
6. Pin and publish the winning config.

It exists because local tuning usually goes wrong in three ways:
- **Flags are guessed without knowing the hardware limit**, for example tuning samplers when the real bottleneck is a 1.65 GB/s PCIe x1 link.
- **WSL2/WDDM hides problems.** Per-process VRAM is not reported, and overflowing VRAM on a display GPU silently spills to system RAM instead of failing (51 → 2.8 tok/s). The `Balanced` power plan drops PCIe links to Gen1 at idle.
- **Noise (±5–10%) is mistaken for real gains** when runs aren't interleaved with controls or tokens are counted per streamed chunk.

## Layout

```text
SKILL.md                                   Agent instructions (entry point)
scripts/
  ceiling.py                               Ceiling calculator: single GPU, unified memory, multi-GPU over PCIe
  bench.py                                 Stdlib-only benchmark harness with ledger, NIAH and VRAM/PCIe guards
  mem.sh                                   Memory probe (Docker, PID, port, DRM, WSL2/WDDM fallback)
  queue.sh                                 Lock-serialized GPU job queue
references/
  ceilings.md                              Decode, prefill, speculative and PCIe all-reduce formulas
  levers.md                                Optimisation levers ranked by typical payoff
  gotchas.md                               Engine, GPU, PCIe and WSL2/WDDM traps
  methodology.md                           Noise control, token counting, long-context checks
  publishing.md                            Qualification gates and pinning
  case-study-dual-gpu-pcie-wsl2.md         Measured data and experiment ledger from a dual-GPU WSL2 machine
examples/
  ceiling-*.json                           Ceiling-calculator inputs
  config-*.json                            bench.py configs
  test_image.png                           Vision needle test image
```

## Install

Clone into your agent's skills directory:

```bash
# Claude Code
git clone https://github.com/alludus/inference-optimisation-skill.git ~/.claude/skills/inference-optimisation

# Gemini CLI
git clone https://github.com/alludus/inference-optimisation-skill.git ~/.gemini/config/skills/inference-optimisation
```

Then ask the agent to optimise or benchmark your model server.

## Running the scripts by hand

Python 3 standard library and bash only.

```bash
python3 scripts/ceiling.py examples/ceiling-qwen38-5060ti-3060.json      # theoretical ceilings
bash scripts/mem.sh --json gpus                                         # GPU / host memory state
BENCH_FLAGS="--long 65536 --skip-cN" bash scripts/queue.sh ctl-a candidate ctl-b
python3 scripts/bench.py show ledger.jsonl                              # view results
```

## Measured results in the reference data

On an i5-13400F + 32 GB DDR5 + RTX 5060 Ti 16 GB (PCIe Gen4 x8) + RTX 3060 12 GB (PCIe Gen4 x1, display, no P2P) under WSL2:

- **+14–17% prefill** (332 → 388 tok/s) from switching Windows to `High performance`, which stops PCIe links idling at Gen1.
- **Inkling-2-Mini (MoE):** 53.2 tok/s greedy decode, ~1,210 tok/s prefill at 96k context, using selective expert offload (`-ot`) and a DSpark `d2` drafter.
- **Qwen3.8-27B (dense):** 55–58 tok/s decode with vision at 128k context, using asymmetric tensor split (`-sm tensor -ts 28,13`), `GGML_CUDA_ALLREDUCE=internal` and MTP `d2`.

Details, including rejected experiments, are in [`references/case-study-dual-gpu-pcie-wsl2.md`](references/case-study-dual-gpu-pcie-wsl2.md).

## Credits & license

Based on [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) by the Sybil Solutions contributors, which provides the original method (ceiling first, interleaved controls, ledger, qualification gates) and harness. Released under the [MIT License](LICENSE); the original copyright notice is retained.
