# Reference: heterogeneous dual-GPU over narrow PCIe on WSL2

Agent reference data. Load when tuning a machine with mismatched GPUs, a narrow (x1/x4) or non-P2P PCIe link, or Windows WSL2/WDDM. Use the measured numbers as priors and sanity checks, not as targets for other hardware. Do not re-run an experiment listed under "Rejected" without a new reason.

- Hardware class: Blackwell `SM 12.0` + Ampere `SM 8.6`, PCIe `Gen4 x8` + `Gen4 x1`, no P2P.
- OS / runtime: Windows 11 (`WDDM 3.2`) + WSL2 (`Ubuntu 24.04`, kernel `6.18`).
- Engine: mainline `llama.cpp` `b12824`; Unsloth `llama.cpp` `b12776-mix-ef2df21` (DSpark).

## 1. Measured hardware and ceilings

All figures measured on idle GPUs, not copied from spec sheets.

| Component | Hardware / topology | Link | Measured | Constraint |
|---|---|---|---|---|
| Motherboard | ASRock B760M | `PCIE1`: CPU Gen5 x16; `PCIE2`: PCH Gen4 x1 | ReBAR 16 GiB on both GPUs | BIOS defaulted `PCIE1` to Gen4; set Gen5 manually. |
| CPU | i5-13400F, 6P + 4E (16 threads) | — | Hyper-V shows 16 uniform vCPUs (`8c × 2t`) | Keep CPU inference threads `≤ 6`; `-t 10` lands on E-cores/SMT and regresses. |
| Host RAM | 32 GB DDR5-4800 dual-channel | — | 23.8 GB/s pageable, 22.8 GB/s pinned | `.wslconfig` `memory=26GB` leaves ~5.8 GiB for Windows + WDDM. |
| `CUDA0` | RTX 5060 Ti 16 GB (16,311 MiB), display off | Gen4 x8 (GB206 is x8 electrical; Gen5 capable) | 398.3 GB/s D2D; 52.2 TFLOPS FP16; 13.6 GB/s H2D | Keep loaded VRAM `≤ 15,500–15,600 MiB`: with `--no-warmup`, cuBLAS allocates ~64 MiB per stream on the first GEMM. |
| `CUDA1` | RTX 3060 12 GB (12,288 MiB), Windows display on | Gen4 x1 via PCH | 294.7 GB/s D2D; 24.9 TFLOPS FP16; 1.69 GB/s H2D | Desktop uses 0.5–1.4 GiB. Overflow silently spills to DDR over x1 (`51 → 2.8 tok/s`). Keep total `≤ 10.8–11.0 GiB`. No FP8 tensor cores. |
| GPU0 ↔ GPU1 | No P2P (`can_device_access_peer = False`); host bounce via DMI | Limited by x1 | 1.65 GB/s; 125.7 µs one-way | Caps dense 27B TP prefill at ~327–388 tok/s; layer split / `-ot` reaches 925–1,350 tok/s. |

Ceiling inputs for this machine:
- `examples/ceiling-qwen38-5060ti-3060.json`
- `examples/ceiling-inkling2mini-5060ti-3060.json`
- Vision needle image (text `COBALT-4826` + red circle, blue square, green triangle): `examples/test_image.png`

## 2. Host changes that affected inference

1. **WSL2 RAM cap and swap placement.**
   - Problem: `memory=30GB` on a 32 GB host left < 2 GiB for Windows + WDDM page tables; Windows pagefile grew to 42 GB. WSL swap sat on a SATA SSD (~500 MB/s) and `vm.swappiness=60` swapped live processes with 26 GiB free.
   - Fix: `memory=26GB`, `swap=24GB`, `swapFile` on Gen4 NVMe, `vm.swappiness=10`, `vm.vfs_cache_pressure=50`, `vm.max_map_count=1048576`.
2. **Windows power plan `Balanced` → `High performance`.**
   - Problem: under `Balanced`, PCIe ASPM idled both GPUs at Gen1 (`pcie.link.gen.current = 1`). Repeated Gen1 ↔ Gen4 transitions accumulated 2,581 `Replays Since Reset` on the x1 slot and added step jitter.
   - Result: both links stay at Gen4; Qwen3.8-27B TP prefill `332 → 376.5–388.5 tok/s` (+14–17%) with no model flag changes.
3. **Clear idle CUDA contexts before every run.** Other GPU services held 250–1,500 MiB while idle and pushed long-context runs over the WDDM spill point. Baseline VRAM for valid runs: `[0, ~530] MiB`.

## 3. Experiment ledger

Method for every run: one server at a time, clean baseline VRAM, interleaved controls (`ctl1 → candidates → ctl2`), decode = `(completion_tokens - 1) / (t_last - t_first)`, server `timings` recorded, 3-needle NIAH plus vision needle check.

### 3.1 Inkling-2-Mini `UD-Q4_K_XL` (26.4B MoE, ~5.4B active, `blk.6-17` looped ×3)

**Adopted**
- **Selective non-looped expert offload:** `-sm layer -ts 100,1 -ot 'blk\.2[0-3]\.ffn_.*_exps\.=CUDA1'`.
  - `blk.6-17` run 3× per token (36 of 48 effective passes); `blk.0-5` and `blk.18-23` run once.
  - Attention, `q8_0` KV, the looped blocks and the DSpark drafter stay on `CUDA0`. Only `blk.20-23` experts (4.33 GB) and `mmproj-F16` (610 MB) go to `CUDA1`.
  - Reaches ~80% of the single-GPU ceiling despite the 1.65 GB/s link.
- **Markov DSpark drafter `d2` at 96k context (98,304):**
  - VRAM `[15,476, 5,447] MiB`.
  - vs previous drafter control: greedy code 53.2 tok/s (+12.9% vs 47.1); sampled prose 41.5 (+9.8% vs 37.8); sampled table 40.2 (+4.7% vs 38.4); 4k 60.2; 32k 46.9 (+8.1% vs 43.4); 64k 37.2 (+6.2% vs 35.1); cold prefill ~1,210 tok/s; NIAH 3/3; vision 66.7 tok/s, needle passed.
  - Optional 112k: `-ot 'blk\.(19|2[0-3])\.ffn_.*_exps\.=CUDA1'` → `[15,274, 5,997] MiB`, 44.9 tok/s @ 32k, 35.2 @ 64k.

**Rejected**
1. New drafter + `blk.20-23` at 112k or 128k: `CUDA0` OOM by 148 MiB (504 MB drafter + 72 MiB target-feature buffer). `-b 512 -ub 512` did not fix it.
2. New drafter + `blk.19-23` at 128k: loaded at `[15,618, 5,997] MiB`, then OOM in `cublas_handle` on the first request (deferred cuBLAS workspace, short by ~30 MiB).
3. `--spec-draft-n-ubatch 512` with `draft-dspark`: OOM (1,324.93 MiB). DSpark auto-sizes `n_ubatch = 64`; overriding inflates its compute buffer 8× (`157 → 1,325 MiB`).
4. `-ctkd q8_0 -ctvd q8_0` (or `q4_0`) with `draft-dspark`: OOM (509.51 MiB). Forces DSpark off its F16 banded-FA path. Keep DSpark KV at F16.
5. `--spec-draft-n-max 3` under `temp=1.0`: faster greedy (62.1 @ 4k, 49.7 @ 32k) but −10% to −14% on sampled output (40.6 vs 47.2 code; 34.2 vs 37.6 prose); acceptance `56.4% → 39.8%`.
6. Drafter on `CUDA1` (`-devd CUDA1`): −12.5% short decode (41.2 vs 47.1) from per-step x1 latency.

### 3.2 Qwen3.8-27B `UD3.1-Q4_K_M` (64 layers: 16 GQA + 48 GDN, embedded MTP)

**Adopted**
- **Asymmetric TP + internal all-reduce + MTP `d2` + GPU vision at 128k (131,072):**
  `-sm tensor -ts 28,13`, `GGML_CUDA_ALLREDUCE=internal`, `--spec-type draft-mtp --spec-draft-n-max 2`, `-ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 512`, `mmproj-F16` on `CUDA1`.
  - Pools bandwidth (398 + 295 GB/s); MTP acceptance ~85–88% on code amortizes 128 host-bounce all-reduces over ~2.4 tokens. 55–58 tok/s vs 37 tok/s with layer split.
  - Engine `b12368 → b12824` beat the old build on every `ctl1 → cand → ctl2` metric (+5.8% prose, +7.6% table, −164/−128 MiB VRAM).
  - Dropping context `184k → 128k` made room for the 885 MB `mmproj` on `CUDA1`: peak `[14,928, 10,067] MiB` (>1.35 GiB free on `CUDA0`, >2.17 GiB on display `CUDA1`), 55.2–58.8 tok/s code decode.

**Rejected**
1. 192k+ (`-ts 24,17`): pushed `CUDA1` into silent WDDM spill. 224k (`-ctk q8_0 -ctv q5_0`): `CUDA0` OOM by 1,200 MiB at MTP draft context allocation.
2. `q4_0` main KV: degraded strict coding / instruction following vs `q8_0` (Hadamard rotation on).
3. `GGML_CUDA_ALLREDUCE=nccl`: slower over non-P2P host bounce. Dropping MTP: long-context decode collapsed.

## 4. Remaining levers

1. BIOS: set `PCIE1` to Gen5 — doubles `CUDA0` H2D/D2H (`13.6 → ~27 GB/s`).
2. Engine: pruned draft vocabulary head (top-32K) once `llama.cpp` supports it — cuts draft LM-head bandwidth on 200K+ vocab models.
