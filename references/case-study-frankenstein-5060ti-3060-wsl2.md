# Case Study: Hill-Climbing Local LLMs on a "Frankenstein" Dual-GPU WSL2 Workstation

**Hardware Class:** Heterogeneous Consumer Dual-GPU (`Blackwell SM 12.0` + `Ampere SM 8.6`) over Asymmetric Narrow PCIe (`Gen 4 x8` + `Gen 4 x1`, No P2P)  
**OS / Runtime:** Windows 11 (`WDDM 3.2`) + WSL2 (`Ubuntu 24.04`, Kernel `6.18`)  
**Serving Stack:** `llama-swap` (`v208`) orchestrating mainline `llama.cpp` (`b12824`) and Unsloth `llama.cpp` (`b12776-mix-ef2df21`)

Read this file as a worked multi-GPU / WSL2 reference (and before re-running experiments on similar asymmetric PCIe setups so rejected experiments are not repeated without a new reason).

---

## 1. Ground-Truth Hardware & Measured Ceilings

All bandwidth/compute figures below were **measured live** on idle GPUs rather than copied from spec sheets:

| Component | Hardware & Topology | Link State | Measured Bandwidth / Compute | Critical Constraints |
|---|---|---|---|---|
| **Motherboard** | ASRock `B760M Steel Legend WiFi` (BIOS `14.02`) | `PCIE1`: CPU Gen5 x16 (`PEG1`)<br>`PCIE2`: PCH Gen4 x1 (`RP15`)<br>`M2_1`: CPU Gen4 x4 (`PEG0`) | Single NUMA node; ReBAR `16 GiB` ON (both GPUs) | BIOS defaulted `PCIE1` `Host Max` to `Gen 4` (check `PCIE1 Link Speed -> Gen5`). |
| **CPU** | Intel Core i5-13400F (**6P + 4E** = 10c / 16t, 20 MB L3) | `AVX2`, `FMA`, `AVX-VNNI` | Hyper-V exposes 16 vCPUs uniformly as `8c × 2t` | Keep CPU-bound inference threads `≤ 6` (`-t 10` crosses onto E-cores/SMT and regresses). Use `-j 16` for builds. |
| **Host RAM** | `2 × 16 GB = 32 GB` DDR5-4800 Dual-Channel | 4800 MT/s JEDEC | **23.8 GB/s** 1-way pageable (`47.6 GB/s` R+W); **22.8 GB/s** pinned | `.wslconfig` `memory=26GB` leaves ~5.8 GiB for Windows 11 + WDDM page tables + NVMe HMB. |
| **`CUDA0` (GPU 0)** | **NVIDIA GeForce RTX 5060 Ti 16 GB** (`16,311 MiB`, Blackwell `SM 12.0`, 36 SMs, **Display OFF**) | **PCIe Gen 4 x8** (GB206 die is physically x8 electrical; Device Max **Gen 5**) | **398.3 GB/s** D2D<br>**52.2 TFLOPS** FP16 (`4096³`)<br>**13.62 GB/s** H2D / **14.78 GB/s** D2H | Keep loaded VRAM `≤ 15,500–15,600 MiB`: Blackwell (`SM 12.0`) lazily allocates `~64 MiB` per-stream `cuBLAS` workspaces on first GEMM when `--no-warmup` is set. |
| **`CUDA1` (GPU 1)** | **NVIDIA GeForce RTX 3060 12 GB** (`12,288 MiB`, Ampere `SM 8.6`, 28 SMs, **Windows Display ON**) | **PCIe Gen 4 x1** (`04:00.0` via PCH) | **294.7 GB/s** D2D<br>**24.9 TFLOPS** FP16 (`4096³`)<br>**1.69 GB/s** H2D / **1.70 GB/s** D2H | Windows `dwm.exe` + desktop dynamically uses **0.5–1.4 GiB**. Exceeding `12,288 MiB` silently spills into DDR5 over the `1.69 GB/s` x1 link (`51 → 2.8 tok/s`). Keep `≤ 10.8–11.0 GiB` total. No FP8 tensor cores on Ampere. |
| **GPU0 ↔ GPU1** | **No P2P** (`can_device_access_peer = False`); host-RAM bounce `PEG1 ↔ DMI ↔ RP15` | Bottlenecked by `CUDA1` **PCIe Gen 4 x1** | **1.65 GB/s** 64 MB copy<br>**125.7 µs** 1-way latency (`~251 µs` RTT) | Caps dense 27B TP prefill at **`~327–388 tok/s`** while layer-split / `-ot` reaches **`925–1,350 tok/s`**. |
| **NVMe (`C:`)** | **WD Blue SN5000 1 TB** (DRAM-less TLC + Windows HMB + dynamic SLC) | PCIe Gen 4 x4 (`M2_1`) | **3.3 GB/s** direct read | Keep `> 120 GB` free on `C:`. After deleting large GGUFs inside WSL2, run `sudo fstrim -v -a` **then** `wsl --shutdown` + `Optimize-VHD -Path <ext4.vhdx> -Mode Full` from Admin PowerShell. |

Ceiling models for this machine live in:
- `examples/ceiling-qwen38-5060ti-3060.json`
- `examples/ceiling-inkling2mini-5060ti-3060.json`
- Vision NIAH test image (`"COBALT-4826"` + red circle, blue square, green triangle): `examples/test_image.png`

---

## 2. Host, Windows 11 & WSL2 Optimizations (What Worked & Why)

1. **Fixed `.wslconfig` (`C:\Users\<user>\.wslconfig`) Host-RAM Starvation & SATA Swap:**
   - **Problem found:** `memory=30GB` on a 32 GB (`31.84 GiB` usable) host left `< 2 GiB` for Windows 11 + WDDM 3.2 kernel GPU page tables + NVMe HMB, forcing Windows `C:\pagefile.sys` to expand to **42 GB** (`20 GB` peak paging). Meanwhile a **64 GB** WSL swap file sat on an older SATA III SSD (`~500 MB/s`), and Ubuntu's default `vm.swappiness=60` had swapped `520 MiB` of live Linux processes onto SATA even with `26 GiB` RAM free.
   - **Fix applied:** Set `memory=26GB`, `swap=24GB`, `swapFile=C:\\wsl_swap\\wsl-swap.vhdx` (on `3.3 GB/s` Gen4 NVMe), `guiApplications=false`, `processors=16`, `autoMemoryReclaim=gradual`; removed the 64 GB SATA swap file.
2. **Tuned Linux VM & Reclaimed VHDX Storage (`/etc/sysctl.d/99-ai-inference.conf` + `Optimize-VHD`):**
   - Set `vm.swappiness = 10` (evicts cold GGUF page cache instead of live KV/process heaps), `vm.vfs_cache_pressure = 50`, `vm.dirty_background_ratio = 5`, `vm.dirty_ratio = 15`, `vm.max_map_count = 1048576`.
   - Ran `sudo fstrim -v -a` followed by `wsl --shutdown` and elevated `Optimize-VHD -Mode Full`, shrinking `ext4.vhdx` by **68.49 GB** (`528.67 → 460.18 GB`, raising NVMe free space from `149.6 → 224.9 GB` to keep the DRAM-less TLC drive's dynamic SLC cache fast). Note: `fstrim` alone marks ext4 blocks free but **never shrinks `ext4.vhdx` on NTFS** without `Optimize-VHD -Mode Full`.
3. **Switched Windows Power Plan (`Balanced` → `High performance`):**
   - **Problem found:** Under `Balanced`, Windows PCIe ASPM idled both GPUs at **PCIe Gen 1** (`pcie.link.gen.current = 1`), causing repeated `Gen 1 ↔ Gen 4` link speed transitions (`2,581 Replays Since Reset` observed on the x1 slot) and hybrid P-core wakeup jitter.
   - **Result:** Under `High performance`, both GPUs stay locked at **PCIe Gen 4** (`x8` and `x1`), lifting **Qwen3.8-27B TP prefill from `332 tok/s` to `376.5–388.5 tok/s` (+14–17%)** before touching a single model flag.
4. **Hardened `llama-swap` (`v208`):**
   - Added `healthCheckTimeout: 300` and `globalTTL: 900` (auto-unloads idle LLMs after 15 min so image/TTS pipelines like `ComfyUI` / `IndexTTS2` never collide with pinned weights; note `llama-swap v208` uses top-level `globalTTL`, whereas `ttl` is per-model).

---

## 3. Model Optimization Ledger — What Worked vs. What Failed

All experiments were run serialized (one server at a time, clean idle VRAM `[0, ~530] MiB`) with interleaved controls (`ctl1 → candidates → ctl2`), `(ct - 1) / (t_last - t_first)`, server `timings`, and 3-needle NIAH + vision (`COBALT-4826`) checks.

### 3.1 `Inkling-2-Mini` (`UD-Q4_K_XL`, 26.4B MoE / ~5.4B active, `blk.6-17` looped ×3)

#### What Worked (Adopted)
- **Selective non-looped MoE expert offload (`-sm layer -ts 100,1 -ot 'blk\.2[0-3]\.ffn_.*_exps\.=CUDA1'`):**
  - Inkling-2-Mini loops `blk.6-17` **3×** per token (36 of 48 effective block passes), while `blk.0-5` and `blk.18-23` execute **1×**. Keeping 100% of attention, `q8_0` KV, 3× looped `blk.6-17`, and the DSpark drafter on `CUDA0` (`398.3 GB/s`) while offloading only `blk.20-23` experts (`4.33 GB`) + `mmproj-F16.gguf` (`610 MB`) to `CUDA1` (`294.7 GB/s`) reaches ~80% of single-GPU theoretical ceiling despite a `1.65 GB/s` PCIe x1 link.
- **Unsloth `llama.cpp` `b12776-mix-ef2df21` + New Markov DSpark Drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`, `d2`) at `96k` (`98,304` ctx):**
  - **VRAM:** `[15,476, 5,447] MiB` (`>6.5 GiB` free on display `CUDA1`).
  - **Speed vs. `old_d2` control:** Greedy code **`53.2 tok/s` (+12.9% vs `47.1`)**, sampled prose **`41.5 tok/s` (+9.8% vs `37.8`)**, sampled table **`40.2 tok/s` (+4.7% vs `38.4`)**, `4k` **`60.2 tok/s`**, `32k` **`46.9 tok/s` (+8.1% vs `43.4`)**, `64k` **`37.2 tok/s` (+6.2% vs `35.1`)**, cold prefill **`~1,210 tok/s`**, `3/3` NIAH, vision **`66.7 tok/s`** (`COBALT-4826` pass).
  - *(Optional `112k` `114,688` split if ever needed: `-ot 'blk\.(19|2[0-3])\.ffn_.*_exps\.=CUDA1'` loads at `[15,274, 5,997] MiB` and decodes at `44.9 tok/s` @ 32k / `35.2 tok/s` @ 64k.)*

#### What Did NOT Work on Inkling-2-Mini (Rejected)
1. **`new_d2` + `blk.20-23` at `112k` (`114,688`) or `128k` (`131,072`):**
   - `cudaMalloc` OOMed `CUDA0` by **`148 MiB`** (`504 MB` Markov drafter vs `402 MB` `Old` + `72 MiB` device target-feature buffer). Even `-b 512 -ub 512` still OOMed `112k` with `blk.20-23`.
2. **`new_d2` + `blk.19-23` at `128k` (`131,072`):**
   - Loaded (`[15,618, 5,997] MiB`), then OOMed on the very first GEMM in `cublas_handle`: `--no-warmup` defers Blackwell's `~64 MiB` per-stream `cuBLAS` workspace allocation until the first request, missing `16,311 MiB` by `~30 MiB`.
3. **Passing `--spec-draft-n-ubatch 512` to `draft-dspark`:**
   - Immediate `CUDA0` OOM (`allocating 1324.93 MiB`). Unlike MTP (`n_ubatch = 2048` default), DSpark auto-sizes `draft n_ubatch = 64` (`block 8`). Overriding to `512` inflates DSpark's compute buffer **8×** (`157 → 1,325 MiB`).
4. **Passing `-ctkd q8_0 -ctvd q8_0` (or `q4_0`) to `draft-dspark`:**
   - Immediate `CUDA0` OOM (`allocating 509.51 MiB`): forces DSpark off its native F16 banded-FA path (`157 → 510 MiB` scratch). Keep DSpark KV at default F16.
5. **`--spec-draft-n-max 3` (`new_d3`) under `temp=1.0` sampling:**
   - Faster on `temp=0` greedy depth (`62.1` @ 4k, `49.7` @ 32k), **but `-10% to -14%` slower on `temp=1.0` sampled generation** (`40.6` vs `47.2 tok/s` code, `34.2` vs `37.6` prose; draft acceptance dropped `56.4% → 39.8%`).
6. **Placing DSpark drafter on `CUDA1` (`-devd CUDA1`):**
   - Regressed short decode **-12.5%** (`41.2` vs `47.1 tok/s` greedy) due to per-draft-step PCIe Gen4 x1 latency (`125.7 µs`).

---

### 3.2 `Qwen3.8-27B` (`UD3.1-Q4_K_M`, 64 Hybrid Layers: 16 GQA + 48 GDN + Embedded MTP)

#### What Worked (Adopted)
- **Asymmetric TP (`-sm tensor -ts 28,13`) + `GGML_CUDA_ALLREDUCE=internal` + Embedded MTP `d2` (`-ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 512`) + GPU Vision (`mmproj-F16.gguf` on `CUDA1`) at `128k` (`131,072` ctx):**
  - Pools memory bandwidth across both GPUs (`398 + 295 GB/s`) while MTP (`~85–88%` draft acceptance on code) amortizes the `128` internal host-bounce all-reduces over `~2.4` emitted tokens (`55–58 tok/s` vs `37 tok/s` layer split).
  - Rebuilding mainline `llama.cpp` `b12368 → b12824` (`SM 86;120`, `GGML_CUDA_FA_ALL_QUANTS=ON`, in-place recurrent states `#30139`, `>64k` CUDA `ADD_ID` fix `#33162`) beat `b12368` across every `ctl1 → cand1 → ctl2` metric (**+5.8%** prose, **+7.6%** table, **`-164/-128 MiB`** VRAM).
  - Stepping context `184k → 128k` with `-ts 28,13` allowed loading the `885 MB` `mmproj-F16.gguf` on `CUDA1` with **peak VRAM `[14,928, 10,067] MiB`** (`>1.35 GiB` free on `CUDA0` and **`>2.17 GiB` free on display `CUDA1`**) while maintaining **`55.2–58.8 tok/s`** code decode.

#### What Did NOT Work on Qwen3.8-27B (Rejected)
1. **`192k+` (`-ts 24,17`) or `224k` (`-ctk q8_0 -ctv q5_0`):** `224k` OOMed `CUDA0` by `1,200 MiB` on MTP draft ctx alloc; `192k` pushed `CUDA1` into silent WDDM shared-RAM spill over PCIe x1.
2. **`q4_0` Main KV Cache:** Degraded strict coding/instruction following after Hadamard Q/K/V rotation vs lossless `q8_0`.
3. **`GGML_CUDA_ALLREDUCE=nccl` / Dropping MTP:** Slower over non-P2P host bounce; dropping MTP collapsed long-context decode.

---

## 4. Ranked Next Levers

1. **[BIOS — Zero Cost] Enable `PCIe Gen 5` on `PCIE1`:** Doubles `CUDA0` (`RTX 5060 Ti` Gen5 x8) H2D/D2H bandwidth (`13.6 → ~27–28 GB/s`).
2. **[Engine Watch] Pruned Draft Vocabulary Head (`top-32K`):** Cuts per-draft LM head bandwidth on 200K–248K vocab models with zero quality loss once supported upstream in `llama.cpp`.
