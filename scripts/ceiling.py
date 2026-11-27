#!/usr/bin/env python3
"""Theoretical ceilings for decode / prefill / KV / PCIe across single-GPU and heterogeneous multi-GPU splits.

  python3 ceiling.py model.json

Supports:
1) Single-pool / unified-memory JSON (backward-compatible):
   {"bandwidth_gbs": 115, "peak_tflops": 36, "mfu": 0.5, ...}

2) Heterogeneous multi-GPU + PCIe topology JSON:
   {
     "gpus": [
       {"name": "RTX 5060 Ti 16GB", "vram_gib": 15.93, "bw_gbs": 398.3, "tflops": 52.2, "pcie_gbs": 13.62, "display_reserved_gib": 0.25},
       {"name": "RTX 3060 12GB",    "vram_gib": 12.00, "bw_gbs": 294.7, "tflops": 24.9, "pcie_gbs": 1.69,  "display_reserved_gib": 1.50}
     ],
     "p2p": false,
     "interconnect_gbs": 1.65,
     "interconnect_latency_us": 125.7,
     "ar_internal_latency_us": 18.0,
     "ar_factor": 2.0,
     "mfu": 0.5,
     "n_layers": 64, "hidden_dim": 5120, "act_dtype_bytes": 2,
     "dense_gb": 16.0, "experts_gb": 0.0, "lm_head_gb": 0.6,
     "active_params_b": 27.0, "attn_layers": 64, "attn_heads": 40, "head_dim": 128,
     "kv_bytes_per_token": 17408,
     "draft_layer_gb": 0.35, "draft_head_gb": 0.0, "draft_weights_total_gb": 0.6,
     "runtime_overhead_gb": 1.2,
     "tensor_split": [25, 16],
     "offloaded_active_gb": 0.68, "offloaded_total_gb": 4.1, "boundary_hops": 2,
     "split_modes": ["single", "layer", "tensor"],
     "spec": [{"drafts": 0, "accept": 1.0}, {"drafts": 2, "accept": 2.4}],
     "contexts": [4096, 32768, 65536, 188416], "concurrency": [1]
   }
"""
import json, sys


def active_verify_bytes_gb(m, drafts, ctx=0, n=1):
    union = 1 - (1 - m["top_k"] / m["n_experts"]) ** ((drafts + 1) * n) if m.get("experts_gb") else 0
    verify = m["dense_gb"] + m["lm_head_gb"] + m.get("experts_gb", 0) * union
    verify += n * m.get("kv_bytes_per_token", 0) * ctx / 1e9 * (drafts + 1 if m.get("kv_per_verify_row") else 1)
    verify += 2 * m.get("recurrent_state_gb", 0) * n
    return verify, union


def draft_step_bytes_gb(m, drafts, n=1):
    return drafts * n * (m.get("draft_layer_gb", 0) + m.get("draft_head_gb", m["lm_head_gb"]))


def total_footprint_gb(m, ctx=0, n=1):
    base_weights = m.get("static_weights_gb", m["dense_gb"] + m["lm_head_gb"] + m.get("experts_gb", 0))
    weights = base_weights + m.get("draft_weights_total_gb", m.get("draft_layer_gb", 0))
    kv = n * m.get("kv_bytes_per_token", 0) * ctx / 1e9 + n * m.get("recurrent_state_gb", 0)
    return weights + kv + m.get("mmproj_gb", 0) + m.get("runtime_overhead_gb", 1.0)


def decode_ceiling_single_pool(m, drafts, accept, ctx=0, n=1):
    verify, _ = active_verify_bytes_gb(m, drafts, ctx, n)
    draft = draft_step_bytes_gb(m, drafts, n)
    return m["bandwidth_gbs"] / ((verify + draft) / (accept * n)) * n


def prefill_flops_per_token(m, L):
    linear = 2 * m["active_params_b"] * 1e9
    attn = 4 * m.get("attn_layers", 0) * m.get("attn_heads", 0) * m.get("head_dim", 0) * (L / 2)
    return linear + attn + m.get("extra_flops_per_token", 0)


def prefill_ceiling_single_pool(m, L):
    return m["mfu"] * m["peak_tflops"] * 1e12 / prefill_flops_per_token(m, L)


def split_fractions(m, gpus):
    ts = m.get("tensor_split")
    if ts and len(ts) == len(gpus):
        s = sum(ts)
        return [x / s for x in ts]
    usable = [max(0.1, (g["vram_gib"] - g.get("display_reserved_gib", 0.0))) for g in gpus]
    s = sum(usable)
    return [x / s for x in usable]


def interconnect_bw(m, gpus):
    if m.get("interconnect_gbs"):
        return m["interconnect_gbs"]
    return min(g.get("pcie_gbs", 16.0) for g in gpus)


def decode_ceiling_multigpu(m, mode, drafts, accept, ctx=0, n=1):
    gpus = m["gpus"]
    verify, union = active_verify_bytes_gb(m, drafts, ctx, n)
    draft = draft_step_bytes_gb(m, drafts, n)
    ic_bw = interconnect_bw(m, gpus)
    lat_s = m.get("interconnect_latency_us", 20.0) * 1e-6
    rows = (drafts + 1) * n
    act_gb = rows * m.get("hidden_dim", 4096) * m.get("act_dtype_bytes", 2) / 1e9

    if mode == "single":
        g0 = gpus[0]
        step_s = (verify + draft) / g0["bw_gbs"]
        return (accept * n) / step_s

    fracs = split_fractions(m, gpus)
    if mode == "expert_ot":
        # Hot/looped weights + KV + drafter on GPU0; only cold/late experts on GPU1
        off_active = m.get("offloaded_active_gb")
        if off_active is None:
            off_active = m.get("offloaded_total_gb", 0.0) * (union if union else 1.0)
        b0 = max(0.0, verify - off_active) + draft
        b1 = off_active
        hops = m.get("boundary_hops", 2)
        step_s = (b0 / gpus[0]["bw_gbs"]) + (b1 / gpus[1]["bw_gbs"]) + hops * (act_gb / ic_bw + lat_s)
        return (accept * n) / step_s

    if mode == "layer":
        hops = m.get("boundary_hops", max(1, len(gpus) - 1))
        t_verify = sum((verify * f) / g["bw_gbs"] for f, g in zip(fracs, gpus))
        # Draft typically resides on the last/primary GPU or splits similarly
        draft_bw = gpus[m.get("draft_gpu", 0)]["bw_gbs"] if m.get("draft_on_single_gpu") else (1.0 / sum(f / g["bw_gbs"] for f, g in zip(fracs, gpus)))
        t_draft = draft / draft_bw if draft else 0.0
        step_s = t_verify + t_draft + hops * (act_gb / ic_bw + lat_s)
        return (accept * n) / step_s

    if mode == "tensor":
        n_layers = m.get("n_layers", m.get("attn_layers", 32))
        ar_factor = m.get("ar_factor", 2.0 if not m.get("p2p", False) else 1.0)
        ar_lat_s = m.get("ar_internal_latency_us", m.get("interconnect_latency_us", 20.0)) * 1e-6
        # Parallel memory read across GPUs; slowest rank gates the step
        t_mem = max(((verify + draft) * f) / g["bw_gbs"] for f, g in zip(fracs, gpus))
        n_ar = 2 * (n_layers + (drafts if m.get("mtp_tp", True) and drafts else 0))
        t_ar = n_ar * ((act_gb * ar_factor) / ic_bw + ar_lat_s)
        step_s = t_mem + t_ar
        return (accept * n) / step_s

    raise ValueError(f"Unknown split mode: {mode}")


def prefill_ceiling_multigpu(m, mode, L):
    gpus = m["gpus"]
    flops_tok = prefill_flops_per_token(m, L)
    mfu = m.get("mfu", 0.5)
    ic_bw = interconnect_bw(m, gpus)
    act_tok_bytes = m.get("hidden_dim", 4096) * m.get("act_dtype_bytes", 2)

    if mode == "single":
        return mfu * gpus[0]["tflops"] * 1e12 / flops_tok

    fracs = split_fractions(m, gpus)
    if mode in ("layer", "expert_ot"):
        if mode == "expert_ot":
            off_frac = m.get("offloaded_flops_fraction", 0.12)
            f_list = [1.0 - off_frac, off_frac]
        else:
            f_list = fracs
        hops = m.get("boundary_hops", max(1, len(gpus) - 1))
        t_comp_per_tok = sum((flops_tok * f) / (mfu * g["tflops"] * 1e12) for f, g in zip(f_list, gpus))
        t_comm_per_tok = hops * act_tok_bytes / (ic_bw * 1e9)
        return 1.0 / (t_comp_per_tok + t_comm_per_tok)

    if mode == "tensor":
        n_layers = m.get("n_layers", m.get("attn_layers", 32))
        ar_factor = m.get("ar_factor", 2.0 if not m.get("p2p", False) else 1.0)
        # Compute runs in parallel (bottlenecked by highest f_i / tflops_i)
        t_comp_per_tok = max((flops_tok * f) / (mfu * g["tflops"] * 1e12) for f, g in zip(fracs, gpus))
        # PCIe all-reduce ceiling: 2 all-reduces per layer
        pcie_ceil = (ic_bw * 1e9) / (2 * n_layers * ar_factor * act_tok_bytes)
        comp_ceil = 1.0 / t_comp_per_tok
        return min(comp_ceil, pcie_ceil), comp_ceil, pcie_ceil

    raise ValueError(f"Unknown split mode: {mode}")


def print_single_gpu_fit(m):
    gpus = m["gpus"]
    g0 = gpus[0]
    usable0_gb = (g0["vram_gib"] - g0.get("display_reserved_gib", 0.0)) * (2**30 / 1e9)
    usable_all_gb = sum((g["vram_gib"] - g.get("display_reserved_gib", 0.0)) * (2**30 / 1e9) for g in gpus)
    print(f"GPU0 usable VRAM: {usable0_gb:.2f} GB ({g0['vram_gib'] - g0.get('display_reserved_gib', 0.0):.2f} GiB) | "
          f"Total usable across {len(gpus)} GPUs: {usable_all_gb:.2f} GB")
    for c in m.get("contexts", [4096]):
        fp = total_footprint_gb(m, c, n=1)
        status = "FITS GPU0" if fp <= usable0_gb else ("FITS MULTI-GPU" if fp <= usable_all_gb else "EXCEEDS TOTAL VRAM")
        print(f"  ctx {c // 1024:>4}K: est. footprint {fp:6.2f} GB -> [{status}]")


def main(path):
    m = json.load(open(path))
    if "gpus" not in m:
        print(f"bandwidth {m['bandwidth_gbs']} GB/s, peak {m['peak_tflops']} TFLOPS, MFU {m['mfu']}")
        for n in m.get("concurrency", [1]):
            print(f"\nDecode ceiling, concurrency {n} (aggregate tok/s):")
            print("  drafts accept" + "".join(f"{c // 1024:>8}K" for c in m.get("contexts", [0])))
            for s in m.get("spec", [{"drafts": 0, "accept": 1.0}]):
                row = "".join(f"{decode_ceiling_single_pool(m, s['drafts'], s['accept'], c, n):9.0f}" for c in m.get("contexts", [0]))
                print(f"  {s['drafts']:>6} {s['accept']:>6}{row}")
        print("\nPrefill ceiling (tok/s, practical):")
        for L in m.get("contexts", [4096]):
            print(f"  {L // 1024:>4}K {prefill_ceiling_single_pool(m, L):8.0f}")
        if m.get("kv_bytes_per_token"):
            print("\nKV: {:.2f} GB per 256K-token stream".format(m["kv_bytes_per_token"] * 262144 / 1e9))
        return

    gpus = m["gpus"]
    ic_bw = interconnect_bw(m, gpus)
    print("=== Hardware & Interconnect ===")
    for i, g in enumerate(gpus):
        print(f"  GPU{i} ({g['name']}): {g['vram_gib']} GiB (reserve {g.get('display_reserved_gib', 0)} GiB), "
              f"BW {g['bw_gbs']} GB/s, FP16 {g['tflops']} TFLOPS, PCIe {g.get('pcie_gbs', '?')} GB/s")
    print(f"  Interconnect: P2P={m.get('p2p', False)}, BW={ic_bw} GB/s, 1-way latency={m.get('interconnect_latency_us', '?')} us\n")

    print("=== Single-GPU Fit Check (c=1) ===")
    print_single_gpu_fit(m)

    modes = m.get("split_modes") or ([m["split_mode"]] if m.get("split_mode") else ["single", "layer", "tensor"])
    for mode in modes:
        print(f"\n=== Mode: {mode} ===")
        for n in m.get("concurrency", [1]):
            print(f"Decode ceiling, concurrency {n} (aggregate tok/s):")
            print("  drafts accept" + "".join(f"{c // 1024:>8}K" for c in m.get("contexts", [0])))
            for s in m.get("spec", [{"drafts": 0, "accept": 1.0}]):
                row = "".join(f"{decode_ceiling_multigpu(m, mode, s['drafts'], s['accept'], c, n):9.1f}" for c in m.get("contexts", [0]))
                print(f"  {s['drafts']:>6} {s['accept']:>6}{row}")
        print("Prefill ceiling (tok/s, practical):")
        for L in m.get("contexts", [4096]):
            if mode == "tensor":
                eff, comp_c, pcie_c = prefill_ceiling_multigpu(m, mode, L)
                print(f"  {L // 1024:>4}K {eff:8.0f}  (compute ceiling {comp_c:.0f}, PCIe all-reduce ceiling {pcie_c:.0f})")
            else:
                print(f"  {L // 1024:>4}K {prefill_ceiling_multigpu(m, mode, L):8.0f}")

    if m.get("kv_bytes_per_token"):
        print("\nKV: {:.2f} GB per 256K-token stream ({:.2f} GB at 128K)".format(
            m["kv_bytes_per_token"] * 262144 / 1e9, m["kv_bytes_per_token"] * 131072 / 1e9))


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
