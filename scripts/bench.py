#!/usr/bin/env python3
"""Engine-agnostic hill-climb benchmark for any OpenAI-compatible server (vLLM, SGLang, llama.cpp server,
TabbyAPI, MLX-LM server, LM Studio, Ollama's /v1 ...). Standard library only.

  python3 bench.py run configs/NAME.json [--long N] [--skip-cN] [--reps 6]
  python3 bench.py show [ledger.jsonl]

Config (JSON):
  {
    "name": "ctl-a",                              # unique run name (ledger key)
    "base_url": "http://127.0.0.1:8000",
    "model": "my-model",                           # served model name
    "launch": ["docker", "run", "-d", "..."],      # optional; omit to benchmark an already-running server
    "stop":   ["docker", "stop", "-t", "60", "srv"],  # optional; run after a drain wait
    "health_timeout_s": 900,
    "concurrency": 4,                              # N for the cN test
    "prefill_lengths": [4096, 32768],              # approximate prompt tokens for cold prefill
    "extra_body": {"chat_template_kwargs": {"enable_thinking": false}},  # merged into every request
    "temperature": 0.6,
    "memory": {
      "cap_gib": 46,
      "probe": ["bash", "mem.sh", "srv"],          # optional; prints bytes
      "gpu_caps_mib": [16000, 10800],              # optional per-GPU device VRAM caps (WSL2/WDDM spill guard)
      "idle_max_used_mib": [900, 2200],            # optional pre-launch dirty-VRAM guard per GPU
      "host_min_avail_mib": 2048,                  # optional host MemAvailable floor
      "wddm_headroom_mib": 350,                    # warn WDDM_SPILL_RISK if free VRAM dips below this
      "interval_s": 2
    },
    "require_ac": true,                            # refuse to run on battery (Linux / macOS)
    "require_clean_vram": false                    # if true, exit instead of flagging DIRTY_VRAM
  }

Measurements (all token counts come from the server's usage stats, never from streamed chunks):
  startup_s, ttft_short_ms, c1_decode (median of --reps using t_last - t_first), srv_c1_decode, draft_accept_rate,
  c1_all, cN_aggregate (wall clock), cN_per_stream, prefill_<L> (prompt_tokens / TTFT on a unique cold prompt),
  long-context needle retrieval (--long), mem_peak_gib, gpu_peak_mib, gpu_pre, gpu_post, pcie_replays_delta,
  flags (LOOP, REQ_FAIL, ON_BATTERY, MEM_CAP, DIRTY_VRAM, WDDM_SPILL_RISK, PCIE_DOWNGRADE, PCIE_REPLAYS, AER_ERR).
  Results are appended to ledger.jsonl.
"""
import json, os, random, re, statistics, string, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = [  # fixed panel: acceptance and speed depend on content, so never randomise these
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def is_wsl():
    try:
        return "microsoft" in open("/proc/sys/kernel/osrelease").read().lower()
    except Exception:
        return False


def query_nvidia_snapshot():
    """Snapshot per-GPU VRAM, PCIe gen/width, WDDM mode, and PCIe link replay counters."""
    try:
        csv = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if csv.returncode != 0 or not csv.stdout.strip():
            return None
        gpus = []
        for line in csv.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue
            to_int = lambda s: int(s) if s.isdigit() else None
            gpus.append({
                "index": to_int(parts[0]),
                "name": parts[1],
                "used_mib": to_int(parts[2]),
                "total_mib": to_int(parts[3]),
                "pcie_gen": to_int(parts[4]),
                "pcie_gen_max": to_int(parts[5]),
                "pcie_width": to_int(parts[6]),
                "pcie_width_max": to_int(parts[7]),
            })
        q = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, timeout=10).stdout
        replays = [int(m) for m in re.findall(r"Replays Since Reset\s*:\s*(\d+)", q)]
        for i, r in enumerate(replays):
            if i < len(gpus):
                gpus[i]["replays"] = r
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        wddm = is_wsl() or any(s in (apps.stdout + apps.stderr).lower() for s in ("not available", "not supported", "[n/a]"))
        return {"gpus": gpus, "wddm": wddm}
    except Exception:
        return None


def check_dmesg_aer():
    if is_wsl():
        return "unavailable_wsl2"
    try:
        r = subprocess.run(["dmesg", "-T"], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return "unavailable"
        tail = "\n".join(r.stdout.splitlines()[-200:])
        if re.search(r"AER:.*(Uncorrected|Fatal|Link Down)|NVRM: Xid", tail, re.IGNORECASE):
            return "error"
        return "clean"
    except Exception:
        return "unavailable"


def host_mem_available_mib():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


class Server:
    def __init__(self, cfg):
        self.cfg, self.base = cfg, cfg.get("base_url", "http://127.0.0.1:8000").rstrip("/")

    def get(self, path, timeout=5):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def healthy(self):
        for p in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(self.base + p, timeout=5) as r:
                    if r.status == 200:
                        return True
            except Exception:
                continue
        return False

    def chat(self, prompt, max_tokens, temperature=None, timeout=7200):
        """Stream one chat completion. Uses t_last - t_first for client decode and records llama.cpp timings."""
        body = {"model": self.cfg["model"], "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
                "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature}
        body.update(self.cfg.get("extra_body", {}))
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.monotonic(); t_first = None; t_last = None; text = []; usage = {}; timings = {}
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("timings"):
                    timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                    if piece:
                        now = time.monotonic()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        text.append(piece)
        t_end = time.monotonic()
        ct, pt = usage.get("completion_tokens"), usage.get("prompt_tokens")
        if ct is None and timings.get("predicted_n") is not None:
            ct = timings.get("predicted_n")
        if pt is None and timings.get("prompt_n") is not None:
            pt = timings.get("prompt_n")
        if t_first is None:
            t_first = t_end
        if t_last is None:
            t_last = t_end
        decode = (ct - 1) / (t_last - t_first) if ct and ct > 1 and t_last > t_first else None
        return {
            "ttft": t_first - t0,
            "decode": decode,
            "srv_decode": timings.get("predicted_per_second"),
            "srv_prefill": timings.get("prompt_per_second"),
            "draft_n": timings.get("draft_n"),
            "draft_n_accepted": timings.get("draft_n_accepted"),
            "completion_tokens": ct,
            "prompt_tokens": pt,
            "wall": t_end - t0,
            "t0": t0,
            "t_last": t_last,
            "t_end": t_end,
            "text": "".join(text),
        }


def looping(text, n=8, thresh=0.5):
    """Degenerate-output flag: share of repeated word n-grams."""
    w = text.split()
    grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


def document(tokens, seed, needles=3):
    """Unique filler document of ~`tokens` tokens with `needles` retrieval codes at spread depths."""
    rng = random.Random(seed)
    n_words = int(tokens / 1.6)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "  # defeats prefix caching
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes


def on_ac():
    try:
        if sys.platform == "darwin":
            return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        import glob
        vals = [open(p).read().strip() for p in glob.glob("/sys/class/power_supply/*/online")]
        return not vals or "1" in vals
    except Exception:
        return True


class MemWatch(threading.Thread):
    def __init__(self, mcfg, wddm, on_trip):
        super().__init__(daemon=True)
        self.mcfg, self.wddm, self.on_trip = mcfg, wddm, on_trip
        self.peak, self.gpu_peak_mib, self.min_host_avail_mib = 0, [], None
        self.tripped, self.spill_risk, self.stop = False, False, threading.Event()

    def run(self):
        cap = self.mcfg.get("cap_gib", 1e9) * 2**30
        gpu_caps = self.mcfg.get("gpu_caps_mib")
        host_floor = self.mcfg.get("host_min_avail_mib")
        wddm_headroom = self.mcfg.get("wddm_headroom_mib", 350)
        probe = self.mcfg.get("probe")

        while not self.stop.wait(self.mcfg.get("interval_s", 2)):
            if probe:
                try:
                    b = int(subprocess.run(probe, capture_output=True, text=True, timeout=15).stdout.strip() or 0)
                    self.peak = max(self.peak, b)
                    if b > cap and not self.tripped:
                        self.tripped = True
                        log(f"MEMORY CAP EXCEEDED: {b / 2**30:.2f} GiB > {cap / 2**30:.2f} GiB")
                        self.on_trip()
                except Exception:
                    pass

            try:
                nv = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                )
                if nv.returncode == 0 and nv.stdout.strip():
                    used, totals = [], []
                    for ln in nv.stdout.strip().splitlines():
                        u, t = [int(x.strip()) for x in ln.split(",")[:2]]
                        used.append(u); totals.append(t)
                    if not self.gpu_peak_mib:
                        self.gpu_peak_mib = list(used)
                    else:
                        self.gpu_peak_mib = [max(a, b) for a, b in zip(self.gpu_peak_mib, used)]
                    if not probe:
                        self.peak = max(self.peak, sum(used) * 1048576)
                    if gpu_caps:
                        for idx, (u, gc) in enumerate(zip(used, gpu_caps)):
                            if u > gc and not self.tripped:
                                self.tripped = True
                                log(f"GPU{idx} VRAM CAP EXCEEDED: {u} MiB > {gc} MiB")
                                self.on_trip()
                    if self.wddm:
                        for idx, (u, t) in enumerate(zip(used, totals)):
                            if (t - u) < wddm_headroom:
                                self.spill_risk = True
            except Exception:
                pass

            avail = host_mem_available_mib()
            if avail is not None:
                self.min_host_avail_mib = avail if self.min_host_avail_mib is None else min(self.min_host_avail_mib, avail)
                if host_floor and avail < host_floor and not self.tripped:
                    self.tripped = True
                    log(f"HOST MEM FLOOR BREACHED: MemAvailable {avail} MiB < {host_floor} MiB")
                    self.on_trip()


def run(cfg_path, long_ctx=None, skip_cn=False, reps=6):
    cfg = json.load(open(cfg_path))
    srv, res, flags = Server(cfg), {"name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, []
    if cfg.get("require_ac") and not on_ac():
        sys.exit("refusing to run on battery (require_ac)")

    def stop_server():
        if cfg.get("stop"):
            subprocess.run(cfg["stop"], capture_output=True)

    mcfg = cfg.get("memory", {})
    if cfg.get("launch"):
        stop_server()

    snap_pre = query_nvidia_snapshot()
    if snap_pre:
        res["gpu_pre"] = snap_pre["gpus"]
        res["wddm"] = snap_pre["wddm"]
        idle_caps = mcfg.get("idle_max_used_mib")
        if idle_caps and cfg.get("launch"):
            for g, ic in zip(snap_pre["gpus"], idle_caps):
                if g["used_mib"] is not None and g["used_mib"] > ic:
                    msg = f"GPU{g['index']} baseline VRAM {g['used_mib']} MiB > idle cap {ic} MiB (stray process?)"
                    if cfg.get("require_clean_vram"):
                        sys.exit("refusing to start: " + msg)
                    log("WARNING:", msg)
                    flags.append("DIRTY_VRAM")

    dmesg_pre = check_dmesg_aer()
    res["dmesg"] = dmesg_pre
    if dmesg_pre == "error":
        flags.append("AER_ERR")

    has_watch = bool(mcfg.get("probe") or mcfg.get("gpu_caps_mib") or mcfg.get("host_min_avail_mib") or snap_pre)
    watch = MemWatch(mcfg, bool(snap_pre and snap_pre["wddm"]), stop_server) if has_watch else None

    if cfg.get("launch"):
        t0 = time.monotonic()
        subprocess.run(cfg["launch"], check=True, capture_output=True)
        if watch:
            watch.start()
        deadline = t0 + cfg.get("health_timeout_s", 900)
        while not srv.healthy():
            if time.monotonic() > deadline or (watch and watch.tripped):
                res.update(ok=False, error="server did not become healthy")
                return finish(res, flags, watch, snap_pre)
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            sys.exit("server not reachable and no launch command given")
        if watch:
            watch.start()
    try:
        srv.chat("Say hello.", 16)  # warm-up (not measured)
        r = srv.chat("Reply with the single word: ready", 8)
        res["ttft_short_ms"] = round(r["ttft"] * 1000, 1)

        c1, srv_c1, draft_n_tot, draft_acc_tot = [], [], 0, 0
        for i in range(reps):
            r = srv.chat(PROMPTS[i % len(PROMPTS)], 512)
            if r["decode"]:
                c1.append(round(r["decode"], 2))
            if r["srv_decode"]:
                srv_c1.append(round(r["srv_decode"], 2))
            if r["draft_n"]:
                draft_n_tot += r["draft_n"]
                draft_acc_tot += (r["draft_n_accepted"] or 0)
            if looping(r["text"]):
                flags.append("LOOP")
        res["c1_decode"] = round(statistics.median(c1), 2) if c1 else None
        res["c1_all"] = c1
        if srv_c1:
            res["srv_c1_decode"] = round(statistics.median(srv_c1), 2)
        if draft_n_tot > 0:
            res["draft_accept_rate"] = round(draft_acc_tot / draft_n_tot, 3)
        log("c1 median", res["c1_decode"], c1, "srv", res.get("srv_c1_decode"), "draft_acc", res.get("draft_accept_rate"))

        n = int(cfg.get("concurrency", 4))
        if n > 1 and not skip_cn:
            with ThreadPoolExecutor(n) as ex:
                rs = list(ex.map(lambda i: srv.chat(PROMPTS[i % len(PROMPTS)], 512), range(n)))
            toks = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_last"] for x in rs) - min(x["t0"] for x in rs)
            res[f"c{n}_aggregate"] = round(toks / wall, 2) if wall > 0 else None
            res[f"c{n}_per_stream"] = [round(x["decode"] or 0, 2) for x in rs]
            log(f"c{n} aggregate", res[f"c{n}_aggregate"])

        for L in cfg.get("prefill_lengths", [4096, 32768]):
            prompt, _ = document(L, seed=L)
            r = srv.chat(prompt, 1, temperature=0.0)
            res[f"prefill_{L}"] = round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None
            res[f"prefill_{L}_tokens"] = r["prompt_tokens"]
            if r["srv_prefill"]:
                res[f"srv_prefill_{L}"] = round(r["srv_prefill"], 1)
            log(f"prefill ~{L}", res[f"prefill_{L}"], "(srv", res.get(f"srv_prefill_{L}"), ") tok/s over", r["prompt_tokens"], "tokens")

        if long_ctx:
            prompt, codes = document(long_ctx, seed=7)
            r = srv.chat(prompt, 256, temperature=0.0)
            res["long"] = {"prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft"], 1),
                           "prefill": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None,
                           "srv_prefill": round(r["srv_prefill"], 1) if r["srv_prefill"] else None,
                           "decode": r["decode"] and round(r["decode"], 2),
                           "srv_decode": r["srv_decode"] and round(r["srv_decode"], 2),
                           "retrieval": f"{sum(c in r['text'] for c in codes)}/{len(codes)}"}
            log("long", res["long"])
        res["ok"] = True
    except Exception as e:
        res.update(ok=False, error=repr(e)); flags.append("REQ_FAIL")
    return finish(res, flags, watch, snap_pre)


def finish(res, flags, watch, snap_pre=None):
    if watch:
        watch.stop.set()
        res["mem_peak_gib"] = round(watch.peak / 2**30, 2)
        if watch.gpu_peak_mib:
            res["gpu_peak_mib"] = watch.gpu_peak_mib
        if watch.min_host_avail_mib is not None:
            res["min_host_avail_mib"] = watch.min_host_avail_mib
        if watch.spill_risk:
            flags.append("WDDM_SPILL_RISK")
        if watch.tripped:
            flags.append("MEM_CAP"); res["ok"] = False

    snap_post = query_nvidia_snapshot()
    if snap_post:
        res["gpu_post"] = snap_post["gpus"]
        if snap_pre:
            deltas = []
            for g0, g1 in zip(snap_pre["gpus"], snap_post["gpus"]):
                if g0.get("pcie_width") and g1.get("pcie_width") and g1["pcie_width"] < g0["pcie_width"]:
                    flags.append("PCIE_DOWNGRADE")
                d = (g1.get("replays") or 0) - (g0.get("replays") or 0)
                deltas.append(d)
                if d > 0:
                    flags.append("PCIE_REPLAYS")
            res["pcie_replays_delta"] = deltas

    if check_dmesg_aer() == "error":
        flags.append("AER_ERR"); res["ok"] = False
    if not on_ac():
        flags.append("ON_BATTERY"); res["ok"] = False
    res["flags"] = sorted(set(flags))
    with open("ledger.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


def show(path="ledger.jsonl"):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    agg = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre = sorted({k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()}, key=lambda k: int(k[8:]))
    keys = ["c1_decode", "srv_c1_decode", *agg, *pre, "ttft_short_ms", "startup_s", "mem_peak_gib"]
    print("name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for d in rows:
        print(d["name"][:24].ljust(24) + "".join(str(d.get(k, "-"))[:13].rjust(14) for k in keys) + "  " + ",".join(d.get("flags", [])))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("run", "show"):
        sys.exit(__doc__)
    if a[0] == "show":
        show(*(a[1:2]))
    else:
        opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
        run(a[1], long_ctx=int(opt("--long")) if opt("--long") else None, skip_cn="--skip-cN" in a, reps=int(opt("--reps", 6)))
