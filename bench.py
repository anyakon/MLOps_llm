import csv
import json
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / "tools" / "llama" / "llama-server.exe"
MODELS = {
    "Q4_K_M": ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "Q8_0": ROOT / "models" / "qwen2.5-0.5b-instruct-q8_0.gguf",
}
PORT = 8088
URL = f"http://127.0.0.1:{PORT}"
REPEATS = 3
CTX = 8192
THREADS = 4
SLOTS = 3
OUT = ROOT / "results"
SEED = (
    "The river carries cold water past the stone bridge. "
    "Fishermen wait on the bank and count the passing boats. "
)


def post(path, payload, timeout=600):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        URL + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def wait_ready(proc, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited during startup")
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.4)
    raise TimeoutError("llama-server health timeout")


def start_server(model_path, kv):
    args = [
        str(SERVER),
        "-m",
        str(model_path),
        "-c",
        str(CTX),
        "-np",
        str(SLOTS),
        "-t",
        str(THREADS),
        "-ngl",
        "0",
        "-fa",
        "on",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--cache-prompt",
    ]
    if kv != "f16":
        args += ["-ctk", kv, "-ctv", kv]
    log = open(OUT / "server.log", "a", encoding="utf-8")
    log.write(f"\n--- start {model_path.name} kv={kv} ---\n")
    log.flush()
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    wait_ready(proc)
    return proc, log


def stop_server(proc, log):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    if log:
        log.close()


def n_tokens(text):
    return len(post("/tokenize", {"content": text})["tokens"])


def fit_prompt(low, high):
    piece = SEED
    text = piece
    while n_tokens(text) < low:
        text += piece
    while n_tokens(text) > high:
        text = text[: int(len(text) * 0.98)]
        if len(text) < 20:
            break
    count = n_tokens(text)
    if not (low <= count <= high):
        raise RuntimeError(f"prompt length {count} outside {low}-{high}")
    return text, count


def rss_mib(pid):
    script = f"(Get-Process -Id {pid}).WorkingSet64"
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", script], text=True
    )
    return int(out.strip()) / (1024 * 1024)


class RssProbe:
    def __init__(self, pid):
        self.pid = pid
        self.peak = 0.0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.is_set():
            try:
                self.peak = max(self.peak, rss_mib(self.pid))
            except subprocess.CalledProcessError:
                pass
            time.sleep(0.25)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=2)


def complete(prompt, n_predict):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "cache_prompt": True,
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        URL + "/completion", data=data, headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    ttft = None
    timings = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            msg = json.loads(body)
            if ttft is None and msg.get("content"):
                ttft = time.perf_counter() - started
            if msg.get("timings"):
                timings = msg["timings"]
    latency = time.perf_counter() - started
    n_out = int(timings.get("predicted_n") or n_predict)
    if ttft is None:
        ttft = latency
    gen = max(latency - ttft, 1e-6)
    tpot = gen / max(n_out - 1, 1)
    return {
        "ttft_s": ttft,
        "tpot_s": tpot,
        "latency_s": latency,
        "out_tps": n_out / latency,
        "n_out": n_out,
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
    }


def percentile(values, q):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] * (1 - (pos - lo)) + ordered[hi] * (pos - lo)


def mean(values):
    return statistics.fmean(values)


def median(values):
    return statistics.median(values)


def launch_desc(kv):
    flags = f"-c {CTX} -np {SLOTS} -t {THREADS} -ngl 0 -fa on"
    if kv != "f16":
        flags += f" -ctk {kv} -ctv {kv}"
    return flags


def run_wave(prompt, n_predict, conc, pid):
    with RssProbe(pid) as probe:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            rows = list(pool.map(lambda _: complete(prompt, n_predict), range(conc)))
        wall = time.perf_counter() - t0
    tokens = sum(row["n_out"] for row in rows)
    return rows, tokens / wall, probe.peak


def summarize(rows, throughputs):
    def col(name):
        return [row[name] for row in rows]

    out = {}
    for name in ("ttft_s", "tpot_s", "latency_s", "out_tps"):
        values = col(name)
        out[f"{name}_mean"] = mean(values)
        out[f"{name}_median"] = median(values)
    lat = col("latency_s")
    out["p50_latency_s"] = percentile(lat, 0.50)
    out["p95_latency_s"] = percentile(lat, 0.95)
    out["throughput_mean"] = mean(throughputs) if throughputs else ""
    out["throughput_median"] = median(throughputs) if throughputs else ""
    out["n"] = len(rows)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    raw_path = OUT / "raw.jsonl"
    raw_path.write_text("", encoding="utf-8")
    prompts = {}
    hardware = {
        "cpu": "Intel Core i5-1035G1, 4 cores / 8 threads, 1.00 GHz",
        "ram_gb": 7.7,
        "gpu": "NVIDIA GeForce MX350, 2048 MiB, not used",
        "driver": "511.69",
        "engine": "llama.cpp llama-server",
        "engine_version": "1.1.1-dev (build 12977, commit 1579b0254)",
        "build": "llama-b12977-bin-win-cpu-x64",
        "model": "Qwen2.5-0.5B-Instruct",
        "files": {name: path.name for name, path in MODELS.items()},
        "temperature": 0,
        "ctx": CTX,
        "threads": THREADS,
        "slots": SLOTS,
        "ngl": 0,
        "flash_attn": "on",
    }
    (OUT / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")

    groups = [
        (
            "Q4_K_M",
            "f16",
            [
                ("baseline", "short", 128, 1, "none"),
                ("long_input", "long", 128, 1, "input_tokens"),
                ("gen_512", "short", 512, 1, "n_predict"),
                ("conc_2", "short", 128, 2, "concurrency"),
                ("conc_3", "short", 128, 3, "concurrency"),
            ],
        ),
        ("Q4_K_M", "q8_0", [("kv_q8_0", "short", 128, 1, "kv_cache")]),
        ("Q8_0", "f16", [("quant_q8_0", "short", 128, 1, "weight_quant")]),
    ]
    table = []
    long_repeats = []
    rss = {"short": None, "long": None}

    for quant, kv, experiments in groups:
        proc, log = start_server(MODELS[quant], kv)
        try:
            if "short" not in prompts:
                prompts["short"] = fit_prompt(90, 120)
                prompts["long"] = fit_prompt(2600, 3400)
                (ROOT / "prompts").mkdir(exist_ok=True)
                (ROOT / "prompts" / "short.txt").write_text(prompts["short"][0], encoding="utf-8")
                (ROOT / "prompts" / "long.txt").write_text(prompts["long"][0], encoding="utf-8")
                complete(prompts["short"][0], 8)
            for exp_id, kind, n_predict, conc, changed in experiments:
                prompt, prompt_n = prompts[kind]
                requests = []
                throughputs = []
                peaks = []
                for repeat in range(1, REPEATS + 1):
                    rows, throughput, peak = run_wave(prompt, n_predict, conc, proc.pid)
                    throughputs.append(throughput)
                    peaks.append(peak)
                    for row in rows:
                        row.update(
                            {
                                "experiment": exp_id,
                                "repeat": repeat,
                                "quant": quant,
                                "kv": kv,
                                "concurrency": conc,
                                "n_predict": n_predict,
                            }
                        )
                        requests.append(row)
                        with raw_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(row) + "\n")
                    print(
                        f"{exp_id} repeat {repeat}: latency {rows[0]['latency_s']:.2f}s "
                        f"ttft {rows[0]['ttft_s']:.3f}s n_out {rows[0]['n_out']}",
                        flush=True,
                    )
                if exp_id == "baseline":
                    rss["short"] = max(peaks)
                if exp_id == "long_input":
                    rss["long"] = max(peaks)
                    long_repeats = requests
                stats = summarize(requests, throughputs if conc > 1 else [])
                table.append(
                    {
                        "experiment": exp_id,
                        "changed": changed,
                        "model": hardware["model"],
                        "file": MODELS[quant].name,
                        "quant": quant,
                        "kv": kv,
                        "engine": hardware["engine_version"],
                        "launch": launch_desc(kv),
                        "prompt_tokens": prompt_n,
                        "n_predict": n_predict,
                        "concurrency": conc,
                        "repeats": REPEATS,
                        "rss_mib": max(peaks),
                        **stats,
                    }
                )
        finally:
            stop_server(proc, log)

    if long_repeats:
        cold = [row for row in long_repeats if row["repeat"] == 1]
        warm = [row for row in long_repeats if row["repeat"] > 1]
        table.append(
            {
                "experiment": "long_input_cache",
                "changed": "prompt_cache",
                "model": hardware["model"],
                "file": MODELS["Q4_K_M"].name,
                "quant": "Q4_K_M",
                "kv": "f16",
                "engine": hardware["engine_version"],
                "launch": launch_desc("f16"),
                "prompt_tokens": prompts["long"][1],
                "n_predict": 128,
                "concurrency": 1,
                "repeats": "1 vs 2-3",
                "rss_mib": rss["long"],
                "ttft_s_mean": mean([row["ttft_s"] for row in cold]),
                "ttft_s_median": median([row["ttft_s"] for row in warm]),
                "tpot_s_mean": mean([row["tpot_s"] for row in cold]),
                "tpot_s_median": median([row["tpot_s"] for row in warm]),
                "latency_s_mean": mean([row["latency_s"] for row in cold]),
                "latency_s_median": median([row["latency_s"] for row in warm]),
                "out_tps_mean": mean([row["out_tps"] for row in cold]),
                "out_tps_median": median([row["out_tps"] for row in warm]),
                "p50_latency_s": "",
                "p95_latency_s": "",
                "throughput_mean": "",
                "throughput_median": "",
                "n": len(long_repeats),
                "note": "mean columns are repeat 1; median columns are repeats 2 and 3",
            }
        )

    fields = [
        "experiment",
        "changed",
        "model",
        "file",
        "quant",
        "kv",
        "engine",
        "launch",
        "prompt_tokens",
        "n_predict",
        "concurrency",
        "repeats",
        "ttft_s_mean",
        "ttft_s_median",
        "tpot_s_mean",
        "tpot_s_median",
        "latency_s_mean",
        "latency_s_median",
        "out_tps_mean",
        "out_tps_median",
        "p50_latency_s",
        "p95_latency_s",
        "throughput_mean",
        "throughput_median",
        "rss_mib",
        "note",
    ]
    with (OUT / "table.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in table:
            writer.writerow(row)
    (OUT / "table.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print("wrote", OUT / "table.csv")


if __name__ == "__main__":
    main()
