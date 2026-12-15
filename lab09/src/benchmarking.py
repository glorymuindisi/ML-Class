#!/usr/bin/env python3
import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

SEED = 42
WARMUP = 10
REPS = 100
DEFAULT_OUT = Path("lab9") / "results"
OUT = DEFAULT_OUT


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def load_data(synthetic=False):
    if not synthetic:
        try:
            import torchvision
            ds = torchvision.datasets.FashionMNIST("data", train=True, download=True)
            x = ds.data.float().div(255.0).sub(0.2860).div(0.3530).unsqueeze(1)
            return x, ds.targets
        except Exception as e:
            print(f"[warn] Fashion-MNIST unavailable ({e}); using synthetic data.")
    g = torch.Generator().manual_seed(SEED)
    return torch.randn(10000, 1, 28, 28, generator=g), torch.randint(0, 10, (10000,), generator=g)


def train(model, x, y, epochs=1, bs=128, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    g = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()
    model.eval()


def get_model(synthetic=False):
    path = OUT / "cnn.pt"
    set_seed()
    model = CNN()
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
    else:
        x, y = load_data(synthetic)
        train(model, x, y, epochs=1)
        torch.save(model.state_dict(), path)
    return model.eval()


def time_calls(fn, warmup=WARMUP, reps=REPS):
    for _ in range(warmup):
        fn()
    t = np.empty(reps)
    for i in range(reps):
        a = time.perf_counter_ns()
        fn()
        t[i] = (time.perf_counter_ns() - a) * 1e-9
    return t


def save_json(name, obj):
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=2)


def load_json_if_exists(name):
    p = OUT / name
    if p.exists():
        return json.loads(p.read_text())
    return None


def system_info():
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "logical_cpus": os.cpu_count(),
        "torch_threads_default": torch.get_num_threads(),
    }
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        b = psutil.sensors_battery()
        info["plugged_in"] = None if b is None else b.power_plugged
    except Exception:
        pass
    try:
        import onnxruntime
        info["onnxruntime"] = onnxruntime.__version__
    except Exception:
        pass
    return info


def task1_protocol(args):
    info = system_info()
    save_json("system_info.json", info)
    lines = [
        "# Benchmark protocol (written BEFORE measuring)",
        "",
        "## Question",
        "How fast and how efficiently does a small Fashion-MNIST CNN run inference on this CPU,",
        "and how do PyTorch and ONNX Runtime compare?",
        "",
        "## Workload",
        "Single-sample inference (input 1x1x28x28, float32) of a 2-conv + 2-linear CNN, trained 1 epoch.",
        "Batched inference is used only in the throughput (task 3) and thread-scaling (task 4) experiments.",
        "",
        "## Metrics",
        "- Latency per call: p50, p95, p99 (also mean/std/min/max), in ms.",
        "- Throughput: samples/s = batch_size / median batch latency.",
        "- Roofline: achieved GFLOP/s (matmul, 2*n^3/t) and achieved GB/s (element-wise add, 3*4*N/t).",
        "- Energy / CO2: CodeCarbon estimate (offline mode, country = POL).",
        "",
        "## Fixed parameters",
        f"- Warm-up calls: {WARMUP} (discarded). Repetitions: {REPS}. Seed: {SEED} (python, numpy, torch).",
        "- Timer: time.perf_counter_ns(), wall clock, one call per timed interval.",
        f"- Threads: {args.threads} intra-op thread(s) for latency and ONNX comparison; swept in task 4.",
        "- Mode: torch.inference_mode(), model.eval(), float32, CPU only, input tensor allocated once outside the timed region.",
        "- Cold start: the very first call on a fresh model is recorded separately and not mixed into steady-state percentiles.",
        "",
        "## Controlled conditions (Ch. 12.4 checklist)",
        "- [ ] Laptop plugged in, power mode = high performance / not battery saver",
        "- [ ] All other apps closed (browser, IDE, chat, cloud sync, antivirus scans paused)",
        "- [ ] Network idle, no background updates",
        "- [ ] CPU cool before start (wait ~2 min between big experiments)",
        "- [ ] Same Python environment, same data, same model weights for all runs",
        "- [ ] Same machine for every measurement; no comparison across machines",
        "- [ ] Software versions recorded (system_info.json)",
        "",
        "## Threats to validity (acknowledged)",
        "- Thermal throttling and turbo-boost changes over time on laptops.",
        "- OS scheduling noise: 100 reps gives a coarse p99 (about the 1 slowest sample).",
        "- Python overhead is included in latency (matters for tiny models).",
        "- Published peak numbers are theoretical upper bounds; sustained clocks are lower.",
        "- CodeCarbon uses TDP-based/estimated power, not metered power.",
        "",
        "## Hardware / software recorded",
        "```json",
        json.dumps(info, indent=2),
        "```",
    ]
    (OUT / "protocol.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT / 'protocol.md'}. Read it, tick the checklist, then continue.")
    if info.get("plugged_in") is False:
        print("[warn] Laptop reports it is NOT plugged in.")


def stats_ms(t):
    ms = t * 1e3
    return {
        "p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95)),
        "p99": float(np.percentile(ms, 99)), "mean": float(ms.mean()),
        "std": float(ms.std(ddof=1)), "min": float(ms.min()), "max": float(ms.max()),
    }


def task2_latency(args):
    torch.set_num_threads(args.threads)
    model = get_model(args.synthetic)
    x = torch.randn(1, 1, 28, 28)
    set_seed()
    with torch.inference_mode():
        fn = lambda: model(x)
        first = []
        for _ in range(WARMUP):
            a = time.perf_counter_ns()
            fn()
            first.append((time.perf_counter_ns() - a) * 1e-3)
        t = time_calls(fn, warmup=0, reps=REPS)
    s = stats_ms(t)
    s["cold_start_first_call_ms"] = first[0] / 1e3
    s["warmup_calls_us"] = first
    save_json("task2_latency.json", s)
    np.savetxt(OUT / "task2_latency_samples_ms.csv", t * 1e3, header="latency_ms")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(t * 1e3, bins=30, color="steelblue", edgecolor="k")
    for k, c in (("p50", "g"), ("p95", "orange"), ("p99", "r")):
        ax[0].axvline(s[k], color=c, ls="--", label=f"{k}={s[k]:.3f} ms")
    ax[0].set_xlabel("latency (ms)"); ax[0].set_ylabel("count")
    ax[0].set_title(f"Single-sample latency ({REPS} reps, {args.threads} thr)"); ax[0].legend()
    ax[1].plot(range(1, WARMUP + 1), np.array(first) / 1e3, "o-", label="warm-up calls")
    ax[1].axhline(s["p50"], color="g", ls="--", label="steady-state p50")
    ax[1].set_xlabel("call index"); ax[1].set_ylabel("latency (ms)")
    ax[1].set_title("Cold-start effect"); ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "task2_latency_hist.png", dpi=150); plt.close(fig)
    print(f"[task2] p50={s['p50']:.3f} p95={s['p95']:.3f} p99={s['p99']:.3f} ms; first call={s['cold_start_first_call_ms']:.3f} ms")


def task3_throughput(args):
    torch.set_num_threads(args.max_threads)
    model = get_model(args.synthetic)
    batches = [1, 2, 4, 8, 16, 32, 64, 128]
    med_lat, thr = [], []
    set_seed()
    with torch.inference_mode():
        for b in batches:
            x = torch.randn(b, 1, 28, 28)
            t = time_calls(lambda: model(x))
            m = float(np.median(t))
            med_lat.append(m * 1e3)
            thr.append(b / m)
            print(f"[task3] batch={b:4d} median={m*1e3:8.3f} ms throughput={b/m:10.0f} samples/s")
    knee = batches[-1]
    for i in range(len(batches) - 1):
        if thr[i + 1] / thr[i] < 1.10:
            knee = batches[i]
            break
    save_json("task3_throughput.json", {
        "batch": batches, "median_latency_ms": med_lat,
        "throughput_sps": thr, "plateau_batch": knee, "threads": args.max_threads
    })
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(batches, thr, "o-"); ax.set_xscale("log", base=2)
    ax.axvline(knee, color="r", ls="--", label=f"gain <10% after batch {knee}")
    ax.set_xlabel("batch size"); ax.set_ylabel("throughput (samples/s)")
    ax.set_title(f"Throughput vs batch size ({args.max_threads} threads)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "task3_throughput.png", dpi=150); plt.close(fig)


def task4_threads(args):
    model = get_model(args.synthetic)
    mx = args.max_threads
    counts = sorted({1, 2, 4, 8, mx})
    counts = [c for c in counts if c <= mx]
    set_seed()
    x = torch.randn(256, 1, 28, 28)
    med = []
    with torch.inference_mode():
        for n in counts:
            torch.set_num_threads(n)
            t = time_calls(lambda: model(x))
            med.append(float(np.median(t)))
            print(f"[task4] threads={n:3d} median={med[-1]*1e3:8.3f} ms")
    speedup = [med[0] / m for m in med]
    save_json("task4_threads.json", {"threads": counts, "median_s": med, "speedup": speedup})
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(counts, speedup, "o-", label="measured")
    ax.plot(counts, counts, "k--", label="ideal linear")
    ax.set_xlabel("threads"); ax.set_ylabel("speedup vs 1 thread")
    ax.set_title("CPU thread scaling (batch 256)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "task4_thread_speedup.png", dpi=150); plt.close(fig)


def task5_roofline(args):
    torch.set_num_threads(args.max_threads)
    set_seed()
    peak_gflops, peak_bw = args.peak_gflops, args.peak_bw
    if peak_gflops is None or peak_bw is None:
        print("[warn] --peak-gflops / --peak-bw not given: using placeholder values.")
        peak_gflops = peak_gflops or 500.0
        peak_bw = peak_bw or 50.0
    ridge = peak_gflops / peak_bw
    rows = []
    for n in [128, 256, 512, 1024, 2048]:
        a, b = torch.randn(n, n), torch.randn(n, n)
        reps = 100 if n <= 512 else 20
        t = float(np.median(time_calls(lambda: a @ b, warmup=5, reps=reps)))
        gflops = 2 * n ** 3 / t / 1e9
        ai = 2 * n ** 3 / (3 * 4 * n * n)
        rows.append({
            "name": f"matmul {n}", "ai": ai, "gflops": gflops,
            "bound": "compute-bound" if ai > ridge else "memory-bound",
            "pct_of_peak_compute": 100 * gflops / peak_gflops
        })
        print(f"[task5] matmul n={n:5d}: {gflops:8.1f} GFLOP/s, AI={ai:6.1f} FLOP/B -> {rows[-1]['bound']}")
    N = 2 ** 25
    a, b, c = torch.randn(N), torch.randn(N), torch.empty(N)
    t = float(np.median(time_calls(lambda: torch.add(a, b, out=c), warmup=5, reps=30)))
    bw = 3 * 4 * N / t / 1e9
    ai = N / (3 * 4 * N)
    rows.append({
        "name": "elementwise add", "ai": ai, "gflops": N / t / 1e9,
        "bound": "compute-bound" if ai > ridge else "memory-bound",
        "achieved_bw_gbs": bw, "pct_of_peak_bw": 100 * bw / peak_bw
    })
    print(f"[task5] add N={N}: {bw:.1f} GB/s ({100*bw/peak_bw:.0f}% of peak BW) -> {rows[-1]['bound']}")
    save_json("task5_roofline.json", {
        "peak_gflops": peak_gflops, "peak_bw_gbs": peak_bw,
        "ridge_flop_per_byte": ridge, "rows": rows, "threads": args.max_threads
    })
    xs = np.logspace(-2, 3, 200)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(xs, np.minimum(peak_gflops, peak_bw * xs), "k-", label="roofline (published peak)")
    for r in rows:
        ax.loglog(r["ai"], r["gflops"], "o", label=r["name"])
    ax.axvline(ridge, color="gray", ls=":", label=f"ridge = {ridge:.1f} FLOP/B")
    ax.set_xlabel("arithmetic intensity (FLOP/byte)"); ax.set_ylabel("achieved GFLOP/s")
    ax.set_title("Roofline-style plot"); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(OUT / "task5_roofline.png", dpi=150); plt.close(fig)


def task6_energy(args):
    try:
        from codecarbon import OfflineEmissionsTracker
    except ImportError:
        print("[task6] pip install codecarbon")
        return
    torch.set_num_threads(args.max_threads)
    set_seed()
    x, y = load_data(args.synthetic)
    res = {}

    def tracked(name, fn):
        tr = OfflineEmissionsTracker(
            country_iso_code="POL", output_dir=str(OUT),
            output_file=f"codecarbon_{name}.csv", measure_power_secs=1, log_level="error"
        )
        tr.start()
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        kg = tr.stop()
        d = tr.final_emissions_data
        res[name] = {
            "seconds": dt, "energy_kwh": float(d.energy_consumed), "emissions_kgco2": float(kg)
        }
        print(f"[task6] {name}: {dt:.1f}s, {d.energy_consumed:.3e} kWh, {kg:.3e} kgCO2eq")

    model = CNN()
    tracked("training_1_epoch", lambda: train(model, x, y, epochs=1))
    model.eval()
    xi = x[:1000]

    def infer():
        with torch.inference_mode():
            for _ in range(30):
                for i in range(0, len(xi), 100):
                    model(xi[i:i + 100])

    tracked("inference_30k_samples", infer)
    res["inference_per_sample_kwh"] = res["inference_30k_samples"]["energy_kwh"] / 30000
    res["note"] = (
        "Estimates: CodeCarbon infers CPU power from TDP/utilisation models (RAPL if available), "
        "not a wall-socket meter; excludes PSU losses, display, idle baseline and embodied carbon; "
        "carbon uses a national average grid intensity, not real-time; short runs have coarse sampling (1 s)."
    )
    save_json("task6_energy.json", res)


def export_onnx(model, path):
    dummy = torch.randn(1, 1, 28, 28)
    kw = dict(
        input_names=["x"], output_names=["y"],
        dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, opset_version=17
    )
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kw)


def task7_onnx(args):
    import onnxruntime as ort
    from scipy import stats
    torch.set_num_threads(args.threads)
    model = get_model(args.synthetic)
    path = OUT / "cnn.onnx"
    export_onnx(model, path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    set_seed()
    xn = np.random.randn(1, 1, 28, 28).astype(np.float32)
    xt = torch.from_numpy(xn)
    with torch.inference_mode():
        diff = np.abs(model(xt).numpy() - sess.run(None, {"x": xn})[0]).max()
    print(f"[task7] max |torch-onnx| output diff = {diff:.2e}")

    def run_torch():
        with torch.inference_mode():
            model(xt)

    def run_ort():
        sess.run(None, {"x": xn})

    RUNS = 5
    samples = {"pytorch": [], "onnxruntime": []}
    for r in range(RUNS):
        order = [("pytorch", run_torch), ("onnxruntime", run_ort)]
        if r % 2:
            order.reverse()
        for name, fn in order:
            samples[name].append(time_calls(fn) * 1e3)
    med = {k: np.array([np.median(v) for v in vs]) for k, vs in samples.items()}
    mean_med = {k: float(v.mean()) for k, v in med.items()}
    run_std = {k: float(v.std(ddof=1)) for k, v in med.items()}
    diff_med = mean_med["pytorch"] - mean_med["onnxruntime"]
    noise = max(run_std.values())
    pooled = {k: np.concatenate(v) for k, v in samples.items()}
    u = stats.mannwhitneyu(pooled["pytorch"], pooled["onnxruntime"])
    welch = stats.ttest_ind(med["pytorch"], med["onnxruntime"], equal_var=False)
    exceeds = abs(diff_med) > 2 * noise
    out = {
        "runs": RUNS,
        "median_ms_per_run": {k: v.tolist() for k, v in med.items()},
        "mean_of_medians_ms": mean_med,
        "run_to_run_std_ms": run_std,
        "difference_ms": diff_med,
        "speedup_onnx_over_torch": mean_med["pytorch"] / mean_med["onnxruntime"],
        "mannwhitney_p": float(u.pvalue),
        "welch_p_on_run_medians": float(welch.pvalue),
        "difference_exceeds_2x_run_to_run_std": bool(exceeds),
        "per_runtime_percentiles_ms": {k: stats_ms(v / 1e3) for k, v in pooled.items()},
    }
    save_json("task7_onnx.json", out)
    print(f"[task7] torch={mean_med['pytorch']:.4f}+/-{run_std['pytorch']:.4f} ms, ort={mean_med['onnxruntime']:.4f}+/-{run_std['onnxruntime']:.4f} ms")
    print(f"[task7] diff={diff_med:.4f} ms; Mann-Whitney p={u.pvalue:.3g}; exceeds 2x run-to-run std: {exceeds}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].boxplot([pooled["pytorch"], pooled["onnxruntime"]], labels=["PyTorch", "ONNX Runtime"], showfliers=False)
    ax[0].set_ylabel("latency (ms)"); ax[0].set_title(f"All {RUNS}x{REPS} calls")
    ax[1].plot(range(1, RUNS + 1), med["pytorch"], "o-", label="PyTorch")
    ax[1].plot(range(1, RUNS + 1), med["onnxruntime"], "s-", label="ONNX Runtime")
    ax[1].set_xlabel("run"); ax[1].set_ylabel("median latency (ms)")
    ax[1].set_title("Run-to-run variation"); ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "task7_onnx_vs_torch.png", dpi=150); plt.close(fig)


def write_report_and_summary():
    t2 = load_json_if_exists("task2_latency.json")
    t3 = load_json_if_exists("task3_throughput.json")
    t4 = load_json_if_exists("task4_threads.json")
    t5 = load_json_if_exists("task5_roofline.json")
    t6 = load_json_if_exists("task6_energy.json")
    t7 = load_json_if_exists("task7_onnx.json")

    has_summary_plot = False
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if t2:
        axes[0].bar(["p50", "p95", "p99"], [t2["p50"], t2["p95"], t2["p99"]], color=["#4c78a8", "#f58518", "#e45756"])
        axes[0].set_ylabel("Latency (ms)")
        axes[0].set_title("Single-Sample Latency Percentiles")
        axes[0].grid(axis="y", alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, "Task 2 data not run", ha="center", va="center")
        axes[0].set_axis_off()

    if t7:
        m = t7["mean_of_medians_ms"]
        axes[1].bar(["PyTorch", "ONNX Runtime"], [m["pytorch"], m["onnxruntime"]], color=["#54a24b", "#72b7b2"])
        axes[1].set_ylabel("Mean Median Latency (ms)")
        axes[1].set_title("PyTorch vs ONNX Runtime")
        axes[1].grid(axis="y", alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "Task 7 data not run", ha="center", va="center")
        axes[1].set_axis_off()

    if t2 or t7:
        fig.tight_layout()
        fig.savefig(OUT / "lab9_summary_overview.png", dpi=150)
        has_summary_plot = True
    plt.close(fig)

    rows = []
    if t2:
        rows.append(
            f"| Single-Sample Latency (Task 2) | p50: {t2['p50']:.3f} ms, p95: {t2['p95']:.3f} ms, p99: {t2['p99']:.3f} ms | Cold start: {t2['cold_start_first_call_ms']:.3f} ms |"
        )
    if t3:
        max_thr = max(t3["throughput_sps"])
        rows.append(
            f"| Batch Throughput (Task 3) | Peak: {max_thr:,.0f} samples/s (batch {t3['batch'][int(np.argmax(t3['throughput_sps']))]}) | Diminishing-gain knee: batch {t3['plateau_batch']} |"
        )
    if t4:
        best_idx = int(np.argmax(t4["speedup"]))
        rows.append(
            f"| Thread Scaling (Task 4) | Max speedup: {t4['speedup'][best_idx]:.2f}x at {t4['threads'][best_idx]} threads | Tested counts: {t4['threads']} |"
        )
    if t5:
        rows.append(
            f"| Roofline Analysis (Task 5) | Ridge: {t5['ridge_flop_per_byte']:.2f} FLOP/B | Peak assumptions: {t5['peak_gflops']} GFLOP/s, {t5['peak_bw_gbs']} GB/s |"
        )
    if t6:
        rows.append(
            f"| Energy & Emissions (Task 6) | 1-epoch train: {t6['training_1_epoch']['energy_kwh']:.3e} kWh | 30k infer: {t6['inference_30k_samples']['energy_kwh']:.3e} kWh |"
        )
    if t7:
        m = t7["mean_of_medians_ms"]
        rows.append(
            f"| PyTorch vs ONNX Runtime (Task 7) | PyTorch: {m['pytorch']:.4f} ms vs ORT: {m['onnxruntime']:.4f} ms | Speedup: {t7['speedup_onnx_over_torch']:.2f}x (p={t7['mannwhitney_p']:.3g}) |"
        )

    table_block = "\n".join([
        "| Experiment | Primary Metric | Key Observation |",
        "| :--- | :--- | :--- |",
        *(rows if rows else ["| No task JSONs found | - | Run tasks 2-7 to populate metrics |"]),
    ])

    plot_lines = []
    for fname in [
        "lab9_summary_overview.png" if has_summary_plot else None,
        "task2_latency_hist.png" if t2 else None,
        "task3_throughput.png" if t3 else None,
        "task4_thread_speedup.png" if t4 else None,
        "task5_roofline.png" if t5 else None,
        "task7_onnx_vs_torch.png" if t7 else None,
    ]:
        if fname:
            plot_lines.append(f"- `{fname}` - ![{fname}]({fname})")
    plots_section = "\n".join(plot_lines) if plot_lines else "No plots generated for the selected tasks."

    report_lines = [
        "# Lab 9 Report: Benchmarking and Acceleration Concepts",
        "",
        "## Goal",
        "Evaluate the CPU inference behavior of a small Fashion-MNIST convolutional neural network across single-sample latency, batched throughput, thread scaling, arithmetic intensity against roofline bounds, estimated energy consumption, and runtime speed between PyTorch and ONNX Runtime.",
        "",
        "## Method",
        "We trained a compact two-convolution, two-linear CNN on Fashion-MNIST (with a synthetic data fallback if download is unavailable) and cached its weights in cnn.pt. After discarding warm-up iterations and recording the initial cold-start pass separately, we measured inference latency with time.perf_counter_ns() under torch.inference_mode() using fixed seeds. Across tasks, we swept batch sizes (1 to 128), varied intra-op CPU threads, profiled matrix multiplication and element-wise addition kernels against a roofline ridge point, logged offline CodeCarbon energy estimates (POL), and ran interleaved comparisons between PyTorch and an exported ONNX Runtime CPU session.",
        "",
        "## Results",
        "",
        table_block,
        "",
        "### Generated Plots",
        plots_section,
        "",
        "## Conclusions",
        "1. Batching and threading scale sub-linearly on compact networks: increasing batch size improves throughput until cache capacity or parallel overhead limits further gains, while adding CPU threads on a small model produces diminishing speedups due to thread synchronization and dispatch overhead.",
        "2. Arithmetic intensity governs whether kernels hit compute or memory limits: large matrix multiplications perform enough operations per byte transferred to approach compute ceilings, whereas streaming element-wise additions remain constrained by memory bandwidth below the roofline ridge point.",
        "3. Runtime comparisons and energy readings require careful interpretation: repeated, alternating runs are necessary to separate real PyTorch vs. ONNX Runtime differences from OS jitter, and software-based energy trackers offer useful relative estimates rather than full wall-socket or embodied carbon totals.",
    ]
    report_path = OUT / "lab9_report.md"
    report_path.write_text("\n".join(report_lines) + "\n")
    print(f"Wrote {report_path}")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="1,2,3,4,5,6,7")
    ap.add_argument("--threads", type=int, default=1, help="intra-op threads for latency and ONNX comparison")
    ap.add_argument("--peak-gflops", type=float, default=None, help="published fp32 peak, GFLOP/s")
    ap.add_argument("--peak-bw", type=float, default=None, help="published memory bandwidth, GB/s")
    ap.add_argument("--synthetic", action="store_true", help="skip Fashion-MNIST download")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="output folder for results and report")
    args = ap.parse_args()
    args.max_threads = os.cpu_count() or 1
    OUT = args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = {t.strip() for t in args.tasks.split(",")}
    steps = {
        "1": task1_protocol,
        "2": task2_latency,
        "3": task3_throughput,
        "4": task4_threads,
        "5": task5_roofline,
        "6": task6_energy,
        "7": task7_onnx,
    }
    if "1" not in tasks:
        print("[note] Task 1 (protocol) must be written before measuring; add it with --tasks 1,...")
    for k in sorted(tasks):
        if k in steps:
            print(f"\n=== Task {k} ===")
            steps[k](args)
    write_report_and_summary()
    print(f"\nDone. See ./{OUT}/")


if __name__ == "__main__":
    main()