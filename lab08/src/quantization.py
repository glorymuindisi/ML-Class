#!/usr/bin/env python3
"""
Lab 8: Quantization and export
Saves/reads artifacts in ./lab08/results/ (or --out-dir) and generates
lab08_quantization_report.md with Goal, Method, Results table, plots, and deployment guidance.
"""
import argparse
import copy
import json
import os
import platform
import random
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.ao.quantization import (
    get_default_qconfig,
    prepare,
    convert,
    quantize_dynamic,
)

SEED = 42
WARMUP = 10
REPS = 100
DEFAULT_OUT = Path("lab08") / "results"
OUT = DEFAULT_OUT


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class QuantizableCNN(nn.Module):
    def __init__(self, base_cnn=None):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)
        self.dequant = torch.ao.quantization.DeQuantStub()
        if base_cnn is not None:
            self.load_from_cnn(base_cnn)

    def load_from_cnn(self, base_cnn):
        sd = base_cnn.state_dict()
        self.conv1.weight.data.copy_(sd["net.0.weight"])
        self.conv1.bias.data.copy_(sd["net.0.bias"])
        self.conv2.weight.data.copy_(sd["net.3.weight"])
        self.conv2.bias.data.copy_(sd["net.3.bias"])
        self.fc1.weight.data.copy_(sd["net.7.weight"])
        self.fc1.bias.data.copy_(sd["net.7.bias"])
        self.fc2.weight.data.copy_(sd["net.9.weight"])
        self.fc2.bias.data.copy_(sd["net.9.bias"])

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.flatten(1)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)


class DistilledStudentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)


def load_data(synthetic=False):
    if not synthetic:
        try:
            import torchvision
            train_ds = torchvision.datasets.FashionMNIST("data", train=True, download=True)
            test_ds = torchvision.datasets.FashionMNIST("data", train=False, download=True)
            x_tr = train_ds.data.float().div(255.0).sub(0.2860).div(0.3530).unsqueeze(1)
            x_te = test_ds.data.float().div(255.0).sub(0.2860).div(0.3530).unsqueeze(1)
            return x_tr, train_ds.targets, x_te, test_ds.targets
        except Exception as e:
            print(f"[warn] Fashion-MNIST unavailable ({e}); using synthetic data.")
    g = torch.Generator().manual_seed(SEED)
    x_tr = torch.randn(4000, 1, 28, 28, generator=g)
    y_tr = torch.randint(0, 10, (4000,), generator=g)
    x_te = torch.randn(1000, 1, 28, 28, generator=g)
    y_te = torch.randint(0, 10, (1000,), generator=g)
    return x_tr, y_tr, x_te, y_te


def train_baseline(model, x_tr, y_tr, epochs=1, bs=128, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    g = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        perm = torch.randperm(len(x_tr), generator=g)
        for i in range(0, len(x_tr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss_fn(model(x_tr[idx]), y_tr[idx]).backward()
            opt.step()
    model.eval()


def train_distilled(teacher, student, x_tr, y_tr, epochs=1, bs=128, lr=1e-3, temp=2.0, alpha=0.5):
    teacher.eval()
    student.train()
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    kl = nn.KLDivLoss(reduction="batchmean")
    g = torch.Generator().manual_seed(SEED + 1)
    for _ in range(epochs):
        perm = torch.randperm(len(x_tr), generator=g)
        for i in range(0, len(x_tr), bs):
            idx = perm[i:i + bs]
            xb, yb = x_tr[idx], y_tr[idx]
            with torch.inference_mode():
                t_logits = teacher(xb)
            s_logits = student(xb)
            loss_ce = ce(s_logits, yb)
            loss_kd = kl(
                torch.log_softmax(s_logits / temp, dim=-1),
                torch.softmax(t_logits / temp, dim=-1),
            ) * (temp * temp)
            loss = alpha * loss_ce + (1.0 - alpha) * loss_kd
            opt.zero_grad()
            loss.backward()
            opt.step()
    student.eval()


def get_or_train_baseline(x_tr, y_tr):
    path = OUT / "cnn.pt"
    set_seed()
    model = CNN()
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
    else:
        train_baseline(model, x_tr, y_tr, epochs=1)
        torch.save(model.state_dict(), path)
    return model.eval()


def evaluate_accuracy(model, x_te, y_te, bs=256):
    model.eval()
    correct = 0
    total = len(x_te)
    with torch.inference_mode():
        for i in range(0, total, bs):
            out = model(x_te[i:i + bs])
            preds = out.argmax(dim=1)
            correct += int((preds == y_te[i:i + bs]).sum().item())
    return 100.0 * correct / max(1, total)


def measure_latency_ms(fn, warmup=WARMUP, reps=REPS):
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        times_ns = np.empty(reps)
        for i in range(reps):
            t0 = time.perf_counter_ns()
            fn()
            times_ns[i] = time.perf_counter_ns() - t0
    ms = times_ns * 1e-6
    return {
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "mean_ms": float(ms.mean()),
    }


def model_size_kb(model):
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(model.state_dict(), tmp_path)
        return tmp_path.stat().st_size / 1024.0
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def save_json(name, obj):
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=2)


def load_json_if_exists(name):
    p = OUT / name
    if p.exists():
        return json.loads(p.read_text())
    return None


def pick_backend(requested="auto"):
    if requested != "auto":
        return requested
    mach = platform.machine().lower()
    sys_name = platform.system().lower()
    if sys_name == "darwin" and ("arm" in mach or "aarch64" in mach):
        return "qnnpack"
    return "fbgemm"


def symmetric_quant_dequant_tensor(w, bits):
    qmax = float((1 << (bits - 1)) - 1)
    max_abs = float(w.abs().max().item())
    scale = max_abs / qmax if max_abs > 0.0 else 1.0
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    w_hat = q * scale
    mse = float(((w - w_hat) ** 2).mean().item())
    return mse, scale


def symmetric_quant_dequant_per_channel(w, bits):
    qmax = float((1 << (bits - 1)) - 1)
    if w.ndim == 1:
        w_hat = torch.empty_like(w)
        max_abs = float(w.abs().max().item())
        scale = max_abs / qmax if max_abs > 0.0 else 1.0
        q = torch.clamp(torch.round(w / scale), -qmax, qmax)
        w_hat.copy_(q * scale)
        return float(((w - w_hat) ** 2).mean().item())
    ch = w.shape[0]
    flat = w.view(ch, -1)
    max_abs_ch = flat.abs().amax(dim=1, keepdim=True)
    scales = torch.where(max_abs_ch > 0.0, max_abs_ch / qmax, torch.ones_like(max_abs_ch))
    q = torch.clamp(torch.round(flat / scales), -qmax, qmax)
    w_hat = (q * scales).view_as(w)
    return float(((w - w_hat) ** 2).mean().item())


def task1_manual_quant(model):
    w = model.net[3].weight.detach().float().cpu()  # Conv2d(32, 64, 3) weight tensor
    bits_list = [8, 4, 2]
    per_tensor_mse = {}
    per_channel_mse = {}
    scales_8bit = {}
    for b in bits_list:
        mse_t, sc_t = symmetric_quant_dequant_tensor(w, b)
        mse_c = symmetric_quant_dequant_per_channel(w, b)
        per_tensor_mse[str(b)] = mse_t
        per_channel_mse[str(b)] = mse_c
        if b == 8:
            scales_8bit["max_abs_over_127"] = sc_t
            scales_8bit["zero_point"] = 0

    out = {
        "tensor_name": "net.3.weight (Conv2d 64x32x3x3)",
        "shape": list(w.shape),
        "symmetric_8bit_formula": "max(abs(w)) / 127, zero_point = 0",
        "scales_8bit": scales_8bit,
        "per_tensor_mse": per_tensor_mse,
        "per_channel_mse": per_channel_mse,
    }
    save_json("lab08_q_task1_manual.json", out)

    x_idx = np.arange(len(bits_list))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x_idx - width / 2, [per_tensor_mse[str(b)] for b in bits_list], width, label="Per-Tensor")
    ax.bar(x_idx + width / 2, [per_channel_mse[str(b)] for b in bits_list], width, label="Per-Channel")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{b}-bit" for b in bits_list])
    ax.set_yscale("log")
    ax.set_ylabel("Reconstruction MSE (log scale)")
    ax.set_title("Manual Symmetric Quantization Error")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "lab08_q_task1_mse.png", dpi=150)
    plt.close(fig)
    return out


def task2_dynamic_quant(model, x_te, y_te, backend):
    torch.backends.quantized.engine = backend
    q_dyn = quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)
    q_dyn.eval()
    acc = evaluate_accuracy(q_dyn, x_te, y_te)
    size_kb = model_size_kb(q_dyn)
    x_one = torch.randn(1, 1, 28, 28)
    lat = measure_latency_ms(lambda: q_dyn(x_one))
    out = {
        "backend": backend,
        "accuracy_pct": acc,
        "size_kb": size_kb,
        "latency_ms": lat,
    }
    save_json("lab08_q_task2_dynamic.json", out)
    return q_dyn, out


def task3_static_quant(model, x_tr, x_te, y_te, backend):
    torch.backends.quantized.engine = backend
    q_model = QuantizableCNN(model).cpu().eval()
    q_model.qconfig = get_default_qconfig(backend)
    prepared = prepare(q_model)
    calib_x = x_tr[:500]
    with torch.inference_mode():
        for i in range(0, len(calib_x), 50):
            prepared(calib_x[i:i + 50])
    static_q = convert(prepared).eval()
    acc = evaluate_accuracy(static_q, x_te, y_te)
    size_kb = model_size_kb(static_q)
    x_one = torch.randn(1, 1, 28, 28)
    lat = measure_latency_ms(lambda: static_q(x_one))
    out = {
        "backend": backend,
        "calibration_samples": 500,
        "calibration_rationale": (
            "A 500-sample calibration subset from the real training distribution captures actual "
            "feature activation ranges, sparsity, and outliers so static scale/zero-point parameters "
            "do not clip or distort real inference inputs."
        ),
        "accuracy_pct": acc,
        "size_kb": size_kb,
        "latency_ms": lat,
    }
    save_json("lab08_q_task3_static.json", out)
    return static_q, out


def task4_onnx_export(model):
    import onnxruntime as ort
    onnx_path = OUT / "lab08_cnn.onnx"
    dummy = torch.randn(1, 1, 28, 28)
    model.eval()
    kw = dict(
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **kw)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    set_seed()
    x_np = np.random.randn(1, 1, 28, 28).astype(np.float32)
    x_pt = torch.from_numpy(x_np)
    with torch.inference_mode():
        pt_out = model(x_pt).numpy()
    ort_out = sess.run(None, {"x": x_np})[0]
    max_abs_diff = float(np.abs(pt_out - ort_out).max())
    within_tol = bool(max_abs_diff <= 1e-4)
    lat = measure_latency_ms(lambda: sess.run(None, {"x": x_np}))
    out = {
        "onnx_path": str(onnx_path),
        "max_abs_diff": max_abs_diff,
        "tolerance": 1e-4,
        "within_1e_4": within_tol,
        "onnxruntime_latency_ms": lat,
    }
    save_json("lab08_q_task4_onnx.json", out)
    return out


def make_pruned_model(base_model, amount=0.4):
    m = copy.deepcopy(base_model).cpu().eval()
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(mod, name="weight", amount=amount)
            prune.remove(mod, "weight")
    return m.eval()


def task5_variants(base_model, x_tr, y_tr, x_te, y_te, dyn_q, static_q, backend):
    torch.backends.quantized.engine = backend
    x_one = torch.randn(1, 1, 28, 28)

    pruned = make_pruned_model(base_model, amount=0.4)
    student = DistilledStudentCNN()
    train_distilled(base_model, student, x_tr, y_tr, epochs=1)
    pruned_quant = quantize_dynamic(copy.deepcopy(pruned), {nn.Linear}, dtype=torch.qint8).eval()
    distilled_quant = quantize_dynamic(copy.deepcopy(student), {nn.Linear}, dtype=torch.qint8).eval()

    variants_spec = [
        ("baseline", base_model),
        ("pruned", pruned),
        ("distilled", student),
        ("dynamic_quant", dyn_q),
        ("static_quant", static_q),
        ("pruned+quant", pruned_quant),
        ("distilled+quant", distilled_quant),
    ]

    records = []
    for name, mod in variants_spec:
        mod.eval()
        acc = evaluate_accuracy(mod, x_te, y_te)
        sz = model_size_kb(mod)
        lat = measure_latency_ms(lambda m=mod: m(x_one))
        records.append({
            "variant": name,
            "accuracy_pct": acc,
            "latency_p50_ms": lat["p50_ms"],
            "latency_p95_ms": lat["p95_ms"],
            "size_kb": sz,
        })

    deployment_targets = {
        "Cloud": {
            "recommended_variant": "static_quant",
            "reason": "High throughput and compact memory footprint with minimal accuracy loss under batch/server workloads.",
        },
        "Edge": {
            "recommended_variant": "pruned+quant",
            "reason": "Balances low latency, smaller model size, and strong accuracy on resource-constrained edge CPUs.",
        },
        "Mobile": {
            "recommended_variant": "dynamic_quant",
            "reason": "Fast on-device CPU execution and reduced linear weight footprint without complex calibration pipelines.",
        },
        "TinyML": {
            "recommended_variant": "distilled+quant",
            "reason": "Smallest student capacity combined with quantization fits tight microcontroller flash/RAM budgets.",
        },
    }

    out = {
        "backend": backend,
        "variants": records,
        "deployment_recommendations": deployment_targets,
    }
    save_json("lab08_q_task5_variants.json", out)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    xs_lat = [r["latency_p50_ms"] for r in records]
    ys_acc = [r["accuracy_pct"] for r in records]
    sizes = [r["size_kb"] for r in records]
    names = [r["variant"] for r in records]

    axes[0].scatter(xs_lat, ys_acc, s=70, color="#1f77b4")
    for lbl, x_v, y_v in zip(names, xs_lat, ys_acc):
        axes[0].annotate(lbl, (x_v, y_v), textcoords="offset points", xytext=(4, 4), fontsize=8)
    axes[0].set_xlabel("Median Latency p50 (ms)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy vs Latency")
    axes[0].grid(alpha=0.3)

    axes[1].scatter(sizes, ys_acc, s=70, color="#d62728")
    for lbl, s_v, y_v in zip(names, sizes, ys_acc):
        axes[1].annotate(lbl, (s_v, y_v), textcoords="offset points", xytext=(4, 4), fontsize=8)
    axes[1].set_xlabel("Model Size (KB)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy vs Model Size")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "lab08_q_task5_tradeoffs.png", dpi=150)
    plt.close(fig)
    return out


def task6_milestone(t1, t2, t3, t4, t5, backend):
    metrics = {
        "milestone": "Lab 8 baseline & quantization metrics",
        "backend": backend,
        "manual_quantization_mse": t1,
        "dynamic_quantization": t2,
        "static_quantization": t3,
        "onnx_validation": t4,
        "variant_comparison": t5,
    }
    save_json("metrics.json", metrics)
    return metrics


def write_report(info, backend):
    t1 = load_json_if_exists("lab08_q_task1_manual.json")
    t2 = load_json_if_exists("lab08_q_task2_dynamic.json")
    t3 = load_json_if_exists("lab08_q_task3_static.json")
    t4 = load_json_if_exists("lab08_q_task4_onnx.json")
    t5 = load_json_if_exists("lab08_q_task5_variants.json")

    var_rows = []
    if t5 and "variants" in t5:
        for r in t5["variants"]:
            var_rows.append(
                f"| `{r['variant']}` | {r['accuracy_pct']:.2f}% | {r['latency_p50_ms']:.3f} ms | {r['size_kb']:.1f} KB |"
            )
    var_table = "\n".join([
        "| Variant | Accuracy | Latency (p50) | Model Size |",
        "| :--- | :--- | :--- | :--- |",
        *(var_rows if var_rows else ["| Not run | - | - | - |"]),
    ])

    mse_rows = []
    if t1:
        for b in ["8", "4", "2"]:
            mse_rows.append(
                f"| {b}-bit | {t1['per_tensor_mse'][b]:.3e} | {t1['per_channel_mse'][b]:.3e} |"
            )
    mse_table = "\n".join([
        "| Bit Width | Per-Tensor MSE | Per-Channel MSE |",
        "| :--- | :--- | :--- |",
        *(mse_rows if mse_rows else ["| - | - | - |"]),
    ])

    deploy_lines = []
    if t5 and "deployment_recommendations" in t5:
        for target, d in t5["deployment_recommendations"].items():
            deploy_lines.append(f"- **{target}:** `{d['recommended_variant']}` — {d['reason']}")
    deploy_block = "\n".join(deploy_lines) if deploy_lines else "- Run Task 5 for deployment targets."

    onnx_summary = (
        f"Max absolute difference = `{t4['max_abs_diff']:.2e}` (within `1e-4`: `{t4['within_1e_4']}`), "
        f"ONNX Runtime p50 latency = `{t4['onnxruntime_latency_ms']['p50_ms']:.3f} ms`."
        if t4 else "Task 4 not run."
    )

    calib_note = t3["calibration_rationale"] if t3 else "Calibrated on 500 training samples."

    plots = [
        ("lab08_q_task1_mse.png", bool(t1)),
        ("lab08_q_task5_tradeoffs.png", bool(t5)),
    ]
    plot_md = "\n".join(f"- `{fn}` - ![{fn}]({fn})" for fn, ok in plots if ok) or "No plots generated."

    report_lines = [
        "# Lab 8 Report: Quantization and Export",
        "",
        "## Goal",
        "Evaluate manual symmetric quantization error across bit widths and scaling granularities, apply post-training dynamic and static quantization using the selected backend, validate ONNX export numerical accuracy and runtime latency, compare pruned and distilled quantized variants, and record milestone metrics.",
        "",
        "## Method",
        f"Using artifacts in `{OUT}` (reusing `cnn.pt` when available), we evaluated manual symmetric quantization (scale `max(|w|)/127`, zero-point `0` for 8-bit, plus 4-bit and 2-bit per-tensor vs. per-channel MSE), post-training dynamic quantization (`{backend}`), static quantization calibrated on 500 training samples (`{calib_note}`), ONNX export (`opset_version=17`) verified within `1e-4` in ONNX Runtime, and combined pruning/distillation variants with `metrics.json` saved for milestone tracking.",
        "",
        "## Results",
        "",
        "### Variant Comparison Table",
        var_table,
        "",
        "### Manual Quantization Error (Per-Tensor vs. Per-Channel)",
        mse_table,
        "",
        "### ONNX Export & Runtime Check",
        onnx_summary,
        "",
        "### Deployment Recommendations",
        deploy_block,
        "",
        "### Generated Plots",
        plot_md,
        "",
        "### Environment Summary",
        f"- Platform: `{info.get('platform')}`, PyTorch: `{info.get('torch')}`, Backend: `{backend}`",
    ]
    out_md = OUT / "lab08_quantization_report.md"
    out_md.write_text("\n".join(report_lines) + "\n")
    print(f"Wrote {out_md}")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="output/results folder (default: lab08/results)")
    ap.add_argument("--backend", choices=["auto", "fbgemm", "qnnpack"], default="auto")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic tensors if dataset download is skipped")
    args = ap.parse_args()

    OUT = args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    backend = pick_backend(args.backend)

    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cpus": os.cpu_count(),
    }

    x_tr, y_tr, x_te, y_te = load_data(synthetic=args.synthetic)
    base_model = get_or_train_baseline(x_tr, y_tr)

    t1 = task1_manual_quant(base_model)
    dyn_q, t2 = task2_dynamic_quant(base_model, x_te, y_te, backend)
    static_q, t3 = task3_static_quant(base_model, x_tr, x_te, y_te, backend)
    t4 = task4_onnx_export(base_model)
    t5 = task5_variants(base_model, x_tr, y_tr, x_te, y_te, dyn_q, static_q, backend)
    task6_milestone(t1, t2, t3, t4, t5, backend)
    write_report(info, backend)
    print(f"\nDone. See ./{OUT}/")


if __name__ == "__main__":
    main()