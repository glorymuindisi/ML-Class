# Lab 9: Benchmarking and acceleration concepts

Student: Glory. Code is in `src/`, raw outputs in `results/`. Values in [brackets] come from `results/` after running `python src/lab9_benchmark.py --peak-gflops <X> --peak-bw <Y>`.

## 1. Goal

Measure how fast and how efficiently a small Fashion-MNIST CNN runs inference on this CPU, using a written protocol: latency percentiles, throughput vs batch size, thread scaling, a roofline-style compute/memory classification, estimated energy and carbon, and a PyTorch vs ONNX Runtime comparison.

## 2. Method

- Protocol written before measuring: `results/protocol.md` (workload, metrics, controlled conditions, Ch. 12.4 checklist, threats to validity).
- Seeds 42 (Python, NumPy, PyTorch, CUDA). Warm-up 10 calls, 100 repetitions, median reported. Machine: [CPU, cores, RAM, OS]; versions in `results/versions.txt`.
- Latency: single-sample input, [1] thread, first call recorded separately as cold start.
- Throughput: batch sizes 1 to 128. Threads: 1, 2, 4, 8, max at batch 256.
- Roofline: matrix multiplication n = 128 to 2048 (2n³/time), element-wise add (3·4·N/time). Published peaks: [GFLOP/s] and [GB/s] from [source].
- Energy: CodeCarbon offline mode, country POL, one training epoch and one 30,000-sample inference run.
- ONNX comparison: same weights, input and threads; 5 independent runs of 100 repetitions, order alternated.

## 3. Results

### 3.1 Single-sample latency (`results/task2_latency_hist.png`)

| p50 (ms) | p95 (ms) | p99 (ms) | first call (ms) |
| --- | --- | --- | --- |
| [ ] | [ ] | [ ] | [ ] |

### 3.2 Throughput vs batch size (`results/task3_throughput.png`)

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Samples/s | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

Throughput stops improving at batch [ ].

### 3.3 Thread scaling (`results/task4_thread_speedup.png`)

| Threads | 1 | 2 | 4 | 8 | max |
| --- | --- | --- | --- | --- | --- |
| Speedup | 1.0 | [ ] | [ ] | [ ] | [ ] |

### 3.4 Roofline (`results/task5_roofline.png`)

| Workload | GFLOP/s or GB/s | % of peak | Intensity (FLOP/B) | Class |
| --- | --- | --- | --- | --- |
| matmul 128 | [ ] | [ ] | 21.3 | [ ] |
| matmul 256 | [ ] | [ ] | 42.7 | [ ] |
| matmul 512 | [ ] | [ ] | 85.3 | [ ] |
| matmul 1024 | [ ] | [ ] | 170.7 | [ ] |
| matmul 2048 | [ ] | [ ] | 341.3 | [ ] |
| element-wise add | [ ] GB/s | [ ] | 0.083 | [ ] |

### 3.5 Energy and carbon (`results/task6_energy.json`)

| Run | Energy (kWh) | kg CO₂eq |
| --- | --- | --- |
| Training, 1 epoch | [ ] | [ ] |
| Inference, 30,000 samples | [ ] | [ ] |

These are estimates: CodeCarbon models CPU power from TDP/utilisation rather than metering it, uses an average grid carbon intensity, excludes PSU, display and embodied carbon, and samples short runs coarsely.

### 3.6 PyTorch vs ONNX Runtime (`results/task7_onnx_vs_torch.png`)

| Runtime | Mean of run medians (ms) | Run-to-run std (ms) |
| --- | --- | --- |
| PyTorch | [ ] | [ ] |
| ONNX Runtime | [ ] | [ ] |

Difference [ ] ms; Mann-Whitney p = [ ]; [does / does not] exceed 2× run-to-run std.

## 4. Conclusions

1. [Latency: median, tail, cold-start effect, and what causes the tail.]
2. [Scaling: where batching and threads stop helping, and why (overhead, serial work, memory bandwidth).]
3. [Bound type and runtime comparison: which workloads are compute-bound vs memory-bound, and whether ONNX Runtime's difference is real or within run-to-run noise.]