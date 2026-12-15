# Lab 08 Report: Benchmarking and Acceleration Concepts

## Goal
Evaluate the CPU inference behavior of a small Fashion-MNIST convolutional neural network across single-sample latency, batched throughput, thread scaling, arithmetic intensity against roofline bounds, estimated energy consumption, and runtime speed between PyTorch and ONNX Runtime.

## Method
We trained a compact two-convolution, two-linear CNN on Fashion-MNIST (with a synthetic data fallback if download is unavailable) and cached its weights in cnn.pt. After discarding warm-up iterations and recording the initial cold-start pass separately, we measured inference latency with time.perf_counter_ns() under torch.inference_mode() using fixed seeds. Across tasks, we swept batch sizes (1 to 128), varied intra-op CPU threads, profiled matrix multiplication and element-wise addition kernels against a roofline ridge point, logged offline CodeCarbon energy estimates (POL), and ran interleaved comparisons between PyTorch and an exported ONNX Runtime CPU session.

## Results

| Experiment | Primary Metric | Key Observation |
| :--- | :--- | :--- |
| Single-Sample Latency (Task 2) | p50: 0.611 ms, p95: 1.214 ms, p99: 1.938 ms | Cold start: 8.138 ms |
| Batch Throughput (Task 3) | Peak: 6,390 samples/s (batch 64) | Diminishing-gain knee: batch 1 |
| Thread Scaling (Task 4) | Max speedup: 2.74x at 8 threads | Tested counts: [1, 2, 4, 8] |
| Roofline Analysis (Task 5) | Ridge: 10.00 FLOP/B | Peak assumptions: 500.0 GFLOP/s, 50.0 GB/s |
| Energy & Emissions (Task 6) | 1-epoch train: 3.176e-04 kWh | 30k infer: 3.210e-05 kWh |
| PyTorch vs ONNX Runtime (Task 7) | PyTorch: 1.0359 ms vs ORT: 0.1683 ms | Speedup: 6.15x (p=2.44e-159) |

### Generated Plots
- `lab08_summary_overview.png` - ![lab08_summary_overview.png](lab08_summary_overview.png)
- `task2_latency_hist.png` - ![task2_latency_hist.png](task2_latency_hist.png)
- `task3_throughput.png` - ![task3_throughput.png](task3_throughput.png)
- `task4_thread_speedup.png` - ![task4_thread_speedup.png](task4_thread_speedup.png)
- `task5_roofline.png` - ![task5_roofline.png](task5_roofline.png)
- `task7_onnx_vs_torch.png` - ![task7_onnx_vs_torch.png](task7_onnx_vs_torch.png)

## Conclusions
1. Batching and threading scale sub-linearly on compact networks: increasing batch size improves throughput until cache capacity or parallel overhead limits further gains, while adding CPU threads on a small model produces diminishing speedups due to thread synchronization and dispatch overhead.
2. Arithmetic intensity governs whether kernels hit compute or memory limits: large matrix multiplications perform enough operations per byte transferred to approach compute ceilings, whereas streaming element-wise additions remain constrained by memory bandwidth below the roofline ridge point.
3. Runtime comparisons and energy readings require careful interpretation: repeated, alternating runs are necessary to separate real PyTorch vs. ONNX Runtime differences from OS jitter, and software-based energy trackers offer useful relative estimates rather than full wall-socket or embodied carbon totals.
