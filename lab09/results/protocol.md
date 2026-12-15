# Benchmark protocol (written BEFORE measuring)

## Question
How fast and how efficiently does a small Fashion-MNIST CNN run inference on this CPU,
and how do PyTorch and ONNX Runtime compare?

## Workload
Single-sample inference (input 1x1x28x28, float32) of a 2-conv + 2-linear CNN, trained 1 epoch.
Batched inference is used only in the throughput (task 3) and thread-scaling (task 4) experiments.

## Metrics
- Latency per call: p50, p95, p99 (also mean/std/min/max), in ms.
- Throughput: samples/s = batch_size / median batch latency.
- Roofline: achieved GFLOP/s (matmul, 2*n^3/t) and achieved GB/s (element-wise add, 3*4*N/t).
- Energy / CO2: CodeCarbon estimate (offline mode, country = POL).

## Fixed parameters
- Warm-up calls: 10 (discarded). Repetitions: 100. Seed: 42 (python, numpy, torch).
- Timer: time.perf_counter_ns(), wall clock, one call per timed interval.
- Threads: 1 intra-op thread(s) for latency and ONNX comparison; swept in task 4.
- Mode: torch.inference_mode(), model.eval(), float32, CPU only, input tensor allocated once outside the timed region.
- Cold start: the very first call on a fresh model is recorded separately and not mixed into steady-state percentiles.

## Controlled conditions (Ch. 12.4 checklist)
- [ ] Laptop plugged in, power mode = high performance / not battery saver
- [ ] All other apps closed (browser, IDE, chat, cloud sync, antivirus scans paused)
- [ ] Network idle, no background updates
- [ ] CPU cool before start (wait ~2 min between big experiments)
- [ ] Same Python environment, same data, same model weights for all runs
- [ ] Same machine for every measurement; no comparison across machines
- [ ] Software versions recorded (system_info.json)

## Threats to validity (acknowledged)
- Thermal throttling and turbo-boost changes over time on laptops.
- OS scheduling noise: 100 reps gives a coarse p99 (about the 1 slowest sample).
- Python overhead is included in latency (matters for tiny models).
- Published peak numbers are theoretical upper bounds; sustained clocks are lower.
- CodeCarbon uses TDP-based/estimated power, not metered power.

## Hardware / software recorded
```
{
  "platform": "Windows-10-10.0.26300-SP0",
  "processor": "Intel64 Family 6 Model 140 Stepping 1, GenuineIntel",
  "python": "3.11.8",
  "torch": "2.3.1+cpu",
  "logical_cpus": 8,
  "torch_threads_default": 4,
  "physical_cores": 4,
  "ram_gb": 8.3,
  "plugged_in": true,
  "onnxruntime": "1.18.0"
}
```
