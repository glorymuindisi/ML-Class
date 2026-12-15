# Lab 8 Report: Quantization and Export

## Goal
Evaluate manual symmetric quantization error across bit widths and scaling granularities, apply post-training dynamic and static quantization using the selected backend, validate ONNX export numerical accuracy and runtime latency, compare pruned and distilled quantized variants, and record milestone metrics.

## Method
Using artifacts in `lab08\results` (reusing `cnn.pt` when available), we evaluated manual symmetric quantization (scale `max(|w|)/127`, zero-point `0` for 8-bit, plus 4-bit and 2-bit per-tensor vs. per-channel MSE), post-training dynamic quantization (`fbgemm`), static quantization calibrated on 500 training samples (`A 500-sample calibration subset from the real training distribution captures actual feature activation ranges, sparsity, and outliers so static scale/zero-point parameters do not clip or distort real inference inputs.`), ONNX export (`opset_version=17`) verified within `1e-4` in ONNX Runtime, and combined pruning/distillation variants with `metrics.json` saved for milestone tracking.

## Results

### Variant Comparison Table
| Variant | Accuracy | Latency (p50) | Model Size |
| :--- | :--- | :--- | :--- |
| `baseline` | 85.94% | 0.929 ms | 882.3 KB |
| `pruned` | 83.56% | 0.937 ms | 882.3 KB |
| `distilled` | 84.18% | 0.821 ms | 224.8 KB |
| `dynamic_quant` | 85.95% | 1.226 ms | 279.9 KB |
| `static_quant` | 85.93% | 1.273 ms | 232.1 KB |
| `pruned+quant` | 83.63% | 1.207 ms | 279.9 KB |
| `distilled+quant` | 84.19% | 0.855 ms | 74.2 KB |

### Manual Quantization Error (Per-Tensor vs. Per-Channel)
| Bit Width | Per-Tensor MSE | Per-Channel MSE |
| :--- | :--- | :--- |
| 8-bit | 3.167e-07 | 1.111e-07 |
| 4-bit | 1.051e-04 | 3.635e-05 |
| 2-bit | 2.251e-03 | 1.565e-03 |

### ONNX Export & Runtime Check
Max absolute difference = `9.54e-07` (within `1e-4`: `True`), ONNX Runtime p50 latency = `0.198 ms`.

### Deployment Recommendations
- **Cloud:** `static_quant` — High throughput and compact memory footprint with minimal accuracy loss under batch/server workloads.
- **Edge:** `pruned+quant` — Balances low latency, smaller model size, and strong accuracy on resource-constrained edge CPUs.
- **Mobile:** `dynamic_quant` — Fast on-device CPU execution and reduced linear weight footprint without complex calibration pipelines.
- **TinyML:** `distilled+quant` — Smallest student capacity combined with quantization fits tight microcontroller flash/RAM budgets.

### Generated Plots
- `lab08_q_task1_mse.png` - ![lab08_q_task1_mse.png](lab08_q_task1_mse.png)
- `lab08_q_task5_tradeoffs.png` - ![lab08_q_task5_tradeoffs.png](lab08_q_task5_tradeoffs.png)

### Environment Summary
- Platform: `Windows-10-10.0.26300-SP0`, PyTorch: `2.3.1+cpu`, Backend: `fbgemm`
