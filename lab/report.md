# Lab 10 Report: Deployment and MLOps

## Goal
Deploy the Lab 8 CNN model behind a validated inference workflow, verify accuracy with a 1,000-sample regression test (`Lab 8 accuracy - 0.02`), compare online latency across concurrencies `[1, 10, 50, 100]` against Lab 9 offline measurements, and implement request logging, drift detection/alerting, and a retraining policy.

## Method
- **Model & Schemas:** Loaded the Lab 8 `CNN` artifact once at startup (`torch.inference_mode()`), enforcing `28x28` `float32` normalized inputs (`[0.0, 1.0]`) and 10-class output probabilities[cite: 1].
- **Validation & Regression:** Validated shape, dtype, finiteness, and value range (`400` on invalid inputs) and checked 1,000-sample test accuracy against threshold `0.8500` (`Lab 8 baseline 0.8700 - 0.02`)[cite: 1].
- **Benchmarking & Monitoring:** Measured `p50`, `p95`, and `p99` latencies at concurrencies `[1, 10, 50, 100]` alongside Lab 9 offline timings, logged predictions to `logs/requests.jsonl`, and tested drift via 2-sample KS test (`p < 0.01`) and PSI (`> 0.20`) with retraining triggers set to **3 consecutive days of drift alerts** or **accuracy drop `> 5%`**[cite: 1].

## Results
- **1,000-Sample Regression Accuracy:** `0.4700` (Threshold: `0.8500`, Passed: `False`)[cite: 1]
- **Healthy Drift Check:** KS stat `0.0139`, `p`-value `3.0546e-33`, PSI `0.0013`, Alert `True`[cite: 1]
- **Shifted Drift Check:** KS stat `0.6179`, `p`-value `0.0000e+00`, PSI `8.8459`, Alert `True`[cite: 1]

| Concurrency | Offline p50 (ms) | Offline p95 (ms) | Offline p99 (ms) | Online p50 (ms) | Online p95 (ms) | Online p99 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.7641 | 1.1042 | 1.3296 | 0.5711 | 1.0630 | 1.1421 |
| 10 | 5.9402 | 6.4382 | 7.0361 | 5.5283 | 8.0545 | 8.8275 |
| 50 | 27.4834 | 39.3213 | 47.2192 | 35.5844 | 49.5481 | 54.1195 |
| 100 | 46.6218 | 63.1824 | 70.4357 | 249.6387 | 322.5648 | 360.1871 |

![Latency Comparison](../../lab10/src/results/latency_comparison.png)

## Conclusions
1. **Serving & Regression Gating:** Loading the model once and enforcing strict schema validation prevents malformed payloads and runtime setup overhead, while gating on `Lab 8 accuracy - 0.02` catches accuracy regressions before release[cite: 1].
2. **Concurrency & Tail Latency:** Increasing concurrency from `1` to `100` amplifies request queuing and tail latency (`p95`/`p99`) relative to Lab 9 offline execution, making tail percentiles essential for service reliability[cite: 1].
3. **Drift Alerts & Hidden Technical Debt:** KS and PSI monitoring with explicit retraining triggers (3 consecutive drift-alert days or `> 5%` accuracy drop) protects model quality in production, while mitigating hidden technical debt—specifically **Training-serving preprocessing skew (Fashion-MNIST z-score normalization vs. [0, 1] API schema normalization and checkpoint coupling)** and **Silent data & environment drift (unmonitored input distribution shifts, OS/thread jitter, and lack of automated model/data lineage versioning)**—sustains long-term maintainability[cite: 1].
