

# Lab 7: Model Compression — Pruning and Knowledge Distillation

## 1. Goal

The goal of this lab is to investigate practical neural network compression techniques—specifically unstructured magnitude pruning, structured $L_2$ filter pruning, and knowledge distillation—on Fashion-MNIST. Through empirical benchmarking, we evaluate the trade-offs among model accuracy, parameter count, on-disk storage footprint, CPU inference latency, compute, and energy efficiency across Reddi's four efficiency pillars.

## 2. Method

* **Oversized Baseline (Teacher):** Constructed a 3-layer convolutional network (`OversizedTeacherCNN`) with BatchNorm, ReLU, and a wide dense classification head totaling **$1,174,090$ parameters**, trained for 8 epochs using Adam ($\text{lr}=10^{-3}$) and Cross-Entropy loss on `cpu`.
* **Magnitude Pruning:**
* **Unstructured Pruning:** Ranked weights by absolute $L_1$ magnitude and masked the smallest weights at target sparsities $[0\%, 25\%, 50\%, 75\%, 90\%, 95\%]$ both globally across all `Conv2d`/`Linear` layers and per-layer, followed by 3 epochs of fine-tuning ($\text{lr}=2\times 10^{-4}$) with fixed binary masks.
* **Structured Pruning:** Ranked entire output convolutional filters by their $L_2$ norm (`dim=0`) and pruned $[10\%, 25\%, 50\%]$ of channels, followed by 3 epochs of fine-tuning ($\text{lr}=2\times 10^{-4}$).


* **Latency & Storage Analysis:** Benchmarked single-sample CPU inference latency (averaged over 300 forward passes after 30 warm-up passes) and compared standard dense `.pt` serialization against Compressed Sparse Row (`scipy.sparse.csr_matrix`) serialization at $90\%$ global sparsity.
* **Knowledge Distillation:** Designed a compact 2-layer student CNN (`CompactStudentCNN`) with **$99,646$ parameters** ($\approx 11.8\times$ smaller than the teacher). Trained two student models for 8 epochs ($\text{lr}=10^{-3}$): one strictly on hard ground-truth labels, and one distilled from the frozen teacher using temperature $T=4.0$ and $\alpha=0.5$:

$$\mathcal{L} = \alpha \, \mathcal{L}_{\text{CE}}(z_s, y) + (1 - \alpha) T^2 \, \text{KL}\!\left(\sigma(z_s / T) \,\Vert{}\, \sigma(z_t / T)\right)$$

## 3. Results

### A. Pruning Sparsity Curves & Accuracy Breakdown

*(Generated plot saved as `sparsity_curves.png` upon running the script.)*

| Sparsity / Removal Target | Global Unstructured Acc (%) | Layer-wise Unstructured Acc (%) | Structured $L_2$ Filter Acc (%) |
| --- | --- | --- | --- |
| **0% (Baseline)** | 92.55% | 92.55% | 92.55% |
| **10%** | — | — | 93.22% |
| **25%** | 93.43% | 93.32% | 93.07% |
| **50%** | 93.47% | 93.20% | 92.17% |
| **75%** | 93.59% | 91.82% | — |
| **90%** | 93.50% | 84.23% | — |
| **95%** | 92.72% | 72.88% | — |


### B. Dense vs. Sparse Storage & CPU Latency (90% Global Sparsity)

* **Dense `.pt` On-Disk Size (Baseline vs. 90% Pruned):** $4,597.8\text{ KB} \rightarrow 4,597.7\text{ KB}$ (virtually unchanged because zeroed weights remain stored in dense tensors).
* **Sparse CSR On-Disk Size (90% Pruned):** $1,254.5\text{ KB}$ ($\approx 3.7\times$ reduction relative to $4,597.7\text{ KB}$ dense size, less than the theoretical $10\times$ due to CSR index/pointer metadata overhead).
* **CPU Inference Latency (Batch = 1):** $5.478\text{ ms}$ (Baseline Teacher) vs. $2.432\text{ ms}$ (90% Global Unstructured Pruned on this run).

### C. Cross-Method Summary by Efficiency Pillars

| Model Variant | Data (Supervision Signal) | Model (Params & Disk Size) | Compute (Latency & Ops) | Energy (Relative Profile) | Test Accuracy |
| --- | --- | --- | --- | --- | --- |
| **Oversized Teacher (Baseline)** | Hard one-hot labels ($y$) | $1,174,090$ params; $4,597.8\text{ KB}$ dense | $5.478\text{ ms}$ CPU; high dense MACs | High: heavy memory traffic and dense compute | **92.55%** |
| **90% Global Pruned (Unstructured)** | Hard labels + 3-epoch mask fine-tuning | $90\%$ sparse weights; $4,597.7\text{ KB}$ dense / $1,254.5\text{ KB}$ CSR | $2.432\text{ ms}$ CPU in this benchmark | Moderate-High: smaller CSR file size, sparse overhead in runtime | **93.50%** |
| **Plain Student (No Teacher)** | Hard one-hot labels ($y$) | $99,646$ params; $395.6\text{ KB}$ dense | $0.540\text{ ms}$ CPU ($\approx 10.1\times$ faster than teacher) | Low: compact model size and far fewer MACs | **91.33%** |
| **Distilled Student ($T=4, \alpha=0.5$)** | Hard labels + Teacher soft logits | $99,646$ params; $395.6\text{ KB}$ dense | $0.527\text{ ms}$ CPU ($\approx 10.4\times$ faster than teacher) | Low: matches plain student's compact runtime cost | **90.65%** |

## 4. Three Conclusions

1. **Global pruning outperforms layer-wise pruning at high sparsity:** Up to $50\%$ sparsity, both global ($93.43\%$, $93.47\%$) and layer-wise ($93.32\%$, $93.20\%$) unstructured pruning exceed the $92.55\%$ baseline after fine-tuning. At $90\%$ and $95\%$ sparsity, however, global pruning stays strong ($93.50\%$ and $92.72\%$), whereas layer-wise pruning drops sharply ($84.23\%$ and $72.88\%$) because forcing uniform sparsity across layers removes capacity from more sensitive layers while leaving redundant capacity in the large linear head under-pruned.
2. **Storage compression requires sparse formats, while compact architectures drive large CPU speedups:** At $90\%$ global sparsity, saving as a dense `.pt` file barely changes size ($4,597.7\text{ KB}$ vs. $4,597.8\text{ KB}$), whereas CSR serialization reduces disk size to $1,254.5\text{ KB}$. Even greater runtime gains come from shrinking the architecture itself: the $99,646$-parameter `CompactStudentCNN` cuts disk size to $395.6\text{ KB}$ and brings CPU latency down to $\sim 0.53\text{–}0.54\text{ ms}$ (about $10\times$ faster than the $5.478\text{ ms}$ baseline teacher).
3. **Hyperparameters and training budget shape distillation outcomes:** In this run, the plain student ($91.33\%$) slightly outperformed the distilled student ($90.65\%$) over 8 epochs with $T=4.0$ and $\alpha=0.5$, showing that distillation is not guaranteed to beat hard-label training on every dataset/epoch budget without tuning temperature, loss weighting ($\alpha$), or training schedule—while still delivering the same compact footprint and fast inference.