import os
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.utils.prune as prune
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp


# 2. Model Definitions
class OversizedTeacherCNN(nn.Module):
    """Oversized baseline CNN targeting ~1M parameters."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        # 256 * 7 * 7 = 12544 -> Linear(12544, 64) ~ 802k params + convs (~370k) = ~1.17M params
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class CompactStudentCNN(nn.Module):
    """Compact student CNN targeting ~100k parameters."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
        )
        # 32 * 7 * 7 = 1568 -> Linear(1568, 60) ~ 94k params + convs (~5k) = ~99.5k params
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 60),
            nn.ReLU(),
            nn.Linear(60, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# Utility Functions
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_disk_size_kb(model, filename="temp_model.pt"):
    torch.save(model.state_dict(), filename)
    size_kb = os.path.getsize(filename) / 1024.0
    os.remove(filename)
    return size_kb


def measure_cpu_latency_ms(model, input_shape=(1, 1, 28, 28), runs=300):
    model_cpu = copy.deepcopy(model).to("cpu")
    model_cpu.eval()
    dummy_input = torch.randn(input_shape)

    # Warmup
    with torch.no_grad():
        for _ in range(30):
            _ = model_cpu(dummy_input)

    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            _ = model_cpu(dummy_input)
    end_time = time.perf_counter()

    return ((end_time - start_time) / runs) * 1000.0


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, predicted = outputs.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
    return 100.0 * correct / total


def train_model(model, loader, device, epochs=8, lr=1e-3):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    return model


def get_prunable_layers(model):
    layers = []
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            layers.append((module, 'weight'))
    return layers


def train_distilled(student, teacher, loader, device, epochs=8, lr=1e-3, T=4.0, alpha=0.5):
    student.to(device)
    teacher.to(device)
    teacher.eval()
    optimizer = optim.Adam(student.parameters(), lr=lr)
    ce_loss_fn = nn.CrossEntropyLoss()
    kl_loss_fn = nn.KLDivLoss(reduction='batchmean')

    for epoch in range(epochs):
        student.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            student_logits = student(x)
            with torch.no_grad():
                teacher_logits = teacher(x)

            loss_ce = ce_loss_fn(student_logits, y)
            loss_kl = kl_loss_fn(
                F.log_softmax(student_logits / T, dim=1),
                F.softmax(teacher_logits / T, dim=1)
            ) * (T ** 2)

            loss = alpha * loss_ce + (1.0 - alpha) * loss_kl
            loss.backward()
            optimizer.step()
    return student


def main():
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Data Preparation (Fashion-MNIST)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)

    # ==============================================================================
    # TASK 1: Train Oversized Baseline CNN (~1M Parameters)
    # ==============================================================================
    print("\n--- Task 1: Training Oversized Baseline CNN ---")
    teacher = OversizedTeacherCNN().to(device)
    print(f"Teacher Parameters: {count_parameters(teacher):,}")
    teacher = train_model(teacher, train_loader, device, epochs=8, lr=1e-3)

    teacher_acc = evaluate(teacher, test_loader, device)
    teacher_size_kb = get_model_disk_size_kb(teacher)
    teacher_lat_ms = measure_cpu_latency_ms(teacher)
    print(f"Baseline Teacher -> Acc: {teacher_acc:.2f}% | Size: {teacher_size_kb:.1f} KB | CPU Latency: {teacher_lat_ms:.3f} ms")

    # ==============================================================================
    # TASK 2: Magnitude Pruning (Global, Layer-wise, and Structured L2)
    # ==============================================================================
    print("\n--- Task 2: Pruning Experiments ---")

    sparsity_targets = [0.0, 0.25, 0.50, 0.75, 0.90, 0.95]
    global_accs = []
    layerwise_accs = []

    # 2A & 2B: Global vs Layer-wise Unstructured Pruning
    for sp_target in sparsity_targets:
        if sp_target == 0.0:
            global_accs.append(teacher_acc)
            layerwise_accs.append(teacher_acc)
            continue

        # Global Unstructured Pruning
        m_global = copy.deepcopy(teacher)
        params_to_prune = get_prunable_layers(m_global)
        prune.global_unstructured(
            params_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=sp_target,
        )
        # Fine-tune 3 epochs with mask fixed
        m_global = train_model(m_global, train_loader, device, epochs=3, lr=2e-4)
        for mod, name in params_to_prune:
            prune.remove(mod, name)
        acc_g = evaluate(m_global, test_loader, device)
        global_accs.append(acc_g)

        # Layer-wise Unstructured Pruning
        m_layer = copy.deepcopy(teacher)
        for mod, name in get_prunable_layers(m_layer):
            prune.l1_unstructured(mod, name=name, amount=sp_target)
        m_layer = train_model(m_layer, train_loader, device, epochs=3, lr=2e-4)
        for mod, name in get_prunable_layers(m_layer):
            prune.remove(mod, name)
        acc_l = evaluate(m_layer, test_loader, device)
        layerwise_accs.append(acc_l)

        print(f"Sparsity {sp_target*100:4.0f}% -> Global Acc: {acc_g:.2f}% | Layer-wise Acc: {acc_l:.2f}%")
        if sp_target == 0.90:
            model_90_global = copy.deepcopy(m_global)

    # 2C: Structured Pruning (Remove whole filters by L2 norm at [10%, 25%, 50%])
    structured_targets = [0.0, 0.10, 0.25, 0.50]
    structured_accs = []
    for st_target in structured_targets:
        if st_target == 0.0:
            structured_accs.append(teacher_acc)
            continue
        m_struct = copy.deepcopy(teacher)
        for mod in m_struct.modules():
            if isinstance(mod, nn.Conv2d):
                prune.ln_structured(mod, name='weight', amount=st_target, n=2, dim=0)
        m_struct = train_model(m_struct, train_loader, device, epochs=3, lr=2e-4)
        for mod in m_struct.modules():
            if isinstance(mod, nn.Conv2d):
                prune.remove(mod, 'weight')
        acc_s = evaluate(m_struct, test_loader, device)
        structured_accs.append(acc_s)
        print(f"Structured L2 Filter Pruning {st_target*100:4.0f}% -> Acc: {acc_s:.2f}%")

    # Plotting Sparsity Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot([s*100 for s in sparsity_targets], global_accs, marker='o', label='Global Unstructured (L1)')
    ax1.plot([s*100 for s in sparsity_targets], layerwise_accs, marker='s', label='Layer-wise Unstructured (L1)')
    ax1.set_title("Unstructured Magnitude Pruning: Accuracy vs Sparsity")
    ax1.set_xlabel("Sparsity (%)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    ax2.plot([s*100 for s in structured_targets], structured_accs, marker='^', color='tab:red', label='Structured Conv Filter (L2)')
    ax2.set_title("Structured L2 Filter Pruning: Accuracy vs Filter Sparsity")
    ax2.set_xlabel("Pruned Filters (%)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("sparsity_curves.png", dpi=150)
    print("Saved sparsity_curves.png")

    # ==============================================================================
    # TASK 3: Latency & On-Disk Size (Dense vs Sparse Format)
    # ==============================================================================
    print("\n--- Task 3: Latency & Dense vs Sparse Storage (90% Global Pruned) ---")
    pruned90_lat_ms = measure_cpu_latency_ms(model_90_global)
    dense_90_kb = get_model_disk_size_kb(model_90_global, "dense_90.pt")

    # Save using scipy CSR sparse matrices to measure actual sparse storage footprint
    sparse_dict = {}
    for k, v in model_90_global.state_dict().items():
        arr = v.cpu().numpy()
        if arr.ndim >= 2:
            sparse_dict[k] = sp.csr_matrix(arr.reshape(arr.shape[0], -1))
        else:
            sparse_dict[k] = arr
    torch.save(sparse_dict, "sparse_90.pt")
    sparse_90_kb = os.path.getsize("sparse_90.pt") / 1024.0
    os.remove("sparse_90.pt")

    print(f"90% Pruned Dense Disk Size:  {dense_90_kb:.1f} KB")
    print(f"90% Pruned Sparse Disk Size: {sparse_90_kb:.1f} KB (CSR format)")
    print(f"Baseline Dense CPU Latency:  {teacher_lat_ms:.3f} ms")
    print(f"90% Pruned Dense CPU Latency:{pruned90_lat_ms:.3f} ms")

    # ==============================================================================
    # TASK 4: Knowledge Distillation
    # ==============================================================================
    print("\n--- Task 4: Knowledge Distillation ---")

    # 4A: Plain Student (trained without teacher)
    student_plain = CompactStudentCNN().to(device)
    print(f"Student Parameters: {count_parameters(student_plain):,}")
    student_plain = train_model(student_plain, train_loader, device, epochs=8, lr=1e-3)
    plain_acc = evaluate(student_plain, test_loader, device)
    plain_size_kb = get_model_disk_size_kb(student_plain)
    plain_lat_ms = measure_cpu_latency_ms(student_plain)
    print(f"Plain Student     -> Acc: {plain_acc:.2f}% | Size: {plain_size_kb:.1f} KB | CPU Latency: {plain_lat_ms:.3f} ms")

    # 4B: Distilled Student (T=4, alpha=0.5)
    student_distilled = CompactStudentCNN().to(device)
    student_distilled = train_distilled(student_distilled, teacher, train_loader, device, epochs=8, lr=1e-3, T=4.0, alpha=0.5)
    distilled_acc = evaluate(student_distilled, test_loader, device)
    distilled_size_kb = get_model_disk_size_kb(student_distilled)
    distilled_lat_ms = measure_cpu_latency_ms(student_distilled)
    print(f"Distilled Student -> Acc: {distilled_acc:.2f}% | Size: {distilled_size_kb:.1f} KB | CPU Latency: {distilled_lat_ms:.3f} ms")


if __name__ == "__main__":
    main()  