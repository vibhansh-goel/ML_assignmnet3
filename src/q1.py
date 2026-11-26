import json
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms

from .config import DATA_DIR, FIGURES_DIR, LOGS_DIR, SEED, ensure_dirs, get_device, seed_everything
from .data import get_or_create_split, make_loaders
from .models import MLPClassifier, count_parameters


def evaluate_acc(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def train_classifier(
    model,
    train_loader,
    val_loader,
    test_loader,
    label: str = "model",
    epochs: int = 6,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device=None,
):
    device = device or get_device()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = -1.0
    best_state = None
    history = {"train_acc": [], "val_acc": [], "train_loss": []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        tr_acc = correct / total
        va_acc = evaluate_acc(model, val_loader, device)
        history["train_loss"].append(running_loss / total)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"  [{label}] Epoch {epoch}/{epochs} ({time.time() - t0:.1f}s) "
            f"| loss={history['train_loss'][-1]:.4f} | train_acc={tr_acc:.3f} | val_acc={va_acc:.3f}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc = evaluate_acc(model, test_loader, device)
    return history, best_val, test_acc


def run_q1(epochs: int = 6, mem_epochs: int = 15, batch_size: int = 256):
    ensure_dirs()
    seed_everything(SEED)
    device = get_device()

    # Ensure split and dataset are loaded from existing disk artifacts
    train_idx, _ = get_or_create_split(SEED)
    raw_train = datasets.CIFAR10(root=DATA_DIR, train=True, download=False, transform=transforms.ToTensor())

    # Q1(a): Parameter-matched MLP comparisons (~160k params each)
    configs = [
        ("mlp_vanilla", dict(hidden_dims=(50,), use_bn=False, dropout=0.0), False),
        ("mlp_reg_bn_drop", dict(hidden_dims=(50,), use_bn=True, dropout=0.2), False),
        ("mlp_aug_crop_flip", dict(hidden_dims=(50,), use_bn=True, dropout=0.1), True),
    ]

    q1a_results = {}
    plt.figure(figsize=(8, 5))
    for name, kw, aug in configs:
        print(f"[Q1a] Starting {name} (aug={aug})...", flush=True)
        seed_everything(SEED)
        tr_l, va_l, te_l = make_loaders(
            batch_size=batch_size, augment_train=aug, normalize=True, num_workers=0
        )
        model = MLPClassifier(**kw)
        n_params = count_parameters(model)
        hist, best_val, test_acc = train_classifier(
            model, tr_l, va_l, te_l, label=name, epochs=epochs, device=device
        )
        q1a_results[name] = {
            "params": n_params,
            "best_val_acc": best_val,
            "test_acc": test_acc,
            "history": hist,
        }
        plt.plot(
            range(1, epochs + 1),
            hist["val_acc"],
            marker="o",
            label=f"{name} (params={n_params}, test={test_acc:.3f})",
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Q1(a): Parameter-Matched MLP Comparisons")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "q1a_val_curves.png", dpi=150)
    plt.close()

    # Q1(b): Capacity & label memorization trajectory (30% noisy labels)
    print("[Q1b] Starting memorization trajectory experiment (30% label noise)...", flush=True)
    seed_everything(SEED)
    clean_train_labels = np.array(raw_train.targets)[train_idx]

    rng = np.random.default_rng(SEED)
    noise_mask = rng.random(len(clean_train_labels)) < 0.30
    noisy_labels = clean_train_labels.copy()
    noisy_labels[noise_mask] = rng.integers(0, 10, size=noise_mask.sum())

    tr_noisy, va_l, _ = make_loaders(
        batch_size=batch_size,
        augment_train=False,
        normalize=True,
        noisy_train_targets=noisy_labels,
        num_workers=0,
    )
    tr_eval, _, _ = make_loaders(
        batch_size=512,
        augment_train=False,
        normalize=True,
        noisy_train_targets=noisy_labels,
        num_workers=0,
    )

    large_mlp = MLPClassifier(hidden_dims=(256, 128), use_bn=False, dropout=0.0).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(large_mlp.parameters(), lr=1e-3)

    mem_log = {"epoch": [], "clean_subset_acc": [], "noisy_subset_acc": [], "val_acc": []}
    for ep in range(1, mem_epochs + 1):
        t0 = time.time()
        large_mlp.train()
        for x, y in tr_noisy:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(large_mlp(x), y)
            loss.backward()
            optimizer.step()

        if ep == 1 or ep % 5 == 0 or ep == mem_epochs:
            large_mlp.eval()
            all_preds = []
            with torch.no_grad():
                for x, _ in tr_eval:
                    all_preds.append(large_mlp(x.to(device)).argmax(dim=1).cpu().numpy())
            preds_arr = np.concatenate(all_preds)
            clean_acc = float((preds_arr[~noise_mask] == noisy_labels[~noise_mask]).mean())
            noisy_acc = float((preds_arr[noise_mask] == noisy_labels[noise_mask]).mean())
            val_acc = evaluate_acc(large_mlp, va_l, device)

            mem_log["epoch"].append(ep)
            mem_log["clean_subset_acc"].append(clean_acc)
            mem_log["noisy_subset_acc"].append(noisy_acc)
            mem_log["val_acc"].append(val_acc)
            print(
                f"  [Q1b] Epoch {ep}/{mem_epochs} ({time.time() - t0:.1f}s) "
                f"| clean={clean_acc:.3f} | noisy={noisy_acc:.3f} | val={val_acc:.3f}",
                flush=True,
            )

    plt.figure(figsize=(8, 5))
    plt.plot(mem_log["epoch"], mem_log["clean_subset_acc"], marker="o", label="Clean-Label Train Acc")
    plt.plot(mem_log["epoch"], mem_log["noisy_subset_acc"], marker="s", label="Corrupted-Label Train Acc")
    plt.plot(mem_log["epoch"], mem_log["val_acc"], marker="^", label="Validation Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Q1(b): Memorization vs. Generalisation Trajectory")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "q1b_memorization.png", dpi=150)
    plt.close()

    out = {
        "q1a": q1a_results,
        "q1b_memorization": mem_log,
        "q1b_params": count_parameters(large_mlp),
    }
    with open(LOGS_DIR / "q1_results.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run_q1()