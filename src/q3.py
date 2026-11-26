import json
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from .config import FIGURES_DIR, LOGS_DIR, SEED, ensure_dirs, get_device, seed_everything
from .data import CIFAR10_MEAN, CIFAR10_STD, make_loaders
from .models import CompactCNN, ConvAutoencoder, count_parameters


def eval_recon_mse(
    ae: ConvAutoencoder, loader, device: torch.device, noisy_sigma: float = 0.0
) -> float:
    ae.eval()
    mse = nn.MSELoss(reduction="sum")
    total_loss, total_elems = 0.0, 0
    rng = torch.Generator(device=device).manual_seed(SEED)
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            if noisy_sigma > 0:
                inp = torch.clamp(
                    x + noisy_sigma * torch.randn(x.shape, generator=rng, device=device), 0.0, 1.0
                )
            else:
                inp = x
            recon, _ = ae(inp)
            total_loss += mse(recon, x).item()
            total_elems += x.numel()
    return total_loss / max(total_elems, 1)


def train_ae(
    ae: ConvAutoencoder,
    train_loader,
    val_loader,
    label: str = "ae",
    epochs: int = 5,
    lr: float = 1e-3,
    noisy_sigma: float = 0.0,
    device=None,
):
    device = device or get_device()
    ae.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(ae.parameters(), lr=lr)
    best_val = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        t0 = time.time()
        ae.train()
        running_loss, total_elems = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            inp = (
                torch.clamp(x + noisy_sigma * torch.randn_like(x), 0.0, 1.0)
                if noisy_sigma > 0
                else x
            )
            optimizer.zero_grad()
            recon, _ = ae(inp)
            loss = criterion(recon, x)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.numel()
            total_elems += x.numel()

        val_mse = eval_recon_mse(ae, val_loader, device, noisy_sigma=0.0)
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.cpu().clone() for k, v in ae.state_dict().items()}

        print(
            f"  [{label}] Epoch {ep}/{epochs} ({time.time() - t0:.1f}s) "
            f"| train_mse={running_loss / max(total_elems, 1):.5f} | val_mse={val_mse:.5f}",
            flush=True,
        )

    if best_state is not None:
        ae.load_state_dict(best_state)
    return best_val


def run_q3(epochs: int = 5, probe_epochs: int = 5, batch_size: int = 256, noise_sigma: float = 0.2):
    ensure_dirs()
    seed_everything(SEED)
    device = get_device()

    tr_raw, va_raw, te_raw = make_loaders(
        batch_size=batch_size, augment_train=False, normalize=False
    )

    # Q3(a): Three bottleneck sizes
    bottlenecks = [32, 128, 512]
    clean_aes = {}
    q3a_summary = {}

    for d in bottlenecks:
        print(f"[Q3a] Training clean ConvAutoencoder (latent_dim={d})...", flush=True)
        seed_everything(SEED)
        ae = ConvAutoencoder(latent_dim=d)
        val_mse = train_ae(
            ae, tr_raw, va_raw, label=f"q3a_z{d}", epochs=epochs, noisy_sigma=0.0, device=device
        )
        clean_aes[d] = ae
        q3a_summary[str(d)] = {
            "latent_dim": d,
            "params": count_parameters(ae),
            "val_mse": val_mse,
        }

    best_d = min(bottlenecks, key=lambda d: q3a_summary[str(d)]["val_mse"])
    best_clean_ae = clean_aes[best_d]
    best_clean_test_mse = eval_recon_mse(best_clean_ae, te_raw, device, noisy_sigma=0.0)
    print(
        f"[Q3a] Selected bottleneck={best_d} | val_mse={q3a_summary[str(best_d)]['val_mse']:.5f} "
        f"| test_mse={best_clean_test_mse:.5f}",
        flush=True,
    )

    # Q3(b): Denoising autoencoder using best bottleneck dimension
    print(f"[Q3b] Training Denoising AE (latent_dim={best_d}, sigma={noise_sigma})...", flush=True)
    seed_everything(SEED)
    dae = ConvAutoencoder(latent_dim=best_d)
    dae_val_mse = train_ae(
        dae,
        tr_raw,
        va_raw,
        label=f"q3b_dae_z{best_d}",
        epochs=epochs,
        noisy_sigma=noise_sigma,
        device=device,
    )
    dae_test_mse = eval_recon_mse(dae, te_raw, device, noisy_sigma=0.0)

    cnn = CompactCNN(channels=(24, 48, 64), dropout=0.1).to(device)
    cnn_ckpt = LOGS_DIR / "q2_cnn_clean.pt"
    if cnn_ckpt.exists():
        cnn.load_state_dict(torch.load(cnn_ckpt, map_location=device))
        print("[Q3b] Loaded saved Q2 clean CNN checkpoint.", flush=True)
    else:
        print("[Q3b] Warning: q2_cnn_clean.pt not found; using randomly initialized CNN.", flush=True)
    cnn.eval()

    norm_tf = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)

    def cls_acc_on_loader(mode: str) -> float:
        correct, total = 0, 0
        rng = torch.Generator(device=device).manual_seed(SEED)
        with torch.no_grad():
            for x, y in te_raw:
                x, y = x.to(device), y.to(device)
                noisy_x = torch.clamp(
                    x + noise_sigma * torch.randn(x.shape, generator=rng, device=device), 0.0, 1.0
                )
                if mode == "noisy":
                    img = noisy_x
                elif mode == "clean_ae_on_noisy":
                    img, _ = best_clean_ae(noisy_x)
                elif mode == "dae_on_noisy":
                    img, _ = dae(noisy_x)
                else:
                    img = x
                preds = cnn(norm_tf(img)).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        return correct / total

    print("[Q3b] Evaluating fixed CNN classifier across clean/noisy/reconstructed test sets...", flush=True)
    q3b_cls = {
        "clean_test_acc": cls_acc_on_loader("clean"),
        "noisy_test_acc": cls_acc_on_loader("noisy"),
        "clean_ae_recon_test_acc": cls_acc_on_loader("clean_ae_on_noisy"),
        "dae_recon_test_acc": cls_acc_on_loader("dae_on_noisy"),
        "dae_val_mse": dae_val_mse,
        "dae_test_mse": dae_test_mse,
    }

    # Q3(c): Linear probe on frozen encoders (no encoder fine-tuning)
    def linear_probe_acc(encoder_fn, feat_dim: int, tag: str) -> float:
        print(f"  [Q3c] Training linear probe on {tag} (dim={feat_dim})...", flush=True)
        probe = nn.Linear(feat_dim, 10).to(device)
        opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
        crit = nn.CrossEntropyLoss()
        for _ in range(probe_epochs):
            probe.train()
            for x, y in tr_raw:
                x, y = x.to(device), y.to(device)
                with torch.no_grad():
                    z = encoder_fn(x)
                opt.zero_grad()
                loss = crit(probe(z), y)
                loss.backward()
                opt.step()
        probe.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in te_raw:
                x, y = x.to(device), y.to(device)
                z = encoder_fn(x)
                correct += (probe(z).argmax(dim=1) == y).sum().item()
                total += y.size(0)
        return correct / total

    q3c_probes = {}
    for d in bottlenecks:
        q3c_probes[f"clean_ae_{d}"] = linear_probe_acc(clean_aes[d].encode, d, f"clean_ae_{d}")
    q3c_probes[f"dae_{best_d}"] = linear_probe_acc(dae.encode, best_d, f"dae_{best_d}")

    torch.save(dae.state_dict(), LOGS_DIR / f"q3_dae_{best_d}.pt")

    results = {
        "q3a_bottlenecks": q3a_summary,
        "q3a_selected_dim": best_d,
        "q3a_selected_test_mse": best_clean_test_mse,
        "q3b_denoising_and_cls": q3b_cls,
        "q3c_linear_probe_test_acc": q3c_probes,
    }

    plt.figure(figsize=(7, 4.5))
    dims_str = [str(d) for d in bottlenecks]
    mses = [q3a_summary[s]["val_mse"] for s in dims_str]
    probes = [q3c_probes[f"clean_ae_{d}"] for d in bottlenecks]
    plt.plot(dims_str, mses, marker="o", label="Val MSE (lower = better recon)")
    plt.xlabel("Bottleneck Dimension")
    plt.ylabel("Validation MSE")
    plt.twinx()
    plt.plot(dims_str, probes, marker="s", color="tab:orange", label="Linear Probe Test Acc")
    plt.ylabel("Linear Probe Test Accuracy")
    plt.title("Q3: Reconstruction MSE vs. Linear Class Separability")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "q3_mse_vs_probe.png", dpi=150)
    plt.close()

    with open(LOGS_DIR / "q3_results.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    run_q3()