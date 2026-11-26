import json
import time
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import FIGURES_DIR, LOGS_DIR, SEED, ensure_dirs, get_device, seed_everything
from .data import make_loaders
from .models import CompactCNN, MLPClassifier, count_parameters
from .q1 import train_classifier


def run_q2(epochs: int = 5, batch_size: int = 256):
    ensure_dirs()
    seed_everything(SEED)
    device = get_device()

    mlp_kwargs = dict(hidden_dims=(50,), use_bn=True, dropout=0.1)
    cnn_kwargs = dict(channels=(24, 48, 64), dropout=0.1)

    # Q2(a): Clean CIFAR-10 comparison
    print("[Q2a] Loading clean CIFAR-10 loaders...", flush=True)
    seed_everything(SEED)
    tr_c, va_c, te_c = make_loaders(batch_size=batch_size, augment_train=False, normalize=True)
    mlp_clean = MLPClassifier(**mlp_kwargs)
    cnn_clean = CompactCNN(**cnn_kwargs)

    print("[Q2a] Training clean MLP...", flush=True)
    _, mlp_val_clean, mlp_test_clean = train_classifier(
        mlp_clean, tr_c, va_c, te_c, label="q2a_mlp_clean", epochs=epochs, device=device
    )
    print("[Q2a] Training clean CNN...", flush=True)
    _, cnn_val_clean, cnn_test_clean = train_classifier(
        cnn_clean, tr_c, va_c, te_c, label="q2a_cnn_clean", epochs=epochs, device=device
    )

    torch.save(cnn_clean.state_dict(), LOGS_DIR / "q2_cnn_clean.pt")

    # Q2(b): Spatial structure disturbed via fixed pixel permutation across all splits
    print("[Q2b] Applying fixed pixel permutation and retraining both models...", flush=True)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(32 * 32)
    seed_everything(SEED)
    tr_p, va_p, te_p = make_loaders(
        batch_size=batch_size, augment_train=False, normalize=True, pixel_perm=perm
    )
    mlp_perm = MLPClassifier(**mlp_kwargs)
    cnn_perm = CompactCNN(**cnn_kwargs)

    _, mlp_val_perm, mlp_test_perm = train_classifier(
        mlp_perm, tr_p, va_p, te_p, label="q2b_mlp_perm", epochs=epochs, device=device
    )
    _, cnn_val_perm, cnn_test_perm = train_classifier(
        cnn_perm, tr_p, va_p, te_p, label="q2b_cnn_perm", epochs=epochs, device=device
    )

    # Q2(c): Center patch occlusion (8x8 zeroed box in normalized space) + confidence/error stats
    print("[Q2c] Evaluating center occlusion accuracy, errors, and confidence...", flush=True)
    t0 = time.time()
    cnn_clean.eval()
    mlp_clean.eval()
    cnn_correct, cnn_err_conf, cnn_corr_conf, cnn_all_conf = 0, [], [], []
    mlp_correct, mlp_err_conf, mlp_corr_conf, mlp_all_conf = 0, [], [], []
    total = 0

    with torch.no_grad():
        for x, y in te_c:
            x_occ = x.clone()
            x_occ[:, :, 12:20, 12:20] = 0.0
            x_occ, y = x_occ.to(device), y.to(device)

            p_cnn = torch.softmax(cnn_clean(x_occ), dim=1)
            conf_c, pred_c = p_cnn.max(dim=1)
            hit_c = pred_c == y
            cnn_correct += hit_c.sum().item()
            c_np = conf_c.cpu().numpy()
            h_np = hit_c.cpu().numpy()
            cnn_all_conf.extend(c_np.tolist())
            cnn_corr_conf.extend(c_np[h_np].tolist())
            cnn_err_conf.extend(c_np[~h_np].tolist())

            p_mlp = torch.softmax(mlp_clean(x_occ), dim=1)
            conf_m, pred_m = p_mlp.max(dim=1)
            hit_m = pred_m == y
            mlp_correct += hit_m.sum().item()
            m_np = conf_m.cpu().numpy()
            hm_np = hit_m.cpu().numpy()
            mlp_all_conf.extend(m_np.tolist())
            mlp_corr_conf.extend(m_np[hm_np].tolist())
            mlp_err_conf.extend(m_np[~hm_np].tolist())

            total += y.size(0)

    occ_stats = {
        "cnn_occ_acc": cnn_correct / total,
        "cnn_error_rate": 1.0 - (cnn_correct / total),
        "cnn_mean_conf": float(np.mean(cnn_all_conf)),
        "cnn_mean_correct_conf": float(np.mean(cnn_corr_conf)) if cnn_corr_conf else 0.0,
        "cnn_mean_error_conf": float(np.mean(cnn_err_conf)) if cnn_err_conf else 0.0,
        "mlp_occ_acc": mlp_correct / total,
        "mlp_error_rate": 1.0 - (mlp_correct / total),
        "mlp_mean_conf": float(np.mean(mlp_all_conf)),
        "mlp_mean_correct_conf": float(np.mean(mlp_corr_conf)) if mlp_corr_conf else 0.0,
        "mlp_mean_error_conf": float(np.mean(mlp_err_conf)) if mlp_err_conf else 0.0,
    }
    print(f"  [Q2c] Completed occlusion evaluation in {time.time() - t0:.1f}s", flush=True)

    results = {
        "params": {
            "mlp": count_parameters(mlp_clean),
            "cnn": count_parameters(cnn_clean),
        },
        "clean": {
            "mlp_val_acc": mlp_val_clean,
            "mlp_test_acc": mlp_test_clean,
            "cnn_val_acc": cnn_val_clean,
            "cnn_test_acc": cnn_test_clean,
        },
        "pixel_permuted": {
            "mlp_val_acc": mlp_val_perm,
            "mlp_test_acc": mlp_test_perm,
            "cnn_val_acc": cnn_val_perm,
            "cnn_test_acc": cnn_test_perm,
        },
        "center_occlusion_eval_on_clean_trained": occ_stats,
    }

    labels = ["Clean Test", "Pixel-Permuted Test", "Center-Occluded Test"]
    mlp_scores = [mlp_test_clean, mlp_test_perm, occ_stats["mlp_occ_acc"]]
    cnn_scores = [cnn_test_clean, cnn_test_perm, occ_stats["cnn_occ_acc"]]

    x_pos = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x_pos - width / 2, mlp_scores, width, label="MLP")
    plt.bar(x_pos + width / 2, cnn_scores, width, label="CNN")
    plt.xticks(x_pos, labels)
    plt.ylabel("Test Accuracy")
    plt.title("Q2: MLP vs. CNN Across Spatial & Occlusion Conditions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "q2_comparison.png", dpi=150)
    plt.close()

    with open(LOGS_DIR / "q2_results.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    run_q2()