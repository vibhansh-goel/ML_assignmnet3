import json
import time
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, confusion_matrix, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch

from .config import CIFAR10_CLASSES, FIGURES_DIR, LOGS_DIR, SEED, ensure_dirs, get_device, seed_everything
from .data import make_loaders
from .models import ConvAutoencoder


def extract_stratified_subset(
    ae: ConvAutoencoder, loader, device: torch.device, max_samples: int | None = None, seed: int = SEED
):
    ae.eval()
    feats, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            z = ae.encode(x).cpu().numpy()
            feats.append(z)
            labels.append(y.numpy())
    X = np.concatenate(feats, axis=0)
    y = np.concatenate(labels, axis=0)

    if max_samples is not None and max_samples < len(y):
        rng = np.random.default_rng(seed)
        chosen = []
        classes = np.unique(y)
        per_cls = max(1, max_samples // len(classes))
        for c in classes:
            idx_c = np.where(y == c)[0]
            take = min(len(idx_c), per_cls)
            chosen.append(rng.choice(idx_c, size=take, replace=False))
        sel = np.concatenate(chosen)
        if len(sel) < max_samples:
            rem = np.setdiff1d(np.arange(len(y)), sel)
            extra = rng.choice(rem, size=min(len(rem), max_samples - len(sel)), replace=False)
            sel = np.concatenate([sel, extra])
        sel = rng.permutation(sel)
        X, y = X[sel], y[sel]

    return X, y


def run_q4(train_subset_n: int = 2500, val_subset_n: int = 1000):
    ensure_dirs()
    seed_everything(SEED)
    device = get_device()

    print("[Q4] Preparing loaders and extracting fixed representations...", flush=True)
    tr_loader, va_loader, te_loader = make_loaders(
        batch_size=256, augment_train=False, normalize=False, shuffle_train=False
    )

    latent_dim = 128
    q3_path = LOGS_DIR / "q3_results.json"
    if q3_path.exists():
        with open(q3_path) as f:
            latent_dim = int(json.load(f).get("q3a_selected_dim", 128))

    ae = ConvAutoencoder(latent_dim=latent_dim).to(device)
    dae_ckpt = LOGS_DIR / f"q3_dae_{latent_dim}.pt"
    if dae_ckpt.exists():
        ae.load_state_dict(torch.load(dae_ckpt, map_location=device))
        print(f"[Q4] Loaded DAE encoder checkpoint (latent_dim={latent_dim}).", flush=True)
    else:
        print("[Q4] Warning: DAE checkpoint not found; using randomly initialized encoder.", flush=True)

    X_tr_raw, y_tr = extract_stratified_subset(ae, tr_loader, device, max_samples=train_subset_n, seed=SEED)
    X_va_raw, y_va = extract_stratified_subset(ae, va_loader, device, max_samples=val_subset_n, seed=SEED)
    X_te_raw, y_te = extract_stratified_subset(ae, te_loader, device, max_samples=None, seed=SEED)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_va = scaler.transform(X_va_raw)
    X_te = scaler.transform(X_te_raw)

    # Q4(a): Sweep C across 5 orders of magnitude and 3 kernels
    c_values = [0.01, 0.1, 1.0, 10.0, 100.0]
    kernels = ["linear", "poly", "rbf"]
    sweep_records = []
    best_cfg = None
    best_val_acc = -1.0

    for kernel in kernels:
        for c_val in c_values:
            t0 = time.time()
            clf = SVC(C=c_val, kernel=kernel, degree=3, random_state=SEED)
            clf.fit(X_tr, y_tr)
            tr_acc = float(clf.score(X_tr, y_tr))
            va_acc = float(clf.score(X_va, y_va))
            sv_frac = float(len(clf.support_) / len(X_tr))
            rec = {
                "kernel": kernel,
                "C": c_val,
                "train_acc": tr_acc,
                "val_acc": va_acc,
                "sv_fraction": sv_frac,
            }
            sweep_records.append(rec)
            print(
                f"  [Q4a] kernel={kernel:6s} | C={c_val:6g} ({time.time() - t0:.1f}s) "
                f"| train={tr_acc:.3f} | val={va_acc:.3f} | sv_frac={sv_frac:.3f}",
                flush=True,
            )
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_cfg = (kernel, c_val, clf)

    best_kernel, best_c, best_svm = best_cfg
    test_acc = float(best_svm.score(X_te, y_te))
    te_preds = best_svm.predict(X_te)
    te_margins = np.abs(best_svm.decision_function(X_te))
    print(
        f"[Q4a] Selected kernel={best_kernel}, C={best_c} | val_acc={best_val_acc:.3f} | test_acc={test_acc:.3f}",
        flush=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for kernel in kernels:
        sub = [r for r in sweep_records if r["kernel"] == kernel]
        cs = [r["C"] for r in sub]
        axes[0].plot(cs, [r["val_acc"] for r in sub], marker="o", label=kernel)
        axes[1].plot(cs, [r["sv_fraction"] for r in sub], marker="s", label=kernel)
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xlabel("C")
    axes[1].set_xlabel("C")
    axes[0].set_ylabel("Validation Accuracy")
    axes[1].set_ylabel("Support Vector Fraction")
    axes[0].set_title("Q4(a): Val Accuracy vs. C")
    axes[1].set_title("Q4(a): SV Fraction vs. C")
    axes[0].legend()
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "q4a_svm_sweep.png", dpi=150)
    plt.close()

    # Q4(b): Difficult test class pairs & near-boundary examples
    print("[Q4b] Analyzing difficult test class pairs and boundary distances...", flush=True)
    cm = confusion_matrix(y_te, te_preds, labels=list(range(10)))
    pair_scores = []
    for i in range(10):
        for j in range(i + 1, 10):
            pair_err = int(cm[i, j] + cm[j, i])
            pair_scores.append((pair_err, i, j))
    pair_scores.sort(reverse=True)
    top_pairs = pair_scores[:3]

    difficult_pairs_info = []
    for err_cnt, c1, c2 in top_pairs:
        mask_pair_te = ((y_te == c1) & (te_preds == c2)) | ((y_te == c2) & (te_preds == c1))
        pair_indices = np.where(mask_pair_te)[0]
        if len(pair_indices) == 0:
            pair_indices = np.where((y_te == c1) | (y_te == c2))[0]
        margins_sub = (
            te_margins[pair_indices].min(axis=1) if te_margins.ndim == 2 else te_margins[pair_indices]
        )
        order = np.argsort(margins_sub)[:5]
        closest_idx = pair_indices[order].tolist()
        closest_scores = margins_sub[order].round(4).tolist()

        sv_labels = y_tr[best_svm.support_]
        sv_pair_count = int(np.sum((sv_labels == c1) | (sv_labels == c2)))
        difficult_pairs_info.append({
            "pair": [CIFAR10_CLASSES[c1], CIFAR10_CLASSES[c2]],
            "mutual_error_count": err_cnt,
            "pair_support_vectors_in_train": sv_pair_count,
            "closest_test_indices": closest_idx,
            "closest_test_margin_scores": closest_scores,
        })

    # Q4(c): Unsupervised K-Means clustering (k=10) without labels during fitting
    print("[Q4c] Fitting KMeans clustering without labels and evaluating on test set...", flush=True)
    km = KMeans(n_clusters=10, random_state=SEED, n_init=5)
    km.fit(X_tr)
    te_clusters = km.predict(X_te)

    test_ari = float(adjusted_rand_score(y_te, te_clusters))
    test_nmi = float(normalized_mutual_info_score(y_te, te_clusters))
    contingency = confusion_matrix(y_te, te_clusters, labels=list(range(10))).tolist()

    cont_arr = np.array(contingency)
    class_agreement = []
    for cls_idx in range(10):
        svm_acc_cls = float((te_preds[y_te == cls_idx] == cls_idx).mean())
        dom_cluster_frac = float(cont_arr[cls_idx].max() / max(cont_arr[cls_idx].sum(), 1))
        class_agreement.append({
            "class": CIFAR10_CLASSES[cls_idx],
            "svm_acc": svm_acc_cls,
            "dominant_cluster_fraction": dom_cluster_frac,
            "gap_svm_minus_cluster": svm_acc_cls - dom_cluster_frac,
        })
    class_agreement.sort(key=lambda d: d["gap_svm_minus_cluster"], reverse=True)

    results = {
        "representation": f"DAE_z{latent_dim}_standardized",
        "subset_sizes": {"train": len(X_tr), "val": len(X_va), "test": len(X_te)},
        "q4a_sweep": sweep_records,
        "q4a_selected": {
            "kernel": best_kernel,
            "C": best_c,
            "val_acc": best_val_acc,
            "test_acc": test_acc,
        },
        "q4b_difficult_pairs": difficult_pairs_info,
        "q4c_clustering": {
            "method": "KMeans(n_clusters=10)",
            "test_ari": test_ari,
            "test_nmi": test_nmi,
            "contingency_rows_true_class_cols_cluster": contingency,
            "largest_svm_vs_cluster_disagreements": class_agreement[:3],
        },
    }

    with open(LOGS_DIR / "q4_results.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    run_q4()