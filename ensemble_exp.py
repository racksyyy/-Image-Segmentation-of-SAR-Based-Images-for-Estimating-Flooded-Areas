import os
import gc
import copy
import csv
import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from thop import profile, clever_format

from dataset_v4 import FastFusedTensorDataset
from models_exp import build_experiment_model
from final_exp import WeaklyLabeledDataset


# ==========================================
# 1. Configure Your 4 Metric-Diverse Specialists
# ==========================================
ENSEMBLE_MODELS = [
    ("exp10_unetpp_ema",      "Precision & Accuracy Specialist"),
    ("exp09_unetpp_gct",      "Recall & Area-MAE Specialist"),
    ("exp05_unetpp_coordatt", "Combined IoU Specialist"),
    ("exp11_unetpp_aspp",     "Multi-Scale / Clean IoU Specialist"),
]


def load_specialist(model_name, device):
    model = build_experiment_model(model_name, in_channels=15).to(device)
    ckpt = f"{model_name}_best_weights.pth"
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return model


def profile_ensemble(models, device, img_size=512):
    total_flops, total_params = 0.0, 0.0
    dummy = torch.randn(1, 15, img_size, img_size, device=device)
    with torch.inference_mode():
        for m in models:
            m_copy = copy.deepcopy(m).to(device).eval()
            macs, params = profile(m_copy, inputs=(dummy,), verbose=False)
            total_flops += macs * 2
            total_params += params
            del m_copy
    del dummy
    torch.cuda.empty_cache()
    return clever_format([total_flops, total_params], "%.3f")


# ==========================================
# 2. Leak-Free Weight Optimization on Validation Set (89 images)
# ==========================================
@torch.inference_mode()
def optimize_weights_on_val(models, val_loader, device, step=0.05, min_w=0.05):
    print("\nCaching Validation probability maps for weight optimization...")
    probs_per_model = [[] for _ in models]
    val_lbls = []

    for imgs, lbls in tqdm(val_loader, desc="Val Inference", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        val_lbls.append(lbls.bool().cpu())
        with torch.amp.autocast("cuda"):
            for idx, m in enumerate(models):
                out = m(imgs)
                if isinstance(out, tuple):
                    out = out[0]
                probs_per_model[idx].append(torch.sigmoid(out.float()).half().cpu())
        del imgs, lbls

    # Stack onto GPU (~210 MB total for 4 models x 89 val chips in fp16)
    P = torch.stack([torch.cat(p, dim=0) for p in probs_per_model], dim=0).to(device)  # (M, N, 1, H, W)
    Y = torch.cat(val_lbls, dim=0).to(device)                                          # (N, 1, H, W)
    not_Y = ~Y

    # Print individual validation IoUs + Equal-Weight baseline
    print("\n--- Validation Set Check (89 images) ---")
    for idx, (name, role) in enumerate(ENSEMBLE_MODELS):
        pred = P[idx] > 0.5
        tp = (pred & Y).sum().item()
        fp = (pred & not_Y).sum().item()
        fn = ((~pred) & Y).sum().item()
        print(f"  {name:<24} ({role:<34}) | Val IoU: {tp / (tp + fp + fn + 1e-8):.4f}")

    eq_w = torch.full((len(models),), 1.0 / len(models), device=device, dtype=torch.float16)
    eq_pred = (P * eq_w.view(-1, 1, 1, 1, 1)).sum(dim=0) > 0.5
    tp = (eq_pred & Y).sum().item()
    fp = (eq_pred & not_Y).sum().item()
    fn = ((~eq_pred) & Y).sum().item()
    eq_iou = tp / (tp + fp + fn + 1e-8)
    print(f"  {'Equal-Weight Ensemble':<24} (weights={[round(1/len(models), 2)]*len(models)})       | Val IoU: {eq_iou:.4f}")

    # Simplex grid search (all weights >= min_w, sum == 1.0)
    units = int(round(1.0 / step))
    min_u = int(round(min_w / step))
    best_iou = -1.0
    best_w = [1.0 / len(models)] * len(models)

    candidates = []
    for a in range(min_u, units - 3 * min_u + 1):
        for b in range(min_u, units - a - 2 * min_u + 1):
            for c in range(min_u, units - a - b - min_u + 1):
                d = units - a - b - c
                if d >= min_u:
                    candidates.append((a * step, b * step, c * step, d * step))

    for w in tqdm(candidates, desc="Grid Search Weights", leave=False):
        wt = torch.tensor(w, device=device, dtype=torch.float16).view(-1, 1, 1, 1, 1)
        pred = (P * wt).sum(dim=0) > 0.5
        tp = (pred & Y).sum().item()
        fp = (pred & not_Y).sum().item()
        fn = ((~pred) & Y).sum().item()
        iou = tp / (tp + fp + fn + 1e-8)
        if iou > best_iou:
            best_iou = iou
            best_w = [round(x, 3) for x in w]

    print(f"  {'OPTIMAL WEIGHTED ENS':<24} (weights={best_w})         | Val IoU: {best_iou:.4f}")

    del P, Y, not_Y, probs_per_model, val_lbls
    gc.collect()
    torch.cuda.empty_cache()
    return best_w, eq_iou, best_iou


# ==========================================
# 3. Ensemble Evaluation (Clean Test + Weakly Labeled)
# ==========================================
@torch.inference_mode()
def evaluate_ensemble_loader(models, weights, loader, loader_name, device, compute_area_err=False):
    tp = fp = fn = tn = 0.0
    area_abs_errs = []

    for i, (imgs, lbls) in enumerate(tqdm(loader, desc=f"Ensemble Eval: {loader_name}", leave=False)):
        imgs = imgs.to(device, non_blocking=True)
        lbls = lbls.to(device, non_blocking=True).float()

        ens_prob = torch.zeros_like(lbls, dtype=torch.float32)
        with torch.amp.autocast("cuda"):
            for m, w in zip(models, weights):
                out = m(imgs)
                if isinstance(out, tuple):
                    out = out[0]
                ens_prob += w * torch.sigmoid(out.float())

        preds = (ens_prob > 0.5).float()
        tp += (preds * lbls).sum().item()
        fp += (preds * (1 - lbls)).sum().item()
        fn += ((1 - preds) * lbls).sum().item()
        tn += ((1 - preds) * (1 - lbls)).sum().item()

        if compute_area_err:
            pred_km2 = preds.sum(dim=(1, 2, 3)) * 1e-4
            true_km2 = lbls.sum(dim=(1, 2, 3)) * 1e-4
            area_abs_errs.extend(torch.abs(pred_km2 - true_km2).cpu().tolist())

        del imgs, lbls, ens_prob, preds
        if i % 100 == 0:
            torch.cuda.empty_cache()

    eps = 1e-8
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)

    return {
        "IoU": iou, "Dice": dice, "Precision": prec,
        "Recall": rec, "F1": f1, "Accuracy": acc,
        "Area_MAE_km2": float(np.mean(area_abs_errs)) if area_abs_errs else 0.0,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def merge_counts(m1, m2):
    tp, fp, fn, tn = m1["TP"] + m2["TP"], m1["FP"] + m2["FP"], m1["FN"] + m2["FN"], m1["TN"] + m2["TN"]
    eps = 1e-8
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "IoU": iou, "Dice": dice, "Precision": prec,
        "Recall": rec, "F1": f1, "Accuracy": acc,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


# ==========================================
# 4. Visualizations (Confusion Matrices + Sample Grids)
# ==========================================
def plot_cm(metrics, save_path, title):
    cm = np.array([[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]])
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues",
        xticklabels=["Predicted Non-Water", "Predicted Water"],
        yticklabels=["Actual Non-Water", "Actual Water"],
    )
    plt.title(title)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close("all")


@torch.inference_mode()
def save_ensemble_samples(models, weights, loader, device, save_dir, max_count=7):
    count = 0
    for imgs, lbls in loader:
        if count >= max_count:
            break
        imgs, lbls = imgs.to(device), lbls.to(device)
        ens_prob = torch.zeros_like(lbls, dtype=torch.float32)
        with torch.amp.autocast("cuda"):
            for m, w in zip(models, weights):
                out = m(imgs)
                if isinstance(out, tuple):
                    out = out[0]
                ens_prob += w * torch.sigmoid(out.float())
        preds = (ens_prob > 0.5).float()

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(imgs[0, 0].cpu().numpy(), cmap="gray")
        axes[0].set_title("Sentinel-1 (SAR VV)"); axes[0].axis("off")

        s2_fcc = np.transpose(imgs[0, [10, 5, 4]].cpu().numpy(), (1, 2, 0))
        s2_fcc = (s2_fcc - s2_fcc.min()) / (s2_fcc.max() - s2_fcc.min() + 1e-8)
        axes[1].imshow(s2_fcc)
        axes[1].set_title("Sentinel-2 (False Color)"); axes[1].axis("off")

        axes[2].imshow(preds[0, 0].cpu().numpy(), cmap="Blues")
        axes[2].set_title("Weighted Ensemble Prediction"); axes[2].axis("off")

        axes[3].imshow(lbls[0, 0].cpu().numpy(), cmap="Blues")
        axes[3].set_title("Ground Truth"); axes[3].axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"ensemble_test_sample_{count+1}.png"), dpi=150, bbox_inches="tight")
        plt.close("all")
        count += 1


# ==========================================
# 5. Main Execution
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = "ensemble_visualizations"
    os.makedirs(save_dir, exist_ok=True)

    print(f"Loading 4 Specialist Models onto {device.type.upper()}...")
    models = [load_specialist(name, device) for name, _ in ENSEMBLE_MODELS]
    gflops, params = profile_ensemble(models, device, img_size=512)
    print(f"[+] Total Ensemble Compute (@512x512): GFLOPS = {gflops} | Params = {params}")

    val_ds = FastFusedTensorDataset("sen1floods11_fused_fast/val/images", "sen1floods11_fused_fast/val/labels")
    test_ds = FastFusedTensorDataset("sen1floods11_fused_fast/test/images", "sen1floods11_fused_fast/test/labels")
    weak_ds = WeaklyLabeledDataset("sen1floods11/v1.1")

    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=2, shuffle=False)
    weak_loader = DataLoader(weak_ds, batch_size=2, shuffle=False)

    # 1. Optimize weights strictly on Validation set
    best_weights, eq_val_iou, opt_val_iou = optimize_weights_on_val(models, val_loader, device)

    # 2. Evaluate on Clean Test + Combined (Test + Weak)
    clean_m = evaluate_ensemble_loader(models, best_weights, test_loader, "Clean Test Set", device, compute_area_err=True)
    weak_m = evaluate_ensemble_loader(models, best_weights, weak_loader, "Weakly Labeled Set", device, compute_area_err=False)
    comb_m = merge_counts(clean_m, weak_m)

    print("\n" + "=" * 90)
    print("WEIGHTED METRIC-DIVERSE ENSEMBLE RESULTS")
    print("=" * 90)
    for (name, role), w in zip(ENSEMBLE_MODELS, best_weights):
        print(f"  Weight {w:.2f} -> {name:<24} ({role})")
    print("-" * 90)
    print(f"Compute      : GFLOPS @512 = {gflops} | Params = {params}")
    print(f"[CLEAN TEST] : IoU: {clean_m['IoU']:.4f} | Dice/F1: {clean_m['Dice']:.4f} | Prec: {clean_m['Precision']:.4f} | Rec: {clean_m['Recall']:.4f} | Acc: {clean_m['Accuracy']:.4f} | Area MAE: {clean_m['Area_MAE_km2']:.4f} km2")
    print(f"[COMBINED]   : IoU: {comb_m['IoU']:.4f} | Dice/F1: {comb_m['Dice']:.4f} | Prec: {comb_m['Precision']:.4f} | Rec: {comb_m['Recall']:.4f} | Acc: {comb_m['Accuracy']:.4f}")
    print("=" * 90)

    # 3. Save Confusion Matrices, Samples & CSV
    plot_cm(clean_m, os.path.join(save_dir, "ensemble_clean_test_cm.png"), "Weighted Ensemble - Clean Test Confusion Matrix")
    plot_cm(comb_m, os.path.join(save_dir, "ensemble_combined_cm.png"), "Weighted Ensemble - Combined Confusion Matrix")

    random.seed(42)
    viz_test_loader = DataLoader(Subset(test_ds, random.sample(range(len(test_ds)), min(7, len(test_ds)))), batch_size=1, shuffle=False)
    save_ensemble_samples(models, best_weights, viz_test_loader, device, save_dir, max_count=7)

    row = {
        "Model": "weighted_specialist_ensemble",
        "Weights": str(best_weights),
        "GFLOPS_512": gflops,
        "Params": params,
        "Clean_IoU": round(clean_m["IoU"], 4),
        "Clean_Dice": round(clean_m["Dice"], 4),
        "Clean_Precision": round(clean_m["Precision"], 4),
        "Clean_Recall": round(clean_m["Recall"], 4),
        "Clean_Accuracy": round(clean_m["Accuracy"], 4),
        "Clean_Area_MAE_km2": round(clean_m["Area_MAE_km2"], 4),
        "Combined_IoU": round(comb_m["IoU"], 4),
        "Combined_Dice": round(comb_m["Dice"], 4),
        "Combined_Precision": round(comb_m["Precision"], 4),
        "Combined_Recall": round(comb_m["Recall"], 4),
        "Combined_Accuracy": round(comb_m["Accuracy"], 4),
    }
    with open("ensemble_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    print(f"[+] Saved ensemble_results.csv and visuals in {save_dir}/")


if __name__ == "__main__":
    main()