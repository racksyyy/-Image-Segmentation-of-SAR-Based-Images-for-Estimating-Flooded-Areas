import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import random
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm
from thop import profile, clever_format

# Import from your existing files
from dataset_v4 import FastFusedTensorDataset
from models_v4 import get_deeplabv3, BASNet, UNetPP

# ==========================================
# 1. On-the-Fly Weakly Labeled Dataset Loader
# ==========================================
class WeaklyLabeledDataset(Dataset):
    def __init__(self, base_dir="sen1floods11/v1.1"):
        self.s1_dir = os.path.join(base_dir, "data", "flood_events", "WeaklyLabeled", "S1Weak")
        self.s2_dir = os.path.join(base_dir, "data", "flood_events", "WeaklyLabeled", "S2Weak")
        self.lbl_dir = os.path.join(base_dir, "data", "flood_events", "WeaklyLabeled", "S1OtsuLabelWeak")
        
        self.items = []
        print(f"Scanning Weakly Labeled directories in: {base_dir} ...")
        if os.path.exists(self.s1_dir):
            lbl_lookup = {f.replace("_S1OtsuLabelWeak.tif", ""): f for f in os.listdir(self.lbl_dir) if f.endswith(".tif")}
            
            for img_name in os.listdir(self.s1_dir):
                if img_name.endswith("_S1Weak.tif"):
                    base_id = img_name.replace("_S1Weak.tif", "")
                    s2_name = f"{base_id}_S2Weak.tif"
                    s2_path = os.path.join(self.s2_dir, s2_name)
                    lbl_name = lbl_lookup.get(base_id)
                    
                    if lbl_name and os.path.exists(s2_path):
                        self.items.append({
                            "img_s1": os.path.join(self.s1_dir, img_name),
                            "img_s2": s2_path,
                            "lbl": os.path.join(self.lbl_dir, lbl_name)
                        })
        print(f"Found {len(self.items)} weakly-labeled 15-channel image pairs.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        s1_path = self.items[idx]["img_s1"]
        s2_path = self.items[idx]["img_s2"]
        lbl_path = self.items[idx]["lbl"]

        # 1. Load S1
        with rasterio.open(s1_path) as src:
            s1_img = src.read().astype(np.float32)
            s1_img = np.nan_to_num(s1_img, nan=0.0, posinf=0.0, neginf=0.0)
            c_min = s1_img.min(axis=(1, 2), keepdims=True)
            c_max = s1_img.max(axis=(1, 2), keepdims=True)
            diff = np.where((c_max - c_min) < 1e-8, 1e-8, c_max - c_min)
            s1_img = np.clip((s1_img - c_min) / diff, 0.0, 1.0)

        # 2. Load S2
        with rasterio.open(s2_path) as src:
            s2_img = src.read().astype(np.float32)
            s2_img = np.nan_to_num(s2_img, nan=0.0, posinf=0.0, neginf=0.0)
            s2_img = np.clip(s2_img / 10000.0, 0.0, 1.0)

        # 3. Fuse 15 Channels
        fused_img = np.concatenate((s1_img, s2_img), axis=0)

        # 4. Load Weak Label
        with rasterio.open(lbl_path) as src:
            lbl = src.read(1).astype(np.float32)
            lbl = np.where(lbl == -1.0, 0.0, lbl)
            lbl = np.clip(lbl, 0.0, 1.0)
            lbl = np.expand_dims(lbl, axis=0)

        return torch.tensor(fused_img, dtype=torch.float32), torch.tensor(lbl, dtype=torch.float32)


# ==========================================
# 2. Helpers & Loss
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.5):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

def load_model(model_name, device):
    if model_name == "deeplabv3":
        model = get_deeplabv3(in_channels=15).to(device)
    elif model_name == "basnet":
        model = BASNet(in_channels=15).to(device)
    elif model_name == "unetpp":
        model = UNetPP(in_channels=15).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    ckpt = f"{model_name}_best_weights.pth"
    if os.path.isfile(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"[+] Loaded weights: {ckpt}")
    else:
        print(f"[warn] Weights NOT found: {ckpt}. Metrics will be random!")
    
    model.eval()
    return model

def calculate_gflops(model, device):
    dummy_input = torch.randn(1, 15, 256, 256).to(device)
    macs, params = profile(model, inputs=(dummy_input,), verbose=False)
    flops = macs * 2
    return clever_format([flops, params], "%.3f")


# ==========================================
# 3. Combined Evaluation
# ==========================================
@torch.inference_mode()
def evaluate_combined_metrics(model, loaders, device):
    criterion = FocalLoss().to(device)
    tp = fp = fn = tn = 0
    total_loss = 0.0
    total_batches = 0
    
    for loader_name, loader in loaders.items():
        for i, (imgs, lbls) in enumerate(tqdm(loader, desc=f"Evaluating {loader_name}", leave=False)):
            imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True).float()
            
            with torch.amp.autocast("cuda"):
                out = model(imgs)
                if isinstance(out, tuple): out = out[0]
                loss = criterion(out, lbls)
                
            total_loss += loss.item()
            total_batches += 1
            
            preds = (torch.sigmoid(out.float()) > 0.5).float()
            tp += (preds * lbls).sum().item()
            fp += (preds * (1 - lbls)).sum().item()
            fn += ((1 - preds) * lbls).sum().item()
            tn += ((1 - preds) * (1 - lbls)).sum().item()

            # AGGRESSIVE MEMORY CLEANUP
            del imgs, lbls, out, preds, loss
            if i % 100 == 0:
                torch.cuda.empty_cache()

    eps = 1e-8
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    avg_loss = total_loss / (total_batches + eps)
    
    return {
        "IoU": iou, "Dice": dice, "Precision": precision, 
        "Recall": recall, "F1": f1, "Accuracy": acc, 
        "Loss": avg_loss, "TP": int(tp), "FP": int(fp), 
        "FN": int(fn), "TN": int(tn)
    }


# ==========================================
# 4. Visualizations
# ==========================================
def plot_confusion_matrix(metrics, model_name, save_dir):
    cm = np.array([[metrics['TN'], metrics['FP']], [metrics['FN'], metrics['TP']]])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', 
                xticklabels=['Predicted Non-Water', 'Predicted Water'],
                yticklabels=['Actual Non-Water', 'Actual Water'])
    
    plt.title(f"{model_name.upper()} - Combined Confusion Matrix")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    save_path = os.path.join(save_dir, f"{model_name}_combined_cm.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close('all') # Make sure matplotlib frees memory

def generate_visualizations(model, loader, device, model_name, save_dir, prefix, max_count):
    count = 0
    for imgs, lbls in loader:
        if count >= max_count: break
        imgs, lbls = imgs.to(device), lbls.to(device)
        
        with torch.inference_mode(), torch.amp.autocast("cuda"):
            out = model(imgs)
            if isinstance(out, tuple): out = out[0]
            preds = (torch.sigmoid(out.float()) > 0.5).float()
            
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        axes[0].imshow(imgs[0, 0].cpu().numpy(), cmap='gray')
        axes[0].set_title("Sentinel-1 (SAR VV)")
        axes[0].axis('off')
        
        s2_fcc = imgs[0, [10, 5, 4]].cpu().numpy()
        s2_fcc = np.transpose(s2_fcc, (1, 2, 0))   
        s2_fcc = (s2_fcc - s2_fcc.min()) / (s2_fcc.max() - s2_fcc.min() + 1e-8)
        axes[1].imshow(s2_fcc)
        axes[1].set_title("Sentinel-2 (False Color)")
        axes[1].axis('off')

        axes[2].imshow(preds[0, 0].cpu().numpy(), cmap='Blues')
        axes[2].set_title(f"{model_name.upper()} Prediction")
        axes[2].axis('off')
        
        axes[3].imshow(lbls[0, 0].cpu().numpy(), cmap='Blues')
        axes[3].set_title("Ground Truth")
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{model_name}_{prefix}_sample_{count+1}.png", dpi=150, bbox_inches='tight')
        plt.close('all')
        count += 1
        
        # AGGRESSIVE MEMORY CLEANUP
        del imgs, lbls, out, preds
        torch.cuda.empty_cache()


# ==========================================
# 5. Main Execution
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Combined Evaluation on {device.type.upper()} in LAPTOP-SAFE MODE...\n")

    save_dir = "combined_report_visualizations"
    os.makedirs(save_dir, exist_ok=True)

    # -------------------------------------------------------------
    # BATCH SIZE REDUCED TO 2 TO PREVENT VRAM OVERFLOW CRASHES
    # -------------------------------------------------------------
    test_ds = FastFusedTensorDataset("sen1floods11_fused_fast/test/images", "sen1floods11_fused_fast/test/labels")
    test_loader = DataLoader(test_ds, batch_size=2, shuffle=False)

    weak_ds = WeaklyLabeledDataset("sen1floods11/v1.1")
    weak_loader = DataLoader(weak_ds, batch_size=2, shuffle=False)

    random.seed(42)
    viz_test_loader = DataLoader(Subset(test_ds, random.sample(range(len(test_ds)), min(7, len(test_ds)))), batch_size=1, shuffle=False)
    viz_weak_loader = DataLoader(Subset(weak_ds, random.sample(range(len(weak_ds)), min(20, len(weak_ds)))), batch_size=1, shuffle=False)

    loaders_dict = {"Fast Test Set": test_loader, "Weakly Labeled Set": weak_loader}
    models_to_eval = ["deeplabv3", "basnet", "unetpp"]
    results = {}

    for name in models_to_eval:
        print(f"\n{'='*70}\nPROCESSING {name.upper()} (Combined Evaluation)\n{'='*70}")
        
        model = load_model(name, device)
        gflops, params = calculate_gflops(model, device)
        
        metrics = evaluate_combined_metrics(model, loaders_dict, device)
        results[name] = {"metrics": metrics, "gflops": gflops, "params": params}
        
        print(f"\n--- {name.upper()} COMBINED RESULTS ---")
        print(f"GFLOPS: {gflops} | Params: {params}")
        print(f"Loss: {metrics['Loss']:.4f}")
        print(f"IoU: {metrics['IoU']:.4f} | Dice: {metrics['Dice']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f}")
        print(f"F1 Score: {metrics['F1']:.4f} | Accuracy: {metrics['Accuracy']:.4f}")
        
        plot_confusion_matrix(metrics, name, save_dir)
        print("Generating visualizations...")
        generate_visualizations(model, viz_test_loader, device, name, save_dir, "test", 7)
        generate_visualizations(model, viz_weak_loader, device, name, save_dir, "weak", 20)
        
        # AGGRESSIVE MODEL CLEANUP
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "="*95)
    print("FINAL COMBINED SUMMARY TABLE (Test Set + Weakly Labeled Set)")
    print("="*95)
    print(f"{'Model':<12} | {'GFLOPS':<8} | {'Params':<8} | {'IoU':<8} | {'Dice':<8} | {'F1':<8} | {'Acc':<8}")
    print("-" * 95)
    for name, data in results.items():
        m = data["metrics"]
        print(f"{name:<12} | {data['gflops']:<8} | {data['params']:<8} | {m['IoU']:.4f}   | {m['Dice']:.4f}   | {m['F1']:.4f}   | {m['Accuracy']:.4f}")
    print("="*95)


if __name__ == "__main__":
    main()