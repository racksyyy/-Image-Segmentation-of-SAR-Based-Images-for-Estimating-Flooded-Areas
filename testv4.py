import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import torch
import rasterio
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from models_v3 import get_deeplabv3, BASNet, UNetPP
from dataset_v3 import FastFusedTensorDataset

# ==========================================
# 1. Helpers & Dataset for Bolivia
# ==========================================
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=0.25, gamma=2.5):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

class BoliviaDataset(Dataset):
    def __init__(self, base_dir="sen1floods11/v1.1"):
        self.s1_dir = os.path.join(base_dir, "data", "flood_events", "HandLabeled", "S1Hand")
        self.s2_dir = os.path.join(base_dir, "data", "flood_events", "HandLabeled", "S2Hand")
        self.lbl_dir = os.path.join(base_dir, "data", "flood_events", "HandLabeled", "LabelHand")
        
        self.items = []
        if os.path.exists(self.s1_dir):
            for img_name in os.listdir(self.s1_dir):
                if img_name.endswith("_S1Hand.tif") and "Bolivia" in img_name:
                    base_id = img_name.replace("_S1Hand.tif", "")
                    self.items.append({
                        "img_s1": os.path.join(self.s1_dir, img_name),
                        "img_s2": os.path.join(self.s2_dir, f"{base_id}_S2Hand.tif"),
                        "lbl": os.path.join(self.lbl_dir, f"{base_id}_LabelHand.tif")
                    })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        with rasterio.open(self.items[idx]["img_s1"]) as src:
            s1_img = src.read().astype(np.float32)
            s1_img = np.nan_to_num(s1_img, nan=0.0, posinf=0.0, neginf=0.0)
            c_min = s1_img.min(axis=(1, 2), keepdims=True)
            c_max = s1_img.max(axis=(1, 2), keepdims=True)
            diff = np.where((c_max - c_min) < 1e-8, 1e-8, c_max - c_min)
            s1_img = np.clip((s1_img - c_min) / diff, 0.0, 1.0)

        with rasterio.open(self.items[idx]["img_s2"]) as src:
            s2_img = src.read().astype(np.float32)
            s2_img = np.nan_to_num(s2_img, nan=0.0, posinf=0.0, neginf=0.0)
            s2_img = np.clip(s2_img / 10000.0, 0.0, 1.0)

        fused_img = np.concatenate((s1_img, s2_img), axis=0)

        with rasterio.open(self.items[idx]["lbl"]) as src:
            lbl = src.read(1).astype(np.float32)
            lbl = np.where(lbl == -1.0, 0.0, lbl)
            lbl = np.clip(lbl, 0.0, 1.0)
            lbl = np.expand_dims(lbl, axis=0)

        return torch.tensor(fused_img, dtype=torch.float32), torch.tensor(lbl, dtype=torch.float32)

def load_model(model_name, device):
    if model_name == "deeplabv3":
        model = get_deeplabv3(in_channels=15).to(device)
    elif model_name == "basnet":
        model = BASNet(in_channels=15).to(device)
    elif model_name == "unetpp":
        model = UNetPP(in_channels=15).to(device)
    
    ckpt = f"{model_name}_best_weights.pth"
    if os.path.isfile(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"    [+] Loaded weights: {ckpt}")
    else:
        print(f"    [!] Warning: Weights NOT found ({ckpt}).")
    
    model.eval()
    return model

@torch.inference_mode()
def evaluate(model, loader, device):
    criterion = FocalLoss().to(device)
    tp = fp = fn = tn = 0
    total_loss = 0.0
    valid_batches = 0
    
    for imgs, lbls in tqdm(loader, desc="    Running Inference", leave=False):
        imgs, lbls = imgs.to(device), lbls.to(device)
        
        with torch.amp.autocast("cuda"):
            out = model(imgs)
            if isinstance(out, tuple): out = out[0]
            
            # --- NAN FIX HERE ---
            out = torch.clamp(out, min=-20.0, max=20.0) 
            loss = criterion(out, lbls)
            
        if not torch.isnan(loss):
            total_loss += loss.item()
            valid_batches += 1
            
        preds = (torch.sigmoid(out.float()) > 0.5).float()
        
        tp += (preds * lbls).sum().item()
        fp += (preds * (1 - lbls)).sum().item()
        fn += ((1 - preds) * lbls).sum().item()
        tn += ((1 - preds) * (1 - lbls)).sum().item()

    eps = 1e-8
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    avg_loss = total_loss / max(valid_batches, 1)
    
    return {"IoU": iou, "Dice": dice, "Precision": precision, "Recall": recall, "F1": f1, "Acc": acc, "Loss": avg_loss}

# ==========================================
# 2. Main Execution
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ULTIMATE MODEL EVALUATION ON {device.type.upper()} ===\n")

    # 1. Prepare Datasets
    bolivia_ds = BoliviaDataset("sen1floods11/v1.1")
    bolivia_loader = DataLoader(bolivia_ds, batch_size=4, shuffle=False, num_workers=2)
    
    clean_test_ds = FastFusedTensorDataset(
        "sen1floods11_fused_fast/test/images",
        "sen1floods11_fused_fast/test/labels"
    )
    clean_test_loader = DataLoader(clean_test_ds, batch_size=8, shuffle=False, num_workers=2)

    print(f"Loaded {len(bolivia_ds)} Bolivia images.")
    print(f"Loaded {len(clean_test_ds)} Clean Held-Out Test images.\n")

    models_to_eval = ["deeplabv3", "basnet", "unetpp"]
    
    results_bolivia = {}
    results_clean = {}

    for name in models_to_eval:
        print(f"\n{'='*60}")
        print(f" EVALUATING {name.upper()}")
        print(f"{'='*60}")
        
        model = load_model(name, device)
        
        # --- Test 1: Bolivia ---
        print(f"  [Test 1] Unseen Geography (Bolivia)...")
        b_metrics = evaluate(model, bolivia_loader, device)
        results_bolivia[name] = b_metrics
        
        # --- Test 2: Clean Split ---
        print(f"  [Test 2] Clean Held-Out Split...")
        c_metrics = evaluate(model, clean_test_loader, device)
        results_clean[name] = c_metrics
        
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # ==========================================
    # 3. Print Final Results
    # ==========================================
    print("\n" + "="*85)
    print(" 🏆 FINAL RESULTS: UNSEEN GEOGRAPHY (BOLIVIA - 15 Images)")
    print("="*85)
    print(f"{'Model':<12} | {'IoU':<8} | {'Dice':<8} | {'Precision':<10} | {'Recall':<8} | {'Acc':<8} | {'Loss':<8}")
    print("-" * 85)
    for name in models_to_eval:
        m = results_bolivia[name]
        print(f"{name:<12} | {m['IoU']:.4f}   | {m['Dice']:.4f}   | {m['Precision']:.4f}     | {m['Recall']:.4f}   | {m['Acc']:.4f}   | {m['Loss']:.4f}")
    
    print("\n" + "="*85)
    print(" 🏆 FINAL RESULTS: CLEAN HELD-OUT SPLIT (90 Images)")
    print("="*85)
    print(f"{'Model':<12} | {'IoU':<8} | {'Dice':<8} | {'Precision':<10} | {'Recall':<8} | {'Acc':<8} | {'Loss':<8}")
    print("-" * 85)
    for name in models_to_eval:
        m = results_clean[name]
        print(f"{name:<12} | {m['IoU']:.4f}   | {m['Dice']:.4f}   | {m['Precision']:.4f}     | {m['Recall']:.4f}   | {m['Acc']:.4f}   | {m['Loss']:.4f}")
    print("="*85 + "\n")