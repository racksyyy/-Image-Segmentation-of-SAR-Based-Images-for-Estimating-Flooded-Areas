import os
import gc
import random
import rasterio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

# Import models from your existing models_v3.py
from models_v3 import get_deeplabv3, BASNet, UNetPP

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
# 2. Evaluation Helpers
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
        print(f"[!] Warning: Weights NOT found ({ckpt}). Model will produce random outputs.")
    
    model.eval()
    return model

@torch.inference_mode()
def evaluate_metrics(model, loader, device):
    criterion = FocalLoss().to(device)
    tp = fp = fn = tn = 0
    total_loss = 0.0
    
    for imgs, lbls in tqdm(loader, desc="Running Inference", leave=False):
        imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
        
        with torch.amp.autocast("cuda"):
            out = model(imgs)
            if isinstance(out, tuple): out = out[0]
            loss = criterion(out, lbls)
            
        total_loss += loss.item()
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
    avg_loss = total_loss / len(loader)
    
    return {
        "IoU": iou, "Dice": dice, "Precision": precision, 
        "Recall": recall, "F1": f1, "Accuracy": acc, 
        "Loss": avg_loss
    }

def generate_20_visualizations(model, loader, device, model_name):
    print(f"\nGenerating 20 sample visualizations for {model_name}...")
    save_dir = "weakly_labeled_visualizations"
    os.makedirs(save_dir, exist_ok=True)
    
    count = 0
    for imgs, lbls in loader:
        if count >= 20: break
        imgs, lbls = imgs.to(device), lbls.to(device)
        
        with torch.inference_mode(), torch.amp.autocast("cuda"):
            out = model(imgs)
            if isinstance(out, tuple): out = out[0]
            preds = (torch.sigmoid(out.float()) > 0.5).float()
            
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # 1. SAR (VV)
        axes[0].imshow(imgs[0, 0].cpu().numpy(), cmap='gray')
        axes[0].set_title("Sentinel-1 (SAR VV)")
        axes[0].axis('off')
        
        # 2. Optical (False Color)
        s2_fcc = imgs[0, [10, 5, 4]].cpu().numpy()
        s2_fcc = np.transpose(s2_fcc, (1, 2, 0))   
        s2_fcc = (s2_fcc - s2_fcc.min()) / (s2_fcc.max() - s2_fcc.min() + 1e-8) 
        axes[1].imshow(s2_fcc)
        axes[1].set_title("Sentinel-2 (False Color)")
        axes[1].axis('off')

        # 3. Prediction
        axes[2].imshow(preds[0, 0].cpu().numpy(), cmap='Blues')
        axes[2].set_title(f"{model_name.upper()} Prediction")
        axes[2].axis('off')
        
        # 4. Weak Ground Truth
        axes[3].imshow(lbls[0, 0].cpu().numpy(), cmap='Blues')
        axes[3].set_title("Weakly Labeled Ground Truth")
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{model_name}_sample_{count+1}.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
        count += 1

# ==========================================
# 3. Main Execution
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Running Large-Scale Evaluation on {device.type.upper()} ---")

    # Load massive dataset
    weak_ds = WeaklyLabeledDataset("sen1floods11/v1.1")
    
    # Loader for Metrics (Batch size 8 speeds up inference)
    test_loader = DataLoader(weak_ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    # Loader for 20 Random Visualizations
    random.seed(42)
    indices = random.sample(range(len(weak_ds)), 20)
    viz_loader = DataLoader(Subset(weak_ds, indices), batch_size=1, shuffle=False)

    models_to_eval = ["deeplabv3", "basnet", "unetpp"]
    results = {}

    for name in models_to_eval:
        print(f"\n{'='*60}\nEVALUATING {name.upper()} ON 4,385 WEAKLY LABELED IMAGES\n{'='*60}")
        
        model = load_model(name, device)
        
        # 1. Calculate Metrics
        metrics = evaluate_metrics(model, test_loader, device)
        results[name] = metrics
        
        print(f"\n--- {name.upper()} RESULTS ---")
        print(f"Loss: {metrics['Loss']:.4f}")
        print(f"IoU: {metrics['IoU']:.4f} | Dice: {metrics['Dice']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f}")
        print(f"F1 Score: {metrics['F1']:.4f} | Accuracy: {metrics['Accuracy']:.4f}")
        
        # 2. Save 20 Images
        generate_20_visualizations(model, viz_loader, device, name)
        
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Print Final Summary Table
    print("\n" + "="*85)
    print("FINAL LARGE-SCALE EVALUATION SUMMARY TABLE")
    print("="*85)
    print(f"{'Model':<12} | {'IoU':<8} | {'Dice':<8} | {'Precision':<10} | {'Recall':<8} | {'F1':<8} | {'Acc':<8}")
    print("-" * 85)
    for name, m in results.items():
        print(f"{name:<12} | {m['IoU']:.4f}   | {m['Dice']:.4f}   | {m['Precision']:.4f}     | {m['Recall']:.4f}   | {m['F1']:.4f}   | {m['Accuracy']:.4f}")
    print("="*85)
    print("[+] Evaluation complete! 20 output samples per model saved in 'weakly_labeled_visualizations'.")