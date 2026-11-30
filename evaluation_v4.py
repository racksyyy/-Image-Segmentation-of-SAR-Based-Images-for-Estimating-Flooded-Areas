import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from thop import profile, clever_format

from dataset_v4 import FastFusedTensorDataset
from models_v4 import get_deeplabv3, BASNet, UNetPP


# ------------------------------------------------------------------ #
# Loss Function (for calculating Test Loss)
# ------------------------------------------------------------------ #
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


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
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
    """Calculates GFLOPs and Params using a dummy input."""
    dummy_input = torch.randn(1, 15, 256, 256).to(device)
    macs, params = profile(model, inputs=(dummy_input,), verbose=False)
    flops = macs * 2  # 1 MAC = 2 FLOPs
    flops_str, params_str = clever_format([flops, params], "%.3f")
    return flops_str, params_str


# ------------------------------------------------------------------ #
# Metric Calculation
# ------------------------------------------------------------------ #
@torch.inference_mode()
def evaluate_all_metrics(model, loader, device):
    criterion = FocalLoss().to(device)
    tp = fp = fn = tn = 0
    total_loss = 0.0
    
    for imgs, lbls in tqdm(loader, desc="Evaluating", leave=False):
        imgs, lbls = imgs.to(device), lbls.to(device).float()
        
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
        "Loss": avg_loss, "TP": int(tp), "FP": int(fp), 
        "FN": int(fn), "TN": int(tn)
    }


# ------------------------------------------------------------------ #
# Visualizations
# ------------------------------------------------------------------ #
def plot_confusion_matrix(metrics, model_name, save_dir):
    """Plots and saves a confusion matrix heatmap."""
    # Format: [[TN, FP], [FN, TP]]
    cm = np.array([
        [metrics['TN'], metrics['FP']],
        [metrics['FN'], metrics['TP']]
    ])
    
    plt.figure(figsize=(8, 6))
    # Use log scale for color because TN is usually vastly larger than TP in flood mapping
    sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', 
                xticklabels=['Predicted Non-Water (0)', 'Predicted Water (1)'],
                yticklabels=['Actual Non-Water (0)', 'Actual Water (1)'])
    
    plt.title(f"{model_name.upper()} - Confusion Matrix")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    save_path = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved Confusion Matrix to {save_path}")


def generate_visualizations(model, loader, device, model_name):
    """Generates 7 sample images for the report."""
    print(f"\nGenerating 7 sample visualizations for {model_name}...")
    model.eval()
    save_dir = "report_visualizations"
    os.makedirs(save_dir, exist_ok=True)
    
    count = 0
    for imgs, lbls in loader:
        if count >= 7: break
        imgs, lbls = imgs.to(device), lbls.to(device)
        
        with torch.inference_mode(), torch.amp.autocast("cuda"):
            out = model(imgs)
            if isinstance(out, tuple): out = out[0]
            preds = (torch.sigmoid(out.float()) > 0.5).float()
            
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # 1. Sentinel-1 (SAR) - VV Band (Channel 0)
        axes[0].imshow(imgs[0, 0].cpu().numpy(), cmap='gray')
        axes[0].set_title("Sentinel-1 (SAR VV)")
        axes[0].axis('off')
        
        # 2. Sentinel-2 (Optical) - False Color Composite (FCC)
        s2_fcc = imgs[0, [10, 5, 4]].cpu().numpy() # NIR, Red, Green
        s2_fcc = np.transpose(s2_fcc, (1, 2, 0))   
        s2_fcc = (s2_fcc - s2_fcc.min()) / (s2_fcc.max() - s2_fcc.min() + 1e-8) # Normalize
        
        axes[1].imshow(s2_fcc)
        axes[1].set_title("Sentinel-2 (False Color)")
        axes[1].axis('off')

        # 3. Prediction
        axes[2].imshow(preds[0, 0].cpu().numpy(), cmap='Blues')
        axes[2].set_title(f"{model_name.upper()} Prediction")
        axes[2].axis('off')
        
        # 4. Ground Truth
        axes[3].imshow(lbls[0, 0].cpu().numpy(), cmap='Blues')
        axes[3].set_title("Ground Truth")
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{model_name}_sample_{count+1}.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
        count += 1


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Evaluation on {device.type.upper()}...\n")

    save_dir = "report_visualizations"
    os.makedirs(save_dir, exist_ok=True)

    # Load Dataset
    test_ds = FastFusedTensorDataset(
        "sen1floods11_fused_fast/test/images",
        "sen1floods11_fused_fast/test/labels"
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    # Create a separate loader for 7 random visualizations
    indices = random.sample(range(len(test_ds)), 7)
    viz_loader = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False)

    models_to_eval = ["deeplabv3", "basnet", "unetpp"]
    results = {}

    for name in models_to_eval:
        print(f"\n{'='*50}\nPROCESSING {name.upper()}\n{'='*50}")
        
        # 1. Load Model
        model = load_model(name, device)
        
        # 2. Calculate FLOPs & Params
        print("Calculating GFLOPs and Parameters...")
        gflops, params = calculate_gflops(model, device)
        
        # 3. Evaluate on Test Set
        print("Evaluating metrics on Test Set...")
        metrics = evaluate_all_metrics(model, test_loader, device)
        results[name] = {"metrics": metrics, "gflops": gflops, "params": params}
        
        # 4. Print Results & Confusion Matrix
        print(f"\n--- {name.upper()} RESULTS ---")
        print(f"GFLOPS: {gflops} | Params: {params}")
        print(f"Loss: {metrics['Loss']:.4f}")
        print(f"IoU: {metrics['IoU']:.4f} | Dice: {metrics['Dice']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f}")
        print(f"F1 Score: {metrics['F1']:.4f} | Accuracy: {metrics['Accuracy']:.4f}")
        print("Confusion Matrix (Raw Counts):")
        print(f"  TN: {metrics['TN']:<10} FP: {metrics['FP']}")
        print(f"  FN: {metrics['FN']:<10} TP: {metrics['TP']}")
        
        # 5. Generate and Save Visualizations
        plot_confusion_matrix(metrics, name, save_dir)
        generate_visualizations(model, viz_loader, device, name)
        
        # Cleanup
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Final Summary Table
    print("\n" + "="*85)
    print("FINAL SUMMARY TABLE")
    print("="*85)
    print(f"{'Model':<12} | {'GFLOPS':<8} | {'Params':<10} | {'IoU':<6} | {'Dice':<6} | {'F1':<6} | {'Acc':<6}")
    print("-" * 85)
    for name, data in results.items():
        m = data["metrics"]
        print(f"{name:<12} | {data['gflops']:<8} | {data['params']:<10} | {m['IoU']:.4f} | {m['Dice']:.4f} | {m['F1']:.4f} | {m['Accuracy']:.4f}")
    print("="*85)
    print(f"[+] Evaluation complete! All plots and matrices saved in '{save_dir}' folder.")


if __name__ == "__main__":
    main()