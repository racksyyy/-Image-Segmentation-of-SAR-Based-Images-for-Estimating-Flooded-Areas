import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import random
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset_v4 import FastFusedTensorDataset
from models_v4 import get_deeplabv3, BASNet, UNetPP

# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
def load_model(model_name, weights_path, device):
    if model_name == "deeplabv3":
        model = get_deeplabv3(in_channels=15).to(device)
    elif model_name == "basnet":
        model = BASNet(in_channels=15).to(device)
    elif model_name == "unetpp":
        model = UNetPP(in_channels=15).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")
        
    if os.path.isfile(weights_path):
        state = torch.load(weights_path, map_location=device)
        model.load_state_dict(state)
        print(f"[+] Loaded {model_name} weights from {weights_path}")
    else:
        print(f"[warn] Weights not found at {weights_path}, using random init!")
        
    model.eval()
    return model

def get_prediction(model, imgs):
    with torch.inference_mode(), torch.amp.autocast("cuda"):
        out = model(imgs)
        if isinstance(out, tuple):
            out = out[0]
        # Convert logits to binary mask (0 or 1)
        preds = (torch.sigmoid(out.float()) > 0.5).float()
    return preds

def visualize_sample(imgs, lbls, preds_dict):
    """Creates a 1x5 plot for a single sample."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    # 1. Input Image (We take the first band, usually SAR VV or VH, to see the terrain)
    # Note: The fused dataset has 15 bands. We just take band 0 for visualization.
    img_np = imgs[0, 0].cpu().numpy()
    axes[0].imshow(img_np, cmap='gray')
    axes[0].set_title("Input Image (Band 0)")
    axes[0].axis('off')

    # 2, 3, 4. Model Predictions
    for i, (name, pred) in enumerate(preds_dict.items()):
        pred_np = pred[0, 0].cpu().numpy()
        axes[i+1].imshow(pred_np, cmap='Blues')
        axes[i+1].set_title(f"{name.upper()} Prediction")
        axes[i+1].axis('off')

    # 5. Ground Truth
    lbl_np = lbls[0, 0].cpu().numpy()
    axes[4].imshow(lbl_np, cmap='Blues')
    axes[4].set_title("Ground Truth (Label)")
    axes[4].axis('off')

    plt.tight_layout()
    return fig

# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running visualization on {device.type.upper()}...")

    # 1. Load Data
    test_images_dir = "sen1floods11_fused_fast/test/images"
    test_labels_dir = "sen1floods11_fused_fast/test/labels"
    ds = FastFusedTensorDataset(test_images_dir, test_labels_dir)

    # 2. Randomly select 10 indices from the test set
    num_samples = min(10, len(ds))
    indices = random.sample(range(len(ds)), num_samples)
    subset = Subset(ds, indices)
    loader = DataLoader(subset, batch_size=1, shuffle=False)

    # 3. Load Models
    models = {
        "deeplabv3": load_model("deeplabv3", "deeplabv3_best_weights.pth", device),
        "basnet": load_model("basnet", "basnet_best_weights.pth", device),
        "unetpp": load_model("unetpp", "unetpp_best_weights.pth", device)
    }

    # 4. Generate plots
    print(f"\nGenerating visualizations for {num_samples} random samples...")
    
    # Create an output directory for the images
    os.makedirs("test_visualizations", exist_ok=True)

    with torch.no_grad():
        for i, (imgs, lbls) in enumerate(tqdm(loader, desc="Visualizing")):
            imgs = imgs.to(device)
            lbls = lbls.to(device)

            preds_dict = {}
            for name, model in models.items():
                preds_dict[name] = get_prediction(model, imgs)

            # Create the plot
            fig = visualize_sample(imgs, lbls, preds_dict)
            
            # Save it
            save_path = f"test_visualizations/sample_{i+1:02d}.png"
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

    print(f"\n[+] Success! All {num_samples} visualizations have been saved to the 'test_visualizations' folder.")
    print("    You can open 'sample_01.png', etc., to see the side-by-side comparisons.")

if __name__ == "__main__":
    main()