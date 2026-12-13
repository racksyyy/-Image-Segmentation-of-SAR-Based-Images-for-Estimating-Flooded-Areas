import os
import gc
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataset_v4 import FastFusedTensorDataset
from models_exp import EXPERIMENTS, build_experiment_model


# ------------------------------------------------------------------ #
# Reproducibility
# ------------------------------------------------------------------ #
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ #
# Loss: Focal Loss (identical to train_v4.py)
# ------------------------------------------------------------------ #
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


# ------------------------------------------------------------------ #
# Build model
# ------------------------------------------------------------------ #
def build_model(model_name, device):
    return build_experiment_model(model_name, in_channels=15).to(device)


# ------------------------------------------------------------------ #
# Train a single model (identical pipeline to train_v4.py)
# ------------------------------------------------------------------ #
def train_one_model(
    model_name,
    train_loader,
    val_loader,
    num_epochs=50,
    patience=5,
    accum_steps=8,
    plot_dir="exp_loss_plots",
    skip_existing=True,
):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    os.makedirs(plot_dir, exist_ok=True)
    ckpt_path = f"{model_name}_best_weights.pth"

    if skip_existing and os.path.isfile(ckpt_path):
        print(f"[SKIP] Found existing weights: {ckpt_path}")
        return {
            "model_name": model_name,
            "best_val_loss": None,
            "train_losses": [],
            "val_losses": [],
            "ckpt": ckpt_path,
        }

    seed_everything(42)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    print(f"\n{'='*70}")
    print(f"=== TRAINING {model_name.upper()} ===")
    print(f"    effective_batch={train_loader.batch_size * accum_steps}")
    print(f"{'='*70}")

    model = build_model(model_name, device)
    criterion = FocalLoss(alpha=0.25, gamma=2.5).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    scaler = torch.amp.GradScaler("cuda")
    max_grad_norm = 1.0

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    epochs_no_improve = 0

    try:
        for epoch in range(num_epochs):
            # ---------------- TRAIN ----------------
            model.train()
            running_t_loss = 0.0
            n_train_steps = 0
            train_pbar = tqdm(train_loader, desc=f"[{model_name}] Ep {epoch+1:02d}/{num_epochs} Train", leave=False)
            optimizer.zero_grad(set_to_none=True)

            for step, (imgs, lbls) in enumerate(train_pbar):
                imgs = imgs.to(device, non_blocking=True)
                lbls = lbls.to(device, non_blocking=True)

                with torch.amp.autocast("cuda"):
                    out = model(imgs)
                    if isinstance(out, tuple):
                        out = out[0]
                    loss = criterion(out, lbls)
                    loss_for_backward = loss / accum_steps

                scaler.scale(loss_for_backward).backward()

                if (step + 1) % accum_steps == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                running_t_loss += loss.item()
                n_train_steps += 1
                train_pbar.set_postfix(loss=f"{loss.item():.4f}")
                del imgs, lbls, out, loss, loss_for_backward

            # flush remaining accumulated gradients
            if len(train_loader) % accum_steps != 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            avg_t_loss = running_t_loss / max(n_train_steps, 1)

            # ---------------- VALID ----------------
            model.eval()
            running_v_loss = 0.0
            n_val_steps = 0
            val_pbar = tqdm(val_loader, desc=f"[{model_name}] Ep {epoch+1:02d}/{num_epochs} Val  ", leave=False)

            with torch.inference_mode():
                for imgs, lbls in val_pbar:
                    imgs = imgs.to(device, non_blocking=True)
                    lbls = lbls.to(device, non_blocking=True)

                    with torch.amp.autocast("cuda"):
                        out = model(imgs)
                        if isinstance(out, tuple):
                            out = out[0]
                        v_loss = criterion(out, lbls)

                    running_v_loss += v_loss.item()
                    n_val_steps += 1
                    val_pbar.set_postfix(loss=f"{v_loss.item():.4f}")
                    del imgs, lbls, out, v_loss

            avg_v_loss = running_v_loss / max(n_val_steps, 1)
            train_losses.append(avg_t_loss)
            val_losses.append(avg_v_loss)

            lr = optimizer.param_groups[0]["lr"]
            print(f"[{model_name}] Epoch {epoch+1:02d}/{num_epochs} | LR: {lr:.1e} | T.Loss: {avg_t_loss:.4f} | V.Loss: {avg_v_loss:.4f}")

            scheduler.step(avg_v_loss)

            # ---------------- SAVE / EARLY STOP ----------------
            if avg_v_loss < best_val_loss:
                best_val_loss = avg_v_loss
                epochs_no_improve = 0
                torch.save(model.state_dict(), ckpt_path)
                print(f"    [*] Best {model_name} saved! (Val Loss: {best_val_loss:.4f})")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"\n[!] Early stopping {model_name} — no improvement for {patience} epochs.")
                    break

    finally:
        if train_losses:
            plt.figure(figsize=(10, 5))
            plt.plot(train_losses, label="Train Loss", color="blue", linewidth=2)
            plt.plot(val_losses, label="Val Loss", color="orange", linewidth=2)
            plt.xlabel("Epochs")
            plt.ylabel("Loss")
            plt.legend()
            plt.title(f"{model_name.upper()} Loss Convergence")
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.ylim(0.0, 0.5)
            plt.savefig(os.path.join(plot_dir, f"{model_name}_loss_plot.png"), dpi=300)
            plt.close("all")
            print(f"[+] {model_name} loss plot saved")

        del model, optimizer, scheduler, scaler, criterion
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "best_val_loss": best_val_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "ckpt": ckpt_path,
    }


# ------------------------------------------------------------------ #
# Main: Train Stage 1 + Stage 2 (exp00..exp14)
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    num_workers = 4 if os.name != "nt" else 2

    train_ds = FastFusedTensorDataset(
        "sen1floods11_fused_fast/train/images",
        "sen1floods11_fused_fast/train/labels",
    )
    val_ds = FastFusedTensorDataset(
        "sen1floods11_fused_fast/val/images",
        "sen1floods11_fused_fast/val/labels",
    )

    print(f"Loaded Train set: {len(train_ds)} tensors | Val set: {len(val_ds)} tensors")
    if len(train_ds) > 500:
        print("[WARN] Train folder has >500 files! Clean & rebuild sen1floods11_fused_fast via convert_to_tensors_v4.py first.")

    train_loader = DataLoader(
        train_ds, batch_size=2, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=2, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False
    )

    # Train exp00..exp14 first; after updating exp15 in models_exp.py, change [:15] to [:]
    models_to_train = list(EXPERIMENTS.keys())[:15]

    results = []
    for exp_name in models_to_train:
        res = train_one_model(
            model_name=exp_name,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=50,
            patience=5,
            accum_steps=8,
            skip_existing=True,
        )
        results.append(res)

    print("\n" + "=" * 75)
    print("=== TRAINING SUMMARY ===")
    print("=" * 75)
    for r in results:
        vloss = f"{r['best_val_loss']:.4f}" if r["best_val_loss"] is not None else "skipped (exists)"
        print(f"  {r['model_name']:<26} best_val_loss={vloss:<18} ckpt={r['ckpt']}")
    print("=" * 75)