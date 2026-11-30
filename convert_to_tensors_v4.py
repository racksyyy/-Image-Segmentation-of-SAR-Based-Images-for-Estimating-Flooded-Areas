import os
import torch
from tqdm import tqdm
from dataset_v4 import build_fused_splits, FusedSen12FloodsDataset

def process_and_save_fused(items, split_name, output_base):
    img_out_dir = os.path.join(output_base, split_name, "images")
    lbl_out_dir = os.path.join(output_base, split_name, "labels")
    os.makedirs(img_out_dir, exist_ok=True)
    os.makedirs(lbl_out_dir, exist_ok=True)

    dataset = FusedSen12FloodsDataset(items)
    print(f"Converting {split_name} split ({len(items)} files)...")

    for i in tqdm(range(len(dataset))):
        img_tensor, lbl_tensor = dataset[i]
        base_name = f"{split_name}_{i:04d}"
        torch.save(img_tensor, os.path.join(img_out_dir, f"{base_name}.pt"))
        torch.save(lbl_tensor, os.path.join(lbl_out_dir, f"{base_name}.pt"))

if __name__ == "__main__":
    print("--- Starting Dataset Conversion for Multi-Source Fused Data ---")
    train_items, val_items, test_items = build_fused_splits("sen1floods11/v1.1")
    output_dir = "sen1floods11_fused_fast"
    process_and_save_fused(train_items, "train", output_dir)
    process_and_save_fused(val_items, "val", output_dir)
    process_and_save_fused(test_items, "test", output_dir)
    print("[SUCCESS] Conversion complete for fused 15-channel data!")