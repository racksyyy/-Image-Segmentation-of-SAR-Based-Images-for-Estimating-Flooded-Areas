import os
import torch
import rasterio
import numpy as np
from torch.utils.data import Dataset
import random

class FusedSen12FloodsDataset(Dataset):
    def __init__(self, file_items):
        self.items = file_items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        s1_path = self.items[idx]["img_s1"]
        s2_path = self.items[idx]["img_s2"]
        lbl_path = self.items[idx]["lbl"]

        # 1. Load Sentinel-1 (2 channels: VV, VH)
        with rasterio.open(s1_path) as src:
            s1_img = src.read().astype(np.float32)
            s1_img = np.nan_to_num(s1_img, nan=0.0, posinf=0.0, neginf=0.0)
            c_min = s1_img.min(axis=(1, 2), keepdims=True)
            c_max = s1_img.max(axis=(1, 2), keepdims=True)
            diff = np.where((c_max - c_min) < 1e-8, 1e-8, c_max - c_min)
            s1_img = np.clip((s1_img - c_min) / diff, 0.0, 1.0)

        # 2. Load Sentinel-2 (13 channels)
        with rasterio.open(s2_path) as src:
            s2_img = src.read().astype(np.float32)
            s2_img = np.nan_to_num(s2_img, nan=0.0, posinf=0.0, neginf=0.0)
            s2_img = np.clip(s2_img / 10000.0, 0.0, 1.0)

        # 3. Fuse Multi-Source Data (15 channels total)
        fused_img = np.concatenate((s1_img, s2_img), axis=0)

        # 4. Load Label
        with rasterio.open(lbl_path) as src:
            lbl = src.read(1).astype(np.float32)
            lbl = np.where(lbl == -1.0, 0.0, lbl)
            lbl = np.clip(lbl, 0.0, 1.0)
            lbl = np.expand_dims(lbl, axis=0)

        return torch.tensor(fused_img, dtype=torch.float32), torch.tensor(lbl, dtype=torch.float32)

class FastFusedTensorDataset(Dataset):
    def __init__(self, images_dir, labels_dir):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.file_names = sorted(f for f in os.listdir(images_dir) if f.endswith(".pt"))

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        fname = self.file_names[idx]
        img_tensor = torch.load(os.path.join(self.images_dir, fname), weights_only=True)
        lbl_tensor = torch.load(os.path.join(self.labels_dir, fname), weights_only=True)
        return img_tensor, lbl_tensor

def build_fused_splits(base_dir="sen1floods11/v1.1", seed=42):
    random.seed(seed)
    hand_s1_dir = os.path.join(base_dir, "data", "flood_events", "HandLabeled", "S1Hand")
    hand_s2_dir = os.path.join(base_dir, "data", "flood_events", "HandLabeled", "S2Hand")
    hand_lbl_dir = os.path.join(base_dir, "data", "flood_events", "HandLabeled", "LabelHand")
    
    items = []
    if os.path.exists(hand_s1_dir) and os.path.exists(hand_s2_dir):
        for img_name in os.listdir(hand_s1_dir):
            if img_name.endswith("_S1Hand.tif"):
                base_id = img_name.replace("_S1Hand.tif", "")
                s2_name = f"{base_id}_S2Hand.tif"
                if os.path.exists(os.path.join(hand_s2_dir, s2_name)):
                    items.append({
                        "img_s1": os.path.join(hand_s1_dir, img_name),
                        "img_s2": os.path.join(hand_s2_dir, s2_name),
                        "lbl": os.path.join(hand_lbl_dir, f"{base_id}_LabelHand.tif")
                    })
    
    random.shuffle(items)
    total = len(items)
    t_idx, v_idx = int(total * 0.60), int(total * 0.80)
    return items[:t_idx], items[t_idx:v_idx], items[v_idx:]