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

        with rasterio.open(s1_path) as src:
            s1_img = src.read().astype(np.float32)
            s1_img = np.nan_to_num(s1_img, nan=0.0, posinf=0.0, neginf=0.0)
            c_min = s1_img.min(axis=(1, 2), keepdims=True)
            c_max = s1_img.max(axis=(1, 2), keepdims=True)
            diff = np.where((c_max - c_min) < 1e-8, 1e-8, c_max - c_min)
            s1_img = np.clip((s1_img - c_min) / diff, 0.0, 1.0)

        with rasterio.open(s2_path) as src:
            s2_img = src.read().astype(np.float32)
            s2_img = np.nan_to_num(s2_img, nan=0.0, posinf=0.0, neginf=0.0)
            s2_img = np.clip(s2_img / 10000.0, 0.0, 1.0)

        fused_img = np.concatenate((s1_img, s2_img), axis=0)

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
    
    weak_s1_dir = os.path.join(base_dir, "data", "flood_events", "WeaklyLabeled", "S1Weak")
    weak_s2_dir = os.path.join(base_dir, "data", "flood_events", "WeaklyLabeled", "S2Weak")
    weak_lbl_dir = os.path.join(base_dir, "data", "flood_events", "WeaklyLabeled", "S1OtsuLabelWeak")
    
    hand_items = []
    if os.path.exists(hand_s1_dir) and os.path.exists(hand_s2_dir):
        for img_name in os.listdir(hand_s1_dir):
            if img_name.endswith("_S1Hand.tif"):
                base_id = img_name.replace("_S1Hand.tif", "")
                s2_name = f"{base_id}_S2Hand.tif"
                if os.path.exists(os.path.join(hand_s2_dir, s2_name)):
                    hand_items.append({
                        "img_s1": os.path.join(hand_s1_dir, img_name),
                        "img_s2": os.path.join(hand_s2_dir, s2_name),
                        "lbl": os.path.join(hand_lbl_dir, f"{base_id}_LabelHand.tif")
                    })
    
    random.shuffle(hand_items)
    total_hand = len(hand_items)
    train_idx = int(total_hand * 0.60)
    val_idx = int(total_hand * 0.80)
    
    train_items = hand_items[:train_idx]
    val_items = hand_items[train_idx:val_idx]
    test_items = hand_items[val_idx:]

    weak_count = 0
    if os.path.exists(weak_s1_dir) and os.path.exists(weak_s2_dir) and os.path.exists(weak_lbl_dir):
        weak_lbl_lookup = {}
        for lbl_name in os.listdir(weak_lbl_dir):
            if lbl_name.endswith("_S1OtsuLabelWeak.tif"):
                key = lbl_name.replace("_S1OtsuLabelWeak.tif", "")
                weak_lbl_lookup[key] = os.path.join(weak_lbl_dir, lbl_name)

        for img_name in os.listdir(weak_s1_dir):
            if img_name.endswith("_S1Weak.tif"):
                base_id = img_name.replace("_S1Weak.tif", "")
                s2_name = f"{base_id}_S2Weak.tif"
                
                s2_path = os.path.join(weak_s2_dir, s2_name)
                lbl_path = weak_lbl_lookup.get(base_id)
                
                if lbl_path and os.path.exists(s2_path):
                    train_items.append({
                        "img_s1": os.path.join(weak_s1_dir, img_name),
                        "img_s2": s2_path,
                        "lbl": lbl_path
                    })
                    weak_count += 1
                    
    print(f"Hand-Labeled Split (60:20:20): Train={train_idx}, Val={val_idx - train_idx}, Test={total_hand - val_idx}")
    print(f"Added {weak_count} weakly-labeled images strictly to Train set.")
    return train_items, val_items, test_items