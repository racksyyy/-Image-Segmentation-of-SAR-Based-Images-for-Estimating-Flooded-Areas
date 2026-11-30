import torch
from torch.utils.data import DataLoader
from dataset_v3 import FastFusedTensorDataset
from test_v3 import load_model, evaluate_metrics
import torch.nn.functional as F

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Running Clean Test Split Evaluation on {device.type.upper()} ---")

    # This loads the 20% hand-labeled images you set aside during conversion
    test_ds = FastFusedTensorDataset(
        "sen1floods11_fused_fast/test/images",
        "sen1floods11_fused_fast/test/labels",
    )
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

    for name in ["deeplabv3", "basnet", "unetpp"]:
        print(f"\nEvaluating {name.upper()} on held-out test set...")
        model = load_model(name, device)
        
        # Using your original evaluate metrics function
        metrics = evaluate_metrics(model, test_loader, device)
        
        print(f"--> {name.upper()} | IoU: {metrics['IoU']:.4f} | Dice: {metrics['Dice']:.4f} | Acc: {metrics['Accuracy']:.4f}")
        
        del model
        torch.cuda.empty_cache()