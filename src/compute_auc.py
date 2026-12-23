"""
补算分类模型的 ROC-AUC（多分类 macro-average）。
对 ISIC 2018（7类）和 ISIC 2017（3类）的最终 baseline 模型各跑一次。
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from classification_dataset import SkinLesionClassificationDataset
from classification_model import SkinLesionClassifier


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 两个数据集的配置
CONFIGS = [
    {
        "name": "ISIC2018",
        "data_root": os.path.join(PROJECT_ROOT, "datasets", "ISIC2018", "classification"),
        "image_dir": os.path.join(PROJECT_ROOT, "datasets", "ISIC2018", "classification", "images", "ISIC2018_Task3_Training_Input"),
        "split_dir": os.path.join(PROJECT_ROOT, "datasets", "ISIC2018", "classification", "splits"),
        "label_csv": os.path.join(PROJECT_ROOT, "datasets", "ISIC2018", "classification", "splits", "classification_labels.csv"),
        "test_split": os.path.join(PROJECT_ROOT, "datasets", "ISIC2018", "classification", "splits", "test_cls.txt"),
        "model_path": os.path.join(PROJECT_ROOT, "outputs", "classification", "classification_rgb_best_macro_f1.pth"),
        "class_names": ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"],
        "num_classes": 7,
    },
    {
        "name": "ISIC2017",
        "data_root": os.path.join(PROJECT_ROOT, "datasets", "ISIC2017"),
        "image_dir": os.path.join(PROJECT_ROOT, "datasets", "ISIC2017", "images"),
        "split_dir": os.path.join(PROJECT_ROOT, "datasets", "ISIC2017", "splits"),
        "label_csv": os.path.join(PROJECT_ROOT, "datasets", "ISIC2017", "splits", "classification_labels.csv"),
        "test_split": os.path.join(PROJECT_ROOT, "datasets", "ISIC2017", "splits", "test_cls.txt"),
        "model_path": os.path.join(PROJECT_ROOT, "outputs", "classification", "isic2017_best.pth"),
        "class_names": ["MEL", "NV", "BKL"],
        "num_classes": 3,
    },
]


def run_auc(config):
    device = torch.device("cpu")
    print(f"\n{'='*60}")
    print(f"Computing AUC: {config['name']} ({config['num_classes']}-class)")
    print(f"{'='*60}")

    dataset = SkinLesionClassificationDataset(
        config["image_dir"], config["label_csv"], config["test_split"],
        image_size=(256, 256), augment=False, num_classes=config["num_classes"],
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

    checkpoint = torch.load(config["model_path"], map_location=device, weights_only=False)
    model = SkinLesionClassifier(num_classes=config["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    labels_all, probs_all = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader, start=1):
            logits = model(batch["image"].to(device))
            probs = F.softmax(logits, dim=1)
            labels_all.extend(batch["label"].numpy().tolist())
            probs_all.extend(probs.detach().cpu().numpy().tolist())
            if i % 50 == 0:
                print(f"  Batch [{i}/{len(loader)}]")

    y_true = np.asarray(labels_all)
    y_proba = np.asarray(probs_all)

    # Multi-class ROC-AUC (macro-average, one-vs-rest)
    try:
        macro_auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        print(f"\n  Macro ROC-AUC (OvR, macro): {macro_auc:.4f}")
    except ValueError as e:
        print(f"  Macro AUC computation failed: {e}")
        macro_auc = None

    # Per-class AUC
    per_class_auc = {}
    for i, name in enumerate(config["class_names"]):
        try:
            # Binary: this class vs rest
            binary_true = (y_true == i).astype(int)
            binary_proba = y_proba[:, i]
            auc = roc_auc_score(binary_true, binary_proba)
            per_class_auc[name] = auc
            print(f"  {name:6s} AUC: {auc:.4f}")
        except ValueError:
            per_class_auc[name] = None
            print(f"  {name:6s} AUC: N/A (single class in test)")

    # Save results
    out_dir = os.path.join(PROJECT_ROOT, "outputs", "classification", f"auc_{config['name'].lower()}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "auc_results.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Dataset: {config['name']} ({config['num_classes']}-class)\n")
        f.write(f"Model: {os.path.basename(config['model_path'])}\n")
        f.write(f"Test images: {len(dataset)}\n")
        f.write(f"\nMacro ROC-AUC (OvR, macro): {macro_auc:.4f}\n")
        f.write(f"\nPer-class AUC:\n")
        for name, auc in per_class_auc.items():
            f.write(f"  {name}: {auc:.4f}\n" if auc is not None else f"  {name}: N/A\n")
    print(f"\n  Results saved to: {out_path}")

    return macro_auc, per_class_auc


def main():
    results = {}
    for config in CONFIGS:
        macro_auc, per_class_auc = run_auc(config)
        results[config["name"]] = {"macro_auc": macro_auc, "per_class": per_class_auc}

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for name, r in results.items():
        print(f"  {name}: Macro AUC = {r['macro_auc']:.4f}")


if __name__ == "__main__":
    main()
