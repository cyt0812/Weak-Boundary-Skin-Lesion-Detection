"""
将 ISIC 2017 Task 3 官方标签 CSV 转换为项目统一格式。

输入（官方）：
  image_id, melanoma, seborrheic_keratosis
  ISIC_0000000, 0.0, 0.0   -> NV (benign nevus)
  ISIC_0000002, 1.0, 0.0   -> MEL (melanoma)
  ISIC_0012086, 0.0, 1.0   -> BKL (seborrheic keratosis)

输出（统一格式，与 ISIC 2018 一致）：
  classification_labels.csv: image,label,disease
  train_cls.txt / val_cls.txt / test_cls.txt: 每行一个 image_id

类别映射：
  0 = MEL (melanoma)
  1 = NV  (benign nevus / nodiease)
  2 = BKL (seborrheic keratosis)
"""

import os
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "datasets", "ISIC2017")
SPLIT_DIR = os.path.join(DATA_ROOT, "splits")

CLASS_MAP = {
    (0.0, 0.0): (1, "NV"),   # benign nevus
    (1.0, 0.0): (0, "MEL"),  # melanoma
    (0.0, 1.0): (2, "BKL"),  # seborrheic keratosis
}

SOURCES = {
    "train": "ISIC-2017_Training_Part3_GroundTruth.csv",
    "val": "ISIC-2017_Validation_Part3_GroundTruth.csv",
    "test": "ISIC-2017_Test_v2_Part3_GroundTruth.csv",
}


def convert_split(csv_name, split_name):
    df = pd.read_csv(os.path.join(SPLIT_DIR, csv_name))
    rows = []
    for _, row in df.iterrows():
        key = (float(row["melanoma"]), float(row["seborrheic_keratosis"]))
        if key not in CLASS_MAP:
            raise ValueError(f"未知标签组合: {key} in {csv_name}")
        label, disease = CLASS_MAP[key]
        rows.append({
            "image": row["image_id"],
            "label": label,
            "disease": disease,
        })

    out_df = pd.DataFrame(rows)
    out_csv = os.path.join(SPLIT_DIR, f"classification_labels_{split_name}.csv")
    out_df.to_csv(out_csv, index=False, encoding="utf-8")

    split_txt = os.path.join(SPLIT_DIR, f"{split_name}_cls.txt")
    with open(split_txt, "w", encoding="utf-8") as f:
        for name in out_df["image"]:
            f.write(name + "\n")

    counts = out_df["disease"].value_counts().to_dict()
    print(f"{split_name}: {len(out_df)} images -> {out_csv} + {split_txt}")
    print(f"  Class distribution: {counts}")
    return out_df


def main():
    all_dfs = []
    for split_name, csv_name in SOURCES.items():
        df = convert_split(csv_name, split_name)
        all_dfs.append(df)

    # 合并为完整 labels.csv（dataset 初始化时会用 split_file 过滤）
    combined = pd.concat(all_dfs, ignore_index=True)
    combined_csv = os.path.join(SPLIT_DIR, "classification_labels.csv")
    combined.to_csv(combined_csv, index=False, encoding="utf-8")
    print(f"\nCombined labels: {len(combined)} images -> {combined_csv}")
    print(f"Overall class distribution: {combined['disease'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
