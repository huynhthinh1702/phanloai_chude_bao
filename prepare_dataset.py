import os
import pandas as pd

BASE_DIR = "data"  # thư mục gốc chứa các folder con
rows = []

for label in os.listdir(BASE_DIR):
    folder = os.path.join(BASE_DIR, label)
    if os.path.isdir(folder):
        for fname in os.listdir(folder):
            path = os.path.join(folder, fname)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                    if text:
                        rows.append({"text": text, "label": label})
            except Exception as e:
                print("Bỏ qua:", path, e)

df = pd.DataFrame(rows)
df.to_csv("D:/study/NewsClassification/data/train_merged.csv", index=False, encoding="utf-8")
print("Tổng số mẫu:", len(df))
print(df["label"].value_counts())
