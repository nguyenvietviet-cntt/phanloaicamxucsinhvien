import pandas as pd
import matplotlib.pyplot as plt

# ===== Đọc dữ liệu =====
train = pd.read_csv("train.csv")[["sentence", "sentiment"]]
val = pd.read_csv("val.csv")[["sentence", "sentiment"]]
test = pd.read_csv("test.csv")[["sentence", "sentiment"]]

# ===== Hàm thống kê phân phối =====
def label_distribution(df, name):
    counts = df["sentiment"].value_counts().sort_index()
    percents = round((counts / len(df)) * 100, 2)
    result = pd.DataFrame({
        f"{name} - Số lượng": counts,
        f"{name} - Tỷ lệ (%)": percents
    })
    return result

# ===== Gom tất cả vào một bảng =====
dist_all = pd.concat([
    label_distribution(train, "Train"),
    label_distribution(val, "Validation"),
    label_distribution(test, "Test")
], axis=1)

print("📊 Bảng so sánh phân phối nhãn (Train / Validation / Test):")
print(dist_all)
