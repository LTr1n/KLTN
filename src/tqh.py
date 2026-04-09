import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

model_path = "models/decision_tree.joblib"
dt_model = joblib.load(model_path)

data_path = "/Users/macbook/Downloads/Khoá luận/data/processed/austin_waste_clean.csv"
df = pd.read_csv(data_path)

feature_cols = [
    "khối lượng (tấn)",
    "điểm đổ rác",
    "giờ thu gom",
    "ngày trong tuần thu gom",
    "buổi trong ngày thu gom"
]

df_shuffled = df.sample(frac=1, random_state=42)

tong_so = len(df_shuffled)
so_test = int(tong_so * 0.2)

df_test = df_shuffled.iloc[:so_test]
df_train = df_shuffled.iloc[so_test:]

X_test = df_test[feature_cols]
y_true = df_test["Loại rác thải"]

y_pred = dt_model.predict(X_test)

label_names = [
    "rác thải khác",
    "rác tái chế",
    "rác hữu cơ",
    "rác cồng kềnh"
]

# ma trậ nhầm lẫn
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,6))
plt.imshow(cm, cmap="Blues")
plt.xticks(np.arange(len(label_names)), label_names, rotation=30)
plt.yticks(np.arange(len(label_names)), label_names)
plt.xlabel("Dự đoán")
plt.ylabel("Thực tế")
plt.title("Ma trận nhầm lẫn")

for i in range(len(label_names)):
    for j in range(len(label_names)):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.show()

# ngày trong tuần
pivot_day = pd.crosstab(
    df_test["ngày trong tuần thu gom"],
    df_test["Loại rác thải"]
)

plt.figure(figsize=(8,5))
for i in range(len(label_names)):
    if i in pivot_day.columns:
        plt.plot(
            pivot_day.index,
            pivot_day[i],
            marker='o',
            label=label_names[i]
        )

plt.xlabel("Ngày trong tuần")
plt.ylabel("Số lượng")
plt.title("Thu gom theo ngày")
plt.legend()
plt.tight_layout()
plt.show()

# so sánh nhãn
true_counts = y_true.value_counts().sort_index()
pred_counts = pd.Series(y_pred).value_counts().sort_index()

x = np.arange(len(label_names))
bar_width = 0.35

plt.figure(figsize=(8,5))
plt.bar(x - bar_width/2, true_counts, bar_width, label="Thực tế")
plt.bar(x + bar_width/2, pred_counts, bar_width, label="Dự đoán")

plt.xticks(x, label_names, rotation=30)
plt.ylabel("Số lượng")
plt.title("So sánh nhãn")
plt.legend()
plt.tight_layout()
plt.show()

# giờ thu gom
plt.figure(figsize=(8,5))

for i in sorted(df_test["Loại rác thải"].unique()):
    subset = df_test[df_test["Loại rác thải"] == i]

    plt.hist(
        subset["giờ thu gom"],
        bins=20,
        alpha=0.5,
        label=label_names[i]
    )

plt.xlabel("Giờ thu gom")
plt.ylabel("Số lượng")
plt.title("Phân bố giờ thu gom")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()