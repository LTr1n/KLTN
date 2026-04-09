import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Dọc model đã huấn luyện
dt_model = joblib.load("models/decision_tree.joblib")

# đọc dữ liệu
df = pd.read_csv("data/processed/austin_waste_clean.csv")
print("Kích thước dữ liệu:", df.shape)
df_sample = df.sample(n=15, random_state=42)

df_train = df_sample.iloc[:12]
df_test = df_sample.iloc[12:]

# TÁCH FEATURES VÀ LABEL
feature_cols = [
    "khối lượng (tấn)",
    "điểm đổ rác",
    "giờ thu gom",
    "ngày trong tuần thu gom",
    "buổi trong ngày thu gom"
]

X_train = df_train[feature_cols]
y_train = df_train["Loại rác thải"]

X_test = df_test[feature_cols]
y_test = df_test["Loại rác thải"]

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# dự đoán 
y_pred = dt_model.predict(X_test)

# đánh giá
acc = accuracy_score(y_test, y_pred)
print("Độ chính xác:", acc)