import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# đọc dữ liệu đã làm sạch
df = pd.read_csv("/Users/macbook/Downloads/Khoá luận/data/processed/austin_waste_clean.csv")
print("kích thước dữ liệu:", df.shape)

# chia train / test
df_shuffled = df.sample(frac=1, random_state=42)

# tính số lượng test
tong_so = len(df_shuffled)
so_test = int(tong_so * 0.2)

# chia dữ liệu
df_test = df_shuffled.iloc[:so_test]
df_train = df_shuffled.iloc[so_test:]
X_train = df_train[[
    "khối lượng (tấn)",
    "điểm đổ rác",
    "giờ thu gom",
    "ngày trong tuần thu gom",
    "buổi trong ngày thu gom"
]]

y_train = df_train["Loại rác thải"]
X_test = df_test[[
    "khối lượng (tấn)",
    "điểm đổ rác",
    "giờ thu gom",
    "ngày trong tuần thu gom",
    "buổi trong ngày thu gom"
]]
y_test = df_test["Loại rác thải"]
print("trainning data:", X_train.shape)
print("testing data:", X_test.shape)

# huấn luyện Decision Tree
dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=12,
    min_samples_split=100,
    min_samples_leaf=30,
    random_state=42
)
dt_model.fit(X_train, y_train)

# dự đoán
y_pred = dt_model.predict(X_test)

# đánh giá mô hình
acc = accuracy_score(y_test, y_pred)
print("độ chính xác:", acc)
print("\nbáo cáo phân loại:")
print(classification_report(
    y_test,
    y_pred,
    target_names=[
        "rác thải khác","rác tái chế",
        "rác hữu cơ", "rác cồng kềnh"
    ]
))
print("\nma trận nhầm lẫn:")
print(confusion_matrix(y_test, y_pred))

# lưu model
joblib.dump(dt_model, "models/decision_tree.joblib")
print("đã lưu model")
