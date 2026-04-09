import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.tree import plot_tree
import os

# cấu hình trang
st.set_page_config(
    page_title="MÔ HÌNH PHÂN TÍCH DỮ LIỆU - DỰ DOÁN CÁC LOẠI RÁC THẢI",
    layout="wide"
)
# tải model và đọc dữ liệu
model = joblib.load("models/decision_tree.joblib")
df = pd.read_csv("data/processed/austin_waste_clean.csv")

# Tiêu đề
st.title("♻️ MÔ HÌNH PHÂN TÍCH DỮ LIỆU - DỰ ĐOÁN CÁC LOẠI RÁC THẢI")

# Dashboard thống kê 
col1, col2, col3 = st.columns(3)
col1.metric("Tổng số dữ liệu", len(df))
col2.metric("Số trường dữ liệu", df.shape[1] - 1)
col3.metric("Số loại rác", df["Loại rác thải"].nunique())
st.divider()

st.markdown("""
<style>

/* ===== BUTTON THƯỜNG ===== */
.stButton > button {
    width: 100%;
    border-radius: 12px;
    height: 45px;
    font-size: 16px;
    font-weight: bold;
    background-color: #ffffff;
    color: #1e3c72;
    border: none;
    margin-bottom: 10px;
    transition: 0.3s;
}

.stButton > button:hover {
    background-color: #ffcc70;
    color: black;
    transform: scale(1.05);
}

/* ===== DOWNLOAD BUTTON ===== */
.stDownloadButton > button {
    width: 100%;
    border-radius: 12px;
    height: 45px;
    font-size: 16px;
    font-weight: bold;
    background-color: #ffffff;
    color: #1e3c72;
    border: none;
    transition: 0.3s;
}

.stDownloadButton > button:hover {
    background-color: #ffcc70;
    color: black;
    transform: scale(1.05);
}

/* ===== SIDEBAR NỀN ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e3c72, #2a5298);
}

</style>
""", unsafe_allow_html=True)

# sidebar
st.sidebar.markdown("""
<div style="text-align: center; margin-bottom: 20px;">
    <span style="
        font-size: 26px;
        font-weight: bold;
        background: linear-gradient(90deg, #ffcc70, #ff6f61);
        -webkit-background-clip: text;
        color: transparent;
    ">
        DANH MỤC
    </span>
</div>
""", unsafe_allow_html=True)

# Danh mục
if "menu" not in st.session_state:
    st.session_state.menu = "predict"

if st.sidebar.button("Dự Đoán Và Phân Loại"):
    st.session_state.menu = "predict"

if st.sidebar.button("Thông Tin Dữ Liệu"):
    st.session_state.menu = "dataset"

if st.sidebar.button("Trực Quan Hoá"):
    st.session_state.menu = "analysis"

if st.sidebar.button("Mô Hình Cây Quyết Định"):
    st.session_state.menu = "tree"

menu = st.session_state.menu

#trang dự đoán
if menu == "predict":

    st.header("Dự Đoán - Phân Loại Rác Thải")
    file_path = "prediction_history.csv"

    # lịch sử
    if os.path.exists(file_path):
        history_df = pd.read_csv(file_path)
    else:
        history_df = pd.DataFrame(columns=[
            "khối lượng (tấn)",
            "điểm đổ rác",
            "giờ thu gom",
            "ngày trong tuần",
            "buổi",
            "kết quả"
        ])

    # nhập liệu
    col1, col2 = st.columns(2)
    with col1:
        weight = st.number_input("Khối lượng (tấn)", min_value=0.0)
        dropoff = st.number_input("Điểm đổ rác (0-32)", 0, 32)
        hour = st.number_input("Giờ thu gom (1-24)", 1, 24)
    with col2:
        weekday = st.number_input("Ngày trong tuần (0-6)", 0, 6)
        period = st.number_input("Buổi (0-4)", 0, 4)

    # dự đoán
    if st.button("Dự đoán"):
        if weight <= 0:
            st.error("Khối lượng phải > 0")
        else:
            input_data = pd.DataFrame({
                "khối lượng (tấn)": [weight],
                "điểm đổ rác": [dropoff],
                "giờ thu gom": [hour],
                "ngày trong tuần thu gom": [weekday],
                "buổi trong ngày thu gom": [period]
            })

            prediction = model.predict(input_data)

            label_map = {
                0: "Rác thải khác",
                1: "Rác tái chế",
                2: "Rác hữu cơ",
                3: "Rác cồng kềnh"
            }

            result = label_map[prediction[0]]
            st.success(f"Kết quả: {result}")

            new_row = pd.DataFrame([{
                "khối lượng (tấn)": weight,
                "điểm đổ rác": dropoff,
                "giờ thu gom": hour,
                "ngày trong tuần": weekday,
                "buổi": period,
                "kết quả": result
            }])

            history_df = pd.concat([history_df, new_row], ignore_index=True)
            history_df.to_csv(file_path, index=False)

    # tải file csv
    st.divider()
    st.subheader("Dự Đoán Từ CSV")

    uploaded_file = st.file_uploader("Tải file CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        df.columns = df.columns.str.strip().str.lower()
        st.dataframe(df)

        if st.button("Dự đoán từ CSV"):
            cols = [
                "khối lượng (tấn)",
                "điểm đổ rác",
                "giờ thu gom",
                "ngày trong tuần thu gom",
                "buổi trong ngày thu gom"
            ]

            if not all(c in df.columns for c in cols):
                st.error("Thiếu cột!")
            else:
                preds = model.predict(df[cols])

                label_map = {
                    0: "Rác thải khác",
                    1: "Rác tái chế",
                    2: "Rác hữu cơ",
                    3: "Rác cồng kềnh"
                }

                df["Kết quả"] = [label_map[p] for p in preds]
                st.dataframe(df)

                csv = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download kết quả",
                    csv,
                    "prediction.csv",
                    "text/csv"
                )

    #Lịch sử dự đoán
    st.divider()
    st.subheader("Lịch Sử Dự Đoán")

    st.dataframe(history_df)

    col1, col2 = st.columns(2)

    with col1:
        csv = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV",
            csv,
            "history.csv",
            "text/csv"
        )

    with col2:
        if st.button("Xoá lịch sử"):
            history_df = history_df.iloc[0:0]
            history_df.to_csv(file_path, index=False)
            st.warning("Đã xoá lịch sử")
# Thống kê dữ liệu
elif menu == "dataset":
    st.header("Thông Tin Dữ Liệu")
    st.write("Kích thước dữ liệu:", df.shape)
    st.dataframe(df, use_container_width=True)

# Trực quan hoá mô hình
elif menu == "analysis":
    st.header("Trực Quan Hoá Mô Hình")

    feature_cols = [
        "khối lượng (tấn)",
        "điểm đổ rác",
        "giờ thu gom",
        "ngày trong tuần thu gom",
        "buổi trong ngày thu gom"
    ]

    label_names = [
        "rác thải khác",
        "rác tái chế",
        "rác hữu cơ",
        "rác cồng kềnh"
    ]

    df_shuffled = df.sample(frac=1, random_state=42)
    so_test = int(len(df_shuffled) * 0.2)

    df_test = df_shuffled.iloc[:so_test]

    X_test = df_test[feature_cols]
    y_true = df_test["Loại rác thải"]
    y_pred = model.predict(X_test)

# Ngày trong tuần
    st.subheader("Ngày thu gom theo từng loại rác")

    pivot_day = pd.crosstab(
        df_test["ngày trong tuần thu gom"],
        df_test["Loại rác thải"]
    )

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    for i in range(len(label_names)):
        if i in pivot_day.columns:
            ax1.plot(
                pivot_day.index,
                pivot_day[i],
                marker='o',
                label=label_names[i]
            )

    ax1.set_xlabel("Ngày trong tuần")
    ax1.set_ylabel("Số lượng")
    ax1.legend()

    st.pyplot(fig1)

# so sánh nhãn
    st.subheader("So sánh phân bố nhãn")

    true_counts = y_true.value_counts().sort_index()
    pred_counts = pd.Series(y_pred).value_counts().sort_index()

    x = np.arange(len(label_names))
    bar_width = 0.35

    fig2, ax2 = plt.subplots(figsize=(8, 5))

    ax2.bar(x - bar_width/2, true_counts, bar_width, label="Thực tế")
    ax2.bar(x + bar_width/2, pred_counts, bar_width, label="Dự đoán")

    ax2.set_xticks(x)
    ax2.set_xticklabels(label_names, rotation=30)
    ax2.set_ylabel("Số lượng")
    ax2.legend()

    st.pyplot(fig2)

# Giờ thu gom
    st.subheader("Phân bố giờ thu gom")

    fig3, ax3 = plt.subplots(figsize=(8, 5))

    for i in sorted(df_test["Loại rác thải"].unique()):
        subset = df_test[df_test["Loại rác thải"] == i]

        ax3.hist(
            subset["giờ thu gom"],
            bins=20,
            alpha=0.5,
            label=label_names[i]
        )

    ax3.set_xlabel("Giờ thu gom")
    ax3.set_ylabel("Số lượng")
    ax3.legend()
    ax3.grid(True)

    st.pyplot(fig3)


elif menu == "tree":
    st.header("Decision Tree Model")

    st.image(
        "/Users/macbook/Desktop/a.jpg",
        caption="Cây quyết định (Decision Tree)",
        use_container_width=True
    )