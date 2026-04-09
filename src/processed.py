import pandas as pd

# đọc dữ liệu
df = pd.read_csv("data/raw/austin_waste_and_diversion.csv")
print("dữ liệu ban đầu:", df.shape)

# xử lý cột load_time
df["load_time"] = pd.to_datetime(df["load_time"], errors="coerce")
gio = []
thu = []
buoi = []
for t in df["load_time"]:
    if pd.isna(t):
        gio.append(None)
        thu.append(None)
        buoi.append("không rõ")
    else:
        h = t.hour
        gio.append(h)
        thu.append(t.weekday())
        if h >= 5 and h < 12:
            buoi.append("sáng")
        elif h >= 12 and h < 17:
            buoi.append("chiều")
        elif h >= 17 and h < 21:
            buoi.append("tối")
        else:
            buoi.append("khuya")
df["giờ thu gom"] = gio
df["ngày trong tuần thu gom"] = thu
df["buổi trong ngày thu gom"] = buoi

# tạo nhãn rác
nhan = []
for x in df["load_type"]:
    if pd.isna(x):
        nhan.append("rác thải khác")
    else:
        x = str(x).lower()
        if ("recycle" in x or "recycling" in x or
            "paper" in x or "plastic" in x or
            "glass" in x or "metal" in x):
            nhan.append("rác tái chế")

        elif ("organic" in x or "compost" in x or
              "food" in x or "yard" in x or
              "brush" in x or "mulch" in x or
              "tree" in x):
            nhan.append("rác hữu cơ")

        elif ("bulk" in x or "mattress" in x ):
            nhan.append("rác cồng kềnh")

        else:
            nhan.append("rác thải khác")
df["Loại rác thải"] = nhan

# đổi đơn vị lb sang tấn
khoi_luong = []
for w in df["load_weight"]:
    if pd.isna(w):
        khoi_luong.append(None)
    else:
        tan = w * 0.453592 / 1000
        khoi_luong.append(round(tan, 4))
df["khối lượng (tấn)"] = khoi_luong

# xoá cột
df = df.drop(columns=[
    "load_id",
    "route_number",
    "report_date",
    "load_type",
    "load_time",
    "route_type",
    "load_weight"
])

# xử lý dữ liệu thiếu
df = df.dropna(subset=["khối lượng (tấn)", "dropoff_site"])
print("sau khi lam sach:", df.shape)

# encode dropofff_site
dropoff_site_map = {
    "AUSTIN WOOD RECYCLING": 0,
    "BALCONES RECYCLING": 1,
    "BALCONES WOODS": 2,
    "BARTON SKYWAY": 3,
    "BFI LANDFILL": 4,
    "BRAKER SITE": 5,
    "BURGER CENTER": 6,
    "CLARKSON": 7,
    "COMMERCIAL METALS": 8,
    "CROSS PARK": 9,
    "CYCLED PLASTICS LTD": 10,
    "DEEP EDDY PARK": 11,
    "ELMONT": 12,
    "GREAT NORTHERN": 13,
    "HORNSBY BEND": 14,
    "INSPIRATION/GUNNISAN": 15,
    "KRAMER": 16,
    "LITTER DROPOFF": 17,
    "MRF": 18,
    "ON ROUTE HIGH DUMP": 19,
    "ONION CREEK": 20,
    "ORGANICS BY GOSH": 21,
    "PARK BEND": 22,
    "PARK CENTER": 23,
    "PEASE PARK": 24,
    "ST. EDWARDS": 25,
    "STEINER LANDFILL": 26,
    "TDS - MRF": 27,
    "TDS LANDFILL": 28,
    "WESTFIELD": 29,
    "WILCAB": 30,
    "WINNEBAGO": 31,
    "ZILKER": 32
}
df["dropoff_site"] = (
    df["dropoff_site"]
    .astype(str)
    .str.strip()
    .str.upper()
)
df["dropoff_site"] = df["dropoff_site"].map(dropoff_site_map)

# encode buổi trong ngày
buoi_map = {
    "sáng": 0,
    "chiều": 1,
    "tối": 2,
    "khuya": 3
}
buoi_encoded = []
for b in df["buổi trong ngày thu gom"]:
    buoi_encoded.append(buoi_map[b])
df["buổi trong ngày thu gom"] = buoi_encoded

# encode nhãn
nhan_map = {
    "rác thải khác": 0,
    "rác tái chế": 1,
    "rác hữu cơ": 2,
    "rác cồng kềnh": 3
}
nhan_encoded = []
for n in df["Loại rác thải"]:
    nhan_encoded.append(nhan_map[n])
df["Loại rác thải"] = nhan_encoded

# đổi tên cột dropoff_site
df.rename(columns={
    "dropoff_site": "điểm đổ rác"
}, inplace=True)

# lưu file
df.to_csv("data/processed/austin_waste_clean.csv", index=False)
print("phân bố nhãn:")
print(df["Loại rác thải"].value_counts())
print("đã lưu ")
