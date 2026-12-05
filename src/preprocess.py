import pandas as pd

# 1. Đọc file gốc NASA GISTEMP v4 và làm sạch
raw = pd.read_csv("data\GLB.TsdSST.csv", skiprows=1)
raw = raw.replace("***", pd.NA)
raw["Year"] = pd.to_numeric(raw["Year"])
raw["J-D"] = pd.to_numeric(raw["J-D"], errors="coerce")

# 2. Lọc 146 năm hoàn chỉnh (1880 - 2025), loại bỏ 2026 chưa đủ 12 tháng
clean_df = (
    raw.dropna(subset=["J-D"])[["Year", "J-D"]]
    .rename(columns={"Year": "year", "J-D": "temperature_anomaly"})
    .sort_values("year")
    .reset_index(drop=True)
)
clean_df.to_csv("data\global_annual_clean.csv", index=False)

# 3. Tạo 7 cột đặc trưng đầu vào + giữ cột nhãn temperature_anomaly
feat_df = clean_df.copy()
y = feat_df["temperature_anomaly"]

feat_df["lag_1"] = y.shift(1)
feat_df["lag_2"] = y.shift(2)
feat_df["lag_3"] = y.shift(3)
feat_df["rolling_mean_5"] = y.shift(1).rolling(5).mean()
feat_df["rolling_mean_10"] = y.shift(1).rolling(10).mean()
feat_df["momentum_5y"] = (y.shift(1) - y.shift(5)) / 4.0

# Sắp xếp đúng thứ tự 7 cột đặc trưng + 1 cột nhãn, bỏ 10 năm đầu (1880-1889)
cols_order = [
    "year", "lag_1", "lag_2", "lag_3",
    "rolling_mean_5", "rolling_mean_10", "momentum_5y",
    "temperature_anomaly"
]
feat_df = feat_df[cols_order].dropna().reset_index(drop=True)
feat_df.to_csv("data\global_features.csv", index=False)

print(f"Đã xuất global_annual_clean.csv: {clean_df.shape}")
print(f"Đã xuất global_features.csv: {feat_df.shape}")