
import pandas as pd
from pathlib import Path

file_path = Path("data/landmask.2degx2deg.txt")

# Bỏ qua dòng mô tả đầu tiên, sử dụng dòng thứ hai làm header
df = pd.read_csv(
    file_path,
    sep=r"\s+",
    skiprows=1
)

print("========== THONG TIN CO BAN ==========")
print("So dong:", len(df))
print("Ten cac cot:", df.columns.tolist())
print("\nKieu du lieu:")
print(df.dtypes)

print("\n========== THONG KE FLAND ==========")
print(df["fland(i,j)"].describe())

print("\n========== PHAN BO TY LE DAT ==========")
print("fland = 0:", (df["fland(i,j)"] == 0).sum())

print("0 < fland < 1:", (
    (df["fland(i,j)"] > 0) &
    (df["fland(i,j)"] < 1)
).sum())

print("fland = 1:", (df["fland(i,j)"] == 1).sum())

print("\n========== KIEM TRA TOA DO ==========")
print("So kinh do duy nhat:", df["lon"].nunique())
print("So vi do duy nhat:", df["lat"].nunique())

print("Khoang kinh do:",
      df["lon"].min(), "->", df["lon"].max())

print("Khoang vi do:",
      df["lat"].min(), "->", df["lat"].max())

print("\n========== CAC GIA TRI FLAND ==========")
print(sorted(df["fland(i,j)"].unique())[:30])

print("\n========== 10 DONG CUOI ==========")
print(df.tail(10).to_string(index=False))
