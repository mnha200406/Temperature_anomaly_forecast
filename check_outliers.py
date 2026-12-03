
import xarray as xr
import numpy as np
import pandas as pd

# Đọc dữ liệu
ds = xr.open_dataset("data/gistemp250_GHCNv4.nc")
temp = ds["tempanomaly"]

# 1. Thống kê các phân vị
print("===== PHAN VI DU LIEU =====")
print(
    temp.quantile(
        [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999],
        dim=["time", "lat", "lon"],
        skipna=True
    ).values
)

# 2. Đếm giá trị ngoài khoảng -5 đến +5 K
print("\n===== GIA TRI NGOAI KHOANG =====")

valid = temp.notnull()
outside = valid & ((temp < -5) | (temp > 5))

print("So gia tri hop le:", int(valid.sum().values))
print("So gia tri ngoai [-5, 5]:", int(outside.sum().values))
print(
    "Ty le (%):",
    round(float(outside.sum().values / valid.sum().values * 100), 4)
)

# 3. Thống kê theo từng năm
annual = temp.groupby("time.year").mean(
    dim="time",
    skipna=True
)

print("\n===== THONG KE THEO NAM =====")
print("Min annual:", float(annual.min(skipna=True).values))
print("Max annual:", float(annual.max(skipna=True).values))

# 4. Kiểm tra số ô hợp lệ theo năm
valid_per_year = temp.notnull().groupby("time.year").sum(
    dim=["time", "lat", "lon"]
)

print("\n===== SO O HOP LE THEO NAM =====")
for year in [1880, 1900, 1950, 2000, 2020, 2024, 2025, 2026]:
    if year in valid_per_year.year.values:
        print(year, ":", int(valid_per_year.sel(year=year).values))

ds.close()
