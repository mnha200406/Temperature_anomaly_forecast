
import pandas as pd
import xarray as xr
import numpy as np

# Đọc Land Mask
landmask = pd.read_csv(
    "data/landmask.2degx2deg.txt",
    sep=r"\s+",
    skiprows=1
)

# Đọc GISTEMP
ds = xr.open_dataset("data/gistemp250_GHCNv4.nc")

# Lấy tọa độ
land_lons = np.sort(landmask["lon"].unique())
land_lats = np.sort(landmask["lat"].unique())

giss_lons = ds["lon"].values
giss_lats = ds["lat"].values

print("========== KIEM TRA KICH THUOC ==========")
print("Land Mask:", len(land_lats), "x", len(land_lons))
print("GISTEMP:", len(giss_lats), "x", len(giss_lons))

print("\n========== KIEM TRA TOA DO ==========")
print("Kinh do khop:", np.array_equal(land_lons, giss_lons))
print("Vi do khop:", np.array_equal(land_lats, giss_lats))

# Kiểm tra bảng Land Mask sau khi sắp xếp
land_grid = (
    landmask
    .pivot(index="lat", columns="lon", values="fland(i,j)")
    .sort_index(axis=0)
    .sort_index(axis=1)
)

print("\n========== KIEM TRA BANG LUOI ==========")
print("Kich thuoc bang Land Mask:", land_grid.shape)
print("So gia tri bi thieu:", land_grid.isna().sum().sum())

# Kiểm tra thứ tự tọa độ thực tế của GISTEMP
print("\n========== TOA DO GISTEMP ==========")
print("5 vi do dau:", giss_lats[:5])
print("5 kinh do dau:", giss_lons[:5])

ds.close()
