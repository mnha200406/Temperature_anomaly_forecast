
import geopandas as gpd
import xarray as xr
import pandas as pd

# 1. Đọc bản đồ sáu khu vực
world = gpd.read_file(
    "data/ne_50m_admin_0_countries/"
    "ne_50m_admin_0_countries.shp"
)

selected_regions = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "South America",
    "Oceania"
]

world = world[
    world["CONTINENT"].isin(selected_regions)
].copy()

# Gộp các quốc gia thuộc cùng một khu vực
regions = world.dissolve(by="CONTINENT")

# 2. Đọc tọa độ lưới NASA
ds = xr.open_dataset(
    "data/gistemp250_GHCNv4.nc"
)

latitudes = ds["lat"].values
longitudes = ds["lon"].values

# 3. Tạo tọa độ tâm của 16.200 ô lưới
lon_grid, lat_grid = __import__("numpy").meshgrid(
    longitudes,
    latitudes
)

grid_points = gpd.GeoDataFrame(
    {
        "lat": lat_grid.ravel(),
        "lon": lon_grid.ravel()
    },
    geometry=gpd.points_from_xy(
        lon_grid.ravel(),
        lat_grid.ravel()
    ),
    crs="EPSG:4326"
)

# 4. Gán khu vực cho từng điểm lưới
grid_regions = gpd.sjoin(
    grid_points,
    regions[["geometry"]],
    how="left",
    predicate="within"
)

# 5. Thống kê kết quả
print("===== TONG QUAN =====")
print("Tong so diem luoi:", len(grid_regions))

print("\n===== SO DIEM THEO KHU VUC =====")
print(
    grid_regions["CONTINENT"]
    .value_counts()
    .sort_index()
)

print("\n===== DIEM CHUA DUOC GAN KHU VUC =====")
print(
    grid_regions["CONTINENT"].isna().sum()
)

print("\n===== KIEM TRA MOT SO DONG =====")
print(
    grid_regions[
        ["lat", "lon", "CONTINENT"]
    ].head(15)
)


print("\n===== TY LE GAN KHU VUC =====")

total = len(grid_regions)
assigned = grid_regions["CONTINENT"].notna().sum()
unassigned = total - assigned

print("Tong so diem:", total)
print("So diem da gan:", assigned)
print("So diem chua gan:", unassigned)

print(
    "Ty le da gan (%):",
    round(assigned / total * 100, 2)
)

print("\n===== SO DIEM THEO KHU VUC =====")
print(
    grid_regions["CONTINENT"]
    .value_counts()
    .sort_index()
)

print("\n===== 15 DIEM DA DUOC GAN =====")
print(
    grid_regions[
        grid_regions["CONTINENT"].notna()
    ][["lat", "lon", "CONTINENT"]].head(15)
)


# 6. Kiểm tra dữ liệu NASA tại các điểm lưới

# Lấy dữ liệu năm 2025
temp_2025 = ds["tempanomaly"].sel(
    time=slice("2025-01-01", "2025-12-31")
)

# Đếm số tháng hợp lệ tại từng ô lưới
valid_months = temp_2025.count(dim="time")

# Một ô lưới được xem là hợp lệ nếu có ít nhất 7 tháng
valid_2025 = (valid_months >= 7).values.ravel()

# Gắn kết quả vào bảng điểm lưới
grid_regions["valid_2025"] = valid_2025

# Phân nhóm điểm đã gán và chưa gán
grid_regions["assignment"] = (
    grid_regions["CONTINENT"]
    .notna()
    .map({
        True: "Da gan khu vuc",
        False: "Chua gan khu vuc"
    })
)

print("\n===== KIEM TRA DU LIEU NASA NAM 2025 =====")

print(
    grid_regions.groupby("assignment", observed=True)
    ["valid_2025"]
    .agg(
        tong_so_diem="count",
        so_diem_co_du_lieu="sum"
    )
)

print("\n===== CAC DIEM CO DU LIEU NHUNG CHUA DUOC GAN =====")

unassigned_valid = grid_regions[
    grid_regions["CONTINENT"].isna()
    & grid_regions["valid_2025"]
]

print("So diem:", len(unassigned_valid))

print(
    unassigned_valid[["lat", "lon"]].head(20)
)


# Đọc lại toàn bộ bản đồ, bao gồm cả Nam Cực
world_all = gpd.read_file(
    "data/ne_50m_admin_0_countries/"
    "ne_50m_admin_0_countries.shp"
)

# Lấy đa giác Nam Cực
antarctica = world_all[
    world_all["CONTINENT"] == "Antarctica"
]

# Chuyển các điểm chưa gán thành GeoDataFrame
unassigned_geo = gpd.GeoDataFrame(
    unassigned_valid.copy(),
    geometry=gpd.points_from_xy(
        unassigned_valid["lon"],
        unassigned_valid["lat"]
    ),
    crs="EPSG:4326"
)

# Kiểm tra điểm thuộc Nam Cực
antarctica_points = gpd.sjoin(
    unassigned_geo,
    antarctica[["geometry"]],
    how="inner",
    predicate="within"
)

print("\n===== KIEM TRA NAM CUC =====")
print("So diem thuoc Nam Cuc:", len(antarctica_points))

# Các điểm chưa được gán và không thuộc Nam Cực
remaining = unassigned_geo[
    ~unassigned_geo.index.isin(antarctica_points.index)
].copy()

print("\n===== CAC DIEM CON LAI =====")
print("So diem:", len(remaining))
print("Vi do nho nhat:", remaining["lat"].min())
print("Vi do lon nhat:", remaining["lat"].max())

# Thống kê số điểm theo dải vĩ độ
remaining["latitude_band"] = (
    remaining["lat"] // 10 * 10
)

print("\n===== PHAN BO THEO DAI VI DO =====")
print(
    remaining.groupby("latitude_band", observed=True)
    .size()
    .sort_index()
)

print("\n===== 30 DIEM DAU TIEN KHONG THUOC NAM CUC =====")
print(
    remaining[["lat", "lon"]].head(30)
)


ds.close()
