
import pandas as pd
import geopandas as gpd
from shapely.geometry import box

# Đọc dữ liệu
landmask = pd.read_csv(
    "data/landmask.2degx2deg.txt",
    sep=r"\s+",
    skiprows=1
)

countries = gpd.read_file(
    "data/ne_50m_admin_0_countries/ne_50m_admin_0_countries.shp"
)

# Tạo mã ô lưới
landmask["cell_id"] = range(len(landmask))

# Tách dữ liệu Nam Cực
antarctica = countries[
    countries["CONTINENT"] == "Antarctica"
]

antarctica_geometry = antarctica.geometry.union_all()

# ==========================================
# PHẦN 1: Ô 51E, 39N
# ==========================================

print("\n========== O 51E, 39N ==========")

row = landmask[
    (landmask["lon"] == 51) &
    (landmask["lat"] == 39)
].iloc[0]

cell = box(
    row["lon"] - 1,
    row["lat"] - 1,
    row["lon"] + 1,
    row["lat"] + 1
)

print("Cell ID:", row["cell_id"])
print("Fland:", row["fland(i,j)"])
print("Bounds:", cell.bounds)

# Tìm 5 quốc gia gần ô lưới nhất
distances = countries.geometry.distance(cell)

nearest = countries.copy()
nearest["distance"] = distances

nearest = nearest.sort_values("distance").head(5)

print("\n5 quoc gia gan nhat:")
print(
    nearest[["NAME", "CONTINENT", "distance"]]
    .to_string(index=False)
)

# ==========================================
# PHẦN 2: CÁC Ô Ở NAM CỰC
# ==========================================

print("\n========== CAC O NAM CUC ==========")

southern_cells = landmask[
    (landmask["lat"] <= -69) &
    (landmask["lat"] >= -83) &
    (landmask["fland(i,j)"] > 0)
].copy()

results = []

for _, row in southern_cells.iterrows():
    cell = box(
        row["lon"] - 1,
        row["lat"] - 1,
        row["lon"] + 1,
        row["lat"] + 1
    )

    intersects = cell.intersects(antarctica_geometry)
    distance = cell.distance(antarctica_geometry)

    results.append({
        "cell_id": row["cell_id"],
        "lon": row["lon"],
        "lat": row["lat"],
        "fland": row["fland(i,j)"],
        "intersects_Antarctica": intersects,
        "distance": distance
    })

result_df = pd.DataFrame(results)

unmatched = result_df[
    result_df["intersects_Antarctica"] == False
]

print("Tong so o dat o vi do -69 den -83:",
      len(result_df))

print("So o giao voi Nam Cuc:",
      result_df["intersects_Antarctica"].sum())

print("So o khong giao voi Nam Cuc:",
      len(unmatched))

print("\nDanh sach cac o khong giao voi Nam Cuc:")
print(
    unmatched.sort_values("distance").to_string(index=False)
)
