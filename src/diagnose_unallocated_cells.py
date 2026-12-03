
import pandas as pd
import geopandas as gpd
import numpy as np

from shapely.geometry import box

# ==========================================
# 1. DOC DU LIEU
# ==========================================

landmask = pd.read_csv(
    "data/landmask.2degx2deg.txt",
    sep=r"\s+",
    skiprows=1
)

weights = pd.read_csv(
    "data/grid_region_weights.csv"
)

countries = gpd.read_file(
    "data/ne_50m_admin_0_countries/"
    "ne_50m_admin_0_countries.shp"
)

# ==========================================
# 2. XAC DINH CAC O DA DUOC PHAN BO
# ==========================================

allocated_ids = set(weights["cell_id"].unique())

landmask["cell_id"] = np.arange(len(landmask))

land_cells = landmask[
    landmask["fland(i,j)"] > 0
].copy()

unallocated = land_cells[
    ~land_cells["cell_id"].isin(allocated_ids)
].copy()

print("========== TONG QUAN ==========")
print("So o co dat:", len(land_cells))
print("So o da phan bo:", len(allocated_ids))
print("So o chua phan bo:", len(unallocated))

print(
    "Tong fland chua phan bo:",
    unallocated["fland(i,j)"].sum()
)

# ==========================================
# 3. TAO DA GIAC CHO CAC O CHUA PHAN BO
# ==========================================

geometries = []

for row in unallocated.itertuples(index=False):
    west = row.lon - 1
    east = row.lon + 1

    south = max(-90, row.lat - 1)
    north = min(90, row.lat + 1)

    geometries.append(
        box(west, south, east, north)
    )

unallocated_gdf = gpd.GeoDataFrame(
    unallocated.copy(),
    geometry=geometries,
    crs="EPSG:4326"
)

# ==========================================
# 4. LAY DA GIAC NAM CUC
# ==========================================

antarctica = countries[
    countries["CONTINENT"] == "Antarctica"
]

if antarctica.empty:
    raise ValueError("Khong tim thay da giac Antarctica!")

antarctica_geometry = antarctica.geometry.union_all()

# ==========================================
# 5. PHAN LOAI O GIAO VOI NAM CUC
# ==========================================

unallocated_gdf["intersects_antarctica"] = (
    unallocated_gdf.geometry.intersects(
        antarctica_geometry
    )
)

antarctica_cells = unallocated_gdf[
    unallocated_gdf["intersects_antarctica"]
]

other_cells = unallocated_gdf[
    ~unallocated_gdf["intersects_antarctica"]
]

print("\n========== PHAN LOAI NAM CUC ==========")

print("O giao voi Nam Cuc:", len(antarctica_cells))
print("O khong giao voi Nam Cuc:", len(other_cells))

print(
    "Tong fland giao voi Nam Cuc:",
    antarctica_cells["fland(i,j)"].sum()
)

print(
    "Tong fland khong giao voi Nam Cuc:",
    other_cells["fland(i,j)"].sum()
)

# ==========================================
# 6. THONG KE CAC O KHONG GIAO NAM CUC
# ==========================================

print("\n========== PHAN BO THEO VI DO ==========")

bins = [-90, -60, -30, 0, 30, 60, 90]

labels = [
    "-90 den -60",
    "-60 den -30",
    "-30 den 0",
    "0 den 30",
    "30 den 60",
    "60 den 90"
]

other_cells = other_cells.copy()

other_cells["latitude_band"] = pd.cut(
    other_cells["lat"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

print(
    other_cells.groupby(
        "latitude_band",
        observed=False
    ).agg(
        so_o=("cell_id", "count"),
        tong_fland=("fland(i,j)", "sum")
    )
)

# ==========================================
# 7. IN MOT SO O BI BO SOT
# ==========================================


print("\n========== KIEM TRA TOAN BO 57 O ==========")

# Tim cac quoc gia giao voi tung o chua phan bo
country_join = gpd.sjoin(
    other_cells,
    countries[["NAME", "CONTINENT", "geometry"]],
    how="left",
    predicate="intersects"
)

# Gom cac quoc gia va chau luc giao voi tung o
country_info = (
    country_join.groupby("cell_id")
    .agg(
        countries=("NAME", lambda x: ", ".join(
            sorted(x.dropna().unique())
        )),
        continents=("CONTINENT", lambda x: ", ".join(
            sorted(x.dropna().unique())
        ))
    )
    .reset_index()
)

# Ket hop thong tin toa do
diagnosis = other_cells[
    ["cell_id", "lon", "lat", "fland(i,j)"]
].merge(
    country_info,
    on="cell_id",
    how="left"
)

diagnosis["countries"] = diagnosis["countries"].fillna(
    "Khong giao quoc gia nao"
)

diagnosis["continents"] = diagnosis["continents"].fillna(
    "Khong xac dinh"
)

diagnosis = diagnosis.sort_values(
    ["lat", "lon"]
)

print(diagnosis.to_string(index=False))

print("\n========== THONG KE THEO CHAU LUC ==========")

print(
    diagnosis["continents"].value_counts(dropna=False)
)

