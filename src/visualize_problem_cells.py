
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import box

# ==========================================
# 1. DOC DU LIEU
# ==========================================

landmask = pd.read_csv(
    "data/landmask.2degx2deg.txt",
    sep=r"\s+",
    skiprows=1
)

countries = gpd.read_file(
    "data/ne_50m_admin_0_countries/ne_50m_admin_0_countries.shp"
)

landmask["cell_id"] = range(len(landmask))

antarctica = countries[
    countries["CONTINENT"] == "Antarctica"
]

antarctica_geometry = antarctica.geometry.union_all()

# ==========================================
# 2. TIM 55 O KHONG GIAO VOI NAM CUC
# ==========================================

southern_cells = landmask[
    (landmask["lat"] <= -69) &
    (landmask["lat"] >= -83) &
    (landmask["fland(i,j)"] > 0)
].copy()

unmatched_rows = []

for _, row in southern_cells.iterrows():
    cell = box(
        row["lon"] - 1,
        row["lat"] - 1,
        row["lon"] + 1,
        row["lat"] + 1
    )

    if not cell.intersects(antarctica_geometry):
        unmatched_rows.append({
            "cell_id": row["cell_id"],
            "lon": row["lon"],
            "lat": row["lat"],
            "fland": row["fland(i,j)"],
            "geometry": cell
        })

unmatched = gpd.GeoDataFrame(
    unmatched_rows,
    geometry="geometry",
    crs="EPSG:4326"
)

# ==========================================
# 3. TAO O LUOI 51E, 39N
# ==========================================

problem_cell = box(50, 38, 52, 40)

problem_cell_gdf = gpd.GeoDataFrame(
    {"name": ["Cell 51E, 39N"]},
    geometry=[problem_cell],
    crs="EPSG:4326"
)

# ==========================================
# 4. VE HAI BAN DO
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# ----- BAN DO NAM CUC -----

ax = axes[0]

countries.plot(
    ax=ax,
    color="lightgrey",
    edgecolor="black",
    linewidth=0.3
)

unmatched.plot(
    ax=ax,
    color="red",
    edgecolor="black",
    linewidth=0.5
)

ax.set_xlim(-180, 180)
ax.set_ylim(-90, -65)
ax.set_title("55 unallocated cells near Antarctica")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.grid(True, linestyle="--", alpha=0.4)

# ----- BAN DO TAY A -----

ax = axes[1]

nearby_countries = countries.cx[35:65, 25:50]

nearby_countries.plot(
    ax=ax,
    color="lightgrey",
    edgecolor="black",
    linewidth=0.7
)

problem_cell_gdf.plot(
    ax=ax,
    color="blue",
    edgecolor="black",
    linewidth=1
)

ax.set_xlim(35, 65)
ax.set_ylim(25, 50)
ax.set_title("Unallocated cell at 51E, 39N")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    "data/problem_cells_map.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("Da luu ban do: data/problem_cells_map.png")
print("So o Nam Cuc khong giao:", len(unmatched))
