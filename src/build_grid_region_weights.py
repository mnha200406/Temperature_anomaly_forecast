
import pandas as pd
import geopandas as gpd

from shapely.geometry import box
from pyproj import Geod


# ==================================================
# 1. KHAI BÁO
# ==================================================

LANDMASK_PATH = "data/landmask.2degx2deg.txt"

SHAPEFILE_PATH = (
    "data/ne_50m_admin_0_countries/"
    "ne_50m_admin_0_countries.shp"
)

OUTPUT_PATH = "data/grid_region_weights.csv"

UNALLOCATED_PATH = "data/unallocated_grid_cells.csv"

REGIONS = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "Oceania",
    "South America"
]

geod = Geod(ellps="WGS84")


# ==================================================
# 2. ĐỌC LAND MASK
# ==================================================

landmask = pd.read_csv(
    LANDMASK_PATH,
    sep=r"\s+",
    skiprows=1
)

# Tạo cell_id trên toàn bộ lưới trước khi lọc
landmask["cell_id"] = range(len(landmask))

# Chỉ giữ các ô có tỷ lệ đất lớn hơn 0
land_cells = landmask[
    landmask["fland(i,j)"] > 0
].copy()

print("========== LAND MASK ==========")
print("Tong so o luoi:", len(landmask))
print("So o co dat:", len(land_cells))


# ==================================================
# 3. ĐỌC VÀ LỌC RANH GIỚI CHÂU LỤC
# ==================================================

countries = gpd.read_file(SHAPEFILE_PATH)

if countries.crs is None:
    raise ValueError("Shapefile khong co CRS.")

if countries.crs.to_epsg() != 4326:
    countries = countries.to_crs("EPSG:4326")

regions = countries[
    countries["CONTINENT"].isin(REGIONS)
].copy()

# Gộp các quốc gia thành từng châu lục
regions = regions.dissolve(
    by="CONTINENT"
).reset_index()

print("\n========== REGIONS ==========")
print("So khu vuc:", len(regions))
print(regions["CONTINENT"].tolist())


# ==================================================
# 4. TẠO ĐA GIÁC Ô LƯỚI 2x2 ĐỘ
# ==================================================

cell_geometries = []

for _, row in land_cells.iterrows():

    lon = row["lon"]
    lat = row["lat"]

    # Giới hạn vĩ độ trong khoảng -90 đến 90
    min_lat = max(lat - 1, -90)
    max_lat = min(lat + 1, 90)

    cell = box(
        lon - 1,
        min_lat,
        lon + 1,
        max_lat
    )

    cell_geometries.append(cell)

cells = gpd.GeoDataFrame(
    land_cells[["cell_id", "lon", "lat", "fland(i,j)"]].copy(),
    geometry=cell_geometries,
    crs="EPSG:4326"
)

# Tính diện tích thực tế của từng ô bằng Geodesic WGS84
cells["cell_area_m2"] = cells.geometry.apply(
    lambda geom: abs(
        geod.geometry_area_perimeter(geom)[0]
    )
)

print("\n========== GRID ==========")
print("So o dat:", len(cells))
print("CRS:", cells.crs)


# ==================================================
# 5. TÌM CÁC Ô GIAO VỚI SÁU CHÂU LỤC
# ==================================================

joined = gpd.sjoin(
    cells,
    regions[["CONTINENT", "geometry"]],
    how="inner",
    predicate="intersects"
)

print("\n========== SPATIAL JOIN ==========")
print("So cap o luoi - chau luc:", len(joined))


# ==================================================
# 6. TÍNH DIỆN TÍCH GIAO NHAU
# ==================================================

records = []

# Tạo từ điển hình học để truy xuất theo tên châu lục
region_geometries = {
    row["CONTINENT"]: row.geometry
    for _, row in regions.iterrows()
}

cell_lookup = cells.set_index("cell_id")

for _, row in joined.iterrows():

    cell_id = row["cell_id"]
    region_name = row["CONTINENT"]

    cell_geometry = cell_lookup.loc[cell_id].geometry
    region_geometry = region_geometries[region_name]

    intersection = cell_geometry.intersection(
        region_geometry
    )

    intersection_area = abs(
        geod.geometry_area_perimeter(intersection)[0]
    )

    if intersection_area <= 1e-6:
        continue

    cell_area = row["cell_area_m2"]

    # Tỷ lệ diện tích giao nhau trên toàn bộ ô lưới
    geometric_fraction = (
        intersection_area / cell_area
    )

    records.append({
        "cell_id": cell_id,
        "lon": row["lon"],
        "lat": row["lat"],
        "region": region_name,
        "fland": row["fland(i,j)"],
        "cell_area_m2": cell_area,
        "intersection_area_m2": intersection_area,
        "geometric_fraction": geometric_fraction
    })


intersections = pd.DataFrame(records)

if intersections.empty:
    raise ValueError(
        "Khong tim thay o luoi giao voi cac chau luc."
    )


# ==================================================
# 7. ĐIỀU CHỈNH THEO NASA LAND MASK
# ==================================================

# Tổng tỷ lệ hình học của các châu lục trong mỗi ô
geometric_totals = (
    intersections.groupby("cell_id")["geometric_fraction"]
    .sum()
)

fland_lookup = cells.set_index("cell_id")["fland(i,j)"]

# Chỉ giảm tỷ lệ nếu tổng hình học vượt quá fland NASA.
# Không tăng tỷ lệ nếu hình học nhỏ hơn fland.
scale_factors = {}

for cell_id, geometric_total in geometric_totals.items():

    fland = fland_lookup.loc[cell_id]

    if geometric_total > fland:
        scale_factors[cell_id] = fland / geometric_total
    else:
        scale_factors[cell_id] = 1.0

intersections["scale_factor"] = (
    intersections["cell_id"].map(scale_factors)
)

# Tỷ lệ đất được phân bổ cho từng châu lục
intersections["region_fraction"] = (
    intersections["geometric_fraction"]
    * intersections["scale_factor"]
)

# Diện tích đất được phân bổ
intersections["land_area_km2"] = (
    intersections["cell_area_m2"]
    * intersections["region_fraction"]
    / 1_000_000
)


# ==================================================
# 8. TẠO FILE TRỌNG SỐ KHU VỰC
# ==================================================

weights = intersections[
    [
        "cell_id",
        "lon",
        "lat",
        "region",
        "fland",
        "geometric_fraction",
        "scale_factor",
        "region_fraction",
        "land_area_km2"
    ]
].copy()

weights.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 9. XÁC ĐỊNH PHẦN DIỆN TÍCH CHƯA PHÂN BỔ
# ==================================================

allocated_totals = (
    weights.groupby("cell_id")["region_fraction"]
    .sum()
)

unallocated_records = []

for _, row in cells.iterrows():

    cell_id = row["cell_id"]
    fland = row["fland(i,j)"]

    allocated = allocated_totals.get(cell_id, 0.0)

    remaining = max(fland - allocated, 0.0)

    if remaining > 1e-9:

        unallocated_records.append({
            "cell_id": cell_id,
            "lon": row["lon"],
            "lat": row["lat"],
            "fland": fland,
            "allocated_fraction": allocated,
            "unallocated_fraction": remaining,
            "unallocated_area_km2": (
                row["cell_area_m2"]
                * remaining
                / 1_000_000
            )
        })

unallocated = pd.DataFrame(unallocated_records)

unallocated.to_csv(
    UNALLOCATED_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 10. BÁO CÁO KIỂM TRA
# ==================================================

print("\n========== KET QUA PHAN BO ==========")

print("So dong trong weights:", len(weights))

print(
    "So o da phan bo:",
    weights["cell_id"].nunique()
)

print(
    "So o chua phan bo:",
    len(unallocated)
)

print("\nDien tich dat duoc phan bo theo chau luc (km2):")

print(
    weights.groupby("region")["land_area_km2"]
    .sum()
    .round(2)
    .to_string()
)

print("\n========== KIEM TRA GIOI HAN ==========")

# Kiểm tra tỷ lệ phân bổ không vượt quá fland
# Tổng tỷ lệ được phân bổ trong từng ô
allocated_check = (
    weights.groupby("cell_id")["region_fraction"].sum()
)

# Đối chiếu với NASA Land Mask
fland_check = fland_lookup.loc[allocated_check.index]

over_allocation = allocated_check - fland_check

print("\n========== KIEM TRA PHAN BO ==========")

print(
    "So o phan bo vuot fland:",
    (over_allocation > 1e-9).sum()
)

print(
    "Muc vuot fland lon nhat:",
    max(0, over_allocation.max())
)

print(
    "Ty le dat duoc phan bo (%):",
    allocated_check.sum() / fland_lookup.sum() * 100
)


print(
    "Tong fland NASA:",
    land_cells["fland(i,j)"].sum()
)

print(
    "Tong fland da phan bo:",
    weights.groupby("cell_id")["region_fraction"]
    .sum()
    .sum()
)

print(
    "Tong fland con de trong:",
    unallocated["unallocated_fraction"].sum()
    if len(unallocated) > 0 else 0
)

print("\n========== FILE DA TAO ==========")
print(OUTPUT_PATH)
print(UNALLOCATED_PATH)

print("\n========== PHAN LOAI O CHUA PHAN BO ==========")

fully_unallocated = unallocated[
    unallocated["allocated_fraction"] <= 1e-9
]

partially_unallocated = unallocated[
    unallocated["allocated_fraction"] > 1e-9
]

print(
    "So o hoan toan chua phan bo:",
    len(fully_unallocated)
)

print(
    "So o phan bo mot phan:",
    len(partially_unallocated)
)

print(
    "Tong so o con dien tich chua phan bo:",
    len(unallocated)
)

print(
    "Tong fland hoan toan chua phan bo:",
    fully_unallocated["fland"].sum()
)

print(
    "Tong dien tich con thieu (km2):",
    unallocated["unallocated_area_km2"].sum()
)

