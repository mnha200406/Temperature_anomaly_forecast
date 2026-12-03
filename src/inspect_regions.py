
import geopandas as gpd

# Đường dẫn đến file Shapefile
file_path = (
    "data/ne_50m_admin_0_countries/"
    "ne_50m_admin_0_countries.shp"
)

# Đọc dữ liệu bản đồ
world = gpd.read_file(file_path)

# Hiển thị các trường dữ liệu
print("===== CAC TRUONG DU LIEU =====")
print(world.columns.tolist())

# Hiển thị một số quốc gia
print("\n===== 10 QUOC GIA DAU TIEN =====")
print(world[["NAME", "CONTINENT"]].head(10))

# Thống kê các châu lục
print("\n===== DANH SACH CAC CHAU LUC =====")
print(world["CONTINENT"].value_counts())

print("\nTong so quoc gia/vung lanh tho:")
print(len(world))


# Sáu khu vực nghiên cứu
selected_regions = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "South America",
    "Oceania"
]

# Lọc dữ liệu bản đồ
world_filtered = world[
    world["CONTINENT"].isin(selected_regions)
].copy()

print("\n===== KET QUA SAU KHI LOC =====")
print("Tong so doi tuong:", len(world_filtered))

print("\nSo doi tuong theo khu vuc:")
print(world_filtered["CONTINENT"].value_counts())

print("\nCac khu vuc con lai:")
print(world_filtered["CONTINENT"].unique())

print("\nHe toa do:")
print(world_filtered.crs)

print("\nSo hinh hoc khong hop le:")
print((~world_filtered.geometry.is_valid).sum())


import matplotlib.pyplot as plt

# Vẽ bản đồ sáu khu vực
fig, ax = plt.subplots(figsize=(15, 8))

world_filtered.plot(
    column="CONTINENT",
    categorical=True,
    legend=True,
    ax=ax,
    edgecolor="black",
    linewidth=0.3
)

ax.set_title(
    "Six Study Regions - Land Areas",
    fontsize=16
)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

ax.set_xlim(-180, 180)
ax.set_ylim(-90, 90)

ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("data/six_regions_map.png", dpi=300)
plt.show()
