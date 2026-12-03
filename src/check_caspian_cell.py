
import xarray as xr
import numpy as np

path = "data/gistemp250_GHCNv4.nc"

ds = xr.open_dataset(path)

# Ô cần kiểm tra
lat = 39
lon = 51

# Lấy chuỗi nhiệt độ tại ô 51E, 39N
series = ds["tempanomaly"].sel(
    lat=lat,
    lon=lon
)

values = series.values

print("========== O 51E, 39N ==========")
print("Latitude:", lat)
print("Longitude:", lon)
print("Tong so thang:", len(values))
print("So thang co du lieu:", np.isfinite(values).sum())
print("So thang thieu:", np.isnan(values).sum())

if np.isfinite(values).any():
    print("Gia tri nho nhat:", np.nanmin(values))
    print("Gia tri lon nhat:", np.nanmax(values))
    print("Gia tri trung binh:", np.nanmean(values))

# Kiểm tra các ô xung quanh
print("\n========== CAC O XUNG QUANH ==========")

for y in [37, 39, 41]:
    for x in [49, 51, 53]:
        cell_series = ds["tempanomaly"].sel(
            lat=y,
            lon=x
        )

        valid_count = int(
            np.isfinite(cell_series.values).sum()
        )

        mean_value = float(
            cell_series.mean(skipna=True).values
        )

        print(
            f"Lat={y}, Lon={x}: "
            f"Valid={valid_count}, "
            f"Mean={mean_value:.3f}"
        )

ds.close()
