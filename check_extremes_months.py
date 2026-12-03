
import xarray as xr

ds = xr.open_dataset("data/gistemp250_GHCNv4.nc")
temp = ds["tempanomaly"]

# Các vị trí có giá trị cực đoan
locations = [
    (1898, 63.0, -143.0),
    (1898, 61.0, -143.0),
    (1898, 61.0, -141.0),
    (1898, 63.0, -141.0),
    (1984, 71.0, -25.0),
]

for year, lat, lon in locations:
    monthly = temp.sel(lat=lat, lon=lon).sel(
        time=str(year)
    )

    valid = monthly.dropna("time")

    print(f"\n===== {year} | Lat={lat} | Lon={lon} =====")
    print("So thang co du lieu:", valid.size)
    print("Gia tri trung binh:", float(valid.mean().values))

    print("Du lieu tung thang:")
    print(valid.to_series())

ds.close()
