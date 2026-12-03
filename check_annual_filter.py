
import xarray as xr

ds = xr.open_dataset("data/gistemp250_GHCNv4.nc")
temp = ds["tempanomaly"]

# Số tháng có dữ liệu tại từng ô lưới trong mỗi năm
monthly_count = temp.groupby("time.year").count(dim="time")

# Trung bình năm tại từng ô lưới
annual_mean = temp.groupby("time.year").mean(
    dim="time",
    skipna=True
)

# Chỉ giữ các ô lưới có ít nhất 7 tháng hợp lệ
annual_filtered = annual_mean.where(monthly_count >= 7)

# Chỉ lấy các năm hoàn chỉnh đến hết 2025
annual_filtered = annual_filtered.sel(year=slice(1880, 2025))

# Kiểm tra giá trị cực trị sau khi lọc
df = annual_filtered.to_dataframe(name="anomaly").dropna()

print("===== 10 GIA TRI THAP NHAT SAU LOC =====")
print(df.sort_values("anomaly").head(10))

print("\n===== 10 GIA TRI CAO NHAT SAU LOC =====")
print(df.sort_values("anomaly", ascending=False).head(10))

print("\n===== THONG KE SAU LOC =====")
print("Min:", float(df["anomaly"].min()))
print("Max:", float(df["anomaly"].max()))

# Số ô lưới còn dữ liệu theo từng năm
valid_cells = annual_filtered.count(dim=["lat", "lon"])

print("\n===== SO O LUOI HOP LE =====")
for year in [1880, 1900, 1950, 2000, 2020, 2024, 2025]:
    print(year, ":", int(valid_cells.sel(year=year).values))


# Kiểm tra 10 giá trị cực đoan sau lọc
print("\n===== VI TRI CAC GIA TRI CUC DOAN =====")

print("10 gia tri thap nhat:")
print(
    df.sort_values("anomaly")
      .head(10)
)

print("\n10 gia tri cao nhat:")
print(
    df.sort_values("anomaly", ascending=False)
      .head(10)
)


ds.close()
