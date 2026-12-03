
import xarray as xr

ds = xr.open_dataset("data/gistemp250_GHCNv4.nc")
temp = ds["tempanomaly"]

# Tính trung bình theo năm tại từng ô lưới
annual = temp.groupby("time.year").mean(
    dim="time",
    skipna=True
)

# Chuyển dữ liệu thành bảng
df = annual.to_dataframe(name="anomaly").dropna()

print("===== 10 GIA TRI THAP NHAT =====")
print(
    df.sort_values("anomaly")
      .head(10)
)

print("\n===== 10 GIA TRI CAO NHAT =====")
print(
    df.sort_values("anomaly", ascending=False)
      .head(10)
)

ds.close()
