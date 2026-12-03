
import xarray as xr
import numpy as np

# 1. Đọc dữ liệu
file_path = "data/gistemp250_GHCNv4.nc"
ds = xr.open_dataset(file_path)

temp = ds["tempanomaly"]

# 2. Thống kê tổng quan
print("========== DATA QUALITY ==========")

total = temp.size
missing = int(temp.isnull().sum().values)
valid = total - missing

print("Total values:", total)
print("Valid values:", valid)
print("Missing values:", missing)
print("Missing percentage:", round(missing / total * 100, 2), "%")

# 3. Phân vị dữ liệu
print("\n========== DATA DISTRIBUTION ==========")

quantiles = temp.quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99], skipna=True)

print(quantiles)

# 4. Xác định vị trí giá trị nhỏ nhất và lớn nhất
print("\n========== EXTREME VALUES ==========")

values = temp.values

min_index = np.unravel_index(np.nanargmin(values), values.shape)
max_index = np.unravel_index(np.nanargmax(values), values.shape)

for label, index in [("MINIMUM", min_index), ("MAXIMUM", max_index)]:
    print(f"\n{label}:")
    print("Value:", values[index])
    print("Time:", ds.time.values[index[0]])
    print("Latitude:", ds.lat.values[index[1]])
    print("Longitude:", ds.lon.values[index[2]])

# 5. Kiểm tra tháng đầu tiên
print("\n========== FIRST MONTH ==========")

first_month = temp.isel(time=0)

print("Time:", ds.time.values[0])
print("Valid grid cells:", int(first_month.count().values))
print("Missing grid cells:", int(first_month.isnull().sum().values))

# 6. Kiểm tra encoding và thuộc tính
print("\n========== VARIABLE METADATA ==========")
print("Attributes:", temp.attrs)
print("Encoding:", temp.encoding)

ds.close()
