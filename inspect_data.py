
import xarray as xr
import numpy as np

# Đọc dữ liệu
file_path = "data/gistemp250_GHCNv4.nc"
ds = xr.open_dataset(file_path)

# Lấy biến dị thường nhiệt độ
temp = ds["tempanomaly"]

print("========== THÔNG TIN TEMPANOMALY ==========")

# Thuộc tính của biến
print("\n1. Attributes:")
print(temp.attrs)

# Đơn vị
print("\n2. Units:")
print(temp.attrs.get("units", "Chưa khai báo"))

# Giá trị nhỏ nhất và lớn nhất
print("\n3. Min:", float(temp.min(skipna=True).values))
print("4. Max:", float(temp.max(skipna=True).values))

# Số lượng giá trị thiếu
print("\n5. Missing values:", int(temp.isnull().sum().values))

# Tổng số phần tử
print("6. Total values:", temp.size)

# Một quan sát thử
print("\n7. First observation:")
print(temp.isel(time=0).values[:5, :5])

ds.close()
