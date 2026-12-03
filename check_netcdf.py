
import xarray as xr

# Đường dẫn đến file dữ liệu NASA
file_path = "data/gistemp250_GHCNv4.nc"

# Đọc file NetCDF
ds = xr.open_dataset(file_path)

# Hiển thị thông tin tổng quan
print("========== DATASET INFORMATION ==========")
print(ds)

# Hiển thị các biến dữ liệu
print("\n========== DATA VARIABLES ==========")
print(ds.data_vars)

# Hiển thị các tọa độ
print("\n========== COORDINATES ==========")
print(ds.coords)

# Hiển thị các thuộc tính mô tả
print("\n========== GLOBAL ATTRIBUTES ==========")
print(ds.attrs)

# Đóng file
ds.close()
