
from pathlib import Path

# Tìm các file có tên chứa landmask trong thư mục data
data_dir = Path("data")

files = list(data_dir.glob("*landmask*"))

print("===== FILE LAND MASK =====")

if not files:
    print("Khong tim thay file landmask!")
else:
    for file in files:
        print("Ten file:", file.name)
        print("Dung luong:", round(file.stat().st_size / 1024, 2), "KB")

        print("\n===== 20 DONG DAU TIEN =====")

        with open(file, "r", encoding="utf-8", errors="replace") as f:
            for i in range(20):
                line = f.readline()
                if not line:
                    break
                print(line.rstrip())

        break
