# === 3. Tải dữ liệu Jena ===

import urllib.request
from pathlib import Path

# Đường dẫn PHẢI khớp với `data_path` trong configs/data_config.yaml
DATA_DIR = Path("data/raw/jena_climate_2009_2016.csv")
CSV_PATH = DATA_DIR / "jena_climate_2009_2016.csv"

if CSV_PATH.exists():
    print("Đã có CSV trong repo:", CSV_PATH, CSV_PATH.stat().st_size // (1024 * 1024), "MB")
else:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Bộ Jena Climate gốc của đề bài (kaggle: punnenga/jena-climate)
    url = "https://archive.org/download/jena-climate/jena_climate_2009_2016.csv"
    print("Đang tải từ", url, "…")
    urllib.request.urlretrieve(url, CSV_PATH)
    print("Tải xong")

assert CSV_PATH.exists(), f"Không tìm thấy {CSV_PATH}"
print("Dung lượng:", CSV_PATH.stat().st_size // (1024 * 1024), "MB")

# Kiểm tra khớp với cấu hình để tránh lỗi "No such file" ở ô sau
import yaml  # noqa: E402

_cfg = yaml.safe_load(Path("configs/data_config.yaml").read_text(encoding="utf-8"))
_expected = Path(_cfg["data_path"])
assert _expected.resolve() == CSV_PATH.resolve(), (
    f"Đường dẫn không khớp cấu hình: {_expected} != {CSV_PATH}"
)
print("✓ Đường dẫn khớp configs/data_config.yaml")
