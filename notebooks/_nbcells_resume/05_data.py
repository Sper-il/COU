# === 5. Tải dữ liệu Jena ===

import io
import urllib.request
import zipfile
from pathlib import Path

# Đường dẫn PHẢI khớp với `data_path` trong configs/data_config.yaml
DATA_DIR = Path("data/raw/jena_climate_2009_2016.csv")
CSV_PATH = DATA_DIR / "jena_climate_2009_2016.csv"

# Nhiều nguồn dự phòng: nếu nguồn đầu lỗi thì thử nguồn sau.
# (1) và (2) là bản ZIP chính thức của Keras; (3) là bản CSV trong repo GitHub.
ZIP_URLS = [
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
    "https://s3.amazonaws.com/keras-datasets/jena_climate_2009_2016.csv.zip",
]
CSV_URLS = [
    "https://raw.githubusercontent.com/zariable/data/master/jena_climate_2009_2016.csv",
]
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _fetch(url: str, timeout: int = 300) -> bytes:
    """Tải nội dung một URL, trả về bytes."""
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_jena_csv(target: Path) -> str:
    """Tải CSV Jena từ nhiều nguồn dự phòng. Trả về tên nguồn đã dùng."""
    errors = []
    for url in ZIP_URLS:
        try:
            print(f"Đang tải từ {url} …")
            blob = _fetch(url)
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                name = zf.namelist()[0]
                target.write_bytes(zf.read(name))
            return url
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url} → {type(exc).__name__}: {exc}")
            print(f"  ✗ Thất bại: {exc}")

    for url in CSV_URLS:
        try:
            print(f"Đang tải từ {url} …")
            target.write_bytes(_fetch(url))
            return url
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url} → {type(exc).__name__}: {exc}")
            print(f"  ✗ Thất bại: {exc}")

    raise RuntimeError("Không tải được dữ liệu Jena từ mọi nguồn:\n  "
                        + "\n  ".join(errors))


if CSV_PATH.exists():
    print("Đã có CSV trong repo:", CSV_PATH,
          CSV_PATH.stat().st_size // (1024 * 1024), "MB")
else:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    source = download_jena_csv(CSV_PATH)
    print("Tải xong từ:", source)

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

# Kiểm tra nhanh: CSV đọc được và có đúng 15 cột (14 biến gốc + "Date Time")
import pandas as pd  # noqa: E402

_head = pd.read_csv(CSV_PATH, nrows=3)
print(f"Số cột trong CSV: {len(_head.columns)}")
assert len(_head.columns) == 15, f"CSV phải có 15 cột, thấy {len(_head.columns)}"
assert "T (degC)" in _head.columns, "Thiếu cột mục tiêu 'T (degC)'"
assert "Date Time" in _head.columns, "Thiếu cột thời gian 'Date Time'"
print("✓ CSV hợp lệ (15 cột, có cột mục tiêu T (degC))")
