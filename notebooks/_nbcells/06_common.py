# === 6. Cấu hình chung cho cả chế độ sweep và chế độ train chính ===

import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

# Thư mục lưu kết quả (bản clone mới chưa có)
Path("results").mkdir(exist_ok=True)

# Thu muc goc repo phai nam tren sys.path de `import src.*` hoat dong
# ( tren Colab, notebook chay tu /content chu khong phai /content/COU ).
def _find_repo_root() -> Path:
    """Dò thư mục gốc repo (thư mục chứa `src/` và `configs/`)."""
    for cand in [Path.cwd(), *Path.cwd().parents]:
        if (cand / "src").is_dir() and (cand / "configs").is_dir():
            return cand
    return Path.cwd()


REPO_ROOT = _find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
print("Thư mục gốc repo:", REPO_ROOT)

# `display` có sẵn trong Colab/Jupyter; thêm bản dự phòng cho môi trường khác.
try:
    from IPython.display import display  # noqa: F401
except Exception:  # noqa: BLE001
    def display(*args, **kwargs):
        """In ra console khi không có IPython."""
        for obj in args:
            print(obj)

from src.data.dataset import build_dataloaders, get_scaler
from src.data.split import load_config
from src.models.architecture import build_model, count_parameters
from src.models.loss import mae_loss, mse_loss
from src.training.scheduler import build_scheduler

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.unicode_minus"] = False

# Ngưỡng nghiệm thu lấy từ docs/description.md mục 6
THRESHOLDS = {"mae": 1.5, "rmse": 2.0, "mae_h24": 1.2, "mae_h144": 2.2}
HORIZONS = (1, 24, 72, 144)

# Mốc đường cơ sở đo từ EDA (results/eda/eda_summary.json) — dùng để tham chiếu
PERSISTENCE_2016 = 2.8058
SEASONAL_2016 = 2.4747


def set_seed(seed: int = SEED) -> None:
    """Cố định hạt giống cho python / numpy / torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(data_config="configs/data_config.yaml"):
    """Dựng 3 DataLoader train/val/test theo cấu hình trong repo."""
    cfg = load_config(data_config)
    cfg["batch_size"] = 64
    # num_workers=0: trên Colab, tiến trình worker đôi khi treo vì giới hạn
    # /dev/shm. Tập chỉ ~26 nghìn mẫu nên nút thắt là GPU, không phải loader.
    cfg["num_workers"] = 0
    cfg["seed"] = SEED
    return build_dataloaders(cfg)


print("Thiết bị:", DEVICE)
print("Torch:", torch.__version__)
