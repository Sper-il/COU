"""Kiểm tra đầy đủ chuỗi ô của notebook Colab (dùng tập con để chạy nhanh).

Chạy: python notebooks/_verify_nb.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NB = ROOT / "notebooks" / "colab_train.ipynb"


def find_cell(code: list[str], pattern: str) -> int:
    """Tìm chỉ số ô đầu tiên có mã khớp regex (nhiều dòng)."""
    for i, src in enumerate(code):
        if re.search(pattern, src, flags=re.MULTILINE):
            return i
    raise LookupError(f"Không tìm thấy ô khớp: {pattern}")


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    print(f"Số ô code: {len(code)}")
    ns: dict = {}

    # --- 1. Các ô định nghĩa (chạy theo thứ tự) ---
    # BỎ QUA ô clone: khi kiểm thử tại máy, clone sẽ tải cả repo về đĩa.
    setup = [
        (r"^import torch$", "ô kiểm tra torch"),
        (r"urllib\.request\.urlretrieve|Đã có CSV trong repo", "ô tải dữ liệu"),
        (r"from src\.data\.dataset import", "ô cấu hình chung"),
        (r"LOADERS = load_data\(\)", "ô dựng DataLoader"),
        (r"def baseline_report", "ô đường cơ sở"),
        (r"def train_loop", "ô hàm huấn luyện"),
        (r"def evaluate_model", "ô đánh giá"),
        (r"def plot_training_curves", "ô vẽ đường cong"),
        (r"def plot_config_comparison", "ô vẽ so sánh"),
        (r"^DEFAULT_CFG = \{", "ô định nghĩa sweep"),
    ]
    for pattern, label in setup:
        i = find_cell(code, pattern)
        exec(compile(code[i], f"cell{i}", "exec"), ns)
        print(f"[OK] {label} (ô {i})")

    # Ô clone: chỉ kiểm tra cú pháp, KHÔNG chạy thật (tránh tải cả repo)
    i = find_cell(code, r"subprocess\.run\(\[\"git\", \"clone\"")
    compile(code[i], f"cell{i}", "exec")  # ném SyntaxError nếu có
    print(f"[OK] ô clone repo (ô {i}) — chỉ kiểm tra cú pháp, không chạy thật")

    # --- 2. Thay bằng tập con để verify nhanh (giữ _meta cho ô đánh giá) ---
    full = ns["LOADERS"]
    small = dict(full)
    for name in ("train", "val", "test"):
        small[name] = list(full[name])[:2]
    ns["LOADERS"] = small
    print("[OK] đã thay bằng tập con (2 lô/bộ) để verify")

    # --- 3. Rút gọn sweep: 3 cấu hình (3 nhóm, gồm num_layers để bắt lỗi kiểu), 1 epoch ---
    ns["SWEEP"] = [
        {"name": "lr_0.001", "arch": "lstm_s2s", "group": "lr", "value": 1e-3, "lr": 1e-3},
        {"name": "num_layers_2", "arch": "lstm_s2s", "group": "num_layers",
         "value": 2, "num_layers": 2},
        {"name": "dropout_0.1", "arch": "lstm_s2s", "group": "dropout",
         "value": 0.1, "dropout": 0.1},
    ]
    ns["DEFAULT_CFG"]["epochs"] = 1
    ns["DEFAULT_CFG"]["early_stop"] = 1

    # 4. ô chạy sweep + ô phân tích
    i = find_cell(code, r"^SWEEP_RESULTS = \[\]")
    exec(compile(code[i], f"cell{i}", "exec"), ns)
    i = find_cell(code, r"plot_config_comparison\(SWEEP_RESULTS\)")
    exec(compile(code[i], f"cell{i}", "exec"), ns)
    print("[OK] ô sweep + phân tích")

    # Kiểm tra kiểu dữ liệu: nn.LSTM yêu cầu `num_layers` là int, không phải
    # np.float64 (lỗi thật đã gặp khi chạy trên Colab).
    for group, value in ns["BEST_PER_GROUP"].items():
        if group == "num_layers":
            assert isinstance(value, (int, np.integer)), (
                f"num_layers phải là int, đang là {type(value).__name__}")
    for key in ns["INT_CAST_KEYS"]:
        assert isinstance(ns["ARCH_KWARGS"]["lstm_s2s"].get(key, 1), (int, np.integer)), (
            f"{key} trong ARCH_KWARGS phải là int")

    # Mô phỏng đúng lỗi gặp trên Colab: giá trị đọc từ pandas DataFrame ra
    # np.float64, truyền vào make_kwargs phải được ép về int.
    _bad_cfg = dict(ns["DEFAULT_CFG"])
    _bad_cfg["num_layers"] = np.float64(2.0)
    _bad_cfg["dropout"] = np.float64(0.1)
    _kw = ns["make_kwargs"]("lstm_s2s", _bad_cfg)
    assert isinstance(_kw["num_layers"], int), (
        f"make_kwargs phải ép num_layers về int, đang là {type(_kw['num_layers']).__name__}")
    assert isinstance(_kw["dropout"], float), (
        f"make_kwargs phải ép dropout về float, đang là {type(_kw['dropout']).__name__}")
    # và phải dựng được mô hình thật (nơi lỗi TypeError từng xảy ra)
    _m = ns["build_model"]("lstm_s2s", **_kw)
    print("[OK] kiểu dữ liệu tham số đúng (num_layers=int kể cả khi là np.float64)")

    # 5. ô train chính: chạy 2 epoch thay vì 30
    i = find_cell(code, r"^FINAL_CFG = make_cfg")
    src = code[i].replace("epochs=30", "epochs=2")
    exec(compile(src, f"cell{i}", "exec"), ns)
    print("[OK] ô train chính")

    # Kịch bản thực tế trên Colab: ô 13 ĐÃ chạy với phiên bản cũ (chưa ép kiểu),
    # nên `make_kwargs` trong bộ nhớ vẫn trả về np.float64. Ô 16 phải tự ép
    # được mà không cần chạy lại ô 13.
    _old_make_kwargs = ns["make_kwargs"]

    def _legacy_make_kwargs(arch, cfg):
        """Bản cũ: không ép kiểu (giống ô 13 trước khi sửa)."""
        kwargs = dict(ns["ARCH_KWARGS"][arch])
        for key in ns["ARCH_KEYS"]:
            if key in cfg:
                kwargs[key] = cfg[key]
        return kwargs

    ns["make_kwargs"] = _legacy_make_kwargs
    _legacy_kw = ns["make_kwargs"]("lstm_s2s", _bad_cfg)
    assert isinstance(_legacy_kw["num_layers"], np.floating), (
        "Bản legacy phải trả np.float64 để mô phỏng đúng lỗi")
    # ô 16 phải ép được dù hàm make_kwargs trong bộ nhớ là bản cũ
    _fixed_kw = ns["cast_model_kwargs"](_legacy_kw)
    assert isinstance(_fixed_kw["num_layers"], int), (
        "cast_model_kwargs phải ép num_layers về int")
    _m2 = ns["build_model"]("lstm_s2s", **_fixed_kw)
    ns["make_kwargs"] = _old_make_kwargs
    print("[OK] ô train chính tự ép kiể được kể cả khi ô 13 đã chạy bản cũ")

    # 6. ô quan sát
    i = find_cell(code, r"plot_training_curves\(final_res")
    exec(compile(code[i], f"cell{i}", "exec"), ns)
    print("[OK] ô quan sát")

    # 7. ô đánh giá cuối
    i = find_cell(code, r"final_metrics, preds_c, targets_c = evaluate_model")
    exec(compile(code[i], f"cell{i}", "exec"), ns)
    print("[OK] ô đánh giá cuối")

    # 8. ô so sánh kiến trúc: rút gọn còn 1 kiến trúc + 1 epoch
    i = find_cell(code, r"^COMPARE_ARCHS = ")
    src = (code[i]
           .replace('COMPARE_ARCHS = ["lstm_s2s", "lstm_attention", "mini_transformer"]',
                    'COMPARE_ARCHS = ["lstm_s2s"]')
           .replace("COMPARE_EPOCHS = 15", "COMPARE_EPOCHS = 1"))
    exec(compile(src, f"cell{i}", "exec"), ns)
    print("[OK] ô so sánh kiến trúc")

    # 9. ô đo độ trễ
    i = find_cell(code, r"^def measure_latency")
    exec(compile(code[i], f"cell{i}", "exec"), ns)
    print("[OK] ô đo độ trễ")

    # 10. ô tổng kết
    i = find_cell(code, r"TỔNG KẾT KẾT QUẢ")
    exec(compile(code[i], f"cell{i}", "exec"), ns)
    print("[OK] ô tổng kết")

    print("\n=== TẤT CẢ Ô CHẠY ĐƯỢC ===")


if __name__ == "__main__":
    main()
