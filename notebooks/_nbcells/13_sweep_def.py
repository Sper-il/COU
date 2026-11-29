# === 13. Sweep siêu tham số (4 nhóm × 4–5 giá trị, 15 epoch mỗi cấu hình) ===

# ------------------------------------------------------------------
# Thiết kế sweep
# ------------------------------------------------------------------
# Quét 4 nhóm siêu tham số, mỗi nhóm 4–5 giá trị. Mỗi lần chạy chỉ thay
# ĐÚNG MỘT yếu tố so với cấu hình gốc (one-factor-at-a-time) nên biết chính
# xác yếu tố nào làm thay đổi chất lượng.
#
# Cấu hình gốc lấy từ `configs/train_config.yaml`.
# Kiến trúc gốc: LSTM Encoder–Decoder (mức Must của đề) — đây là nền để
# so sánh, các mở rộng Attention / Transformer được đánh giá ở ô 18.
#
# Lưu ý: sweep CHỈ chạy trên tập kiểm định 2015. Tập kiểm thử 2016 giữ lại
# để đánh giá một lần cuối, tránh rò rỉ thông tin.
DEFAULT_CFG = {
    "epochs": 15,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "teacher_forcing": 0.5,
    "teacher_forcing_decay_epochs": 5,
    "teacher_forcing_warmup_epochs": 1,
    "teacher_forcing_min": 0.0,
    "clip": 1.0,
    "early_stop": 15,
    "seed": SEED,
    "scheduler": {"lr_factor": 0.5, "lr_patience": 3, "min_lr": 1e-6},
}

# Tham số khởi tạo mô hình theo từng kiến trúc (khớp configs/model_config.yaml)
ARCH_KWARGS = {
    "lstm_s2s": {"input_dim": 15, "hidden_dim": 128, "num_layers": 2, "dropout": 0.1, "pred_len": 144},
    "lstm_attention": {"input_dim": 15, "hidden_dim": 128, "num_layers": 2, "dropout": 0.1, "pred_len": 144},
    "mini_transformer": {"input_dim": 15, "d_model": 64, "nhead": 4, "num_layers": 2, "dropout": 0.1, "pred_len": 144},
}

# Các khoá có thể ghi đè trong cấu hình sweep (dùng cho make_kwargs)
ARCH_KEYS = ("hidden_dim", "num_layers", "dropout", "d_model", "nhead")

# Kiểu dữ liệu bắt buộc cho từng tham số mô hình (nn.LSTM / nn.Transformer
# yêu cầu đúng kiểu, không chấp nhận np.float64)
INT_CAST_KEYS = ("hidden_dim", "num_layers", "d_model", "nhead")
FLOAT_CAST_KEYS = ("dropout",)

# Kiến trúc dùng làm nền cho toàn bộ sweep
BASE_ARCH = "lstm_s2s"


def make_cfg(spec, epochs, early_stop=None, decay_epochs=10):
    """Dựng cấu hình huấn luyện từ một spec của sweep (copy sâu 2 tầng)."""
    cfg = dict(DEFAULT_CFG)
    cfg["scheduler"] = dict(DEFAULT_CFG["scheduler"])
    cfg.update({k: v for k, v in spec.items() if k not in ("name", "arch")})
    cfg["epochs"] = epochs
    if early_stop is not None:
        cfg["early_stop"] = early_stop
    cfg["teacher_forcing_decay_epochs"] = decay_epochs
    return cfg


def make_kwargs(arch, cfg):
    """Tham số khởi tạo mô hình theo kiến trúc và các override trong cfg.

    Ép kiểu cho các tham số nguyên: giá trị đọc từ pandas DataFrame ra
    `np.float64` (ví dụ `num_layers = 2.0`), mà `nn.LSTM` yêu cầu `int`.
    """
    kwargs = dict(ARCH_KWARGS[arch])
    for key in ARCH_KEYS:
        if key in cfg:
            value = cfg[key]
            if key in INT_CAST_KEYS:
                value = int(value)
            elif key in FLOAT_CAST_KEYS:
                value = float(value)
            kwargs[key] = value
    return kwargs


# ------------------------------------------------------------------
# 4 nhóm siêu tham số, mỗi nhóm 4–5 giá trị
# ------------------------------------------------------------------
# Nhóm 1 — Learning rate: tốc độ học, quyết định mô hình hội tụ nhanh hay chậm.
# Nhóm 2 — Số lớp ẩn: độ sâu của encoder/decoder, đánh đổi sức mạnh với quá khớp.
# Nhóm 3 — Dropout: chống quá khớp trên tập huấn luyện 2009–2014.
# Nhóm 4 — Teacher forcing: chiến lược chống exposure bias (sai số tích luỹ).
SWEEP_GROUPS = {
    "lr": [1e-4, 3e-4, 1e-3, 3e-3],
    "num_layers": [1, 2, 3, 4],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "teacher_forcing": [0.0, 0.3, 0.5, 0.8],
}

# Nhãn tiếng Việt cho từng nhóm (dùng khi in báo cáo)
GROUP_LABELS = {
    "lr": "Tốc độ học (learning rate)",
    "num_layers": "Số lớp ẩn (num_layers)",
    "dropout": "Dropout",
    "teacher_forcing": "Teacher forcing khởi đầu",
}


def build_sweep():
    """Dựng danh sách cấu hình sweep từ 4 nhóm siêu tham số.

    Mỗi cấu hình chỉ ghi đè MỘT tham số so với `DEFAULT_CFG`, nhờ đó kết
    quả từng nhóm đọc ra độc lập (one-factor-at-a-time).

    Nhóm "lr" chạy trên kiến trúc gốc. Ba nhóm còn lại cũng chạy trên kiến
    trúc gốc để so sánh công bằng; ô phân tích sẽ ghép lại thành cấu hình
    tối ưu (lấy giá trị tốt nhất của mỗi nhóm).
    """
    specs = []
    for group, values in SWEEP_GROUPS.items():
        for v in values:
            spec = {
                "name": f"{group}_{v}",
                "arch": BASE_ARCH,
                "group": group,
                "value": v,
            }
            spec[group] = v
            specs.append(spec)
    return specs


SWEEP = build_sweep()

print(f"Sweep gồm {len(SWEEP)} cấu hình × {DEFAULT_CFG['epochs']} epoch trên {DEVICE}")
print("Các nhóm siêu tham số được quét:")
for g, vals in SWEEP_GROUPS.items():
    print(f"  - {GROUP_LABELS[g]}: {len(vals)} giá trị → {vals}")
print("Lưu ý: chỉ chạy sweep trên tập kiểm định 2015; tập kiểm thử 2016 giữ lại để đánh giá một lần cuối.")
