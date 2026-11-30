# === 16. Huấn luyện chính 30 epoch với cấu hình tốt nhất ===

# Dùng cấu hình tối ưu đã ghép ở ô 15 (lấy giá trị tốt nhất của từng nhóm
# siêu tham số), nâng `epochs` lên 30 và bật lại `early_stop` để dừng sớm
# khi bão hoà.
best_spec = dict(OPTIMAL_SPEC)
BEST_ARCH = best_spec.get("arch", BASE_ARCH)

FINAL_CFG = make_cfg(best_spec, epochs=30, early_stop=5, decay_epochs=10)
FINAL_KWARGS = make_kwargs(BEST_ARCH, FINAL_CFG)

# Ép kiể tham số mô hình về đúng kiểu mà PyTorch yêu cầu.
# nn.LSTM cần `num_layers` là int, nhưng giá trị đọc từ pandas DataFrame ra
# np.float64 (ví dụ 2.0) → TypeError: 'numpy.float64' object cannot be
# interpreted as an integer. Ép tại đây để ô này chạy được dù ô 13 đã
# chạy trước đó với phiên bản cũ (chưa ép kiể).
INT_MODEL_KEYS = ("hidden_dim", "num_layers", "d_model", "nhead")
FLOAT_MODEL_KEYS = ("dropout",)


def cast_model_kwargs(kwargs: dict) -> dict:
    """Ép kiể tham số mô hình về đúng kiểu PyTorch yêu cầu (int / float)."""
    out = dict(kwargs)
    for k in INT_MODEL_KEYS:
        if k in out:
            out[k] = int(out[k])
    for k in FLOAT_MODEL_KEYS:
        if k in out:
            out[k] = float(out[k])
    return out


FINAL_KWARGS = cast_model_kwargs(FINAL_KWARGS)

print("=" * 70)
print(f"CHẠY CHÍNH: {best_spec.get('name', 'toi_uu_gop')} | "
      f"arch={BEST_ARCH} | 30 epoch | {DEVICE}")
print("=" * 70)
for k, v in FINAL_CFG.items():
    if k != "scheduler":
        print(f"  {k} = {v}")
print(f"  kwargs mô hình = {FINAL_KWARGS}")

set_seed(FINAL_CFG["seed"])
final_model = build_model(BEST_ARCH, **FINAL_KWARGS)
print(f"Số tham số: {count_parameters(final_model):,}")

final_res = train_loop(final_model, LOADERS, FINAL_CFG,
                       run_name=best_spec.get("name", "toi_uu_gop"), verbose=True)
final_model = final_res["model"]
print(f"Epoch tốt nhất: {final_res['best_epoch']} | val loss {final_res['best_val_loss']:.5f}")
