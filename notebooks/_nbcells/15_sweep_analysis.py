# === 15. Phân tích kết quả sweep: cấu hình nào tốt nhất? ===

plot_config_comparison(SWEEP_RESULTS)
plot_learning_curves_grid(SWEEP_HISTORIES)

# ------------------------------------------------------------------
# 1. Bảng xếp hạng tổng thể
# ------------------------------------------------------------------
BEST_ROW = SWEEP_DF.iloc[0]
BEST_NAME = BEST_ROW["name"]
print("=" * 70)
print("BẢNG XẾP HẠNG TỔNG THỂ THEO VAL MAE")
print("=" * 70)
print(SWEEP_DF[["name", "group", "value", "val_mae", "val_rmse",
                "best_epoch", "params", "train_time_s"]].to_string(index=False))

# ------------------------------------------------------------------
# 2. Phân tích từng nhóm siêu tham số: giá trị nào tốt nhất?
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("PHÂN TÍCH TỪNG NHÓM SIÊU THAM SỐ")
print("=" * 70)

# Kiểu đúng cho từng nhóm: đọc từ pandas DataFrame nên `num_layers` ra
# np.float64 — mà nn.LSTM yêu cầu int. Ép kiểu ngay tại đây.
GROUP_CAST = {
    "lr": float,
    "num_layers": int,
    "dropout": float,
    "teacher_forcing": float,
}

# Lưu giá trị tốt nhất của mỗi nhóm để ghép cấu hình tối ưu
BEST_PER_GROUP = {}
for group, values in SWEEP_GROUPS.items():
    sub = SWEEP_DF[SWEEP_DF["group"] == group]
    if sub.empty:
        continue
    best = sub.loc[sub["val_mae"].idxmin()]
    worst = sub.loc[sub["val_mae"].idxmax()]
    spread = worst["val_mae"] - best["val_mae"]
    cast = GROUP_CAST.get(group, lambda v: v)
    BEST_PER_GROUP[group] = cast(best["value"])
    print(f"\n{GROUP_LABELS[group]}  ({len(sub)} giá trị)")
    print(f"  tốt nhất : {best['value']}  → val MAE {best['val_mae']:.4f} °C")
    print(f"  xấu nhất : {worst['value']}  → val MAE {worst['val_mae']:.4f} °C")
    print(f"  chênh lệch: {spread:.4f} °C  "
          f"({'ảnh hưởng lớn' if spread > 0.05 else 'ảnh hưởng nhỏ'})")

# ------------------------------------------------------------------
# 3. Ghép cấu hình tối ưu: lấy giá trị tốt nhất của MỖI nhóm
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("CẤU HÌNH TỐI ƯU (ghép giá trị tốt nhất của từng nhóm)")
print("=" * 70)

OPTIMAL_CFG = {
    "name": "toi_uu_gop",
    "arch": BASE_ARCH,
}
for group, value in BEST_PER_GROUP.items():
    OPTIMAL_CFG[group] = value
    print(f"  {GROUP_LABELS[group]:<28} = {value}")

print("\nCấu hình gốc để so sánh:")
print(f"  {GROUP_LABELS['lr']:<28} = {DEFAULT_CFG['lr']}")
print(f"  {GROUP_LABELS['num_layers']:<28} = {DEFAULT_CFG.get('num_layers', 2)}")
print(f"  {GROUP_LABELS['dropout']:<28} = {DEFAULT_CFG.get('dropout', 0.1)}")
print(f"  {GROUP_LABELS['teacher_forcing']:<28} = {DEFAULT_CFG['teacher_forcing']}")

# Nếu ghép ra đúng bằng cấu hình gốc thì cảnh báo người dùng
_base_name = "_".join([f"{k}_{v}" for k, v in BEST_PER_GROUP.items()])
if _base_name in set(SWEEP_DF["name"]):
    print(f"\nGhi chú: cấu hình tối ưu trùng với cấu hình gốc ({_base_name}) — "
          f"các yếu tố không ảnh hưởng đáng kể tới chất lượng.")

# Cấu hình dùng cho lần chạy chính: ghép tối ưu, giữ kiến trúc nền
OPTIMAL_SPEC = {k: v for k, v in OPTIMAL_CFG.items() if k != "name"}
print("\nCấu hình sẽ dùng cho lần chạy 30 epoch:")
print(f"  {OPTIMAL_SPEC}")
