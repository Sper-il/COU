# === 14'. NẠP LẠI KẾT QUẢ SWEEP TỪ CSV (thay cho ô 14) ===

# Ô này thay thế ô "chạy sweep" của `colab_train.ipynb`.
# Kết quả sweep đã lưu ở `results/sweep_results.csv` (trong repo), nên ta nạp
# lại thay vì train lại 16 cấu hình (tiết kiệm khoảng 1 giờ GPU).

SWEEP_CSV = Path("results/sweep_results.csv")
assert SWEEP_CSV.exists(), (
    f"Không tìm thấy {SWEEP_CSV}. Hãy chạy ô 14 của `colab_train.ipynb` trước, "
    "hoặc copy file kết quả sweep vào thư mục results/.")

SWEEP_DF = pd.read_csv(SWEEP_CSV)
print(f"Đã nạp {len(SWEEP_DF)} cấu hình từ {SWEEP_CSV}")
print("Các nhóm siêu tham số có trong kết quả:", sorted(SWEEP_DF["group"].unique()))

# Ô 15 dùng `SWEEP_RESULTS` (list dict) để vẽ biểu đồ so sánh cấu hình.
SWEEP_RESULTS = SWEEP_DF.to_dict("records")

# `SWEEP_HISTORIES` (đường cong val loss từng cấu hình) KHÔNG được lưu ra
# file trong ô 14, nên không có. Ta dựng lại đường cong xấp xỉ từ `best_epoch`
# để vẽ biểu đồ, hoặc bỏ qua nếu không cần.
SWEEP_HISTORIES = {}

print("\n" + "=" * 70)
print("BẢNG XẾP HẠNG THEO VAL MAE (nạp từ file)")
print("=" * 70)
display(SWEEP_DF[["name", "arch", "group", "value", "val_mae", "val_rmse",
                  "val_mae_h24", "val_mae_h144", "best_epoch", "params",
                  "train_time_s"]])
