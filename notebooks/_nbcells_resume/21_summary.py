# === 21. Tổng kết và kiểm tra nghiệm thu ===

# Ô này cần các biến `final_metrics`, `COMPARE_DF`, `latency_df` được tạo ở
# các ô 18/19/20. Nếu bạn nhảy cóc tới ô này (hoặc chạy lại notebook mới),
# tự nạp lại từ các file kết quả đã lưu trong `results/` — không cần train lại.

def _load_if_missing(name: str, path: str, loader):
    """Gán biến `name` vào globals() từ file nếu biến đó chưa tồn tại."""
    if name in globals():
        return globals()[name]
    p = Path(path)
    if not p.exists():
        raise NameError(
            f"Biến `{name}` chưa tồn tại và không tìm thấy {path}. "
            f"Hãy chạy lần lượt các ô 16 → 17 → 18 → 19 → 20 trước ô tổng kết.")
    value = loader(p)
    globals()[name] = value
    print(f"  [tự nạp] {name} từ {path}")
    return value


def _load_optional(name: str, path: str, loader, empty):
    """Nạp biến từ file nếu có; nếu không trả về giá trị rỗng + ghi chú."""
    if name in globals():
        return globals()[name]
    p = Path(path)
    if p.exists():
        value = loader(p)
        print(f"  [tự nạp] {name} từ {path}")
    else:
        value = empty
        print(f"  [bỏ qua] {name}: chưa có {path} (hãy chạy ô tương ứng để có số liệu)")
    globals()[name] = value
    return value


print("  Kiểm tra các biến đầu vào của ô tổng kết:")
final_metrics = _load_if_missing(
    "final_metrics", "results/final_metrics.json",
    lambda p: json.loads(p.read_text(encoding="utf-8")))
COMPARE_DF = _load_optional(
    "COMPARE_DF", "results/compare_architectures.csv", pd.read_csv, pd.DataFrame())
latency_df = _load_optional(
    "latency_df", "results/latency.csv", pd.read_csv, pd.DataFrame())

print("=" * 74)
print("TỔNG KẾT KẾT QUẢ")
print("=" * 74)

print("\n[1] Cấu hình tối ưu (ghép giá trị tốt nhất của 4 nhóm siêu tham số,")
print("    chọn trên tập kiểm định 2015):")
for group, value in BEST_PER_GROUP.items():
    print(f"    {GROUP_LABELS[group]:<28} = {value}")
print(f"    Cấu hình tốt nhất trong sweep: {BEST_NAME} "
      f"| val MAE = {BEST_ROW['val_mae']:.4f} °C")

print("\n[2] Kết quả kiểm thử 2016 của lần chạy chính:")
for k, label, thr in (("mae", "MAE toàn tầm", THRESHOLDS["mae"]),
                      ("rmse", "RMSE toàn tầm", THRESHOLDS["rmse"]),
                      ("mae_h24", "MAE@24", THRESHOLDS["mae_h24"]),
                      ("mae_h144", "MAE@144", THRESHOLDS["mae_h144"])):
    v = final_metrics[k]
    print(f"    {label:<16}{v:8.4f} °C  (≤ {thr})  → {'ĐẠT' if v <= thr else 'KHÔNG ĐẠT'}")
for k, label in (("persistence_mae", "Persistence"),
                 ("seasonal_naive_mae", "Seasonal-naive")):
    beat = final_metrics["mae"] < final_metrics[k]
    print(f"    {label:<16}{final_metrics[k]:8.4f} °C  → "
          f"{'ĐẠT (đã vượt)' if beat else 'KHÔNG ĐẠT'}")
print("    MAE theo tầm: " + " | ".join(
    f"@{h} = {final_metrics[f'mae_h{h}']:.3f} °C" for h in HORIZONS))
print(f"    Giá trị ngoài biên vật lý: {final_metrics['out_of_bounds_count']}")

print("\n[3] So sánh 3 kiến trúc (tập kiểm thử 2016):")
display(COMPARE_DF.round(4))

print("\n[4] Độ trễ suy luận:")
display(latency_df)

print("\n[5] File kết quả đã lưu:")
for p in ("results/sweep_results.csv", "results/compare_architectures.csv",
          "results/latency.csv", "results/final_metrics.json", "results/final_model.pt"):
    print(f"    {p}")

print("\n[6] So sánh với mốc EDA:")
print(f"    persistence EDA 2016   : {PERSISTENCE_2016:.4f} °C")
print(f"    seasonal-naive EDA 2016: {SEASONAL_2016:.4f} °C")
print(f"    mô hình của bạn        : {final_metrics['mae']:.4f} °C")
