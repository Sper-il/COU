# === 21. Tổng kết và kiểm tra nghiệm thu ===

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
