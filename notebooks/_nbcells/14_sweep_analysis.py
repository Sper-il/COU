# === 14. Phân tích kết quả sweep: cấu hình nào tốt nhất? ===

plot_config_comparison(SWEEP_RESULTS)
plot_learning_curves_grid(SWEEP_HISTORIES)

BEST_NAME = SWEEP_DF.iloc[0]["name"]
BEST_ROW = SWEEP_DF.iloc[0]
print(f"Cấu hình tốt nhất theo val MAE: {BEST_NAME}")
print(SWEEP_DF.iloc[0].to_string())

# Phân tích thêm: yếu tố nào ảnh hưởng mạnh nhất
print("\n" + "=" * 70)
print("PHÂN TÍCH YẾU TỐ")
print("=" * 70)

for arch in SWEEP_DF["arch"].unique():
    sub = SWEEP_DF[SWEEP_DF["arch"] == arch]
    if len(sub) > 1:
        spread = sub["val_mae"].max() - sub["val_mae"].min()
        print(f"{arch:<18} tốt nhất {sub['val_mae'].min():.4f} | xấu nhất {sub['val_mae'].max():.4f} "
              f"| chênh lệch {spread:.4f} °C")

lr_sub = SWEEP_DF[SWEEP_DF["arch"] == "lstm_s2s"]
if len(lr_sub) > 1:
    print("\nTác động của learning rate (LSTM S2S):")
    for _, r in lr_sub.iterrows():
        print(f"  lr = {r['lr']:.0e} → val MAE {r['val_mae']:.4f} °C")

# So sánh 3 kiến trúc ở cùng cấu hình gốc
print("\nSo sánh 3 kiến trúc (cấu hình gốc):")
base = SWEEP_DF[SWEEP_DF["name"].isin(
    ["lstm_s2s_goc", "attn_bahdanau_goc", "transformer_goc"])]
if len(base) == 3:
    print(base[["name", "val_mae", "val_rmse", "params", "train_time_s"]].to_string(index=False))
