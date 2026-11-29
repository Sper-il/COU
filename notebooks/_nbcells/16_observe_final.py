# === 16. Quan sát chi tiết quá trình train của lần chạy chính ===

plot_training_curves(final_res["history"], title=f"Quan sát lần chạy chính - {BEST_NAME}")

# Bảng số liệu từng epoch
final_df = pd.DataFrame(final_res["history"])
print("Bảng chi tiết từng epoch:")
display(final_df[["epoch", "train_loss", "val_loss", "train_mae", "val_mae",
                  "teacher_forcing", "lr", "train_time_s", "val_time_s"]].round(5))

# Nhận xét tự động dựa trên đường cong
best_h = min(final_res["history"], key=lambda h: h["val_loss"])
last_h = final_res["history"][-1]
train_gap_last = last_h["train_loss"] - last_h["val_loss"]
val_mae_best = best_h["val_mae"]

print("\n" + "=" * 70)
print("DIỄN GIẢI QUÁ TRÌNH TRAIN")
print("=" * 70)
print(f"Epoch tốt nhất         : {best_h['epoch']} (val loss {best_h['val_loss']:.5f})")
print(f"Val loss cuối cùng     : {last_h['val_loss']:.5f} sau {len(final_res['history'])} epoch")
print(f"Val MAE tốt nhất       : {val_mae_best:.5f} (đơn vị chuẩn hóa)")
if train_gap_last < -0.005:
    print("→ Dấu hiệu QUÁ KHỚP: val loss thấp hơn train loss, mô hình đang chưa hội tụ.")
elif train_gap_last > 0.02:
    print("→ Dấu hiệu QUÁ KHỚP: train loss cao hơn val loss, cần chỉnh regularization.")
else:
    print("→ Train và val khớp nhau, chưa thấy hiện quá khớp rõ rệt.")
if last_h["teacher_forcing"] <= 0.01:
    print("→ Teacher forcing đã về 0: mô hình đã được huấn luyện ở đúng chế độ tự hồi tiếp.")
else:
    print(f"→ Teacher forcing còn {last_h['teacher_forcing']:.3f}, chưa về 0 hoàn toàn.")
if len(final_res["history"]) < FINAL_CFG["epochs"]:
    print(f"→ Đã dừng sớm sau {len(final_res['history'])} epoch (val loss không cải thiện).")
else:
    print("→ Đã chạy hết số epoch cho phép.")
