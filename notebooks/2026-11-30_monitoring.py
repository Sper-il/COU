"""Đánh giá giám sát (monitoring) từ các kết quả đã lưu trong `results/`.

Chạy: python notebooks/2026-11-30_monitoring.py

Nguồn số liệu (không train lại, không gõ tay):
- results/sweep_results.csv          — 16 cấu hình × 15 epoch
- results/final_metrics.json         — lần chạy chính 30 epoch
- results/compare_architectures.csv  — so sánh 3 kiến trúc
- results/latency.csv                — độ trễ suy luận

Xuất các hình PNG vào results/monitoring/ và bảng tóm tắt monitoring.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
OUT = RESULTS / "monitoring"
OUT.mkdir(exist_ok=True)

# Font hỗ trợ tiếng Việt có dấu trên Windows (để tiêu đề hình không bị ô vuông)
plt.rcParams["font.family"] = ["Segoe UI", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    ax.set_axisbelow(True)


def _save(fig, name: str) -> Path:
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path.relative_to(ROOT)}")
    return path


def main() -> None:
    sweep = pd.read_csv(RESULTS / "sweep_results.csv")
    final = json.loads((RESULTS / "final_metrics.json").read_text(encoding="utf-8"))
    compare = pd.read_csv(RESULTS / "compare_architectures.csv")
    latency = pd.read_csv(RESULTS / "latency.csv")

    print("Đang vẽ biểu đồ monitoring:")

    # 1. Giám sát sweep: MAE/RMSE của 16 cấu hình, xếp theo val MAE
    s = sweep.sort_values("val_mae").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(s))
    ax.bar(x - 0.2, s["val_mae"], 0.4, label="val MAE", color="steelblue")
    ax.bar(x + 0.2, s["val_rmse"], 0.4, label="val RMSE", color="indianred")
    ax.axhline(final["mae"], ls="--", color="navy", lw=1.2,
               label=f"MAE kiểm thử 2016 ({final['mae']:.3f} °C)")
    ax.set_xticks(x)
    ax.set_xticklabels(s["name"], rotation=45, ha="right", fontsize=8)
    _style(ax, "Giám sát sweep: sai số kiểm định 2015 theo cấu hình",
           "cấu hình (xếp theo val MAE)", "°C")
    ax.legend(fontsize=9)
    _save(fig, "01_giam_sat_sweep.png")

    # 2. Giám sát theo nhóm siêu tham số: giá trị tốt nhất / xấu nhất
    groups = ["lr", "num_layers", "dropout", "teacher_forcing"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, group in zip(axes.ravel(), groups):
        sub = sweep[sweep["group"] == group].sort_values("value")
        ax.plot(sub["value"].astype(float), sub["val_mae"], "o-", color="steelblue", ms=6)
        ax.set_title(group, fontsize=11, fontweight="bold")
        ax.set_xlabel("giá trị")
        ax.set_ylabel("val MAE (°C)")
        ax.grid(alpha=0.3)
    fig.suptitle("Giám sát mức ảnh hưởng của từng nhóm siêu tham số", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = OUT / "02_giam_sat_nhom_tham_so.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path.relative_to(ROOT)}")

    # 3. Giám sát sai số theo tầm dự báo: mô hình vs 2 đường cơ sở
    horizons = [1, 24, 72, 144]
    model = [final[f"mae_h{h}"] for h in horizons]
    pers = [final[f"persistence_mae_h{h}"] for h in horizons]
    seas = [final[f"seasonal_naive_mae_h{h}"] for h in horizons]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(horizons, model, "o-", ms=7, lw=2, color="steelblue", label="mô hình (30 epoch)")
    ax.plot(horizons, pers, "s--", ms=6, color="indianred", label="persistence")
    ax.plot(horizons, seas, "^--", ms=6, color="seagreen", label="seasonal-naive")
    ax.axhline(1.5, ls=":", color="navy", label="ngưỡng MAE 1,5 °C")
    ax.set_xticks(horizons)
    _style(ax, "Giám sát sai số theo tầm dự báo (tập kiểm thử 2016)",
           "bước dự báo (10 phút)", "MAE (°C)")
    ax.legend(fontsize=9)
    _save(fig, "03_giam_sat_theo_tam.png")

    # 4. Giám sát so sánh 3 kiến trúc: MAE toàn tầm + theo tầm
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    x = np.arange(len(compare))
    ax.bar(x, compare["mae"], 0.55, color=["steelblue", "indianred", "seagreen"])
    ax.set_xticks(x)
    ax.set_xticklabels(compare["arch"], rotation=15, ha="right", fontsize=9)
    _style(ax, "MAE toàn tầm theo kiến trúc", "kiến trúc", "MAE (°C)")

    ax = axes[1]
    for _, row in compare.iterrows():
        ax.plot(horizons, [row[f"mae_h{h}"] for h in horizons], "o-", ms=5,
                label=row["arch"])
    ax.set_xticks(horizons)
    _style(ax, "Sai số theo tầm và kiến trúc", "bước dự báo (10 phút)", "MAE (°C)")
    ax.legend(fontsize=9)
    fig.suptitle("Giám sát so sánh 3 kiến trúc", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = OUT / "04_giam_sat_kien_truc.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path.relative_to(ROOT)}")

    # 5. Giám sát độ trễ suy luận
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(latency["arch"], latency["latency_ms"],
                  color=["steelblue", "indianred", "seagreen"])
    ax.axhline(100, ls="--", color="crimson", label="ngưỡng 100 ms")
    for bar, v in zip(bars, latency["latency_ms"]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.2f}",
                ha="center", fontsize=9)
    _style(ax, "Giám sát độ trễ suy luận (≤ 100 ms/mẫu)", "kiến trúc", "ms/mẫu")
    ax.legend(fontsize=9)
    _save(fig, "05_giam_sat_do_tre.png")

    # 6. Bảng tóm tắt monitoring
    rows = []
    for _, r in sweep.sort_values("val_mae").head(5).iterrows():
        rows.append({"hạng_mục": "sweep tốt nhất", "tên": r["name"],
                     "chỉ_số": "val MAE", "giá_trị": round(float(r["val_mae"]), 4),
                     "đơn_vị": "°C"})
    for key, label in (("mae", "MAE toàn tầm"), ("rmse", "RMSE toàn tầm"),
                       ("mae_h24", "MAE@24"), ("mae_h144", "MAE@144")):
        rows.append({"hạng_mục": "train chính 30 epoch", "tên": "toi_uu_gop",
                     "chỉ_số": label, "giá_trị": round(float(final[key]), 4),
                     "đơn_vị": "°C"})
    for _, r in compare.iterrows():
        rows.append({"hạng_mục": "so sánh kiến trúc", "tên": r["arch"],
                     "chỉ_số": "MAE toàn tầm", "giá_trị": round(float(r["mae"]), 4),
                     "đơn_vị": "°C"})
    for _, r in latency.iterrows():
        rows.append({"hạng_mục": "độ trễ", "tên": r["arch"],
                     "chỉ_số": "latency", "giá_trị": round(float(r["latency_ms"]), 2),
                     "đơn_vị": "ms"})
    monitor = pd.DataFrame(rows)
    csv_path = OUT / "monitoring.csv"
    monitor.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"  → {csv_path.relative_to(ROOT)}")
    print(f"\nHoàn tất: {len(list(OUT.glob('*.png')))} hình + monitoring.csv")


if __name__ == "__main__":
    main()
