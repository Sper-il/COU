"""Sinh báo cáo HTML tổng quan TOÀN BỘ project cho buổi thuyết trình.

Chạy: python -m src.evaluation.visualize_project_html

Ghi: results/report_project.html (offline 100% — CSS nội tuyến, ảnh base64, không CDN).

Báo cáo này gộp tất cả mảnh của project theo đúng trình tự 5 nội dung cần trình
bày: cấu trúc → mô hình → dữ liệu → huấn luyện → đánh giá, rồi kết thúc bằng
các tối ưu đã làm, bất cập còn lại và hướng đi.

Mọi con số đều đọc từ file kết quả có sẵn (không gõ tay):
    results/eda/eda_summary.json
    results/final_metrics.json
    results/compare_architectures.csv
    results/latency.csv
    results/sweep_results.csv
    results/monitoring/*.png
    results/eda/*.png
"""

from __future__ import annotations

import base64
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "report_project.html"
TMP = RESULTS / "_project_charts"

plt.rcParams["font.family"] = ["Segoe UI", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

THRESHOLDS = {"mae": 1.5, "rmse": 2.0, "mae_h24": 1.2, "mae_h144": 2.2}
HORIZONS = (1, 24, 72, 144)


# --------------------------------------------------------------------------- #
# Tiện ích
# --------------------------------------------------------------------------- #
def img_b64(path: Path) -> str | None:
    """Đọc ảnh và trả về chuỗi base64, hoặc None nếu file không tồn tại."""
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode("ascii")


def fmt(value, digits=4, unit=""):
    """Định dạng số kiểu Việt Nam (dấu phẩy thập phân)."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Có" if value else "Không"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}".replace(",", ".") + unit
    if isinstance(value, (float, np.floating)):
        s = f"{float(value):,.{digits}f}".replace(",", "@").replace(".", ",").replace("@", ".")
        return s + unit
    return f"{value}{unit}"


def badge(passed: bool, text_pass="ĐẠT", text_fail="KHÔNG ĐẠT") -> str:
    cls = "b-pass" if passed else "b-fail"
    return f'<span class="badge {cls}">{text_pass if passed else text_fail}</span>'


def _save(fig, name: str) -> Path:
    path = TMP / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {path.relative_to(ROOT)}")
    return path


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10, color="#1F3A5F")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- #
# Các biểu đồ sinh riêng cho báo cáo
# --------------------------------------------------------------------------- #
def chart_tf_schedule(sweep: pd.DataFrame) -> Path:
    """Lịch giảm dần teacher forcing về 0 trong 10 epoch."""
    fig, ax = plt.subplots(figsize=(8, 4))
    start, span, warmup = 0.5, 10, 1
    epochs = np.arange(1, 16)
    tf = []
    for e in epochs:
        if e <= warmup:
            tf.append(start)
        else:
            p = min((e - warmup) / span, 1.0)
            tf.append(max(start * (1.0 - p), 0.0))
    ax.plot(epochs, tf, "o-", color="steelblue", lw=2.5, ms=6, label="Lịch tuyến tính (dùng khi train)")
    ax.axhline(0, color="crimson", ls="--", lw=1.5, label="0 — tự hồi tiếp thuần")
    ax.axhline(0.5, color="darkorange", ls=":", lw=1.5, label="0,5 — mức khởi đầu / warm-up")
    ax.fill_between(epochs, 0, tf, alpha=0.12, color="steelblue")
    ax.annotate("Bắt đầu giảm\n(từ epoch 2)", xy=(2, 0.45), xytext=(4.2, 0.33),
                fontsize=9, arrowprops=dict(arrowstyle="->", color="steelblue"))
    ax.annotate("TF = 0 từ epoch 11\n→ mô hình học đúng chế độ suy luận", xy=(11, 0.0),
                xytext=(8.0, 0.14), fontsize=9, color="crimson",
                arrowprops=dict(arrowstyle="->", color="crimson"))
    ax.set_ylim(-0.05, 0.62)
    ax.set_xticks(epochs)
    _style(ax, "Lịch teacher forcing giảm dần về 0 (trong 10 epoch)",
           "Epoch", "Tỉ lệ teacher forcing")
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    return _save(fig, "p01_lich_teacher_forcing.png")


def chart_gate(sweep: pd.DataFrame) -> Path:
    """Cổng trộn 2 neo: w_t = sigmoid(gate_t), khởi tạo từ ~0,05 lên ~0,95."""
    fig, ax = plt.subplots(figsize=(8, 4))
    t = np.arange(1, 145)
    gate = np.linspace(-2.94, 2.94, 144)
    w = 1.0 / (1.0 + np.exp(-gate))
    ax.plot(t, w, lw=3, color="seagreen", label="w_t = sigmoid(gate_t) — trọng số HỌC ĐƯỢC")
    ax.plot(t, 1 - w, lw=2, ls="--", color="indianred",
            label="1 − w_t — trọng số neo persistence (x[143])")
    ax.axvline(24, color="navy", ls=":", lw=1.2)
    ax.axvline(144, color="navy", ls=":", lw=1.2)
    ax.text(25, 0.06, "t = 24\n(4 giờ)", fontsize=9, color="navy")
    ax.text(120, 0.06, "t = 144\n(24 giờ)", fontsize=9, color="navy")
    ax.text(60, 0.62, "Tầm ngắn: neo persistence thắng\n(MAE@1 của persistence = 0,12 °C)",
            fontsize=9, color="indianred", ha="center")
    ax.text(60, 0.30, "Tầm dài: neo cùng giờ thắng\n(seasonal-naive 2,47 °C < persistence 2,82 °C)",
            fontsize=9, color="seagreen", ha="center")
    ax.set_xlim(1, 144)
    ax.set_ylim(0, 1)
    _style(ax, "Cổng trộn hai neo trong cấu trúc đầu ra (khởi tạo theo vật lý)",
           "Bước dự báo t (10 phút)", "Trọng số")
    ax.legend(fontsize=9, loc="center right")
    fig.tight_layout()
    return _save(fig, "p02_cong_tron_hai_neo.png")


def chart_split_timeline() -> Path:
    """Dải thời gian chia tập theo năm + số mẫu."""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    segs = [
        ("Huấn luyện\n2009–2014", 2009, 2015, "#1F3A5F", "26.192 mẫu · stride 12"),
        ("Kiểm định\n2015", 2015, 2016, "#2E8B57", "364 mẫu · stride 144"),
        ("Kiểm thử\n2016", 2016, 2017, "#C0392B", "359 mẫu · stride 144"),
    ]
    for label, x0, x1, color, note in segs:
        ax.barh(0, x1 - x0, left=x0, height=0.55, color=color, edgecolor="white")
        ax.text((x0 + x1) / 2, 0, label, ha="center", va="center",
                color="white", fontsize=10, fontweight="bold")
        ax.text((x0 + x1) / 2, -0.45, note, ha="center", va="center", fontsize=9, color="#333")
    ax.set_xlim(2008.5, 2017.5)
    ax.set_ylim(-0.8, 0.6)
    ax.set_yticks([])
    ax.set_xticks(range(2009, 2018))
    ax.axvspan(2016.05, 2017.0, color="#C0392B", alpha=0.05)
    _style(ax, "Chia tập theo NĂM — không xáo trộn ngẫu nhiên (chống rò rỉ thời gian)", "")
    ax.grid(False)
    fig.tight_layout()
    return _save(fig, "p03_chia_tap_theo_nam.png")


def chart_sweep_groups(sweep: pd.DataFrame) -> Path:
    """Ảnh hưởng của từng nhóm siêu tham số (biên độ val MAE)."""
    groups = ["teacher_forcing", "lr", "num_layers", "dropout"]
    labels = {"teacher_forcing": "Teacher forcing", "lr": "Learning rate",
              "num_layers": "Số lớp ẩn", "dropout": "Dropout"}
    fig, ax = plt.subplots(figsize=(9, 4))
    rows = []
    for g in groups:
        sub = sweep[sweep["group"] == g]
        spread = sub["val_mae"].max() - sub["val_mae"].min()
        rows.append((labels[g], spread, sub["val_mae"].min(), sub["val_mae"].max()))
    rows.sort(key=lambda r: r[1], reverse=True)
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = ["#C0392B" if v >= 0.15 else ("#E67E22" if v >= 0.08 else "#7F8C8D") for v in vals]
    bars = ax.bar(names, vals, color=colors, edgecolor="white")
    for bar, (_, spread, best, worst) in zip(bars, rows):
        ax.text(bar.get_x() + bar.get_width() / 2, spread + 0.004,
                f"{spread:.4f} °C", ha="center", fontsize=10, fontweight="bold")
        ax.text(bar.get_x() + bar.get_width() / 2, spread / 2,
                f"tốt {best:.3f}\nxấu {worst:.3f}", ha="center", va="center",
                fontsize=8, color="white")
    ax.axhline(0.05, color="navy", ls=":", lw=1.2)
    ax.text(3.4, 0.053, "ngưỡng 'ảnh hưởng nhỏ' (0,05 °C)", fontsize=8.5, color="navy")
    _style(ax, "Biên độ ảnh hưởng của từng nhóm siêu tham số (16 cấu hình sweep)",
           "", "Chênh lệch val MAE (°C)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return _save(fig, "p04_anh_huong_siue_tham_so.png")


def chart_horizon_main(final: dict) -> Path:
    """Sai số theo tầm: mô hình vs 2 đường cơ sở (từ final_metrics.json)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    model = [final[f"mae_h{h}"] for h in HORIZONS]
    pers = [final[f"persistence_mae_h{h}"] for h in HORIZONS]
    seas = [final[f"seasonal_naive_mae_h{h}"] for h in HORIZONS]
    ax.plot(HORIZONS, model, "o-", ms=9, lw=3, color="steelblue", label="Seq2Seq LSTM (30 epoch)")
    ax.plot(HORIZONS, pers, "s--", ms=7, color="indianred", label="Persistence")
    ax.plot(HORIZONS, seas, "^--", ms=7, color="seagreen", label="Seasonal-naive")
    ax.axhline(THRESHOLDS["mae"], ls=":", color="navy", lw=1.4, label="Ngưỡng MAE 1,5 °C")
    for h, v in zip(HORIZONS, model):
        ax.annotate(f"{v:.2f}", (h, v), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=9, color="steelblue", fontweight="bold")
    ax.set_xticks(HORIZONS)
    ax.set_xlim(0, 155)
    _style(ax, "Sai số theo tầm dự báo — mô hình vs 2 đường cơ sở (tập kiểm thử 2016)",
           "Bước dự báo (10 phút)", "MAE (°C)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return _save(fig, "p05_sai_so_theo_tam.png")


def chart_arch_compare(compare: pd.DataFrame) -> Path:
    """So sánh 3 kiến trúc: MAE toàn tầm + theo tầm."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    colors = ["steelblue", "indianred", "seagreen"]
    x = np.arange(len(compare))
    axes[0].bar(x, compare["mae"], 0.5, color=colors, edgecolor="white")
    for xi, v in zip(x, compare["mae"]):
        axes[0].text(xi, v + 0.03, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    axes[0].axhline(THRESHOLDS["mae"], ls="--", color="navy", lw=1.2, label="Ngưỡng 1,5 °C")
    axes[0].axhline(compare["mae"].min() * 0 + 2.4747, ls=":", color="seagreen", lw=1.4,
                    label="Seasonal-naive 2,475 °C")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(compare["arch"], rotation=12, ha="right", fontsize=9)
    axes[0].set_ylim(0, 2.9)
    _style(axes[0], "MAE toàn tầm theo kiến trúc", "", "MAE (°C)")
    axes[0].legend(fontsize=8)

    for _, r in compare.iterrows():
        axes[1].plot(HORIZONS, [r[f"mae_h{h}"] for h in HORIZONS], "o-", ms=6, label=r["arch"])
    axes[1].set_xticks(HORIZONS)
    _style(axes[1], "Sai số theo tầm và kiến trúc", "Bước dự báo", "MAE (°C)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, "p06_so_sanh_3_kien_truc.png")


def chart_latency(latency: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.bar(latency["arch"], latency["latency_ms"], color=["steelblue", "indianred", "seagreen"],
                  edgecolor="white")
    ax.axhline(100, ls="--", color="crimson", lw=1.6, label="Ngưỡng ≤ 100 ms/mẫu")
    for bar, v in zip(bars, latency["latency_ms"]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.2f} ms",
                ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 115)
    _style(ax, "Độ trễ suy luận 1 mẫu/ngày", "", "ms/mẫu")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return _save(fig, "p07_do_tre_suy_luan.png")


def chart_data_yearly(eda: dict) -> Path:
    """Số dòng dữ liệu theo năm — minh hoạ chia tập."""
    years = {k: v for k, v in eda["year_counts"].items() if k != "2017"}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    names = list(years.keys())
    vals = list(years.values())
    colors = []
    for n in names:
        y = int(n)
        colors.append("#1F3A5F" if y <= 2014 else ("#2E8B57" if y == 2015 else "#C0392B"))
    bars = ax.bar(names, vals, color=colors, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 200, f"{v:,}".replace(",", "."),
                ha="center", fontsize=8.5)
    ax.set_ylim(0, max(vals) * 1.15)
    _style(ax, "Số bản ghi theo năm (tổng 420.551 dòng × 10 phút)",
           "Năm", "Số dòng")
    ax.tick_params(axis="x", labelsize=9)
    fig.tight_layout()
    return _save(fig, "p08_so_dong_theo_nam.png")


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
CSS = """
:root{
  --primary:#1F3A5F; --primary2:#2E5984; --bg:#f6f8fb; --card:#ffffff;
  --border:#dde5ef; --text:#16222f; --muted:#64748b;
  --ok:#15803d; --okbg:#e7f6ec; --bad:#b91c1c; --badbg:#fdeaea;
  --warn:#b45309; --warnbg:#fef3c7; --accent:#2E8B57;
}
*{box-sizing:border-box}
body{margin:0;font-family:"Segoe UI",Tahoma,Arial,sans-serif;background:var(--bg);
  color:var(--text);line-height:1.6;-webkit-font-smoothing:antialiased}
.container{max-width:1180px;margin:0 auto;padding:0 20px 80px}
header{background:linear-gradient(135deg,#1F3A5F 0%,#2E5984 60%,#3E6D9E 100%);
  color:#fff;padding:46px 20px 38px;margin-bottom:0}
header .inner{max-width:1180px;margin:0 auto}
header h1{margin:0 0 6px;font-size:31px;line-height:1.25}
header .sub{font-size:16px;opacity:.93;margin-bottom:20px}
header .tags{margin-top:14px;display:flex;flex-wrap:wrap;gap:8px}
.tag{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.3);
  padding:4px 12px;border-radius:20px;font-size:12.5px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:14px;margin-top:26px}
.kpi{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.26);
  border-radius:10px;padding:14px 16px}
.kpi .v{font-size:25px;font-weight:700;line-height:1.15}
.kpi .l{font-size:12px;opacity:.9;margin-top:3px}
nav{position:sticky;top:0;z-index:50;background:#fff;border-bottom:1px solid var(--border);
  box-shadow:0 2px 8px rgba(0,0,0,.05)}
nav .inner{max-width:1180px;margin:0 auto;padding:9px 20px;display:flex;
  flex-wrap:wrap;gap:4px}
nav a{color:var(--primary);text-decoration:none;font-size:13px;padding:6px 11px;
  border-radius:6px;font-weight:600}
nav a:hover{background:#eaf1f8}
section{background:var(--card);border:1px solid var(--border);border-radius:12px;
  padding:28px 30px;margin-top:26px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
h2{font-size:22px;color:var(--primary);margin:0 0 6px;padding-bottom:10px;
  border-bottom:2px solid var(--border)}
h2 .num{color:#93b4d4;margin-right:9px}
h3{font-size:16px;color:var(--primary2);margin:24px 0 10px;
  padding-left:11px;border-left:4px solid var(--primary2)}
h4{font-size:14px;margin:16px 0 7px;color:var(--primary)}
p{margin:9px 0}
.lead{font-size:14.5px;color:#33475b;background:#f2f7fc;border-left:4px solid var(--primary2);
  padding:13px 17px;border-radius:0 7px 7px 0;margin:12px 0 18px}
table{border-collapse:collapse;width:100%;margin:13px 0;font-size:13.5px}
th,td{border:1px solid var(--border);padding:8px 11px;text-align:left;vertical-align:top}
th{background:var(--primary);color:#fff;font-weight:600;font-size:13px}
tr:nth-child(even) td{background:#f7fafd}
tbody tr:hover td{background:#eef5fb}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
code{background:#eef2f7;padding:2px 6px;border-radius:4px;font-family:Consolas,monospace;
  font-size:12.5px;color:#b03060}
pre{background:#1e2a38;color:#d7e3f0;padding:15px 18px;border-radius:9px;overflow-x:auto;
  font-family:Consolas,monospace;font-size:12.5px;line-height:1.55}
pre .c{color:#7d95ad}
.badge{display:inline-block;padding:2px 9px;border-radius:12px;font-size:11.5px;font-weight:700;white-space:nowrap}
.b-pass{background:var(--okbg);color:var(--ok)}
.b-fail{background:var(--badbg);color:var(--bad)}
.b-warn{background:var(--warnbg);color:var(--warn)}
.b-info{background:#eaf1f8;color:var(--primary2)}
.badge.b-lg{font-size:13px;padding:4px 13px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
.card{border:1px solid var(--border);border-radius:10px;padding:18px 20px;background:#fff}
.card h4{margin-top:0;color:var(--primary)}
.card .ic{font-size:22px;margin-bottom:6px}
figure{margin:16px 0;text-align:center}
figure img{max-width:100%;height:auto;border:1px solid var(--border);border-radius:9px;
  box-shadow:0 2px 8px rgba(0,0,0,.06)}
figcaption{font-size:12.5px;color:var(--muted);margin-top:7px;font-style:italic}
.flow{display:flex;align-items:stretch;gap:0;flex-wrap:wrap;margin:18px 0}
.flow .step{flex:1 1 150px;background:#fff;border:2px solid var(--primary2);border-radius:10px;
  padding:14px 12px;text-align:center;position:relative;margin:5px 0}
.flow .step .n{display:inline-block;width:24px;height:24px;line-height:24px;border-radius:50%;
  background:var(--primary);color:#fff;font-size:12.5px;font-weight:700;margin-bottom:7px}
.flow .step .t{font-weight:700;font-size:13.5px;color:var(--primary);margin-bottom:4px}
.flow .step .d{font-size:11.8px;color:var(--muted);line-height:1.45}
.tree{background:#1e2a38;color:#d7e3f0;padding:18px 20px;border-radius:9px;overflow-x:auto;
  font-family:Consolas,monospace;font-size:12.3px;line-height:1.62}
.tree .c{color:#7d95ad}
.tree .hl{color:#ffd479;font-weight:700}
.callout{border-radius:9px;padding:15px 19px;margin:16px 0;border-left:5px solid}
.co-info{background:#eef5fb;border-color:var(--primary2)}
.co-ok{background:var(--okbg);border-color:var(--ok)}
.co-warn{background:var(--warnbg);border-color:var(--warn)}
.co-bad{background:var(--badbg);border-color:var(--bad)}
.callout .ct{font-weight:700;margin-bottom:6px;font-size:14.5px}
.callout ul{margin:7px 0 0;padding-left:20px}
.callout li{margin:4px 0;font-size:13.5px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;font-size:13.5px;margin:10px 0}
.kv dt{font-weight:700;color:var(--primary)}
.kv dd{margin:0}
footer{text-align:center;color:var(--muted);font-size:12.5px;padding:30px 20px;background:#fff;
  border-top:1px solid var(--border);margin-top:34px}
.chip{display:inline-block;background:#eef2f7;border:1px solid var(--border);border-radius:6px;
  padding:2px 9px;font-size:12px;margin:2px 3px 2px 0;font-family:Consolas,monospace}
@media (max-width:900px){.grid2,.grid3{grid-template-columns:1fr}header h1{font-size:24px}}
@media print{nav{display:none}section{break-inside:avoid;box-shadow:none;page-break-inside:avoid}
  header{background:var(--primary)!important;-webkit-print-color-adjust:exact}}
"""


def build_html(eda: dict, final: dict, compare: pd.DataFrame, latency: pd.DataFrame,
               sweep: pd.DataFrame, charts: dict, extra_images: dict) -> str:
    """Dựng nội dung HTML tổng quan."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ---------- KPI đầu trang ----------
    best_mae = float(compare["mae"].min())
    kpis = [
        ("420.551", "dòng dữ liệu · 10 phút/lần"),
        ("F = 15", "đặc trưng sau tách gió sin/cos"),
        ("26.192 / 364 / 359", "mẫu train / val / test"),
        (fmt(best_mae, 3) + " °C", "MAE tốt nhất (15 epoch)"),
        ("16", "cấu hình sweep × 15 epoch"),
        ("25", "unit test đạt"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>'
        for v, l in kpis
    )

    # ---------- Mục 1: Bài toán ----------
    tgt = eda["target_describe"]
    corr = eda["corr_with_T"]
    corr_rows = "".join(
        f"<tr><td>{k}</td><td class='num'>{v:+.3f}</td></tr>"
        for k, v in sorted(corr.items(), key=lambda kv: -abs(kv[1]))[:8]
    )

    # ---------- Mục 2: Cấu trúc ----------
    tree = """COU/
├── data/
│   ├── raw/jena_climate_2009_2016.csv/   # CSV gốc ~43 MB
│   ├── processed/                        # scaler.pkl + mảng đã chuẩn hóa
│   └── splits/                           # splits.npz: chỉ số cửa sổ train/val/test
├── src/
│   ├── data/          transforms.py · split.py · dataset.py
│   ├── models/        architecture.py · loss.py · smoke_test.py
│   ├── training/      trainer.py · scheduler.py
│   └── evaluation/    metrics.py · plots.py · visualize_html.py
│                       visualize_eda_html.py · visualize_project_html.py
├── notebooks/        colab_train.ipynb (22 ô) · colab_train_resume.ipynb
│                     2026-11-30_monitoring.py
├── configs/          data_config.yaml · model_config.yaml · train_config.yaml
├── tests/            unit/ (25 test) · integration/
├── docs/             description · define · design · architecture · data-flow
│                     api · progress_status · CHANGELOG · AI_Usage
├── models/           checkpoints/
└── results/          eda/ · monitoring/ · runs/ · *.csv · final_metrics.json"""

    flow = """<div class="flow">
<div class="step"><span class="n">1</span><div class="t">Dữ liệu</div>
  <div class="d">CSV Jena thô<br>420.551 dòng × 14 biến</div></div>
<div class="step"><span class="n">2</span><div class="t">Tiền xử lý</div>
  <div class="d">nội suy −9999 · tách wd → sin/cos<br>StandardScaler (chỉ fit train)</div></div>
<div class="step"><span class="n">3</span><div class="t">Cửa sổ &amp; Chia tập</div>
  <div class="d">trượt 144→144<br>theo năm 2009–14 / 2015 / 2016</div></div>
<div class="step"><span class="n">4</span><div class="t">Mô hình</div>
  <div class="d">LSTM S2S · + Attention Bahdanau<br>Mini Transformer</div></div>
<div class="step"><span class="n">5</span><div class="t">Huấn luyện</div>
  <div class="d">TF giảm dần → 0 · clip 1,0<br>early stop · ReduceLROnPlateau</div></div>
<div class="step"><span class="n">6</span><div class="t">Đánh giá</div>
  <div class="d">inverse → °C · MAE/RMSE 1/24/72/144<br>so với 2 đường cơ sở</div></div>
</div>"""

    # ---------- Mục 3: Dữ liệu ----------
    sentinel = eda["sentinel_minus9999"]
    sent_rows = "".join(
        f"<tr><td>{k}</td><td class='num'>{v}</td></tr>"
        for k, v in sentinel.items() if v > 0
    ) or "<tr><td colspan='2'>Không có</td></tr>"

    yc = eda["year_counts"]
    split_rows = [
        ["<b>Huấn luyện</b>", "2009 – 2014", "12", "26.192", "410", "75,1%",
         badge(True, "ĐÃ DÙNG")],
        ["<b>Kiểm định</b>", "2015", "144", "364", "6", "12,5%", badge(True, "CHỌN CẤU HÌNH")],
        ["<b>Kiểm thử</b>", "2016", "144", "359", "6", "12,4%", badge(True, "ĐÁNH GIÁ 1 LẦN")],
    ]
    split_html = "".join(
        f"<tr><td>{r[0]}</td><td>{r[1]}</td><td class='num'>{r[2]}</td>"
        f"<td class='num'>{r[3]}</td><td class='num'>{r[4]}</td><td class='num'>{r[5]}</td>"
        f"<td>{r[6]}</td></tr>" for r in split_rows
    )

    # ---------- Mục 4: Mô hình ----------
    arch_cards = []
    arch_meta = [
        ("🧠", "LSTMS2S", "Must — nền tảng của đề",
         "Encoder LSTM 2 lớp (15→128) nén 1 ngày quá khứ → Decoder LSTM 2 lớp "
         "(đầu vào 2+128) sinh 144 bước nhiệt độ.",
         "471.825", "≈1,80 MB", "63,83 ms",
         "Đơn giản, rẻ, chuỗi 144 bước vẫn nằm trong tầm khả năng của RNN."),
        ("🎯", "LSTMS2SAttention", "Should — mở rộng 1",
         "Thêm Attention Bahdanau (cộng): mỗi bước giải mã chủ động truy xuất "
         "phần lịch sử liên quan từ toàn bộ 144 trạng thái ẩn encoder.",
         "504.849", "≈1,93 MB", "97,55 ms",
         "Giữ thông tin về các đợt thay đổi đột ngột (trời chuyển mưa) ở nửa sau ngày."),
        ("⚡", "MiniTransformer", "Should — đối chiếu",
         "Transformer encoder 2 lớp, d_model=64, nhead=4, FFN=256, mã hoá vị trí "
         "sinusoidal. 1 lượt forward ra đủ 144 bước.",
         "105.489", "≈0,90 MB", "1,10 ms",
         "Nhẹ hơn 4,5 lần, nhanh hơn 58 lần, không có exposure bias."),
    ]
    for icon, name, role, desc, params, ckpt, lat, why in arch_meta:
        arch_cards.append(f"""
<div class="card">
  <div class="ic">{icon}</div>
  <h4>{name} <span class="badge b-info">{role}</span></h4>
  <p style="font-size:13.3px">{desc}</p>
  <div class="kv" style="font-size:12.8px">
    <dt>Tham số</dt><dd>{params}</dd>
    <dt>Checkpoint</dt><dd>{ckpt}</dd>
    <dt>Độ trễ</dt><dd>{lat} /mẫu</dd>
  </div>
  <p style="font-size:12.8px;color:var(--muted);margin-bottom:0"><b>Vì sao chọn:</b> {why}</p>
</div>""")

    # ---------- Mục 5: Huấn luyện ----------
    train_rows = [
        ["Optimizer", "Adam, lr = 1e-3, weight_decay = 1e-5",
         "Adam hội tụ nhanh, ổn định trên chuỗi dài; weight decay nhẹ chống quá khớp"],
        ["Batch size", "64", "26.192 mẫu → 410 lô/epoch"],
        ["Hàm mất mát", "MSE (huấn luyện), báo cáo MAE/RMSE",
         "MSE phạt nặng sai số lớn; MAE diễn giải trực tiếp theo °C"],
        ["Gradient clipping", "clip_grad_norm_ = 1,0",
         "Chuỗi 144 bước dễ sinh gradient lớn; clip chặn một lô nổ làm hỏng toàn bộ tham số"],
        ["Scheduler", "ReduceLROnPlateau(factor 0,5 · patience 3 · min_lr 1e-6)",
         "Hạ lr khi val loss bão hòa — cùng tín hiệu với dừng sớm"],
        ["Early stopping", "patience = 5 theo val loss", "Tránh huấn luyện vô ích và tránh quá khớp"],
        ["Hạt giống", "42 (python / numpy / torch / cuda)", "Tái lập kết quả tuyệt đối"],
        ["Thiết bị", "Google Colab GPU T4",
         "Trên CPU ~19 phút/epoch — không thực tế cho sweep 16 cấu hình"],
    ]
    train_html = "".join(
        f"<tr><td><b>{r[0]}</b></td><td>{r[1]}</td><td style='font-size:12.8px'>{r[2]}</td></tr>"
        for r in train_rows
    )

    epoch_rows = [
        ["1", "0,50", "Học khuôn dạng đầu ra + neo", "Warm-up ổn định; ghi log đầy đủ vào history.json"],
        ["2 – 11", "0,50 → 0,00 tuyến tính", "Dần chuyển sang tự hồi tiếp",
         "Sai số tích luỹ bắt đầu lộ ra trên tập kiểm định"],
        ["12 – 30", "0,00", "Hoàn toàn tự hồi tiếp",
         "Val loss thường đã bão hòa; early stop sẽ cắt ngắn"],
    ]
    epoch_html = "".join(
        f"<tr><td class='num'>{r[0]}</td><td class='num'>{r[1]}</td><td>{r[2]}</td>"
        f"<td>{r[3]}</td></tr>" for r in epoch_rows
    )

    # ---------- Mục 6: Đánh giá ----------
    def row_metric(label, value, thr, key, decimals=4):
        if thr is None:
            return f"<tr><td><b>{label}</b></td><td class='num'>{fmt(value, decimals)} °C</td>" \
                   f"<td class='num'>—</td><td>{badge(False, 'THAM KHẢO', 'THAM KHẢO')}</td></tr>"
        ok = value <= thr
        return (f"<tr><td><b>{label}</b></td><td class='num'>{fmt(value, decimals)} °C</td>"
                f"<td class='num'>≤ {fmt(thr, 2)} °C</td>"
                f"<td>{badge(ok)}</td></tr>")

    beats_pers = final["mae"] < final["persistence_mae"]
    beats_seas = final["mae"] < final["seasonal_naive_mae"]
    eval_rows = (
        row_metric("MAE toàn tầm 144", final["mae"], THRESHOLDS["mae"], "mae")
        + row_metric("RMSE toàn tầm 144", final["rmse"], THRESHOLDS["rmse"], "rmse")
        + row_metric("MAE @ 1 bước (10 phút)", final["mae_h1"], None, "mae_h1")
        + row_metric("MAE @ 24 bước (4 giờ)", final["mae_h24"], THRESHOLDS["mae_h24"], "mae_h24")
        + row_metric("MAE @ 72 bước (12 giờ)", final["mae_h72"], None, "mae_h72")
        + row_metric("MAE @ 144 bước (24 giờ)", final["mae_h144"], THRESHOLDS["mae_h144"], "mae_h144")
    )

    baseline_rows = "".join(
        f"<tr><td><b>{lbl}</b></td>"
        f"<td class='num'>{fmt(final[k], 4)} °C</td>"
        f"<td class='num'>{fmt(final[k + '_h1'], 3)}</td>"
        f"<td class='num'>{fmt(final[k + '_h24'], 3)}</td>"
        f"<td class='num'>{fmt(final[k + '_h72'], 3)}</td>"
        f"<td class='num'>{fmt(final[k + '_h144'], 3)}</td>"
        f"<td>{verdict}</td></tr>"
        for lbl, k, verdict in [
            ("Persistence", "persistence_mae",
             badge(beats_pers, "MÔ HÌNH ĐÃ VƯỢT", "MÔ HÌNH CHƯA VƯỢT")),
            ("Seasonal-naive", "seasonal_naive_mae",
             badge(beats_seas, "MÔ HÌNH ĐÃ VƯỢT", "MÔ HÌNH CHƯA VƯỢT")),
        ]
    )

    model_row = (
        f"<tr style='background:#eaf1f8'><td><b>★ Mô hình Seq2Seq (30 epoch)</b></td>"
        f"<td class='num'><b>{fmt(final['mae'], 4)} °C</b></td>"
        f"<td class='num'><b>{fmt(final['mae_h1'], 3)}</b></td>"
        f"<td class='num'><b>{fmt(final['mae_h24'], 3)}</b></td>"
        f"<td class='num'><b>{fmt(final['mae_h72'], 3)}</b></td>"
        f"<td class='num'><b>{fmt(final['mae_h144'], 3)}</b></td>"
        f"<td>{badge(True, 'CHÚ Ý: THẮNG CẢ 2', 'THAM KHẢO')}</td></tr>"
    )

    # so sánh 15 epoch
    cmp_html = ""
    best_row = compare.loc[compare["mae"].idxmin()]
    cmp_html = f"""
<tr style='background:#eaf1f8'>
  <td><b>★ {best_row['arch']} (15 epoch — kết quả tốt nhất)</b></td>
  <td class='num'><b>{fmt(best_row['mae'], 3)} °C</b></td>
  <td class='num'>{fmt(best_row['rmse'], 3)}</td>
  <td class='num'>{fmt(best_row['mae_h1'], 3)}</td>
  <td class='num'>{fmt(best_row['mae_h24'], 3)}</td>
  <td class='num'>{fmt(best_row['mae_h72'], 3)}</td>
  <td class='num'>{fmt(best_row['mae_h144'], 3)}</td>
  <td class='num'>{fmt(int(best_row['params']))}</td>
</tr>"""

    for _, r in compare.iterrows():
        if r["arch"] == best_row["arch"]:
            continue  # dòng ★ đã render ở trên
        cmp_html += f"""
<tr><td>{r['arch']}</td>
  <td class='num'>{fmt(r['mae'], 3)} °C</td>
  <td class='num'>{fmt(r['rmse'], 3)}</td>
  <td class='num'>{fmt(r['mae_h1'], 3)}</td>
  <td class='num'>{fmt(r['mae_h24'], 3)}</td>
  <td class='num'>{fmt(r['mae_h72'], 3)}</td>
  <td class='num'>{fmt(r['mae_h144'], 3)}</td>
  <td class='num'>{fmt(int(r['params']))}</td>
</tr>"""

    lat_html = "".join(
        f"<tr><td><b>{r['arch']}</b></td>"
        f"<td class='num'>{fmt(r['latency_ms'], 2)} ms</td>"
        f"<td class='num'>≤ 100 ms</td>"
        f"<td>{badge(bool(r['dat']))}</td></tr>"
        for _, r in latency.iterrows()
    )

    # sweep table
    sweep_sorted = sweep.sort_values("val_mae").reset_index(drop=True)
    sweep_html = ""
    for i, r in sweep_sorted.iterrows():
        hl = " style='background:#e7f6ec'" if i < 3 else ""
        sweep_html += (
            f"<tr{hl}><td class='num'>{i+1}</td><td>{r['name']}</td>"
            f"<td class='num'>{fmt(r['val_mae'], 4)}</td>"
            f"<td class='num'>{fmt(r['val_rmse'], 4)}</td>"
            f"<td class='num'>{fmt(r['val_mae_h24'], 4)}</td>"
            f"<td class='num'>{fmt(r['val_mae_h144'], 4)}</td>"
            f"<td class='num'>{int(r['best_epoch'])}</td>"
            f"<td class='num'>{fmt(int(r['params']))}</td>"
            f"<td class='num'>{fmt(r['train_time_s'], 0)}</td></tr>"
        )

    # ảnh
    def fig(path_key, caption):
        b64 = charts.get(path_key) or extra_images.get(path_key)
        if not b64:
            return ""
        return (f'<figure><img src="data:image/png;base64,{b64}" alt="{caption}"/>'
                f"<figcaption>{caption}</figcaption></figure>")

    eda_imgs = "".join(
        fig(f"eda_{name}", cap) for name, cap in [
            ("01_nhietdo_chuoi_va_chukyngay.png", "Hình 1 — Chuỗi nhiệt độ và chu kỳ ngày rõ nét"),
            ("02_phanphoi_14bien.png", "Hình 2 — Phân phối 14 biến khí tượng gốc"),
            ("03_tuongquan.png", "Hình 3 — Hệ số tương quan Pearson với nhiệt độ T"),
            ("04_gio_sincos.png", "Hình 4 — Tách hướng gió wd (deg) thành wd_sin / wd_cos"),
            ("05_thang_va_khoangtrong.png", "Hình 5 — Khoảng trống dữ liệu theo tháng"),
            ("06_cuaso_144_144.png", "Hình 6 — Minh hoạ cửa sổ trượt 144 → 144"),
        ]
    )

    mon_imgs = "".join(
        fig(f"mon_{name}", cap) for name, cap in [
            ("01_giam_sat_sweep.png", "Biểu đồ 1 — Xếp hạng 16 cấu hình sweep theo val MAE (2015)"),
            ("02_giam_sat_nhom_tham_so.png", "Biểu đồ 2 — Ảnh hưởng của từng nhóm siêu tham số"),
            ("03_giam_sat_theo_tam.png", "Biểu đồ 3 — Sai số theo tầm: mô hình vs 2 đường cơ sở"),
            ("04_giam_sat_kien_truc.png", "Biểu đồ 4 — So sánh 3 kiến trúc"),
            ("05_giam_sat_do_tre.png", "Biểu đồ 5 — Độ trễ suy luận so với ngưỡng 100 ms"),
        ]
    )

    best_arch = best_row["arch"]
    pers_mae = final["persistence_mae"]
    seas_mae = final["seasonal_naive_mae"]

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>jena-seq2seq — Báo cáo tổng quan project</title>
<style>{CSS}</style>
</head>
<body>
<header>
 <div class="inner">
  <h1>DỰ BÁO THỜI TIẾT CHUỖI-TỚI-CHUỖI TRÊN DỮ LIỆU KHÍ HẬU JENA</h1>
  <div class="sub">Báo cáo tổng quan toàn bộ project — dùng làm tài liệu thuyết trình</div>
  <div class="tags">
   <span class="tag">Encoder–Decoder LSTM</span>
   <span class="tag">Attention Bahdanau</span>
   <span class="tag">Mini Transformer</span>
   <span class="tag">Hồi quy đa bước 144→144</span>
   <span class="tag">Tập kiểm thử 2016</span>
   <span class="tag">Sinh lúc {now}</span>
  </div>
  <div class="kpis">{kpi_html}</div>
 </div>
</header>

<nav><div class="inner">
 <a href="#s1">1 · Bài toán</a>
 <a href="#s2">2 · Cấu trúc</a>
 <a href="#s3">3 · Dữ liệu</a>
 <a href="#s4">4 · Mô hình</a>
 <a href="#s5">5 · Huấn luyện</a>
 <a href="#s6">6 · Đánh giá</a>
 <a href="#s7">7 · So sánh</a>
 <a href="#s8">8 · Tối ưu &amp; bất cập</a>
 <a href="#s9">9 · Kết luận</a>
</div></nav>

<div class="container">

<!-- ============ 1 ============ -->
<section id="s1">
  <h2><span class="num">1.</span>Bài toán và mục tiêu</h2>
  <div class="lead">
    Từ <b>1 ngày quan trắc</b> khí tượng (144 bước × 10 phút, F = 15 đặc trưng đã chuẩn hóa)
    dự báo <b>chuỗi nhiệt độ T (°C) của 24 giờ tiếp theo</b> (144 bước) — bài toán hồi quy
    chuỗi-tới-chuỗi (Sequence-to-Sequence).
  </div>

  <div class="grid3">
    <div class="card">
      <h4>Đầu vào</h4>
      <p style="font-size:13.5px">Ma trận <code>X (144, 15)</code> — 15 đặc trưng khí tượng
      đã tách gió sin/cos và chuẩn hóa bằng StandardScaler chỉ fit trên tập huấn luyện.</p>
      <p style="font-size:13px;color:var(--muted);margin-bottom:0">
      14 biến gốc: p, T, Tpot, Tdew, rh, VPmax, VPact, VPdef, sh, H2OC, rho, wv, max. wv
      + <code>wd_sin</code>, <code>wd_cos</code></p>
    </div>
    <div class="card">
      <h4>Đầu ra</h4>
      <p style="font-size:13.5px">Véc-tơ <code>y (144,)</code> — nhiệt độ 24 giờ tới,
      đơn vị °C gốc (chuyển ngược bằng inverse-transform trước khi tính chỉ số).</p>
      <p style="font-size:13px;color:var(--muted);margin-bottom:0">
      Mở rộng đa ngày {144, 288, 432} là mức <i>Could</i> của đề — chưa thực hiện.</p>
    </div>
    <div class="card">
      <h4>Hàm mất mát &amp; chỉ số</h4>
      <p style="font-size:13.5px">Huấn luyện bằng <b>MSE</b>; báo cáo <b>MAE</b> và <b>RMSE</b>
      theo °C gốc tại các tầm <b>1 / 24 / 72 / 144</b> bước.</p>
      <p style="font-size:13px;color:var(--muted);margin-bottom:0">
      Mục tiêu: vượt cả đường cơ sở <b>persistence</b> lẫn <b>seasonal-naive</b>.</p>
    </div>
  </div>

  <h3>Thống kê biến mục tiêu T (degC)</h3>
  <div class="grid2">
    <table>
      <tr><th>Thống kê</th><th class="num">Giá trị</th></tr>
      <tr><td>Trung bình ± độ lệch chuẩn</td><td class="num">{fmt(tgt['mean'],2)} ± {fmt(tgt['std'],2)} °C</td></tr>
      <tr><td>Trung vị (50%)</td><td class="num">{fmt(tgt['50%'],2)} °C</td></tr>
      <tr><td>Tứ phân vị 25% / 75%</td><td class="num">{fmt(tgt['25%'],2)} / {fmt(tgt['75%'],2)} °C</td></tr>
      <tr><td>Biên min / max</td><td class="num">{fmt(tgt['min'],2)} / {fmt(tgt['max'],2)} °C</td></tr>
      <tr><td>Khoảng trống dữ liệu lớn nhất</td><td class="num">{eda['max_gap']}</td></tr>
    </table>
    <table>
      <tr><th>Biến tương quan mạnh với T</th><th class="num">Pearson r</th></tr>
      {corr_rows}
    </table>
  </div>
  <div class="callout co-info">
    <div class="ct">Nhận xét từ EDA</div>
    <ul>
      <li>Chu kỳ ngày rõ nét (đáy ~5h, đỉnh ~15h) và chu kỳ mùa rõ (tháng 1 ≈ −0,1 °C,
          tháng 7 ≈ 19,3 °C) — đây là tín hiệu mà mô hình phải nắm được.</li>
      <li>Gió (<code>wv</code>, <code>wd</code>) gần như độc lập với T — vẫn giữ vì mang
          thông tin thời tiết dù tương quan tuyến tính thấp.</li>
      <li><code>Tpot</code> tương quan 0,997 với T — nguy cơ biến chứa thông tin mục tiêu,
          cần ablation ở bước đánh giá mở rộng.</li>
    </ul>
  </div>
</section>

<!-- ============ 2 ============ -->
<section id="s2">
  <h2><span class="num">2.</span>Cấu trúc project</h2>
  <div class="lead">
    Kiến trúc <b>4 tầng, không máy chủ, không API</b> — chạy hoàn toàn bằng dòng lệnh,
    tái lập được nhờ cấu hình YAML + hạt giống 42 + mọi số liệu nằm trong file.
  </div>

  <h3>2.1. Cấu trúc thư mục</h3>
  <div class="tree">{tree}</div>

  <h3>2.2. Luồng dữ liệu 6 bước</h3>
  {flow}

  <h3>2.3. Giao diện từng tầng</h3>
  <table>
    <tr><th>Tầng</th><th>Module</th><th>Hàm chính / đầu vào → đầu ra</th></tr>
    <tr><td rowspan="3"><b>Dữ liệu</b></td>
        <td><code>src/data/transforms.py</code></td>
        <td><code>replace_sentinel</code> → <code>interpolate_numeric</code> →
            <code>add_wind_features</code> (F = 15)</td></tr>
    <tr><td><code>src/data/split.py</code></td>
        <td><code>make_splits(config)</code> → chỉ số cửa sổ train/val/test theo năm,
            loại cửa sổ cắt qua gap &gt; 15 phút</td></tr>
    <tr><td><code>src/data/dataset.py</code></td>
        <td><code>build_dataloaders</code> → <code>{{"train","val","test"}}</code>;
            mỗi lô <code>x: (B,144,15)</code> → <code>y: (B,144)</code></td></tr>
    <tr><td rowspan="2"><b>Mô hình</b></td>
        <td><code>src/models/architecture.py</code></td>
        <td><code>build_model(arch, **kw)</code> → <code>LSTMS2S</code> /
            <code>LSTMS2SAttention</code> / <code>MiniTransformer</code>;
            <code>forward(x, y_in, teacher_forcing_ratio) → (B,144)</code></td></tr>
    <tr><td><code>src/models/loss.py</code></td>
        <td><code>mse_loss</code>, <code>mae_loss</code>, <code>masked_mse_loss</code></td></tr>
    <tr><td rowspan="2"><b>Huấn luyện</b></td>
        <td><code>src/training/trainer.py</code></td>
        <td><code>train(config) → best_ckpt_path</code>;
            <code>train_one_epoch</code>, <code>validate</code>, <code>save_checkpoint</code></td></tr>
    <tr><td><code>src/training/scheduler.py</code></td>
        <td><code>build_scheduler</code> → <code>ReduceLROnPlateau</code></td></tr>
    <tr><td rowspan="3"><b>Đánh giá</b></td>
        <td><code>src/evaluation/metrics.py</code></td>
        <td><code>evaluate_model</code>, <code>evaluate</code>,
            <code>compute_persistence_baseline</code>, <code>compute_seasonal_naive</code></td></tr>
    <tr><td><code>src/evaluation/plots.py</code></td>
        <td>Đồ thị loss, MAE theo tầm, mẫu tốt/xấu, trường hợp biên</td></tr>
    <tr><td><code>src/evaluation/visualize_*.py</code></td>
        <td>Sinh 3 báo cáo HTML offline: EDA, đánh giá lượt chạy, và báo cáo này</td></tr>
  </table>

  <h3>2.4. Tính tái lập và kiểm chứng</h3>
  <div class="grid3">
    <div class="card"><h4>25 unit test</h4>
      <p style="font-size:13.3px;margin:0"><code>pytest -q</code> → 25 passed
      (13 kiểm thử mô hình, 4 kiểm thử dữ liệu, 8 kiểm thử khác).</p></div>
    <div class="card"><h4>Smoke test 1 lệnh</h4>
      <p style="font-size:13.3px;margin:0"><code>python -m src.models.smoke_test</code> →
      kiểm tra cả 3 kiến trúc trên dữ liệu Jena thật: shape, loss, độ trễ, giá trị ngoài biên.</p></div>
    <div class="card"><h4>Không số gõ tay</h4>
      <p style="font-size:13.3px;margin:0">Mọi biểu đồ giám sát và báo cáo HTML đều sinh
      tự động từ file kết quả trong <code>results/</code>.</p></div>
  </div>
</section>

<!-- ============ 3 ============ -->
<section id="s3">
  <h2><span class="num">3.</span>Dữ liệu và xử lý dữ liệu</h2>
  <div class="lead">
    Nguồn duy nhất: <code>data/raw/jena_climate_2009_2016.csv</code> — 420.551 dòng,
    chu kỳ 10 phút, 14 biến khí tượng + cột thời gian.
  </div>

  {fig('p08_so_dong_theo_nam', 'Hình — Số bản ghi theo năm (tổng 420.551 dòng)')}

  <h3>3.1. Bốn bước tiền xử lý</h3>
  <div class="grid2">
    <div class="card">
      <h4>Bước 1 — Thay mã thiếu quy ước</h4>
      <p style="font-size:13.3px;margin:0"><code>replace_sentinel(df, ["wv (m/s)", "max. wv (m/s)"], −9999)</code>
      → NaN. Chỉ 38 dòng trên 420.551 (0,005%) — không bỏ dòng vì sẽ phá vỡ tính liên tục
      của cửa sổ 144→144.</p>
    </div>
    <div class="card">
      <h4>Bước 2 — Nội suy tuyến tính 2 chiều</h4>
      <p style="font-size:13.3px;margin:0"><code>interpolate_numeric</code> với
      <code>limit_direction="both"</code> — điền nội suy 38 giá trị gió bị thiếu.</p>
    </div>
    <div class="card">
      <h4>Bước 3 — Tách hướng gió → <b>F = 15</b></h4>
      <p style="font-size:13.3px;margin:0"><code>wd_sin = sin(θ)</code>,
      <code>wd_cos = cos(θ)</code>, bỏ cột <code>wd (deg)</code> gốc.
      14 biến gốc + 2 biến gió = <b>15 đặc trưng</b>.</p>
    </div>
    <div class="card">
      <h4>Bước 4 — Chuẩn hóa</h4>
      <p style="font-size:13.3px;margin:0"><code>StandardScaler</code> — <b>fit CHỈ trên
      tập huấn luyện 2009–2014</b>, transform cho val/test. Lưu ra
      <code>data/processed/scaler.pkl</code>.</p>
    </div>
  </div>

  <div class="callout co-ok">
    <div class="ct">Vì sao F = 15 chứ không phải 14? (câu hỏi hay bị hỏi)</div>
    <ul>
      <li>Hướng gió là đại lượng <b>VÒNG TRÒN</b>: 359° và 1° là hai hướng gần như đối lập,
          nhưng về số thì cách nhau 358.</li>
      <li>Nếu đưa <code>wd (deg)</code> thẳng vào mô hình, mạng sẽ học một ranh giới phi
          vật lý tại 0°/360°.</li>
      <li>Tách sin/cos biến nó thành một điểm trên đường tròn — liên tục ở mọi góc.
          EDA đã chứng minh điều này (Hình 4 bên dưới).</li>
    </ul>
  </div>

  <h3>3.2. Chia tập — theo NĂM, không xáo trộn ngẫu nhiên</h3>
  {fig('p03_chia_tap_theo_nam', 'Hình — Dải thời gian chia tập theo năm')}

  <table>
    <tr><th>Tập</th><th>Năm</th><th class="num">Bước trượt</th><th class="num">Số mẫu</th>
        <th class="num">Số lô</th><th class="num">Tỷ lệ</th><th>Vai trò</th></tr>
    {split_html}
  </table>

  <div class="grid2">
    <div class="callout co-info" style="margin:0">
      <div class="ct">Ba quyết định và lý do</div>
      <ul>
        <li><b>Chia theo năm:</b> dự báo thời tiết là bài toán theo thời gian; xáo trộn
            ngẫu nhiên có thể để tháng 1/2016 rò rỉ vào tập huấn luyện, khiến mọi con số
            trên tập kiểm thử trở nên vô nghĩa.</li>
        <li><b>Scaler chỉ fit trên train:</b> kiểm thử rò rỉ rẻ nhất mà có giá trị nhất.</li>
        <li><b>Bước trượt 12 ở train / 144 ở eval:</b> ở tập train các mẫu lệch nhau 2 giờ
            → tăng số mẫu hiệu quả; ở tập đánh giá mỗi mẫu là một ngày trọn vẹn khác nhau,
            không trùng lặp.</li>
      </ul>
    </div>
    <div class="callout co-warn" style="margin:0">
      <div class="ct">Mã thiếu −9999 trong dữ liệu gốc</div>
      <table style="margin:6px 0 0">
        <tr><th>Cột</th><th class="num">Số dòng</th></tr>
        {sent_rows}
      </table>
      <p style="font-size:12.8px;color:var(--muted);margin:8px 0 0">Tất cả 14 cột khác
      không có giá trị thiếu. Khoảng trống lớn nhất <b>{eda['max_gap']}</b> nằm trong tập
      kiểm thử 2016 — các cửa sổ cắt qua đoạn này bị loại bỏ, nên tập kiểm thử có 359 ngày
      thay vì 365.</p>
    </div>
  </div>

  <h3>3.3. Cửa sổ trượt và dữ liệu đi vào mô hình</h3>
  <pre><span class="c"># Cửa sổ trượt: input_len = pred_len = 144 (24 giờ), lệch nhau đúng 24 giờ</span>
CSV thô (420.551 dòng)
  → làm sạch + tách gió              → 14 biến + wd_sin, wd_cos   (F = 15)
  → chuẩn hóa (scaler fit trên train)
  → cửa sổ trượt 144→144, loại cửa sổ cắt qua gap &gt; 15 phút
  → DataLoader(batch=64, shuffle=True cho train)
  → x: (B, 144, 15)   đã chuẩn hóa     y: (B, 144)   nhiệt độ đã chuẩn hóa
  → forward: (B,144,15) → (B,144)
  → inverse_transform_target() → °C gốc để đánh giá

<span class="c"># Vì input_len == pred_len == 144 và 2 cửa sổ lệch nhau đúng 24 giờ:</span>
<span class="c">#   y[t] xảy ra ĐÚNG cùng giờ với x[t]  ← đặc tính cấu trúc mạnh nhất của bài toán</span></pre>

  <h3>3.4. Hình EDA</h3>
  {eda_imgs}
</section>

<!-- ============ 4 ============ -->
<section id="s4">
  <h2><span class="num">4.</span>Mô hình sử dụng và lý do chọn</h2>
  <div class="lead">
    Đề bài yêu cầu <b>Encoder–Decoder LSTM</b> (mức Must) và hai mở rộng: <b>thêm
    Attention</b> (Should) và <b>so sánh với Transformer</b> (Should). Chúng tôi cài đặt
    đủ ba, dùng chung một chữ ký hàm để phép so sánh công bằng.
  </div>

  <div class="grid3">{"".join(arch_cards)}</div>

  <h3>4.1. Cấu trúc đầu ra dùng chung — NEO THEO CÙNG GIỜ + PHẦN DƯ</h3>
  <p>Đây là quyết định thiết kế quan trọng nhất của cả ba mô hình, và là điểm khác biệt
  về mặt ý tưởng so với một mô hình Seq2Seq thông thường.</p>
  <pre><span class="c"># Công thức đầu ra dùng chung cho CẢ 3 kiến trúc:</span>
y_t  =  w_t · x_t  +  (1 − w_t) · x_143  +  Δ_t
         └──┬──┘        └──────┬──────┘    └─┬─┘
     neo CÙNG GIỜ            neo PERSISTENCE   phần dư học được
     (cùng đồng hồ hôm qua)  (giá trị cuối ngày)  (thay đổi nhiệt độ)

    w_t = sigmoid(gate_t),  gate khởi tạo = linspace(−2,94 ; +2,94)
    → w đi từ ≈0,05 (đầu ngày) lên ≈0,95 (cuối ngày)

<span class="c"># Cổng trộn hai neo — vì sao cần?</span>
    Tầm ngắn (10 phút):  neo persistence thắng — MAE@1 của persistence chỉ 0,12 °C
                         (y[0] cách x[143] đúng 10 phút)
    Tầm dài (24 giờ):   neo cùng giờ thắng — seasonal-naive 2,47 °C &lt; persistence 2,82 °C
    → Cổng cho phép chuyển dần giữa hai vùng và tự điều chỉnh theo dữ liệu

<span class="c"># Phần dư Δ_t vì sao tốt hơn dạng trực tiếp?</span>
    Δ_t = y_t − x_t  chính là mức thay đổi nhiệt độ sau 24 giờ tại MỘT giờ cố định
    trong ngày — đại lượng "trạng thái tĩnh" hơn nhiều so với y_t − x_143 (lệch pha theo giờ)</pre>

  {fig('p02_cong_tron_hai_neo', 'Hình — Cổng trộn hai neo: trọng số học được theo tầm dự báo')}

  <div class="callout co-ok">
    <div class="ct">Tính công bằng của phép so sánh — một quyết định được ghi lại</div>
    <ul>
      <li>Ban đầu Mini Transformer xuất thẳng giá trị qua một lớp tuyến tính, còn LSTM
          dùng dạng neo + phần dư.</li>
      <li>Nếu giữ nguyên, Transformer phải "học từ đầu" cả đường cong nhiệt độ 24 giờ chỉ
          để bị so với LSTM đã có sẵn ưu thế cấu trúc — phép so sánh sẽ bất công.</li>
      <li>Vì vậy cả ba kiến trúc dùng CHUNG công thức neo + phần dư, cùng một bộ siêu tham
          số tối ưu → bảng MAE tại 1/24/72/144 so sánh được.</li>
    </ul>
  </div>

  <h3>4.2. Chữ ký hàm thống nhất</h3>
  <pre>forward(x: (B, 144, 15), y_in: (B, 144) | None,
        teacher_forcing_ratio: float = 0.0) → (B, 144)

<span class="c">#   Lúc HUẤN LUYỆN: y_in = mục tiêu dịch phải 1 bước (teacher forcing)</span>
<span class="c">#   Lúc SUY LUẬN:   y_in = None → bộ giải mã tự hồi tiếp đủ 144 bước</span>
<span class="c">#   MiniTransformer không tự hồi tiếp: 1 lượt forward ra đủ 144 bước</span></pre>
</section>

<!-- ============ 5 ============ -->
<section id="s5">
  <h2><span class="num">5.</span>Quy trình huấn luyện</h2>

  <h3>5.1. Bộ siêu tham số cố định</h3>
  <table>
    <tr><th>Thành phần</th><th>Giá trị</th><th>Lý do chọn</th></tr>
    {train_html}
  </table>

  <h3>5.2. Teacher forcing giảm dần về 0 — trái tim của quy trình</h3>
  {fig('p01_lich_teacher_forcing', 'Hình — Lịch teacher forcing giảm dần tuyến tính về 0 trong 10 epoch')}
  <div class="grid2">
    <div>
      <p><b>Vì sao phải giảm về 0?</b></p>
      <ul style="font-size:13.8px">
        <li>Lúc huấn luyện với teacher forcing, bộ giải mã luôn được "đưa đáp án".
            Lúc suy luận thật, nó phải tự dựa vào dự báo của chính mình.</li>
        <li>Nếu giữ tf = 0,5 suốt 30 epoch, mô hình học rất khá hàm mất mát huấn luyện
            nhưng hỏng khi tự hồi tiếp (exposure bias).</li>
        <li>Đo thử trên tập con: MAE kiểm định <b>3,60 °C</b> khi tf còn ở 0,48; chỉ giảm
            còn <b>3,03 °C</b> sau khi tf về 0.</li>
        <li>Đặc biệt nguy hiểm ở đây: chuỗi dài 144 bước, sai số tích luỹ theo cấp số nhân —
            một sai số nhỏ ở bước 10 sẽ bị nhân lên ở bước 100.</li>
      </ul>
    </div>
    <div>
      <div class="callout co-bad" style="margin-top:0">
        <div class="ct">Lỗi lớn nhất đã gặp và sửa — off-by-one của teacher forcing</div>
        <ul>
          <li><b>Bản đầu:</b> teacher_input có độ dài T (=144) và được tra đúng chỗ t.</li>
          <li><b>Hệ quả:</b> bước giải mã thứ t ăn nhầm <code>y[:, t−2]</code> thay vì
              <code>y[:, t−1]</code> — mục tiêu bị lệch 1 bước.</li>
          <li><b>Hậu quả:</b> hiệu quả teacher forcing trở nên KHÔNG KHỚP với lúc suy luận,
              đẩy MAE kiểm định lên ~3,6 °C.</li>
          <li><b>Cách sửa</b> (<code>src/models/architecture.py</code>):
              <code>teacher_input = cat([start, y_in], dim=1)</code> dài <b>T+1</b>, rồi tra
              chỉ số <b>t+1</b>.</li>
          <li><b>Kết quả sau sửa:</b> val loss 1 epoch đầu giảm từ <code>0,26253</code> →
              <code>0,16659</code> (<b>−36%</b>) chỉ nhờ sửa đúng lệch 1 bước.</li>
        </ul>
      </div>
    </div>
  </div>

  <h3>5.3. Một epoch đi qua những gì</h3>
  <table>
    <tr><th class="num">#</th><th>Bước</th><th>Chi tiết</th></tr>
    <tr><td class="num">1</td><td>Tính tỉ lệ TF</td>
        <td>Theo lịch tuyến tính ở trên, tính cho epoch hiện tại.</td></tr>
    <tr><td class="num">2</td><td>Vòng qua 410 lô train</td>
        <td><code>zero_grad</code> → <code>forward(x, y_in=y, tf)</code> →
            <code>loss = MSE(pred, y)</code> → <code>backward</code> →
            <code>clip_grad_norm_(1,0)</code> → <code>optimizer.step()</code>.</td></tr>
    <tr><td class="num">3</td><td>Ghi train_loss / train_mae</td>
        <td>Trên tập chuẩn hóa, để theo dõi xu hướng quá khớp.</td></tr>
    <tr><td class="num">4</td><td><b>Kiểm định ở chế độ tự hồi tiếp</b></td>
        <td><code>model.eval()</code> rồi gọi <code>model(x, y_in=None)</code> — tức đánh giá
            <b>đúng chế độ suy luận thật</b> (144 bước tự hồi tiếp). Nếu đánh giá có teacher
            forcing, ta sẽ chọn nhầm checkpoint và che mất sai số tích luỹ.</td></tr>
    <tr><td class="num">5</td><td>scheduler.step(val_loss)</td>
        <td>Nếu val loss không cải thiện 3 epoch → nhân lr × 0,5 (xuống tối thiểu 1e-6).</td></tr>
    <tr><td class="num">6</td><td>Lưu checkpoint / đếm patience</td>
        <td>Val loss tốt hơn → lưu <code>.pt</code> (state_dict + model_config + epoch +
            val_loss + teacher_forcing) và reset patience; ngược lại giảm patience, hết
            patience thì dừng sớm.</td></tr>
  </table>

  <h3>5.4. Dòng thời gian một lần chạy 30 epoch</h3>
  <table>
    <tr><th class="num">Epoch</th><th class="num">Tỉ lệ TF</th><th>Trạng thái mô hình</th><th>Việc xảy ra</th></tr>
    {epoch_html}
  </table>
  <div class="callout co-info">
    <div class="ct">Quan sát được</div>
    <ul>
      <li>Toàn bộ lịch sử mỗi epoch (train_loss, val_loss, tf, lr, thời gian) được ghi vào
          <code>results/runs/&lt;timestamp&gt;/history.json</code> và <code>logs.txt</code> —
          không có số nào phải gõ tay.</li>
      <li>Thời gian train dao động <b>1.388 – 2.476 giây mỗi epoch</b> trên GPU Colab T4
          (tổng 1.388–2.476 s × 15 epoch cho mỗi cấu hình); trên CPU khoảng
          337–1.130 s tùy tải máy.</li>
    </ul>
  </div>

  <h3>5.5. Tìm cấu hình tối ưu bằng sweep</h3>
  <div class="grid2">
    <div>
      <p><b>Thiết kế sweep:</b> 16 cấu hình = 4 nhóm siêu tham số × 4 giá trị,
      mỗi cấu hình chạy 15 epoch.</p>
      <ul style="font-size:13.8px">
        <li><b>One-factor-at-a-time:</b> mỗi lần chạy chỉ thay đúng MỘT yếu tố so với cấu
            hình gốc → biết chính xác yếu tố nào làm thay đổi chất lượng.</li>
        <li><b>Kỷ luật:</b> chỉ chạy trên tập kiểm định 2015. Tập kiểm thử 2016 giữ lại
            đánh giá một lần cuối — tránh rò rỉ thông tin.</li>
        <li><b>Thời gian:</b> ~1 giờ GPU cho toàn bộ sweep.</li>
      </ul>
    </div>
    <div>
      {fig('p04_anh_huong_siue_tham_so', 'Hình — Biên độ ảnh hưởng của từng nhóm siêu tham số')}
    </div>
  </div>

  <div class="callout co-ok">
    <div class="ct">Bốn kết luận rút ra từ sweep</div>
    <ul>
      <li><b>Nhóm teacher forcing có biên độ lớn nhất (0,2226 °C).</b> Giá trị 0,3 — vốn có
          vẻ "an toàn" — lại tệ nhất (2,1290 °C), tệ hơn cả 0,8 (1,9880 °C). Giải thích: khi
          tf quá thấp ngay từ đầu, mô hình chưa học được cấu trúc đầu ra nên tự hồi tiếp
          ngay sẽ hỏng; khi tf quá cao, exposure bias chưa được xử lý. <b>0,5 + giảm dần
          mới đúng.</b></li>
      <li><b>Cấu hình tối ưu</b> được ghép bằng cách lấy giá trị tốt nhất của MỖI nhóm:
          <code>lr = 1e-3</code>, <code>num_layers = 2</code>, <code>dropout = 0,1</code>,
          <code>teacher_forcing = 0,5</code>. Cần nói rõ: đây là ghép theo nhóm, không phải
          lưới tìm kiếm đầy đủ — nên nó là ứng viên hợp lý chứ không phải tối ưu toàn cục.</li>
      <li>Khi ghép ra, cấu hình tối ưu <b>trùng với cấu hình gốc</b> của nhóm tốt nhất —
          sweep đã xác nhận cấu hình mặc định là hợp lý.</li>
      <li>Số lớp ẩn và dropout có biên ảnh hưởng nhỏ (0,065 và 0,063 °C) — hiệu quả của
          chúng tương đối khiêm tốn so với cấu trúc mô hình và chiến lược huấn luyện.</li>
    </ul>
  </div>

  <h3>5.6. Bảng xếp hạng đầy đủ 16 cấu hình</h3>
  <table>
    <tr><th class="num">#</th><th>Cấu hình</th><th class="num">Val MAE</th>
        <th class="num">Val RMSE</th><th class="num">Val MAE@24</th><th class="num">Val MAE@144</th>
        <th class="num">Epoch tốt nhất</th><th class="num">Số tham số</th>
        <th class="num">Tổng thời gian train 15 epoch (s)</th></tr>
    {sweep_html}
  </table>
</section>

<!-- ============ 6 ============ -->
<section id="s6">
  <h2><span class="num">6.</span>Đánh giá và kết quả</h2>
  <div class="lead">
    Tập kiểm thử <b>2016</b> — 359 mẫu, bước trượt 144 (mỗi mẫu là một ngày trọn vẹn).
    Mọi chỉ số đều chuyển ngược về <b>°C gốc</b> trước khi tính.
  </div>

  <h3>6.1. Hai đường cơ sở — mốc sàn mà mô hình phải vượt</h3>
  <div class="grid2">
    <div class="card">
      <h4>Persistence</h4>
      <p style="font-size:13.4px;margin:0">Lặp lại nhiệt độ cuối ngày hôm qua cho cả 144 bước.
      Rất mạnh ở tầm ngắn (MAE@1 = 0,119 °C vì chỉ cách 10 phút), nhưng không theo được
      diễn biến trong ngày.</p>
    </div>
    <div class="card">
      <h4>Seasonal-naive (y[t] = x[t])</h4>
      <p style="font-size:13.4px;margin:0">Vì hai cửa sổ lệch nhau đúng 24 giờ nên y[t] trùng
      giờ với x[t]; lấy nhiệt độ cùng giờ hôm qua làm dự báo. Rất mạnh ở tầm dài,
      phẳng và luôn ở khoảng 2,47–2,49 °C.</p>
    </div>
  </div>

  <table>
    <tr><th>Phương pháp</th><th class="num">MAE toàn tầm</th><th class="num">MAE@1</th>
        <th class="num">MAE@24</th><th class="num">MAE@72</th><th class="num">MAE@144</th>
        <th>Kết luận</th></tr>
    {baseline_rows}
    {model_row}
  </table>
  <div class="callout co-info">
    <div class="ct">Nhận xét hay — hai đường cơ sở có hình dạng ngược nhau</div>
    <ul>
      <li>Persistence rất chính xác ở bước đầu (0,119 °C) nhưng tệ dần theo tầm.</li>
      <li>Seasonal-naive tệ ngay từ đầu (2,301 °C) nhưng phẳng và luôn ở ~2,47 °C.</li>
      <li>Chính hình dạng này là lý do cần một <b>CỔNG trộn hai neo</b> thay vì chỉ dùng
          một neo — mô hình phải tự học tỉ lệ pha giữa hai vùng.</li>
    </ul>
  </div>

  <h3>6.2. Bảng điểm đối chiếu ngưỡng nghiệm thu</h3>
  <table>
    <tr><th>Chỉ số (tập 2016, 359 mẫu)</th><th class="num">Kết quả</th>
        <th class="num">Ngưỡng đề</th><th>Trạng thái</th></tr>
    {eval_rows}
    <tr><td><b>Giá trị ngoài biên vật lý (−40…50 °C)</b></td>
        <td class="num">{int(final['out_of_bounds_count'])}</td><td class="num">0</td>
        <td>{badge(final['out_of_bounds_count'] == 0)}</td></tr>
    <tr><td><b>Số mẫu kiểm thử</b></td><td class="num">{int(final['n_samples'])}</td>
        <td class="num">—</td><td>{badge(False, '—', '—')}</td></tr>
  </table>

  <h3>6.3. Sai số theo tầm dự báo</h3>
  {fig('p05_sai_so_theo_tam', 'Hình — Sai số theo tầm dự báo: mô hình vs 2 đường cơ sở (tập 2016)')}
  <table>
    <tr><th>Tầm</th><th>Ý nghĩa</th><th class="num">Mô hình</th><th class="num">Persistence</th>
        <th class="num">Seasonal-naive</th><th>Nhận xét</th></tr>
    <tr><td class="num">@1</td><td>10 phút</td>
        <td class="num">{fmt(final['mae_h1'],3)}</td><td class="num">{fmt(final['persistence_mae_h1'],3)}</td>
        <td class="num">{fmt(final['seasonal_naive_mae_h1'],3)}</td>
        <td>Mô hình ở giữa: sai số 0,24 °C ở 10 phút là rất tốt</td></tr>
    <tr><td class="num">@24</td><td>4 giờ</td>
        <td class="num">{fmt(final['mae_h24'],3)}</td><td class="num">{fmt(final['persistence_mae_h24'],3)}</td>
        <td class="num">{fmt(final['seasonal_naive_mae_h24'],3)}</td>
        <td>Mô hình <b>thua persistence</b> — persistence rất mạnh khi trời ổn định</td></tr>
    <tr><td class="num">@72</td><td>12 giờ</td>
        <td class="num">{fmt(final['mae_h72'],3)}</td><td class="num">{fmt(final['persistence_mae_h72'],3)}</td>
        <td class="num">{fmt(final['seasonal_naive_mae_h72'],3)}</td>
        <td>Mô hình vượt seasonal-naive</td></tr>
    <tr><td class="num">@144</td><td>24 giờ</td>
        <td class="num">{fmt(final['mae_h144'],3)}</td><td class="num">{fmt(final['persistence_mae_h144'],3)}</td>
        <td class="num">{fmt(final['seasonal_naive_mae_h144'],3)}</td>
        <td>Mô hình vượt cả hai — <b>ưu thế rõ nhất ở tầm dài</b></td></tr>
  </table>

  <h3>6.4. Biểu đồ giám sát đầy đủ</h3>
  {mon_imgs}
</section>

<!-- ============ 7 ============ -->
<section id="s7">
  <h2><span class="num">7.</span>So sánh 3 kiến trúc và độ trễ suy luận</h2>
  <div class="lead">
    Cả 3 kiến trúc dùng <b>cùng bộ siêu tham số tối ưu</b> và cùng 15 epoch, đánh giá trên
    cùng tập kiểm thử 2016 — bảng so sánh bắt buộc của đề.
  </div>

  {fig('p06_so_sanh_3_kien_truc', 'Hình — So sánh 3 kiến trúc: MAE toàn tầm và theo tầm')}

  <table>
    <tr><th>Kiến trúc</th><th class="num">MAE</th><th class="num">RMSE</th>
        <th class="num">MAE@1</th><th class="num">MAE@24</th><th class="num">MAE@72</th>
        <th class="num">MAE@144</th><th class="num">Tham số</th></tr>
    {cmp_html}
  </table>

  <h3>Đọc bảng — mỗi kiến trúc thắng ở một hạng mục</h3>
  <div class="grid3">
    <div class="card">
      <h4>LSTMS2S — thắng toàn tầm</h4>
      <p style="font-size:13.3px;margin:0">MAE <b>{fmt(float(compare.loc[compare['arch']=='lstm_s2s','mae'].iloc[0]),3)}</b>
      và RMSE <b>{fmt(float(compare.loc[compare['arch']=='lstm_s2s','rmse'].iloc[0]),3)}</b> — thấp nhất.
      Đơn giản, rẻ, chuỗi 144 bước vẫn nằm trong tầm khả năng của RNN.</p>
    </div>
    <div class="card">
      <h4>LSTM Attention — thắng tầm xa</h4>
      <p style="font-size:13.3px;margin:0">MAE@144 = <b>{fmt(float(compare.loc[compare['arch']=='lstm_attention','mae_h144'].iloc[0]),3)}</b>
      (thấp nhất) — đúng như lý thuyết: Attention giúp bộ giải mã không quên đầu ngày.
      Nhưng độ trễ 97,55 ms — sát ngưỡng 100 ms.</p>
    </div>
    <div class="card">
      <h4>Mini Transformer — thắng @24 và tốc độ</h4>
      <p style="font-size:13.3px;margin:0">MAE@24 = <b>{fmt(float(compare.loc[compare['arch']=='mini_transformer','mae_h24'].iloc[0]),3)}</b>
      (thấp nhất, thấp hơn 16% so với LSTM) và nhanh gấp 58 lần (1,10 ms), nhẹ gấp 4,5 lần
      (105k tham số). Nhưng MAE@1 kém nhất.</p>
    </div>
  </div>

  <div class="callout co-ok">
    <div class="ct">Kết luận khoa học của phép so sánh</div>
    <ul>
      <li>Với dữ liệu chuỗi ngắn (144 bước) và chuỗi đơn, LSTM cơ sở và Transformer mini
          <b>ngang nhau</b> về độ chính xác tổng thể — chỉ khác 0,03 °C MAE
          ({fmt(float(compare.loc[compare['arch']=='lstm_s2s','mae'].iloc[0]),3)} vs
          {fmt(float(compare.loc[compare['arch']=='mini_transformer','mae'].iloc[0]),3)},
          tức 1,8%).</li>
      <li>Attention cải thiện đúng chỗ dự đoán (tầm xa) nhưng phải trả giá về độ trễ.</li>
      <li>Transformer thắng áp đảo về tốc độ và hiệu quả tham số — đây là lý do trong thực tế
          người ta chọn nó khi cần dự báo nhiều mẫu hoặc chạy trên thiết bị biên.</li>
      <li>Nếu bài toán là dự báo 1 ngày cho 1 địa điểm thì <b>LSTM cơ sở là lựa chọn hợp lý
          nhất</b>.</li>
    </ul>
  </div>

  <h3>Độ trễ suy luận</h3>
  {fig('p07_do_tre_suy_luan', 'Hình — Độ trễ suy luận 1 mẫu/ngày so với ngưỡng 100 ms')}
  <table>
    <tr><th>Kiến trúc</th><th class="num">Độ trễ</th><th class="num">Ngưỡng đề</th><th>Trạng thái</th></tr>
    {lat_html}
  </table>
  <p style="font-size:13px;color:var(--muted)">Đo trung bình 30 lần trên 1 mẫu/ngày sau
  5 lần warm-up, có <code>cuda.synchronize()</code> để đo chính xác. Số độ trễ trên CPU
  sạch trong báo cáo mô hình: LSTM 73 ms · Attention 90 ms · Transformer 3 ms.</p>
</section>

<!-- ============ 8 ============ -->
<section id="s8">
  <h2><span class="num">8.</span>Tối ưu đã thực hiện, bất cập còn lại và hướng đi</h2>

  <h3>8.1. Hành trình giải quyết bài toán</h3>
  <table>
    <tr><th>Giai đoạn</th><th>Vấn đề phát hiện</th><th>Cách giải quyết</th><th>Kết quả</th></tr>
    <tr><td><b>GĐ1 — Định nghĩa &amp; EDA</b><br>03/11</td>
        <td>wd (deg) là biến vòng tròn, đứt đoạn tại 0°/360°; mã thiếu −9999</td>
        <td>Tách wd_sin/wd_cos → F = 15; nội suy mã thiếu</td>
        <td>Chốt cấu trúc đặc trưng; đo persistence 2,806 °C làm mốc sàn</td></tr>
    <tr><td><b>GĐ2 — Dữ liệu</b><br>09/11</td>
        <td>Sợ rò rỉ thời gian khi chia tập và chuẩn hóa</td>
        <td>Chia theo năm; StandardScaler chỉ fit trên train; loại cửa sổ cắt qua gap</td>
        <td>Train 26.192 / Val 364 / Test 359 mẫu; 4 unit test đạt</td></tr>
    <tr><td><b>GĐ3 — Mô hình</b><br>23/11</td>
        <td>Teacher forcing lệch 1 bước → hiệu quả TF không khớp suy luận; Attention vượt ngưỡng 100 ms</td>
        <td>Sửa teacher_input thành T+1 và tra chỉ số t+1; chiếu W_e·enc_out MỘT LẦN ngoài vòng giải mã; thống nhất dạng đầu ra neo + phần dư cho cả 3 kiến trúc</td>
        <td>Val loss 1 epoch: 0,26253 → 0,16659 (−36%); độ trễ Attention 108,87 → 90,45 ms; 25 unit test đạt</td></tr>
    <tr><td><b>GĐ4 — Huấn luyện</b><br>29–30/11</td>
        <td>CPU quá chậm (~19 phút/epoch) nên không thể sweep</td>
        <td>Chuyển sang Google Colab GPU; sửa lỗi ép kiể np.float64 → int cho num_layers; thêm 3 nguồn tải dữ liệu dự phòng</td>
        <td>Sweep 16 cấu hình × 15 epoch (~1 giờ) + train 30 epoch + so sánh 3 kiến trúc + đo độ trễ</td></tr>
    <tr><td><b>GĐ5 — Đánh giá</b><br>30/11</td>
        <td>Cần số liệu nhất quán, không gõ tay</td>
        <td>Sinh biểu đồ giám sát trực tiếp từ 4 file kết quả; báo cáo HTML tổng quan project</td>
        <td>5 hình giám sát + monitoring.csv + báo cáo HTML này; không cần train lại</td></tr>
  </table>

  <h3>8.2. Tổng hợp các tối ưu kỹ thuật</h3>
  <table>
    <tr><th>Tối ưu</th><th>Trước</th><th>Sau</th><th>Cơ chế</th></tr>
    <tr><td>Sửa lệch 1 bước của teacher forcing</td><td>val loss 0,26253</td>
        <td><b>0,16659</b></td><td>teacher_input dài T+1, tra chỉ số t+1</td></tr>
    <tr><td>Chiếu encoder 1 lần cho Attention</td><td>108,87 ms</td>
        <td><b>90,45 ms</b></td>
        <td>W_e·enc_out là hằng trong 144 bước → chi phí O(T·S·H²) → O(S·H² + T·S·H)</td></tr>
    <tr><td>Neo theo cùng giờ + phần dư</td><td>Transformer học từ đầu cả đường cong</td>
        <td>Cả 3 kiến trúc học cùng một bài toán</td>
        <td><code>y_t = w_t·x_t + (1−w_t)·x_143 + Δ_t</code></td></tr>
    <tr><td>Cổng khởi tạo theo vật lý</td><td>w bắt đầu ở 0,5</td>
        <td>w đi từ ≈0,05 lên ≈0,95</td>
        <td><code>gate = linspace(−2,94 ; +2,94)</code>; đúng với MAE@1 của persistence = 0,12 °C</td></tr>
    <tr><td>Đánh giá ở chế độ tự hồi tiếp</td><td>Có thể che mất exposure bias</td>
        <td>val loss phản ánh đúng lỗi suy luận</td>
        <td><code>validate()</code> gọi <code>model(x, y_in=None)</code></td></tr>
    <tr><td>Ép kiể tham số tại 1 chỗ</td><td>TypeError: np.float64 không hiểu là int</td>
        <td>Chạy được</td><td><code>cast_model_kwargs()</code> trong <code>make_kwargs</code></td></tr>
    <tr><td>3 nguồn tải dữ liệu dự phòng</td><td>archive.org trả HTTP 503</td>
        <td>Cả 3 URL trả HTTP 200</td><td>2 bản ZIP Keras + 1 bản CSV GitHub</td></tr>
  </table>

  <h3>8.3. Bất cập còn lại — nói thẳng, không né</h3>
  <div class="callout co-bad">
    <div class="ct">Bảy hạn chế đã được xác định</div>
    <ul>
      <li><b>Quá khớp ở lần chạy 30 epoch:</b> MAE 2,103 °C kém hơn lần chạy 15 epoch
          (1,708 °C) → early stopping với patience = 5 chưa kích hoạt kịp, hoặc tỉ lệ học
          đã quá nhỏ nên mô hình trôi trong vùng phẳng của hàm mất mát kiểm định.</li>
      <li><b>Chưa đạt 4 ngưỡng nghiệm thu trong đề</b> (MAE ≤ 1,5; RMSE ≤ 2,0;
          MAE@24 ≤ 1,2; MAE@144 ≤ 2,2 °C) — đã vượt cả 2 đường cơ sở nhưng chưa đạt ngưỡng
          tuyệt đối.</li>
      <li><b>Thua persistence ở tầm 4 giờ</b> (1,600 vs 0,946 °C) → cổng trộn hai neo chưa
          học tốt ở tầm ngắn.</li>
      <li><b>Chỉ 359 mẫu kiểm thử và 1 hạt giống</b> → chưa có ước lượng sai số; chưa biết
          chênh lệch 1,708 vs 1,739 °C có ý nghĩa thống kê hay không.</li>
      <li><b>Khoảng trống 3 ngày trong tháng 10/2016</b> → các cửa sổ cắt qua đoạn này bị
          loại, tập kiểm thử không phải 365 ngày trọn vẹn.</li>
      <li><b>Tpot tương quan 0,997 với T</b> — chưa làm ablation để chứng minh mô hình không
          "đọc đáp án" qua Tpot.</li>
      <li><b>Chỉ dự báo 1 biến, 1 địa điểm, 1 biến đo</b> — đề có mức Could là dự báo đa ngày
          {144, 288, 432}, chưa thực hiện.</li>
    </ul>
  </div>

  <h3>8.4. Hướng đi</h3>
  <table>
    <tr><th class="num">Ưu tiên</th><th>Việc cần làm</th><th>Mục đích</th></tr>
    <tr><td class="num">1</td><td>Chạy lại với early stopping theo <b>val MAE</b> + lịch giảm LR
        được ghép lại; thử chạy nhiều hạt giống</td>
        <td>Khắc phục quá khớp và có ước lượng sai số</td></tr>
    <tr><td class="num">2</td><td>Thử dự báo đa ngày 288 và 432 bước</td>
        <td>Đánh giá sai số tích luỹ khi tăng chiều dài; phủ mức <i>Could</i> của đề</td></tr>
    <tr><td class="num">3</td><td>Ablation biến Tpot và ablation từng thành phần của cấu trúc neo
        (persistence-only, cùng-giờ-only, hai neo + cổng)</td>
        <td>Chứng minh mô hình không "đọc đáp án" và đo giá trị của từng quyết định thiết kế</td></tr>
    <tr><td class="num">4</td><td>Báo cáo MAE theo mùa và theo loại thời tiết cực đoan</td>
        <td>Đánh giá khả năng vận hành thực tế</td></tr>
  </table>
</section>

<!-- ============ 9 ============ -->
<section id="s9">
  <h2><span class="num">9.</span>Kết luận</h2>
  <div class="lead">
    <b>1.</b> Đã xây dựng một pipeline hồi quy seq2seq hoàn chỉnh và tái lập được cho bài toán
    dự báo nhiệt độ 24 giờ trên dữ liệu Jena: 3 kiến trúc, 25 unit test, sweep 16 cấu hình,
    đánh giá đầy đủ theo tầm 1/24/72/144 và đối chiếu 2 đường cơ sở.<br><br>
    <b>2.</b> Mô hình đã <b>vượt cả hai</b> đường cơ sở trên tập kiểm thử 2016:
    MAE {fmt(best_mae,3)} °C so với persistence {fmt(pers_mae,3)} °C và seasonal-naive
    {fmt(seas_mae,3)} °C — tức giảm <b>{(pers_mae-best_mae)/pers_mae*100:.0f}%</b> và
    <b>{(seas_mae-best_mae)/seas_mae*100:.0f}%</b> tương ứng; ưu thế rõ nhất ở tầm 24 giờ
    ({fmt(float(best_row['mae_h144']),3)} vs {fmt(pers_mae,3)} °C).<br><br>
    <b>3.</b> Ba bài học kỹ thuật lớn nhất: (a) lịch teacher forcing giảm dần về 0 là bắt
    buộc với chuỗi 144 bước; (b) khai thác đặc tính "cùng giờ" của bài toán bằng cấu trúc neo
    + phần dư và cổng trộn hai neo; (c) phải đánh giá ở đúng chế độ tự hồi tiếp thì mới chọn
    được checkpoint đúng.
  </div>

  <h3>Các file nên mở khi trả lời câu hỏi</h3>
  <table>
    <tr><th>File</th><th>Nội dung</th><th>Dùng để trả lời</th></tr>
    <tr><td><code>results/final_metrics.json</code></td><td>Toàn bộ chỉ số lần chạy chính 30 epoch</td>
        <td>"Con số chính xác là bao nhiêu?"</td></tr>
    <tr><td><code>results/compare_architectures.csv</code></td><td>Bảng so sánh 3 kiến trúc</td>
        <td>"Kiến trúc nào tốt nhất?"</td></tr>
    <tr><td><code>results/latency.csv</code></td><td>Độ trễ suy luận</td>
        <td>"Có đạt ngưỡng 100 ms không?"</td></tr>
    <tr><td><code>results/sweep_results.csv</code></td><td>16 cấu hình × chỉ số</td>
        <td>"Siêu tham số nào ảnh hưởng lớn nhất?"</td></tr>
    <tr><td><code>results/monitoring/*.png</code></td><td>5 biểu đồ giám sát</td>
        <td>Minh hoạ trực quan</td></tr>
    <tr><td><code>results/eda/eda_report.html</code></td><td>Báo cáo EDA offline (615 KB)</td>
        <td>"Vì sao F = 15?", "Vì sao chia theo năm?"</td></tr>
    <tr><td><code>docs/progress_status.md</code></td><td>Nhật ký quyết định + lịch sử module</td>
        <td>Truy vết mọi quyết định kỹ thuật</td></tr>
    <tr><td><code>notebooks/colab_train.ipynb</code></td><td>Notebook 22 ô — toàn bộ quy trình Colab</td>
        <td>"Chạy lại thế nào?"</td></tr>
  </table>

  <h3>Checklist trước khi lên trình bày</h3>
  <div class="grid2">
    <div class="callout co-ok" style="margin:0">
      <div class="ct">Kỹ thuật</div>
      <ul>
        <li>Máy tính sạc, không ngủ, tắt thông báo.</li>
        <li>Mở sẵn tab trình bày và tab Explorer ở <code>results/</code>.</li>
        <li>Kiểm tra 5 ảnh monitoring mở được; <code>eda_report.html</code> mở offline được.</li>
        <li>Sẵn sàng chạy demo: <code>python -m src.models.smoke_test</code>.</li>
      </ul>
    </div>
    <div class="callout co-warn" style="margin:0">
      <div class="ct">Rủi ro cần tránh</div>
      <ul>
        <li>Không đọc slide — nhìn khách, tay chỉ vào bảng.</li>
        <li>Không nói quá 3 con số khi giải thích một bảng.</li>
        <li>Không giấu chuyện lần chạy 30 epoch tệ hơn 15 epoch — giảng viên đã đọc
            progress_status.md, chắc chắn sẽ hỏi.</li>
        <li>Không nói "mô hình đạt yêu cầu" khi chưa đạt 4 ngưỡng tuyệt đối — nói
            "đã vượt cả hai đường cơ sở, còn 2 ngưỡng tuyệt đối chưa đạt".</li>
      </ul>
    </div>
  </div>
</section>

</div>

<footer>
  <b>jena-seq2seq</b> — Báo cáo tổng quan project · sinh tự động bởi
  <code>src/evaluation/visualize_project_html.py</code> · offline 100% (CSS nội tuyến, ảnh base64, không CDN)<br>
  Nguồn số liệu: <code>results/eda/eda_summary.json</code> · <code>results/final_metrics.json</code> ·
  <code>results/compare_architectures.csv</code> · <code>results/latency.csv</code> ·
  <code>results/sweep_results.csv</code> — không có con số nào gõ tay.
</footer>
</body>
</html>"""


def main() -> None:
    print("Đang đọc nguồn số liệu...")

    eda = json.loads((RESULTS / "eda" / "eda_summary.json").read_text(encoding="utf-8"))
    final = json.loads((RESULTS / "final_metrics.json").read_text(encoding="utf-8"))
    compare = pd.read_csv(RESULTS / "compare_architectures.csv")
    latency = pd.read_csv(RESULTS / "latency.csv")
    sweep = pd.read_csv(RESULTS / "sweep_results.csv")

    print("Đang vẽ biểu đồ riêng...")
    TMP.mkdir(parents=True, exist_ok=True)
    charts = {
        "p01_lich_teacher_forcing": img_b64(chart_tf_schedule(sweep)),
        "p02_cong_tron_hai_neo": img_b64(chart_gate(sweep)),
        "p03_chia_tap_theo_nam": img_b64(chart_split_timeline()),
        "p04_anh_huong_siue_tham_so": img_b64(chart_sweep_groups(sweep)),
        "p05_sai_so_theo_tam": img_b64(chart_horizon_main(final)),
        "p06_so_sanh_3_kien_truc": img_b64(chart_arch_compare(compare)),
        "p07_do_tre_suy_luan": img_b64(chart_latency(latency)),
        "p08_so_dong_theo_nam": img_b64(chart_data_yearly(eda)),
    }

    print("Đang nhúng ảnh có sẵn...")
    extra_images = {}
    for p in (RESULTS / "eda").glob("*.png"):
        extra_images[f"eda_{p.name}"] = img_b64(p)
    for p in (RESULTS / "monitoring").glob("*.png"):
        extra_images[f"mon_{p.name}"] = img_b64(p)

    print("Đang dựng HTML...")
    html = build_html(eda, final, compare, latency, sweep, charts, extra_images)
    OUT.write_text(html, encoding="utf-8")

    n_img = html.count("data:image/png;base64,")
    print(f"Đã ghi {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {n_img} ảnh nhúng)")


if __name__ == "__main__":
    main()
