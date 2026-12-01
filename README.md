# Dự báo thời tiết chuỗi-tới-chuỗi trên bộ dữ liệu khí hậu Jena (`jena-seq2seq`)

> Từ 1 ngày quan trắc khí tượng (144 bước × 10 phút), dự báo chuỗi nhiệt độ của 1 ngày tiếp theo (144 bước) bằng Encoder–Decoder LSTM, có mở rộng Attention và đối sánh với Transformer.

## 1. Project Overview

Dự án `jena-seq2seq` giải bài toán hồi quy chuỗi-tới-chuỗi (Sequence-to-Sequence) trên bộ dữ liệu khí hậu Jena (2009–2016, chu kỳ 10 phút). Mô hình bộ mã hóa (Encoder) nén 1 ngày quá khứ `X (144, F)` thành véc-tơ ngữ cảnh, bộ giải mã (Decoder) sinh từng bước nhiệt độ `T (degC)` của 1 ngày tiếp theo `y (144,)`.

Đối tượng phục vụ: sinh viên làm bài tập Seq2Seq (chạy được bằng một lệnh, có `report.html`), giảng viên chấm phần hồi quy và mở rộng Attention/Transformer (chỉ số theo tầm 1/24/72/144), người nghiên cứu thời tiết cần đường cơ sở Jena tái lập được. Dự báo nhiệt độ theo ngày phục vụ nông nghiệp, điều độ năng lượng và cảnh báo thời tiết cực đoan.

Báo cáo EDA mới nhất: mở `results/eda/eda_report.html` bằng double-click (offline 100%, 6 hình, số liệu khớp `results/eda/eda_summary.json`).

## 2. Problem Statement

Cho ma trận quá khứ `X ∈ R^{144×15}` (1 ngày, 15 đặc trưng đã chuẩn hóa sau khi tách gió), dự báo véc-tơ tương lai `y ∈ R^{144}` là nhiệt độ `T (degC)` của 144 bước kế tiếp. Hàm mất mát huấn luyện là MSE; chỉ số báo cáo là MAE/RMSE trên °C gốc, chi tiết tại tầm 1/24/72/144, kèm đường cơ sở persistence (lặp giá trị cuối ngày hôm qua). Ngưỡng bản chạy tối thiểu trên tập kiểm thử 2016: MAE toàn tầm ≤ 1,5 °C, RMSE ≤ 2,0 °C, vượt persistence (MAE 2,806 °C đo từ EDA).

## 3. Main Features

| Độ ưu tiên | Tính năng | Lý do |
|------------|-----------|-------|
| Must | Quy trình dữ liệu tái lập: đọc CSV Jena → nội suy mã thiếu `-9999` → tách gió sin/cos → StandardScaler (chỉ fit trên train) → cửa sổ 144→144 → DataLoader | Không có thì không huấn luyện được mô hình nào |
| Must | Encoder–Decoder LSTM cơ sở (không attention), MSE, teacher forcing | Đúng tên mô hình trong đề, làm mốc đối sánh |
| Must | Đánh giá nhiều bước: MAE/RMSE toàn tầm 144 và tại 1/24/72/144 kèm persistence | Đề là multi-step, một số trung bình là chưa đủ |
| Must | `metrics.json` kèm `report.html` offline, đồ thị loss, mẫu tốt/xấu theo ngày | Chuẩn nghiệm thu |
| Should | LSTM Encoder–Decoder kèm Attention Bahdanau | Phần mở rộng thứ nhất trong đề |
| Should | Transformer mini đối sánh cùng đặc trưng, cùng tầm 144 | Phần mở rộng thứ hai trong đề |
| Should | Teacher forcing giảm dần kèm early stopping và checkpoint theo loss kiểm định | Ổn định giải mã dài 144 bước |
| Could | Dự báo đa ngày `{144, 288, 432}` và demo một lệnh `python -m src.demo` | Bao phủ chữ "days" số nhiều, phục vụ trình bày |

Ngoài phạm vi: không dự báo đa biến, không thêm dữ liệu ngoài Jena, không triển khai API/đám mây hay giao diện web, không tìm kiếm siêu tham số quy mô lớn.

## 4. System Architecture

```text
data/raw/jena_*.csv (10 phút, 14 biến + Date Time)
        │  src/data (đọc, nội suy -9999, tách wd → sin/cos, chuẩn hóa, cửa sổ 144→144, chia theo năm)
        v
data/processed + data/splits ──► DataLoader (B,144,15) → (B,144)
        │  src/models (LSTM S2S / kèm Attention Bahdanau / Transformer mini)
        v
src/training (teacher forcing giảm dần, early stopping) ──► models/checkpoints
        │  src/evaluation (inverse-transform, MAE/RMSE tại 1/24/72/144, persistence, report.html)
        v
results/runs/<thời gian>/{metrics.json, plots/, report.html}
```

Chi tiết xem `docs/architecture.md`, luồng dữ liệu xem `docs/data-flow.md`, giao diện module xem `docs/api.md`.

## 5. Folder Structure

```text
e:/COU/
├── data/{raw,processed,splits}      # dữ liệu (gitignore trừ raw gốc)
├── src/{data,models,training,evaluation}  # mã nguồn (evaluation chứa visualize_eda_html.py)
├── models/{checkpoints,trained,configs}
├── configs/{data_config.yaml,model_config.yaml,train_config.yaml}
├── notebooks/
│   ├── colab_train.ipynb              # notebook Colab đầy đủ 22 ô (gồm sweep 16 cấu hình)
│   ├── colab_train_resume.ipynb       # notebook Colab chạy TIẾP từ ô 15, nạp sweep từ CSV
│   ├── 2026-11-30_monitoring.py       # vẽ 5 hình giám sát từ kết quả trong results/
│   ├── _nbcells/ , _nbcells_resume/   # nguồn các ô của 2 notebook Colab
├── tests/{unit,integration}
├── docs/{description.md,define.md,design.md,architecture.md,data-flow.md,api.md,
│         data.md,progress_status.md,AI_Usage.md,CHANGELOG.md,
│         PRESENTATION_15P_2_NGUOI.docx}   # kịch bản thuyết trình 15p cho 2 người
├── results/eda/{eda_report.html,eda_summary.json,*.png}  # báo cáo EDA offline
├── results/report_project.html   # báo cáo HTML tổng quan TOÀN BỘ project (thuyết trình)
├── results/{sweep_results.csv,final_metrics.json,final_model.pt,
│            compare_architectures.csv,latency.csv}        # kết quả huấn luyện Colab GPU
├── results/runs/<thời gian>/{metrics.json,plots/,report.html}
├── requirements.txt / .gitignore / README.md
```

## 6. Installation / Run / Test

```bash
# 1. Tạo môi trường
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# 2. Cài dependency
pip install -r requirements.txt

# 3. Dữ liệu: file CSV nằm sẵn tại
# data/raw/jena_climate_2009_2016.csv/jena_climate_2009_2016.csv (~43 MB)

# 4. Sinh báo cáo EDA HTML offline (638 KB, double-click là xem; số lấy từ eda_summary.json)
python -m src.evaluation.visualize_eda_html
# → results/eda/eda_report.html

# 5. Kiểm thử nhanh module mô hình trên dữ liệu Jena thật (1 lệnh, vài phút)
python -m src.models.smoke_test
# → in shape, MAE (°C gốc) so với persistence/seasonal-naive, loss, độ trễ suy luận

# 6. Test (khi có tests ở giai đoạn Data)
pytest -q

# 7. Vẽ biểu đồ giám sát từ kết quả có sẵn (5 hình PNG + monitoring.csv)
python notebooks/2026-11-30_monitoring.py
# → results/monitoring/*.png

# 7b. Sinh báo cáo HTML tổng quan TOÀN BỘ project (dùng để thuyết trình)
python -m src.evaluation.visualize_project_html
# → results/report_project.html (~1,6 MB, offline 100%, 9 mục + 19 ảnh nhúng)

# 8. Huấn luyện trên Google Colab GPU (khuyến nghị — CPU quá chậm ở tầm 144)
#    Upload notebooks/colab_train.ipynb lên Colab, đổi Runtime → GPU, chạy từ ô 1.
#    Nếu đã chạy xong ô 14 (sweep) và không muốn chạy lại: upload
#    notebooks/colab_train_resume.ipynb — ô 14' nạp results/sweep_results.csv có sẵn,
#    rồi chạy tiếp ô 15 → 22 (train 30 epoch, đánh giá, so sánh, latency, Drive).
```

## 6.1. Kết quả huấn luyện Colab GPU (2026-11-30)

Cấu hình tối ưu từ sweep 16 cấu hình (4 nhóm × 4 giá trị, chọn trên tập kiểm định 2015): `lr = 1e-3`, `num_layers = 2`, `dropout = 0.1`, `teacher_forcing = 0.5`.

**Train chính 30 epoch** (`results/final_metrics.json`, tập kiểm thử 2016):

| Chỉ số | Ngưỡng đề | Kết quả 30 epoch | Kết quả 15 epoch |
|--------|-----------|------------------|------------------|
| MAE toàn tầm 144 | ≤ 1,5 °C | 2,103 °C | 1,708 °C |
| RMSE toàn tầm 144 | ≤ 2,0 °C | 2,802 °C | 2,269 °C |
| MAE@24 | ≤ 1,2 °C | 1,600 °C | 1,164 °C |
| MAE@144 | ≤ 2,2 °C | 2,474 °C | 2,070 °C |
| Persistence (đối sánh) | — | 2,815 °C | 2,815 °C |
| Seasonal-naive (đối sánh) | — | 2,475 °C | 2,475 °C |
| Giá trị ngoài biên vật lý | 0 | 0 | 0 |

**So sánh 3 kiến trúc** (`results/compare_architectures.csv`, cùng 15 epoch):

| Kiến trúc | MAE (°C) | RMSE (°C) | MAE@24 | MAE@144 | Tham số | Độ trễ (ms) |
|-----------|----------|-----------|--------|---------|---------|-------------|
| `lstm_s2s` (**tốt nhất**) | **1,708** | 2,269 | 1,164 | 2,070 | 471.825 | 63,83 |
| `lstm_attention` | 1,739 | 2,305 | 1,161 | 2,043 | 504.849 | 97,55 |
| `mini_transformer` | 1,738 | 2,316 | 0,977 | 2,061 | 105.489 | 1,10 |

Cả 3 kiến trúc đều nằm trong ngưỡng suy luận ≤ 100 ms/mẫu (`results/latency.csv`). LSTM cơ sở có MAE toàn tầm thấp nhất; Attention có MAE@144 thấp nhất; Transformer có MAE@24 và độ trễ tốt nhất.

## 6.1. Module Mô hình (`src/models`) — Bước 4

Ba kiến trúc đúng đề, cùng dùng chung dạng đầu ra **neo theo cùng giờ + phần dư**
(`y_t = w_t·x[t] + (1−w_t)·x[143] + Δ_t`, với `w_t = sigmoid(gate_t)` học được):

| Kiến trúc | Tham số | Checkpoint | Độ trễ suy luận (CPU) |
|-----------|---------|-----------|------------------------|
| `LSTMS2S` — Encoder–Decoder LSTM cơ sở (**Must**) | 471.825 | ~1,80 MB | ~73 ms/mẫu |
| `LSTMS2SAttention` — + Attention Bahdanau (**Should**) | 504.849 | ~1,93 MB | ~90 ms/mẫu |
| `MiniTransformer` — Transformer mini encoder-only (**Should**) | 105.489 | ~0,90 MB | ~3 ms/mẫu |

Chữ ký thống nhất:

```python
forward(x: (B, 144, 15), y_in: (B, 144) | None,
        teacher_forcing_ratio: float = 0.0) -> (B, 144)
```

* Lúc **huấn luyện**: `y_in` là mục tiêu *dịch phải 1 bước*.
* Lúc **suy luận**: `y_in = None` → bộ giải mã tự hồi tiếp đủ 144 bước.

Kiểm thử: `pytest tests/unit/test_models.py -q` → 13 passed; `pytest -q` → 25 passed.

## 7. Example Input → Output

**Input** — một mẫu một ngày quá khứ (đã chuẩn hóa, `F = 15` sau tách gió):

```json
{
  "X_shape": [144, 15],
  "X_sample": "1 ngày quá khứ, 144 bước × 10 phút, 15 đặc trưng (p, T, Tpot, Tdew, rh, VPmax, VPact, VPdef, sh, H2OC, rho, wv, max_wv, wd_sin, wd_cos)",
  "date": "2016-06-15"
}
```

**Output** — chuỗi nhiệt độ 1 ngày tiếp theo:

```json
{
  "y_shape": [144],
  "y_unit": "degC (đã inverse-transform về đơn vị gốc)",
  "y_preview": [18.2, 18.0, 17.8, "...", 21.5],
  "inference_time_ms": "<= 100 (mục tiêu CPU)"
}
```

## 8. Results

Báo cáo EDA: `results/eda/eda_report.html` + `results/eda/eda_summary.json` (nguồn số đúng duy nhất của giai đoạn EDA).

**Kết quả huấn luyện cuối (Colab GPU, 2026-11-30)** — số liệu đầy đủ ở mục 6.1 và các file `results/*.csv`, `results/final_metrics.json`:

| Metric (tập 2016, stride 144) | Target | Persistence | Seq2Seq (30 epoch) | Seq2Seq (15 epoch, ô so sánh) |
|-------------------------------|--------|-------------|--------------------|-------------------------------|
| MAE toàn tầm 144 | ≤ 1,50 °C | 2,815 °C | 2,103 °C | **1,708 °C** |
| RMSE toàn tầm 144 | ≤ 2,00 °C | — | 2,802 °C | 2,269 °C |
| MAE@1 / @24 / @72 / @144 | — / ≤ 1,20 / — / ≤ 2,20 °C | 0,12 / 0,95 / 1,78 / 2,82 °C | 0,24 / 1,60 / 2,65 / 2,47 °C | 0,24 / 1,16 / 1,90 / 2,07 °C |
| Suy luận 1 mẫu/ngày (CPU) | ≤ 100 ms | — | 63,83 ms (LSTM) | 1,10 ms (Transformer) |

Kết quả đã lưu: `results/final_metrics.json`, `results/final_model.pt`, `results/compare_architectures.csv`, `results/latency.csv`, `results/sweep_results.csv`.

**Biểu đồ giám sát (monitoring):** chạy `python notebooks/2026-11-30_monitoring.py` → 5 hình PNG trong `results/monitoring/` (sweep, nhóm siêu tham số, sai số theo tầm, so sánh kiến trúc, độ trễ) kèm `results/monitoring/monitoring.csv`. Sinh trực tiếp từ các file kết quả, không train lại.

**Báo cáo HTML tổng quan toàn bộ project (dùng để thuyết trình):** chạy `python -m src.evaluation.visualize_project_html` → `results/report_project.html` (~1,6 MB, offline 100%, CSS nội tuyến + 19 ảnh base64). Gộp đủ 9 mục: bài toán → cấu trúc project → dữ liệu → mô hình → quy trình huấn luyện → đánh giá & kết quả → so sánh 3 kiến trúc → tối ưu & bất cập → kết luận. Mọi số liệu đọc từ file kết quả trong `results/`, không gõ tay.

## 9. Limitations

- Có 1 khoảng trống 3 ngày trong tập kiểm thử 10/2016 — các cửa sổ trượt cắt qua đoạn này được loại bỏ khi tạo `src/data`.
- Biến `Tpot` tương quan 0,997 với `T` — phần ablation được để lại cho bước đánh giá mở rộng.
- EDA hiện dừng ở thống kê mô tả; dự báo MAE theo từng mùa nằm trong kế hoạch báo cáo mở rộng.
- Kết quả sweep và so sánh kiến trúc chạy trên cùng tập kiểm định 2015; tập kiểm thử 2016 dùng một lần ở ô đánh giá cuối (tránh rò rỉ thông tin).

## 10. Future Improvements

- Tiếp tục tinh chỉnh lịch trình huấn luyện (patience, `teacher_forcing_decay_epochs`) để tối ưu MAE trên tập kiểm định.
- Thử đa ngày `{288, 432}` và demo một lệnh ở mức Could.
- Bổ sung ablation biến `Tpot` (tương quan 0,997 với `T`).

---
Được duy trì với skill **ai-fusion-workflow**. Xem `docs/AI_Usage.md` để biết cách AI được sử dụng trong dự án.
