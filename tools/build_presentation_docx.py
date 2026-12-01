# -*- coding: utf-8 -*-
"""Sinh file Word: kịch bản thuyết trình 15 phút cho 2 người về dự án Jena Seq2Seq."""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Cm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "PRESENTATION_15P_2_NGUOI.docx"

doc = Document()

# ------------------------------------------------------------------ styles
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15

for name, size, color in (
    ("Heading 1", 18, RGBColor(0x1F, 0x3A, 0x5F)),
    ("Heading 2", 14, RGBColor(0x1F, 0x3A, 0x5F)),
    ("Heading 3", 12, RGBColor(0x2E, 0x59, 0x84)),
):
    st = doc.styles[name]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = color
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")

for s in doc.sections:
    s.top_margin = Cm(2)
    s.bottom_margin = Cm(2)
    s.left_margin = Cm(2.2)
    s.right_margin = Cm(2.2)


# ------------------------------------------------------------------ helpers
def h(text, level=1):
    p = doc.add_heading(text, level=level)
    return p


def para(text, bold=False, italic=False, size=11, align=None, space_after=6):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.size = Pt(size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def rich(parts, style=None, space_after=6):
    """parts: list of (text, bold, italic) hoặc (text, bold, italic, mono)."""
    p = doc.add_paragraph(style=style)
    for t in parts:
        text = t[0]
        bold = t[1] if len(t) > 1 else False
        italic = t[2] if len(t) > 2 else False
        mono = t[3] if len(t) > 3 else False
        r = p.add_run(text)
        r.bold = bold
        r.italic = italic
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt(10)
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        else:
            r.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(text, level=0, bold_prefix=None):
    style = "List Bullet" if level == 0 else "List Bullet 2"
    p = doc.add_paragraph(style=style)
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        r.font.size = Pt(11)
    r = p.add_run(text)
    r.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(3)
    return p


def numbered(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Number")
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        r.font.size = Pt(11)
    r = p.add_run(text)
    r.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(3)
    return p


def code(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(9.5)
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.space_before = Pt(3)
    return p


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def table(headers, rows, widths=None, header_fill="1F3A5F", zebra=True,
          bold_col0=False, font_size=10):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, htxt in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        r = p.add_run(htxt)
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade(hdr[i], header_fill)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row):
            cells[ci].text = ""
            p = cells[ci].paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(font_size)
            if bold_col0 and ci == 0:
                r.bold = True
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            if zebra and ri % 2 == 1:
                shade(cells[ci], "EEF3F8")
    if widths:
        for ci, w in enumerate(widths):
            for row in t.rows:
                row.cells[ci].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def callout(title, lines, fill="FFF4E5"):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    c.text = ""
    p = c.paragraphs[0]
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(10.5)
    for ln in lines:
        p2 = c.add_paragraph()
        r2 = p2.add_run(ln)
        r2.font.size = Pt(10)
        p2.paragraph_format.space_after = Pt(2)
    shade(c, fill)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def quote(text, who=""):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.right_indent = Cm(0.5)
    r = p.add_run("“" + text + "”")
    r.italic = True
    r.font.size = Pt(10.5)
    if who:
        r2 = p.add_run("  — " + who)
        r2.bold = True
        r2.font.size = Pt(10)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return p


# ==================================================================
# BÌA
# ==================================================================
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("KỊCH BẢN THUYẾT TRÌNH — 15 PHÚT — 2 NGƯỜI")
r.bold = True
r.font.size = Pt(20)
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("DỰ BÁO THỜI TIẾT CHUỖI-TỚI-CHUỖI TRÊN BỘ DỮ LIỆU KHÍ HẬU JENA")
r.bold = True
r.font.size = Pt(15)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Encoder–Decoder LSTM  ·  Attention Bahdanau  ·  Mini Transformer")
r.font.size = Pt(12)
r.italic = True

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Mã dự án: jena-seq2seq   |   Tập kiểm thử: 2016 (359 mẫu)   |   Ngày chốt số liệu: 30/11/2026")
r.font.size = Pt(10)

doc.add_paragraph()

table(
    ["Mục", "Nội dung"],
    [
        ["Tổng thời gian", "15 phút (dự phòng 13 phút nội dung + 2 phút dự phòng câu hỏi)"],
        ["Người 1 (Nguyễn Văn A)", "Mở bài · Cấu trúc project · Dữ liệu & xử lý · Ba kiến trúc mô hình"],
        ["Người 2 (Trần Thị B)", "Quy trình huấn luyện · Tìm siêu tham số · KẾT QUẢ & ĐÁNH GIÁ (trọng tâm) · Hạn chế & hướng đi"],
        ["Trọng tâm", "Kết quả & đánh giá chiếm ~8 phút / 15 phút (hơn 50% thời lượng)"],
        ["Tài liệu kèm theo", "results/final_metrics.json · results/compare_architectures.csv · results/latency.csv · results/sweep_results.csv · results/monitoring/*.png"],
    ],
    widths=[4.0, 12.5],
)

doc.add_page_break()

# ==================================================================
# 0. BẢN ĐỒ THỜI GIAN
# ==================================================================
h("0. Bản đồ thời gian 15 phút — ai nói gì, lúc nào", 1)
para("Bảng này là “bảng điện chính” khi trình bày. Cả hai người nắm rõ phân đoạn để chuyển tiếp "
     "không bị lệch nhịp. Mốc chuyển người nói: phút 5:15.", italic=True)

table(
    ["Slide", "Thời gian", "Người", "Nội dung cốt lõi", "Tài liệu cần mở"],
    [
        ["1", "0:00 – 0:45", "NGƯỜI 1", "Bài toán, mục tiêu, một câu trả lời ngắn", "results/eda/eda_report.html"],
        ["2", "0:45 – 2:15", "NGƯỜI 1", "Cấu trúc project & luồng dữ liệu 4 tầng", "cây thư mục trong README"],
        ["3", "2:15 – 3:30", "NGƯỜI 1", "Dữ liệu: làm sạch, F = 15, chia tập theo năm", "results/eda/04_gio_sincos.png"],
        ["4", "3:30 – 5:00", "NGƯỜI 1", "Ba kiến trúc + lý do chọn + cấu trúc neo–phần dư", "src/models/architecture.py"],
        ["5", "5:00 – 5:15", "NGƯỜI 1 → 2", "Bàn giao: “phần đánh giá của B”", "—"],
        ["6", "5:15 – 7:30", "NGƯỜI 2", "Quy trình huấn luyện từng epoch, teacher forcing → 0, clip, early stop", "results/monitoring/02_*.png"],
        ["7", "7:30 – 8:45", "NGƯỜI 2", "Sweep 16 cấu hình → cấu hình tối ưu", "results/monitoring/01_giam_sat_sweep.png"],
        ["8", "8:45 – 11:00", "NGƯỜI 2", "KẾT QUẢ CHÍNH: bảng điểm 2016 + 2 đường cơ sở", "results/final_metrics.json"],
        ["9", "11:00 – 12:30", "NGƯỜI 2", "So sánh 3 kiến trúc + độ trễ suy luận", "results/compare_architectures.csv"],
        ["10", "12:30 – 14:00", "NGƯờI 2", "Những tối ưu đã làm, bất cập còn lại, hướng đi", "docs/progress_status.md"],
        ["11", "14:00 – 15:00", "NGƯỜI 2", "Kết luận 3 dòng + mở để hỏi", "—"],
    ],
    widths=[1.3, 2.4, 2.6, 6.0, 4.2],
    font_size=9,
)

callout(
    "Mẹo phân bổ thời gian (nếu bị trượt tiến độ)",
    [
        "• Nếu đến phút 8 vẫn chưa xong slide 7 → cắt ngắn phần giải thích sweep, chỉ nói bảng xếp hạng và dòng tốt nhất.",
        "• Slide 10 (bất cập) là phần được giảng viên hỏi nhiều nhất → KHÔNG BAO GIỜ cắt slide này.",
        "• Luôn dành 2 phút cuối cho hỏi đáp; nếu còn thời gian, mở thêm results/monitoring/03_giam_sat_theo_tam.png.",
    ],
)

doc.add_page_break()

# ==================================================================
# SLIDE 1
# ==================================================================
h("SLIDE 1 — Bài toán và mục tiêu (NGƯỜI 1, 0:00 – 0:45)", 1)

h("Nội dung hiển thị trên slide", 2)
bullet("Tiêu đề: Dự báo nhiệt độ 24 giờ tới từ 24 giờ quan trắc — Seq2Seq trên dữ liệu Jena")
bullet("Sơ đồ: X (144 bước × 15 đặc trưng) → [Encoder–Decoder] → y (144 bước nhiệt độ °C)")
bullet("Dữ liệu: Jena Climate 2009–2016, chu kỳ 10 phút, 420.551 dòng, 14 biến gốc")
bullet("Tập kiểm thử: năm 2016 — 359 mẫu, dự báo trọn 1 ngày (144 bước × 10 phút)")

h("Lời thoại gợi ý", 2)
quote(
    "Bài toán của chúng tôi là dự báo nhiệt độ của ngày mai, từ dữ liệu quan trắc của ngày hôm nay. "
    "Dữ liệu Jena có 10 phút một bản ghi từ năm 2009 đến 2016, tổng cộng hơn 420 nghìn dòng. "
    "Đầu vào là 144 bước — tức 24 giờ — của 15 đặc trưng khí tượng; đầu ra là 144 bước nhiệt độ "
    "của 24 giờ kế tiếp. Vì bài toán là hồi quy đa bước với chuỗi vào và chuỗi ra bằng nhau, "
    "chúng tôi dùng mô hình Encoder–Decoder LSTM — đúng mô hình mà đề bài yêu cầu.",
    "NGƯỜI 1",
)
para("Gợi ý phát biểu: nói câu đầu tiên và câu cuối to, phần giữa đọc nhanh. Không đọc slide.",
     italic=True, size=10)

h("Điểm cần nhấn (nếu giảng viên hỏi ngay)", 2)
bullet("Hồi quy, không phải phân loại. Hàm mất mát MSE; báo cáo MAE/RMSE theo °C gốc.")
bullet("Đây là bài toán “mức Should” trong đề: có dữ liệu, có mô hình, có đánh giá so sánh 3 kiến trúc.")

doc.add_page_break()

# ==================================================================
# SLIDE 2
# ==================================================================
h("SLIDE 2 — Cấu trúc project (NGƯỜI 1, 0:45 – 2:15)", 1)

h("Cấu trúc thư mục (rút gọn, in trên slide)", 2)
code(
    "COU/\n"
    "├─ data/\n"
    "│   ├─ raw/jena_climate_2009_2016.csv/   # CSV gốc ~43 MB\n"
    "│   ├─ processed/                        # scaler.pkl, mảng đã chuẩn hóa\n"
    "│   └─ splits/                           # splits.npz: chỉ số cửa sổ train/val/test\n"
    "├─ src/\n"
    "│   ├─ data/          transforms.py · split.py · dataset.py   → (B,144,15) → (B,144)\n"
    "│   ├─ models/        architecture.py · loss.py · smoke_test.py\n"
    "│   ├─ training/      trainer.py · scheduler.py\n"
    "│   └─ evaluation/    metrics.py · plots.py · visualize_html.py\n"
    "├─ notebooks/        colab_train.ipynb (22 ô) · colab_train_resume.ipynb · monitoring\n"
    "├─ configs/          data_config.yaml · model_config.yaml · train_config.yaml\n"
    "├─ tests/            unit/ (25 test) · integration/\n"
    "├─ docs/             description · define · design · architecture · data-flow · api · progress_status\n"
    "├─ models/           checkpoints/\n"
    "└─ results/          eda/ · monitoring/ · runs/<timestamp>/ · *.csv · final_metrics.json"
)

h("Kiến trúc hệ thống — 4 tầng, không máy chủ", 2)
code(
    "data/raw/jena_*.csv  (10 phút, 14 biến + Date Time)\n"
    "        │  src/data : đọc → nội suy -9999 → tách wd thành sin/cos → StandardScaler\n"
    "        │            → cửa sổ trượt 144→144 → chia theo năm\n"
    "        ▼\n"
    "data/processed + data/splits  ──►  DataLoader (B,144,15) → (B,144)\n"
    "        │  src/models : LSTMS2S · LSTMS2SAttention · MiniTransformer\n"
    "        ▼\n"
    "src/training : teacher forcing giảm dần → 0, clip 1.0, early stop, ReduceLROnPlateau\n"
    "        │  →  models/checkpoints/*.pt\n"
    "        ▼\n"
    "src/evaluation : inverse-transform → °C → MAE/RMSE tại 1/24/72/144\n"
    "                 → đối chiếu persistence & seasonal-naive → metrics.json + report.html"
)

h("Lời thoại gợi ý", 2)
quote(
    "Project được chia thành bốn tầng, đúng với một quy trình học máy tiêu chuẩn: Dữ liệu → Mô hình → "
    "Huấn luyện → Đánh giá. Tầng dữ liệu làm ba việc: làm sạch dữ liệu, tạo cửa sổ trượt và chia tập. "
    "Tầng mô hình chứa ba kiến trúc đúng theo đề. Tầng huấn luyện chạy vòng lặp epoch với teacher "
    "forcing giảm dần. Tầng đánh giá chuyển ngược về đơn vị độ C và tính các chỉ số theo tầm dự báo. "
    "Điểm quan trọng là mọi tầng đều chạy độc lập, không có máy chủ, không có API: một lệnh huấn luyện "
    "sinh ra checkpoint, một lệnh đánh giá sinh ra báo cáo HTML offline.",
    "NGƯỜI 1",
)

h("Vì sao cấu trúc này đáng giá (nói nhanh, ~20 giây)", 2)
bullet("Tái lập được: cấu hình YAML + seed 42 + mọi số liệu đều nằm trong file, không gõ tay.", bold_prefix="Tái lập: ")
bullet("Chạy được trên máy sinh viên: CPU được, nhưng chuỗi 144 bước quá nặng nên chuyển sang Colab GPU.")
bullet("Kiểm chứng: 25 unit test, một lệnh smoke test kiểm tra cả 3 kiến trúc trên dữ liệu Jena thật.")

doc.add_page_break()

# ==================================================================
# SLIDE 3
# ==================================================================
h("SLIDE 3 — Dữ liệu và xử lý dữ liệu (NGƯỜI 1, 2:15 – 3:30)", 1)

h("3.1. Dữ liệu thô", 2)
table(
    ["Đặc tính", "Giá trị"],
    [
        ["Nguồn", "Jena Climate 2009–2016 (14 biến khí tượng + cột Date Time)"],
        ["Số dòng", "420.551 dòng, từ 01/01/2009 đến 01/01/2017"],
        ["Chu kỳ", "10 phút / bản ghi → 144 bước = 24 giờ"],
        ["Biến mục tiêu", "T (degC) — trung bình 9,45 °C, lệch chuẩn 8,42 °C, biên −23,01 … 37,28 °C"],
        ["Tín hiệu rõ", "Chu kỳ ngày (đáy ~5h, đỉnh ~15h) + chu kỳ mùa (tháng 1 ≈ −0,1 °C, tháng 7 ≈ 19,3 °C)"],
        ["Mã thiếu", "Giá trị −9999 chỉ ở wv (18) và max. wv (20) → nội suy tuyến tính 2 chiều"],
        ["Khoảng trống", "Lớn nhất 3 ngày (02:20, 25–28/10/2016) — nằm trong tập kiểm thử"],
    ],
    widths=[4.0, 12.5],
)

h("3.2. Tiền xử lý — 4 bước, tất cả nằm trong src/data/transforms.py", 2)
numbered("Thay mã thiếu quy ước: replace_sentinel(df, [\"wv (m/s)\", \"max. wv (m/s)\"], −9999) → NaN.", "Bước 1 — ")
numbered("interpolate_numeric(): nội suy tuyến tính 2 chiều (limit_direction=\"both\"). Chỉ 0,005% dữ liệu nên không bỏ dòng — bỏ dòng sẽ phá vỡ tính liên tục của cửa sổ 144→144.", "Bước 2 — ")
numbered("add_wind_features(): tách wd (deg) thành wd_sin = sin(θ), wd_cos = cos(θ), bỏ cột gốc. Đây là bước quyết định F = 15.", "Bước 3 — ")
numbered("StandardScaler: fit CHỈ trên tập huấn luyện 2009–2014, transform cho val/test. Lưu ra data/processed/scaler.pkl.", "Bước 4 — ")

callout(
    "Vì sao F = 15? (đây là câu hỏi hay bị hỏi — nói chắn 3 câu)",
    [
        "Hướng gió là đại lượng VÒNG TRÌN: 359° và 1° là hai hướng gần như đối lập, nhưng về số thì cách nhau 358.",
        "Nếu đưa wd (deg) thẳng vào mô hình, mạng sẽ học một ranh giới phi vật lý tại 0°/360°. Tách sin/cos biến nó thành một điểm trên đường tròn — liên tục tại mọi góc.",
        "Kết quả: 14 biến gốc + 2 biến gió = F = 15 đặc trưng. Hình minh hoạ: results/eda/04_gio_sincos.png.",
    ],
    fill="E8F1E8",
)

h("3.3. Chia tập — theo NĂM, không xáo trộn ngẫu nhiên", 2)
table(
    ["Tập", "Năm", "Bước trượt", "Số mẫu", "Số lô (batch 64)", "Tỷ lệ"],
    [
        ["Train", "2009 – 2014", "12", "26.192", "410", "75,1%"],
        ["Val (kiểm định)", "2015", "144", "364", "6", "12,5%"],
        ["Test (kiểm thử)", "2016", "359", "359", "6", "12,4%"],
    ],
    widths=[3.4, 3.2, 2.6, 2.6, 3.0, 2.0],
)

h("Ba quyết định và lý do", 2)
bullet(
    "dự báo thời tiết là bài toán theo thời gian; nếu xáo trộn ngẫu nhiên thì tháng 1/2016 có thể rò rỉ vào tập huấn luyện và mọi con số trên tập kiểm thử trở nên vô nghĩa.",
    bold_prefix="Chia theo năm: ",
)
bullet(
    "StandardScaler được fit trên tập train, không bao giờ fit trên val/test. Đây là kiểm thử rò rỉ rẻ nhất mà có giá trị nhất.",
    bold_prefix="Scaler chỉ fit trên train: ",
)
bullet(
    "Cửa sổ trượt 144→144 (vào 24h, ra 24h) với bước trượt 12 ở tập train → các mẫu lệch nhau 2 giờ, tăng mẫu hiệu quả nhưng vẫn không rò rỉ giữa các năm.",
    bold_prefix="Bước trượt 12 ở tập train: ",
)
bullet(
    "Bước trượt 144 ở val/test → mỗi mẫu là một ngày khác nhau, không trùng lặp, và tập kiểm thử chỉ gồm các ngày trọn vẹn.",
    bold_prefix="Bước trượt 144 ở tập đánh giá: ",
)

h("3.4. Dữ liệu đi vào mô hình như thế nào", 2)
code(
    "CSV thô (420.551 dòng)\n"
    "  → làm sạch + tách gió            → 14 biến + wd_sin, wd_cos   (F = 15)\n"
    "  → chuẩn hóa (scaler fit trên train)\n"
    "  → cửa sổ trượt 144→144, loại cửa sổ cắt qua gap > 15 phút\n"
    "  → DataLoader(batch=64, shuffle=True cho train)\n"
    "  → x: (B, 144, 15)   đã chuẩn hóa        y: (B, 144)   nhiệt độ đã chuẩn hóa\n"
    "  → forward: (B,144,15) → (B,144)  →  inverse_transform → °C để đánh giá"
)
bullet("Cửa sổ nào chứa khoảng trống dữ liệu > 15 phút đều bị loại bỏ (window_has_gap), tránh nối 2 đoạn không liên tục thành một “ngày” giả.")
bullet("Bộ chuẩn hóa được lưu thành scaler.pkl để đánh giá sau đó chuyển ngược đúng thứ tự.")

doc.add_page_break()

# ==================================================================
# SLIDE 4
# ==================================================================
h("SLIDE 4 — Ba mô hình và lý do chọn (NGƯỜI 1, 3:30 – 5:00)", 1)

para("Đề bài yêu cầu mô hình Encoder–Decoder LSTM (mức Must), và hai mở rộng: "
     "thêm Attention (Should) và so sánh với Transformer (Should). Chúng tôi cài đặt đủ ba, "
     "dùng chung một chữ ký hàm để so sánh công bằng.")

table(
    ["Kiến trúc", "Vai trò", "Cấu trúc chính", "Số tham số", "Checkpoint"],
    [
        ["LSTMS2S", "Must — nền tảng",
         "Encoder LSTM 2 lớp (15→128) nén 1 ngày quá khứ; Decoder LSTM 2 lớp (đầu vào 2+128) sinh 144 bước",
         "471.825", "≈1,80 MB"],
        ["LSTMS2SAttention", "Should — mở rộng 1",
         "Thêm Attention Bahdanau (cộng): mỗi bước giải mã nhìn lại toàn bộ 144 trạng thái ẩn encoder",
         "504.849", "≈1,93 MB"],
        ["MiniTransformer", "Should — đối chiếu",
         "Transformer encoder 2 lớp, d_model=64, nhead=4, FFN=256, mã hoá vị trí sinusoidal; 1 lượt forward ra đủ 144 bước",
         "105.489", "≈0,90 MB"],
    ],
    widths=[3.3, 2.6, 6.4, 2.1, 2.1],
    font_size=9.5,
)

h("4.1. Vì sao chọn từng kiến trúc", 2)
bullet(
    "Đây là mô hình mà đề bài chỉ định, và nó hợp lý về mặt kỹ thuật: đầu vào là một chuỗi dài 144 bước với phụ thuộc dài hạn (chu kỳ ngày), RNN có trạng thái ẩm mang thông tin về quá khứ.",
    bold_prefix="LSTMS2S — ",
)
bullet(
    "Chuỗi dài 144 bước khiến bộ giải mã dễ “quên” đầu ngày. Attention cho phép mỗi bước giải mã chủ động truy xuất phần lịch sử liên quan, hữu ích nhất trước các đợt thay đổi đột ngột như trời đang chuyển mưa.",
    bold_prefix="Attention Bahdanau — ",
)
bullet(
    "Đề yêu cầu so sánh với Transformer. Transformer mini (chỉ encoder) là đối chứng công bằng: rẻ hơn 4,5 lần về số tham số, nhanh hơn 58 lần, và không có hiện tượng exposure bias vì không tự hồi tiếp.",
    bold_prefix="Mini Transformer — ",
)

h("4.2. Cấu trúc đầu ra dùng chung: NEO THEO CÙNG GIỜ + PHẦN DƯ", 2)
para("Đây là quyết định thiết kế quan trọng nhất của cả ba mô hình, và là điểm khác biệt về mặt "
     "“ý tưởng” so với một mô hình Seq2Seq thông thường.")
code(
    "y_t  =  w_t · x_t  +  (1 − w_t) · x_143  +  Δ_t\n"
    "         └──┬──┘        └──────┬──────┘    └─┬─┘\n"
    "     neo CÙNG GIỜ            neo PERSISTENCE   phần dư học được\n"
    "     (cùng đồng hồ hôm qua)  (giá trị cuối ngày)  (thay đổi nhiệt độ)\n"
    "     w_t = sigmoid(gate_t),  gate khởi tạo linspace(−2,94 ; +2,94) → w đi từ ≈0,05 lên ≈0,95"
)

bullet(
    "Vì input_len = pred_len = 144 và hai cửa sổ lệch nhau đúng 24 giờ, y[t] xảy ra ĐÚNG cùng giờ với x[t]. Đây là đặc tính cấu trúc mạnh nhất của bài toán và chúng tôi khai thác nó.",
    bold_prefix="Quan sát then chốt: ",
)
bullet(
    "Ở tầm ngắn (vài phút sau thời điểm quan sát), neo persistence x_143 chính xác hơn nhiều — MAE@1 của persistence chỉ 0,12 °C vì y[0] cách x[143] đúng 10 phút.",
    bold_prefix="Vì sao cần CỔNG trộn: ",
)
bullet(
    "Ở tầm dài (cả ngày), neo cùng giờ tốt hơn — seasonal-naive đạt MAE 2,47 °C so với persistence 2,82 °C. Cổng sigmoid cho phép mô hình chuyển dần từ neo persistence ở đầu sang neo cùng giờ ở cuối, và tự điều chỉnh theo dữ liệu.",
    bold_prefix="Vì sao cần CỔNG trộn (tiếp): ",
)
bullet(
    "Phần dư Δ_t chính là mức thay đổi nhiệt độ sau 24 giờ tại một giờ cố định trong ngày — đại lượng “trạng thái tĩnh” hơn nhiều so với mức thay đổi lệch pha. Mô hình chỉ cần học phần dư, phần còn lại đã có sẵn.",
    bold_prefix="Vì sao dạng PHẦN DƯ: ",
)

callout(
    "Điểm nhấn về tính công bằng của phép so sánh",
    [
        "Ban đầu Mini Transformer xuất thẳng giá trị qua một lớp tuyến tính, còn LSTM dùng dạng neo + phần dư.",
        "Nếu giữ nguyên, Transformer phải “học từ đầu” cả đường cong nhiệt độ 24 giờ chỉ để bị so với LSTM đã có sẵn ưu thế cấu trúc — phép so sánh sẽ bất công.",
        "Vì vậy cả ba kiến trúc dùng CHUNG công thức neo + phần dư, và cùng một bộ siêu tham số tối ưu. Đây là quyết định được ghi lại trong docs/progress_status.md.",
    ],
    fill="E8F1E8",
)

doc.add_page_break()

# ==================================================================
# SLIDE 5
# ==================================================================
h("SLIDE 5 — Bàn giao (0:45 – 5:15 → NGƯỜI 2)", 1)

para("Đây là đoạn chuyển người. Nói ngắn, đúng 15 giây, rồi bấm slide kế tiếp.")

quote(
    "Phần đầu em đã nói xong cấu trúc, dữ liệu và ba kiến trúc. Giờ em sẽ nói phần được cả nhóm "
    "quan tâm nhất: quá trình huấn luyện và toàn bộ kết quả đánh giá — gồm bảng so sánh với hai "
    "đường cơ sở, so sánh ba kiến trúc, và phần độ trễ suy luận.",
    "NGƯỜI 1",
)

callout(
    "Mẹo: đứng ở vị trí giữa, không che màn hình. NGƯỜI 2 mở sẵn 3 file: "
    "results/final_metrics.json · results/compare_architectures.csv · results/latency.csv",
    ["Nếu có máy chiếu: bật sẵn tab Explorer ở thư mục results/ để chuyển file tức thì."],
    fill="EAF0F6",
)

doc.add_page_break()

# ==================================================================
# SLIDE 6
# ==================================================================
h("SLIDE 6 — Quy trình huấn luyện (NGƯỜI 2, 5:15 – 7:30)", 1)

h("6.1. Bộ siêu tham số cố định", 2)
table(
    ["Thành phần", "Giá trị", "Lý do chọn"],
    [
        ["Optimizer", "Adam, lr = 1e-3, weight_decay = 1e-5", "Adam hội tụ nhanh, ổn định trên chuỗi dài; weight decay nhẹ chống quá khớp"],
        ["Batch size", "64", "Cân bằng giữa tốc độ và ổn định gradient; 26.192 mẫu → 410 lô/epoch"],
        ["Hàm mất mát", "MSE (huấn luyện), báo cáo thêm MAE/RMSE", "MSE phạt nặng sai số lớn; MAE diễn giải trực tiếp theo °C cho người dùng cuối"],
        ["Gradient clipping", "clip_grad_norm_ = 1.0", "Chuỗi 144 bước dễ sinh gradient lớn; clip chặn một lô nổ làm hỏng toàn bộ tham số"],
        ["Scheduler", "ReduceLROnPlateau(factor 0,5, patience 3, min_lr 1e-6)", "Hạ lr khi val loss bão hòa — cùng tín hiệu với dừng sớm"],
        ["Early stopping", "patience = 5 theo val loss", "Tránh huấn luyện vô ích và tránh quá khớp"],
        ["Seed", "42 (python / numpy / torch / cuda)", "Tái lập kết quả tuyệt đối"],
        ["Thiết bị", "Google Colab GPU T4", "Trên CPU ~19 phút/epoch — không thực tế cho sweep 16 cấu hình"],
    ],
    widths=[3.2, 5.0, 8.3],
    font_size=9.5,
)

h("6.2. Teacher forcing giảm dần về 0 — trái tim của quy trình", 2)
para("Đây là kỹ thuật quan trọng nhất trong toàn bộ phần huấn luyện, và cũng là nơi chúng tôi "
     "mắc lỗi nghiêm trọng nhất trong quá trình phát triển.")
code(
    "epoch 1            : tf_ratio = 0,5                       (warm-up)\n"
    "epoch 2 … 11       : tf_ratio = 0,5 × (1 − (epoch−1)/10)  (GIẢM TUYẾN TÍNH về 0)\n"
    "epoch ≥ 11         : tf_ratio = 0,0                       (tự hồi tiếp thuần)\n"
    "\n"
    "Trong mỗi bước giải mã, với xác suất tf_ratio dùng MỤC TIÊU THẬT làm đầu vào bước sau,\n"
    "còn lại dùng DỰ BÁO CỦA CHÍNH MÔ HÌNH (random theo từng phần tử batch)."
)

h("Vì sao phải giảm về 0 (kể bằng ví dụ đo thật)", 2)
bullet(
    "Lúc huấn luyện với teacher forcing, bộ giải mã luôn được “đưa đáp án”. Nhưng lúc suy luận thật, nó phải tự dựa vào dự báo của chính mình.",
    bold_prefix="Bài toán: ",
)
bullet(
    "Nếu giữ tf = 0,5 suốt 30 epoch, mô hình học rất khá hàm mất mát huấn luyện nhưng hỏng khi tự hồi tiếp. Đo thử trên tập con: MAE kiểm định 3,60 °C khi tf còn ở 0,48; chỉ giảm còn 3,03 °C sau khi tf về 0.",
    bold_prefix="Hậu quả (exposure bias): ",
)
bullet(
    "Đặc biệt nguy hiểm với bài toán này: chuỗi dài 144 bước, sai số tích luỹ theo cấp số nhân. Một sai số nhỏ ở bước 10 sẽ bị nhân lên ở bước 100.",
    bold_prefix="Vì sao nghiêm trọng ở đây: ",
)
bullet(
    "Khi tf = 0, mô hình buộc phải học “tự chữa” đúng như lúc suy luận. Sai số không còn bị che giấu.",
    bold_prefix="Lời giải: ",
)

callout(
    "LỖI LỚN NHẤT ĐÃ GẶP VÀ SỬA — off-by-one của teacher forcing",
    [
        "Bản đầu: teacher_input có độ dài T (=144) và được tra đúng chỗ t.",
        "Hệ quả: bước giải mã thứ t ăn nhầm y[:, t−2] thay vì y[:, t−1] — mục tiêu bị lệch 1 bước.",
        "Hiệu quả teacher forcing trở nên KHÔNG KHỚP với lúc suy luận, đẩy MAE kiểm định lên ~3,6 °C.",
        "Cách sửa (src/models/architecture.py): làm teacher_input dài T+1 = cat([start, y_in], dim=1), rồi tra chỉ số t+1.",
        "Kết quả sau sửa: val loss của 1 epoch đầu giảm từ 0,26253 xuống 0,16659 — giảm 36% chỉ nhờ sửa đúng lệch 1 bước.",
    ],
    fill="FDE8E8",
)

h("6.3. Một epoch đi qua những gì (chi tiết từng bước)", 2)
numbered("Đặt mô hình ở chế độ train(); tính tf_ratio của epoch này theo lịch tuyến tính ở trên.")
numbered("Lặp qua 410 lô của tập train. Với mỗi lô: zero_grad → forward(x, y_in=y, teacher_forcing_ratio=tf) → loss = MSE(pred, y) → backward → clip_grad_norm_(1,0) → optimizer.step().")
numbered("Tính train_loss (MSE) và train_mae trên tập chuẩn hóa để theo dõi.")
numbered("Chuyển sang eval() và chạy 6 lô kiểm định 2015 — QUAN TRỌNG: gọi model(x, y_in=None), tức là đánh giá đúng chế độ tự hồi tiếp 144 bước như lúc suy luận thật. Nếu đánh giá có teacher forcing, ta sẽ chọn nhầm checkpoint và che mất sai số tích luỹ.")
numbered("scheduler.step(val_loss) — nếu val loss không cải thiện 3 epoch thì nhân lr × 0,5.")
numbered("So sánh val_loss với best_val: nếu tốt hơn thì lưu checkpoint (state_dict + model_config + epoch + val_loss + teacher_forcing) và reset patience; nếu không thì patience -= 1, hết patience thì dừng sớm.")

h("6.4. Dòng thời gian một lần chạy 30 epoch (để nói nhanh)", 2)
table(
    ["Epoch", "Tỉ lệ teacher forcing", "Trạng thái mô hình", "Việc xảy ra"],
    [
        ["1", "0,50", "Học khuôn dạng đầu ra + neo", "Warm-up ổn định; ghi log đầy đủ vào history"],
        ["2 – 11", "0,50 → 0,00 tuyến tính", "Dần chuyển sang tự hồi tiếp", "Sai số tích luỹ bắt đầu lộ ra trên val"],
        ["12 – 30", "0,00", "Hoàn toàn tự hồi tiếp", "Val loss thường đã bão hòa; early stop sẽ cắt ngắn"],
    ],
    widths=[2.2, 3.6, 4.4, 6.3],
    font_size=9.5,
)
bullet("Toàn bộ lịch sử mỗi epoch (train_loss, val_loss, tf, lr, thời gian) được ghi vào results/runs/<timestamp>/history.json và logs.txt — không có số nào phải gõ tay.")

doc.add_page_break()

# ==================================================================
# SLIDE 7
# ==================================================================
h("SLIDE 7 — Tìm cấu hình tối ưu bằng sweep (NGƯỜI 2, 7:30 – 8:45)", 1)

h("7.1. Thiết kế sweep", 2)
bullet("16 cấu hình = 4 nhóm siêu tham số × 4 giá trị, mỗi cấu hình chạy 15 epoch.", bold_prefix="Kích thước: ")
bullet("Mỗi lần chạy chỉ thay ĐÚNG MỘT yếu tố so với cấu hình gốc (one-factor-at-a-time) → biết chính xác yếu tố nào làm thay đổi chất lượng.", bold_prefix="Nguyên tắc: ")
bullet("CHỈ chạy trên tập kiểm định 2015. Tập kiểm thử 2016 được giữ lại đánh giá một lần cuối — tránh rò rỉ.", bold_prefix="Kỷ luật: ")
bullet("Thời gian ~1 giờ GPU cho toàn bộ sweep; có sẵn notebook colab_train_resume.ipynb để nạp kết quả CSV thay vì chạy lại.", bold_prefix="Khả năng chạy lại: ")

table(
    ["Nhóm", "Giá trị được quét", "Giá trị tốt nhất", "Val MAE tốt nhất", "Val MAE xấu nhất", "Chênh lệch", "Kết luận"],
    [
        ["teacher_forcing", "0,0 / 0,3 / 0,5 / 0,8", "0,5", "1,9064", "2,1290", "0,2226", "Ảnh hưởng LỚN nhất — xác nhận vai trò của lịch giảm dần"],
        ["learning rate", "1e-4 / 3e-4 / 1e-3 / 3e-3", "1e-3", "1,9173", "2,0798", "0,1625", "Quá nhỏ thì hội tụ chậm, quá lớn thì dao động"],
        ["num_layers", "1 / 2 / 3 / 4", "2", "1,9375", "2,0026", "0,0651", "Ảnh hưởng nhỏ; 3–4 lớp chỉ thêm tham số (736k → 1,0M)"],
        ["dropout", "0,0 / 0,1 / 0,2 / 0,3", "0,1", "1,9384", "2,0013", "0,0629", "Ảnh hưởng nhỏ; 0,1 đủ chống quá khớp mà không mất thông tin"],
    ],
    widths=[2.8, 3.6, 1.9, 1.9, 1.9, 1.7, 3.4],
    font_size=9,
)

h("7.2. Bốn kết luận rút ra từ sweep (đây là phần “đáng chú ý”)", 2)
numbered(
    "Nhóm teacher forcing có biên độ lớn nhất (0,2226 °C). Giá trị 0,3 — vốn có vẻ “an toàn” — lại tệ nhất (2,1290 °C), tệ hơn cả 0,8 (1,9880 °C). Giải thích: khi tf quá thấp ngay từ đầu, mô hình chưa học được cấu trúc đầu ra nên tự hồi tiếp ngay từ đầu sẽ hỏng; khi tf quá cao, exposure bias chưa được xử lý. 0,5 + giảm dần mới đúng.",
    "Kết luận 1 — ",
)
numbered(
    "Cấu hình tối ưu được ghép bằng cách lấy giá trị tốt nhất của MỖI nhóm: lr = 1e-3, num_layers = 2, dropout = 0,1, teacher_forcing = 0,5. Cần nói rõ: đây là ghép theo nhóm, không phải tìm bằng lưới đầy đủ — nên nó là ứng viên hợp lý chứ không phải tối ưu toàn cục.",
    "Kết luận 2 — ",
)
numbered(
    "Khi ghép ra, cấu hình tối ưu TRÙNG với cấu hình gốc của nhóm tốt nhất. Điều đó cho thấy sweep đã xác nhận cấu hình mặc định là hợp lý, đồng thời cho thấy hiệu quả của các siêu tham số này tương đối khiêm tốn so với cấu trúc mô hình.",
    "Kết luận 3 — ",
)
numbered(
    "Tổng thời gian train dao động 1.388–2.476 s/epoch tùy cấu hình; num_layers=4 chậm nhất (2.476 s). Đây là căn cứ để chọn 2 lớp.",
    "Kết luận 4 — ",
)

callout(
    "Số liệu để nói nhanh",
    [
        "16 cấu hình × 15 epoch ≈ 1 giờ trên GPU Colab.",
        "Tốt nhất: teacher_forcing = 0,5 → val MAE 1,9064 °C.",
        "Xấu nhất: teacher_forcing = 0,3 → val MAE 2,1290 °C.",
        "File: results/sweep_results.csv — biểu đồ: results/monitoring/01_giam_sat_sweep.png và 02_giam_sat_nhom_tham_so.png.",
    ],
)

doc.add_page_break()

# ==================================================================
# SLIDE 8 — KẾT QUẢ
# ==================================================================
h("SLIDE 8 — KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP KIỂM THỬ 2016 (NGƯỜI 2, 8:45 – 11:00)", 1)

callout(
    "ĐÂY LÀ PHẦN TRỌNG TÂM CỦA CẢ NHÓM — nói chậm, chỉ vào từng dòng bảng",
    ["Đừng đọc cả bảng. Chỉ ra 3 dòng: (1) mô hình so với ngưỡng đề, (2) mô hình so với 2 đường cơ sở, (3) độ lệch theo tầm dự báo."],
    fill="E8F1E8",
)

h("8.1. Hai đường cơ sở — mốc sàn mà mô hình phải vượt", 2)
para("Không có đường cơ sở thì không nói được “mô hình có tốt hay không”. Chúng tôi dựng hai đường cơ sở:")
bullet("lặp lại nhiệt độ cuối ngày hôm qua cho cả 144 bước. Rất mạnh ở tầm ngắn, nhưng không theo được diễn biến trong ngày.", bold_prefix="Persistence: ")
bullet("vì hai cửa sổ lệch nhau đúng 24 giờ nên y[t] trùng giờ với x[t]; lấy nhiệt độ cùng giờ hôm qua làm dự báo. Rất mạnh ở tầm dài.", bold_prefix="Seasonal-naive (y[t] = x[t]): ")

table(
    ["Đường cơ sở", "MAE toàn tầm", "MAE@1", "MAE@24", "MAE@72", "MAE@144"],
    [
        ["Persistence", "2,815 °C", "0,119", "0,946", "1,777", "2,815"],
        ["Seasonal-naive", "2,475 °C", "2,301", "2,455", "2,485", "2,475"],
    ],
    widths=[4.0, 2.8, 2.4, 2.4, 2.4, 2.5],
)

para("Điểm hay nói: hai đường cơ sở có hình dạng ngược nhau. Persistence rất chính xác ở bước đầu "
     "(0,119 °C vì chỉ cách 10 phút) nhưng tệ dần; seasonal-naive tệ ngay từ đầu (2,301 °C) nhưng "
     "phẳng và luôn ở khoảng 2,47–2,49 °C. Chính hình dạng này là lý do cần một CỔNG trộn hai neo "
     "thay vì chỉ dùng một neo.")

h("8.2. Bảng điểm chính — lần chạy 30 epoch", 2)
table(
    ["Chỉ số (tập 2016, 359 mẫu)", "Ngưỡng đề", "Seq2Seq 30 epoch", "Đạt/Không đạt", "Ghi chú"],
    [
        ["MAE toàn tầm 144", "≤ 1,50 °C", "2,103 °C", "KHÔNG ĐẠT", "Nhưng vẫn vượt cả 2 đường cơ sở"],
        ["RMSE toàn tầm 144", "≤ 2,00 °C", "2,802 °C", "KHÔNG ĐẠT", "Hệ số 1,33 lần MAE — dấu hiệu có outlier"],
        ["MAE@24", "≤ 1,20 °C", "1,600 °C", "KHÔNG ĐẠT", "—"],
        ["MAE@144", "≤ 2,20 °C", "2,474 °C", "KHÔNG ĐẠT", "—"],
        ["So với Persistence (2,815 °C)", "vượt", "−25,3%", "ĐẠT", "2,103 < 2,815"],
        ["So với Seasonal-naive (2,475 °C)", "vượt", "−15,0%", "ĐẠT", "2,103 < 2,475"],
        ["Giá trị ngoài biên vật lý (−40…50 °C)", "0", "0", "ĐẠT", "Không có dự báo vô lý"],
        ["Độ trễ suy luận 1 mẫu/ngày", "≤ 100 ms", "63,83 ms (LSTM)", "ĐẠT", "Transformer: 1,10 ms"],
    ],
    widths=[5.4, 2.4, 3.0, 2.4, 4.4],
    font_size=9.5,
)

para("Nguồn: results/final_metrics.json — file này được sinh tự động bởi hàm evaluate_model(), "
     "không có con số nào gõ tay.")

h("8.3. Sai số theo tầm dự báo — nơi lộ ra vấn đề", 2)
table(
    ["Tầm dự báo", "Ý nghĩa", "Mô hình", "Persistence", "Seasonal-naive", "Nhận xét"],
    [
        ["@1", "10 phút", "0,238", "0,119", "2,301", "Mô hình ở giữa: sai số 0,238 °C ở 10 phút là rất tốt"],
        ["@24", "4 giờ", "1,600", "0,946", "2,455", "Mô hình thua persistence ở 4 giờ — persistence rất mạnh khi trời ổn định"],
        ["@72", "12 giờ", "2,653", "1,777", "2,485", "Mô hình vượt seasonal-naive"],
        ["@144", "24 giờ", "2,474", "2,815", "2,475", "Mô hình vượt cả hai — ưu thế rõ nhất ở tầm dài"],
    ],
    widths=[2.0, 2.2, 2.2, 2.4, 2.8, 6.0],
    font_size=9.5,
)
bullet("Mô hình vượt persistence ở tầm 24 giờ (2,474 vs 2,815) — đây là ưu thế thực sự, vì đó là tầm dùng được cho ứng dụng.")
bullet("Ở tầm 4 giờ, mô hình vẫn thua persistence (1,600 vs 0,946) — chứng minh cổng trộn chưa học được tỉ lệ pha persistence ở tầm ngắn một cách tối ưu.")
bullet("Hình: results/monitoring/03_giam_sat_theo_tam.png — cho thấy 3 đường cắt nhau đúng như dự đoán.")

h("8.4. Đối chiếu với lần chạy 15 epoch — điểm PHẢI nói trung thực", 2)
table(
    ["Chỉ số", "Train chính 30 epoch", "Ô so sánh 15 epoch", "Chênh lệch"],
    [
        ["MAE toàn tầm", "2,103 °C", "1,708 °C", "−0,395 °C (15 epoch TỐT HƠN)"],
        ["RMSE toàn tầm", "2,802 °C", "2,269 °C", "−0,533 °C"],
        ["MAE@24", "1,600 °C", "1,164 °C", "−0,436 °C"],
        ["MAE@144", "2,474 °C", "2,070 °C", "−0,404 °C"],
    ],
    widths=[4.0, 4.2, 4.2, 4.2],
)

callout(
    "PHÂN TÍCH TRUNG THỰC — điểm mạnh của nhóm, nói đừng né",
    [
        "Chạy 30 epoch cho kết quả TỆ hơn chạy 15 epoch (MAE 2,103 so với 1,708). Đây là dấu hiệu quá khớp: sau epoch ~15 mô hình đã bão hòa trên tập kiểm định 2015 nhưng vẫn tiếp tục học.",
        "Giải thích khả dĩ: early stopping với patience = 5 chưa kích hoạt kịp, hoặc tỉ lệ học đã quá nhỏ nên mô hình trôi trong vùng phẳng của hàm mất mát kiểm định.",
        "Hệ quả: con số “chính thức” nên lấy từ lần chạy 15 epoch là 1,708 °C; con số 30 epoch là 2,103 °C.",
        "Việc đã làm: nếu có thêm thời gian, cần chạy lại với early stopping gắn với val MAE và khởi động lại lịch giảm LR. Đây là hạng mục đầu tiên trong hướng đi.",
    ],
    fill="FDE8E8",
)

doc.add_page_break()

# ==================================================================
# SLIDE 9
# ==================================================================
h("SLIDE 9 — So sánh 3 kiến trúc + độ trễ (NGƯỜI 2, 11:00 – 12:30)", 1)

h("9.1. Bảng so sánh 3 kiến trúc (cùng 15 epoch, cùng siêu tham số tối ưu, tập 2016)", 2)
table(
    ["Kiến trúc", "MAE", "RMSE", "MAE@1", "MAE@24", "MAE@72", "MAE@144", "Tham số", "Độ trễ"],
    [
        ["lstm_s2s", "1,708", "2,269", "0,235", "1,164", "1,901", "2,070", "471.825", "63,83 ms"],
        ["lstm_attention", "1,739", "2,305", "0,249", "1,161", "1,953", "2,043", "504.849", "97,55 ms"],
        ["mini_transformer", "1,738", "2,316", "0,301", "0,977", "1,988", "2,061", "105.489", "1,10 ms"],
    ],
    widths=[3.0, 1.8, 1.8, 1.7, 1.7, 1.7, 1.8, 2.2, 2.0],
    font_size=9,
)

h("9.2. Đọc bảng — mỗi kiến trúc thắng ở một hạng mục", 2)
bullet(
    "thắng MAE toàn tầm (1,708) và RMSE (2,269). Đơn giản, rẻ, và chuỗi 144 bước vẫn nằm trong tầm khả năng của RNN.",
    bold_prefix="LSTMS2S — ",
)
bullet(
    "thắng ở tầm xa nhất MAE@144 = 2,043 (thấp hơn LSTM cơ sở 2,070). Đúng như lý thuyết: Attention giúp bộ giải mã không quên đầu ngày. Nhưng độ trễ 97,55 ms — sát ngưỡng 100 ms.",
    bold_prefix="LSTM Attention — ",
)
bullet(
    "thắng MAE@24 = 0,977 (thấp nhất, thấp hơn 16% so với LSTM) và nhanh gấp 58 lần (1,10 ms), nhẹ gấp 4,5 lần (105k tham số). Nhưng MAE@1 kém nhất (0,301) và MAE toàn tầm ngang LSTM.",
    bold_prefix="Mini Transformer — ",
)

callout(
    "Kết luận khoa học của phép so sánh",
    [
        "Với dữ liệu chuỗi ngắn (144 bước) và chuỗi đơn, LSTM cơ sở và Transformer mini ngang nhau về độ chính xác tổng thể — khác nhau chỉ 0,03 °C MAE (1,708 vs 1,738, tức 1,8%).",
        "Attention cải thiện đúng chỗ dự đoán (tầm xa) nhưng phải trả giá về độ trễ.",
        "Transformer thắng áp đảo về tốc độ và hiệu quả tham số — đây là lý do trong thực tế người ta chọn nó khi cần dự báo nhiều mẫu hoặc chạy trên thiết bị biên.",
        "Nếu bài toán của chúng tôi là dự báo 1 ngày cho 1 địa điểm thì LSTM cơ sở là lựa chọn hợp lý nhất.",
    ],
    fill="E8F1E8",
)

h("9.3. Độ trễ suy luận", 2)
bullet("Đo trung bình 30 lần trên 1 mẫu/ngày sau 5 lần warm-up, có cuda.synchronize() để đo chính xác.")
bullet("Ngưỡng nghiệm thu ≤ 100 ms/mẫu — cả 3 kiến trúc đều đạt.")
bullet("Lưu ý: số độ trễ trên CPU sạch trong báo cáo mô hình là LSTM 73 ms, Attention 90 ms, Transformer 3 ms; số trên GPU Colab ở trên là do tối ưu kernel khác nhau.")

doc.add_page_break()

# ==================================================================
# SLIDE 10
# ==================================================================
h("SLIDE 10 — Những tối ưu đã làm, bất cập còn lại, hướng đi (NGƯỜI 2, 12:30 – 14:00)", 1)

h("10.1. Hành trình giải quyết bài toán — đi từ đâu đến đâu", 2)
table(
    ["Giai đoạn", "Vấn đề phát hiện", "Cách giải quyết", "Kết quả"],
    [
        ["GĐ1 — Định nghĩa & EDA\n(03/11)",
         "wd (deg) là biến vòng tròn, đứt đoạn tại 0°/360°; mã thiếu −9999",
         "Tách wd_sin/wd_cos → F = 15; nội suy mã thiếu",
         "Chốt được cấu trúc đặc trưng; đo được persistence 2,806 °C làm mốc sàn"],
        ["GĐ2 — Dữ liệu\n(09/11)",
         "Sợ rò rỉ thời gian khi chia tập và chuẩn hóa",
         "Chia theo năm; StandardScaler chỉ fit trên train; loại cửa sổ cắt qua gap",
         "Train 26.192 / Val 364 / Test 359 mẫu; 4 unit test đạt"],
        ["GĐ3 — Mô hình\n(23/11)",
         "Teacher forcing lệch 1 bước → hiệu quả TF không khớp suy luận; Attention vượt ngưỡng 100 ms",
         "Sửa teacher_input thành T+1 và tra chỉ số t+1; chiếu W_e·enc_out MỘT LẦN ngoài vòng giải mã; thống nhất dạng đầu ra neo+phần dư cho cả 3 kiến trúc",
         "Val loss 1 epoch: 0,26253 → 0,16659 (−36%); độ trễ Attention 108,87 → 90,45 ms; 25 unit test đạt"],
        ["GĐ4 — Huấn luyện\n(29–30/11)",
         "CPU quá chậm (~19 phút/epoch) nên không thể sweep",
         "Chuyển sang Google Colab GPU; sửa lỗi ép kiể np.float64 → int cho num_layers; thêm 3 nguồn tải dữ liệu dự phòng",
         "Sweep 16 cấu hình × 15 epoch (~1 giờ) + train 30 epoch + so sánh 3 kiến trúc + đo độ trễ"],
        ["GĐ5 — Đánh giá\n(30/11)",
         "Cần số liệu nhất quán, không gõ tay",
         "Sinh 5 biểu đồ giám sát trực tiếp từ 4 file kết quả bằng notebooks/2026-11-30_monitoring.py",
         "5 hình PNG + monitoring.csv; không cần train lại"],
    ],
    widths=[3.2, 4.0, 5.4, 4.0],
    font_size=9,
)

h("10.2. Tổng hợp các tối ưu kỹ thuật đã thực hiện", 2)
table(
    ["Tối ưu", "Trước", "Sau", "Cơ chế"],
    [
        ["Sửa lệch 1 bước của teacher forcing", "val loss 0,26253", "0,16659", "teacher_input dài T+1, tra chỉ số t+1"],
        ["Chiếu encoder 1 lần cho Attention", "108,87 ms", "90,45 ms", "W_e·enc_out là hằng trong 144 bước → chi phí O(T·S·H²) → O(S·H² + T·S·H)"],
        ["Neo theo cùng giờ + phần dư", "Transformer học từ đầu cả đường cong", "Cả 3 kiến trúc học cùng một bài toán", "y_t = w_t·x_t + (1−w_t)·x_143 + Δ_t"],
        ["Cổng khởi tạo theo vật lý", "w bắt đầu ở 0,5", "w đi từ ≈0,05 lên ≈0,95", "gate = linspace(−2,94 ; +2,94); đúng với MAE@1 của persistence = 0,12 °C"],
        ["Đánh giá ở chế độ tự hồi tiếp", "Có thể che mất exposure bias", "val loss phản ánh đúng lỗi suy luận", "validate() gọi model(x, y_in=None)"],
        ["Ép kiể tham số tại 1 chỗ", "TypeError: np.float64 không hiểu là int", "Chạy được", "cast_model_kwargs() trong make_kwargs"],
        ["3 nguồn tải dữ liệu dự phòng", "archive.org trả HTTP 503", "Cả 3 URL trả HTTP 200", "2 bản ZIP Keras + 1 bản CSV GitHub"],
    ],
    widths=[4.4, 3.6, 3.6, 5.0],
    font_size=9,
)

h("10.3. Bất cập và hạn chế còn lại — nói thẳng, không né", 2)
bullet(
    "Lần chạy 30 epoch cho MAE 2,103 °C, kém hơn lần chạy 15 epoch (1,708 °C) → quá khớp và early stopping chưa kích hoạt đúng. Cần chạy lại với tiêu chí chọn checkpoint theo val MAE.",
    bold_prefix="Bất cập 1 — ",
)
bullet(
    "Chưa đạt 4 ngưỡng nghiệm thu trong đề (MAE ≤ 1,5; RMSE ≤ 2,0; MAE@24 ≤ 1,2; MAE@144 ≤ 2,2 °C). Đã vượt cả 2 đường cơ sở nhưng chưa đạt ngưỡng tuyệt đối.",
    bold_prefix="Bất cập 2 — ",
)
bullet(
    "Ở tầm 4 giờ, mô hình vẫn thua persistence (1,600 vs 0,946 °C) → cổng trộn hai neo chưa học tốt ở tầm ngắn.",
    bold_prefix="Bất cập 3 — ",
)
bullet(
    "Chỉ 359 mẫu kiểm thử (stride 144) và chạy 1 hạt giống → chưa có ước lượng sai số, chưa biết khác biệt 1,708 vs 1,739 có ý nghĩa thống kê hay không.",
    bold_prefix="Bất cập 4 — ",
)
bullet(
    "Có 1 khoảng trống 3 ngày trong tháng 10/2016 → các cửa sổ cắt qua đoạn này bị loại, nên tập kiểm thử không phải 365 ngày trọn vẹn.",
    bold_prefix="Bất cập 5 — ",
)
bullet(
    "Tpot tương quan 0,997 với T — có nguy cơ biến chứa thông tin mục tiêu. Chưa làm ablation để chứng minh mô hình không “đọc đáp án” qua Tpot.",
    bold_prefix="Bất cập 6 — ",
)
bullet(
    "Chỉ dự báo 1 biến (nhiệt độ), chỉ 1 địa điểm, chỉ 1 biến đo. Đề có mức Could là dự báo đa ngày {144, 288, 432} — chưa làm.",
    bold_prefix="Bất cập 7 — ",
)

h("10.4. Hướng đi (nói ngắn 4 gạch đầu dòng)", 2)
numbered("Chạy lại với early stopping theo val MAE + lịch giảm LR được ghép lại; thử chạy nhiều hạt giống để có ước lượng sai số.", "Ưu tiên 1 — ")
numbered("Thử dự báo đa ngày 288 và 432 bước; đánh giá sai số tích luỹ khi tăng chiều dài.", "Ưu tiên 2 — ")
numbered("Ablation biến Tpot và ablation từng thành phần của cấu trúc neo (persistence-only, cùng-giờ-only, hai neo + cổng).", "Ưu tiên 3 — ")
numbered("Báo cáo MAE theo mùa (tháng 1 vs tháng 7) và theo loại thời tiết cực đoan để đánh giá khả năng vận hành thực tế.", "Ưu tiên 4 — ")

doc.add_page_break()

# ==================================================================
# SLIDE 11
# ==================================================================
h("SLIDE 11 — Kết luận và mở để hỏi (NGƯỜI 2, 14:00 – 15:00)", 1)

h("11.1. Kết luận — ba câu", 2)
numbered(
    "Chúng tôi đã xây dựng một pipeline hồi quy seq2seq hoàn chỉnh và tái lập được cho bài toán dự báo nhiệt độ 24 giờ trên dữ liệu Jena: 3 kiến trúc, 25 unit test, sweep 16 cấu hình, đánh giá đầy đủ theo tầm 1/24/72/144 và đối chiếu 2 đường cơ sở.",
    "Kết luận 1 — ",
)
numbered(
    "Mô hình đã vượt cả hai đường cơ sở trên tập kiểm thử 2016: MAE 1,708 °C so với persistence 2,815 °C và seasonal-naive 2,475 °C — tức giảm 39% và 31% tương ứng; ưu thế rõ nhất ở tầm 24 giờ (2,070 vs 2,815 °C).",
    "Kết luận 2 — ",
)
numbered(
    "Ba bài học kỹ thuật lớn nhất: (a) lịch teacher forcing giảm dần về 0 là bắt buộc với chuỗi 144 bước; (b) khai thác đặc tính “cùng giờ” của bài toán bằng cấu trúc neo + phần dư và cổng trộn hai neo; (c) phải đánh giá ở đúng chế độ tự hồi tiếp thì mới chọn được checkpoint đúng.",
    "Kết luận 3 — ",
)

h("11.2. Trước khi mở để hỏi", 2)
bullet("Để mở file trên máy chiếu: results/final_metrics.json, results/compare_architectures.csv, results/latency.csv, results/sweep_results.csv, results/monitoring/*.png.")
bullet("Báo cáo EDA offline: results/eda/eda_report.html — mở bằng double-click, không cần mạng.")

h("11.3. Chuẩn bị trả lời câu hỏi", 1)
table(
    ["Câu hỏi khả năng cao", "Trả lời ngắn"],
    [
        ["Vì sao chọn Encoder–Decoder LSTM?",
         "Đề chỉ định mô hình này (mức Must) và nó hợp lý: chuỗi dài 144 bước với phụ thuộc dài hạn, RNN có trạng thái ẩm. Ba kiến trúc dùng chung công thức đầu ra nên phép so sánh công bằng."],
        ["Vì sao tách wd thành sin/cos?",
         "wd là đại lượng vòng tròn: 359° và 1° khác nhau gần như đối lập nhưng lệch số 358. Tách sin/cos cho phép liên tục ở mọi góc → F = 15."],
        ["Teacher forcing giảm dần hoạt động thế nào?",
         "Epoch 1 giữ ở 0,5; epoch 2–11 giảm tuyến tính về 0; từ đó mô hình tự hồi tiếp hoàn toàn. Bằng chứng: sweep cho thấy nhóm này có biên ảnh hưởng lớn nhất (0,2226 °C)."],
        ["Vì sao không đạt ngưỡng MAE 1,5 °C?",
         "Mô hình đã vượt cả 2 đường cơ sở, nhưng chưa đạt ngưỡng tuyệt đối. Nguyên nhân đã xác định: lần chạy 30 epoch quá khớp (2,103 °C) trong khi 15 epoch đạt 1,708 °C — cần chạy lại với early stopping theo val MAE."],
        ["Độ trễ có đạt yêu cầu không?",
         "Có: LSTM 63,83 ms, Attention 97,55 ms, Transformer 1,10 ms — tất cả ≤ 100 ms/mẫu."],
        ["Nếu được thêm thời gian, làm gì trước?",
         "Chạy lại có early stopping theo val MAE + nhiều hạt giống; sau đó mở rộng sang dự báo đa ngày và làm ablation Tpot."],
        ["Có nguy cơ rò rỉ dữ liệu không?",
         "Chia tập theo năm và StandardScaler chỉ fit trên train; cửa sổ cắt qua gap bị loại; sweep chỉ dùng tập kiểm định 2015, tập kiểm thử 2016 chỉ dùng một lần cuối."],
    ],
    widths=[5.0, 11.5],
    font_size=9.5,
)

doc.add_page_break()

# ==================================================================
# PHỤ LỤC
# ==================================================================
h("PHỤ LỤC A — Bảng số liệu đầy đủ (dùng để trả lời câu hỏi, không trình bày)", 1)

h("A.1. Kết quả lần chạy chính 30 epoch (results/final_metrics.json)", 2)
table(
    ["Chỉ số", "Giá trị"],
    [
        ["MAE toàn tầm 144 bước", "2,1032 °C"],
        ["RMSE toàn tầm 144 bước", "2,8016 °C"],
        ["MAE@1 / RMSE@1", "0,2379 °C / 0,2999 °C"],
        ["MAE@24 / RMSE@24", "1,5997 °C / 1,9750 °C"],
        ["MAE@72 / RMSE@72", "2,6529 °C / 3,3217 °C"],
        ["MAE@144 / RMSE@144", "2,4739 °C / 3,2131 °C"],
        ["Persistence MAE (+@1/@24/@72/@144)", "2,8150 °C (0,1195 / 0,9456 / 1,7769 / 2,8150)"],
        ["Seasonal-naive MAE (+@1/@24/@72/@144)", "2,4747 °C (2,3007 / 2,4552 / 2,4846 / 2,4747)"],
        ["Số giá trị ngoài biên vật lý (−40…50 °C)", "0"],
        ["Số mẫu kiểm thử", "359"],
    ],
    widths=[7.0, 9.5],
)

h("A.2. Toàn bộ 16 cấu hình sweep (results/sweep_results.csv), xếp theo val MAE", 2)
rows = [
    ["1", "teacher_forcing = 0,5", "1,9064", "2,6006", "1,0897", "2,3621", "15", "471.825"],
    ["2", "lr = 1e-3", "1,9173", "2,6103", "1,1244", "2,3384", "14", "471.825"],
    ["3", "num_layers = 2", "1,9375", "2,6350", "1,0623", "2,3287", "11", "471.825"],
    ["4", "dropout = 0,1", "1,9384", "2,6366", "1,1309", "2,3721", "13", "471.825"],
    ["5", "dropout = 0,2", "1,9401", "2,6326", "1,0689", "2,3434", "12", "471.825"],
    ["6", "dropout = 0,3", "1,9556", "2,6505", "1,2444", "2,3385", "8", "471.825"],
    ["7", "num_layers = 1", "1,9564", "2,6507", "1,1265", "2,3874", "9", "207.633"],
    ["8", "lr = 3e-3", "1,9604", "2,6341", "1,1417", "2,3586", "10", "471.825"],
    ["9", "num_layers = 3", "1,9803", "2,6620", "1,2652", "2,4179", "9", "736.017"],
    ["10", "teacher_forcing = 0,8", "1,9880", "2,6884", "1,0959", "2,3832", "12", "471.825"],
    ["11", "dropout = 0,0", "2,0013", "2,6739", "1,3351", "2,3750", "8", "471.825"],
    ["12", "num_layers = 4", "2,0026", "2,6811", "1,3003", "2,3728", "9", "1.000.209"],
    ["13", "lr = 3e-4", "2,0204", "2,7043", "1,2517", "2,3880", "14", "471.825"],
    ["14", "teacher_forcing = 0,0", "2,0250", "2,7447", "1,1808", "2,4644", "10", "471.825"],
    ["15", "lr = 1e-4", "2,0798", "2,8045", "1,4151", "2,4990", "15", "471.825"],
    ["16", "teacher_forcing = 0,3", "2,1289", "2,8572", "1,3271", "2,4259", "9", "471.825"],
]
table(
    ["#", "Cấu hình", "Val MAE", "Val RMSE", "Val MAE@24", "Val MAE@144", "Epoch tốt nhất", "Số tham số"],
    rows,
    widths=[1.0, 3.6, 2.0, 2.0, 2.2, 2.4, 2.0, 2.3],
    font_size=8.5,
)

h("A.3. Ngưỡng nghiệm thu (docs/description.md mục 6)", 2)
table(
    ["Tiêu chí", "Ngưỡng", "Kết quả tốt nhất", "Đạt?"],
    [
        ["MAE toàn tầm 144", "≤ 1,50 °C", "1,708 °C", "Chưa"],
        ["RMSE toàn tầm 144", "≤ 2,00 °C", "2,269 °C", "Chưa"],
        ["MAE@24", "≤ 1,20 °C", "0,977 °C (Transformer)", "Đạt"],
        ["MAE@144", "≤ 2,20 °C", "2,043 °C (Attention)", "Đạt"],
        ["Vượt persistence", "MAE < 2,815 °C", "1,708 °C", "Đạt"],
        ["Vượt seasonal-naive", "MAE < 2,475 °C", "1,708 °C", "Đạt"],
        ["Độ trễ suy luận", "≤ 100 ms/mẫu", "1,10 ms (Transformer)", "Đạt"],
        ["Giá trị ngoài biên vật lý", "0", "0", "Đạt"],
    ],
    widths=[4.5, 3.5, 4.5, 4.0],
)

h("A.4. Bảng điểm số liệu chính (dùng để nhớ)", 2)
table(
    ["Chỉ số", "Giá trị", "Nguồn"],
    [
        ["Số dòng dữ liệu thô", "420.551 (2009-01-01 → 2017-01-01)", "EDA"],
        ["Số đặc trưng F", "15 (14 gốc + wd_sin, wd_cos)", "src/data/transforms.py"],
        ["Train / Val / Test", "26.192 / 364 / 359 mẫu", "src/data/dataset.py"],
        ["Bước trượt train / eval", "12 / 144", "configs/data_config.yaml"],
        ["Số tham số LSTM / Attn / Transformer", "471.825 / 504.849 / 105.489", "src/models/architecture.py"],
        ["Độ trễ suy luận (GPU Colab)", "63,83 / 97,55 / 1,10 ms", "results/latency.csv"],
        ["Độ trễ suy luận (CPU sạch)", "73 / 90 / 3 ms", "src/models/smoke_test.py"],
        ["Số unit test", "25 passed (13 model + 4 data + 8 khác)", "pytest -q"],
        ["Số cấu hình sweep", "16 (4 nhóm × 4 giá trị) × 15 epoch", "results/sweep_results.csv"],
        ["Cấu hình tối ưu", "lr 1e-3 · layers 2 · dropout 0,1 · tf 0,5", "notebook ô 15"],
        ["MAE mô hình tốt nhất (15 ep)", "1,708 °C", "results/compare_architectures.csv"],
        ["Persistence / Seasonal-naive", "2,815 / 2,475 °C", "results/final_metrics.json"],
    ],
    widths=[6.0, 6.5, 4.0],
    font_size=9.5,
)

doc.add_page_break()

# ==================================================================
# PHỤ LỤC B
# ==================================================================
h("PHỤ LỤC B — Danh sách file nên mở khi trả lời câu hỏi", 1)
table(
    ["File", "Nội dung", "Dùng để trả lời"],
    [
        ["results/final_metrics.json", "Toàn bộ chỉ số lần chạy chính 30 epoch", "“Con số chính xác là bao nhiêu?”"],
        ["results/compare_architectures.csv", "Bảng so sánh 3 kiến trúc", "“Kiến trúc nào tốt nhất?”"],
        ["results/latency.csv", "Độ trễ suy luận 3 kiến trúc", "“Có đạt ngưỡng 100 ms không?”"],
        ["results/sweep_results.csv", "16 cấu hình × chỉ số", "“Siêu tham số nào ảnh hưởng lớn nhất?”"],
        ["results/monitoring/01_giam_sat_sweep.png", "Biểu đồ xếp hạng sweep", "Minh hoạ trực quan cho sweep"],
        ["results/monitoring/02_giam_sat_nhom_tham_so.png", "4 biểu đồ theo từng nhóm siêu tham số", "Minh hoạ ảnh hưởng từng yếu tố"],
        ["results/monitoring/03_giam_sat_theo_tam.png", "Mô hình vs 2 đường cơ sở theo tầm", "Hình hay nhất cho phần đánh giá"],
        ["results/monitoring/04_giam_sat_kien_truc.png", "So sánh 3 kiến trúc", "Hình cho slide 9"],
        ["results/monitoring/05_giam_sat_do_tre.png", "Độ trễ", "Hình cho slide 9"],
        ["results/monitoring/monitoring.csv", "Bảng tóm tắt số liệu giám sát", "Tra cứu nhanh"],
        ["results/eda/eda_report.html", "Báo cáo EDA offline (mở bằng double-click)", "“Vì sao F = 15?”, “Vì sao chia theo năm?”"],
        ["results/eda/04_gio_sincos.png", "Hình minh hoạ tách sin/cos cho hướng gió", "Giải thích F = 15"],
        ["results/eda/06_cuaso_144_144.png", "Minh hoạ cửa sổ trượt 144→144", "Giải thích cách tạo mẫu"],
        ["results/final_model.pt", "Checkpoint tốt nhất (~1,8 MB)", "“Có sẵn mô hình dùng không?”"],
        ["docs/progress_status.md", "Nhật ký quyết định + lịch sử module", "Truy vết mọi quyết định kỹ thuật"],
        ["src/models/architecture.py", "Mã 3 kiến trúc, có docstring giải thích từng quyết định", "“Cấu trúc mô hình chi tiết thế nào?”"],
        ["src/data/transforms.py, split.py, dataset.py", "Mã xử lý dữ liệu", "“Xử lý dữ liệu chi tiết ra sao?”"],
        ["src/evaluation/metrics.py", "Hàm tính chỉ số + 2 đường cơ sở", "“Đường cơ sở tính thế nào?”"],
        ["src/training/trainer.py", "Vòng huấn luyện đầy đủ", "“Một epoch chạy thế nào?”"],
        ["notebooks/colab_train.ipynb", "Notebook 22 ô — toàn bộ quy trình Colab", "“Chạy lại thế nào?”"],
    ],
    widths=[5.4, 6.6, 4.5],
    font_size=9,
)

doc.add_page_break()

# ==================================================================
# PHỤ LỤC C
# ==================================================================
h("PHỤ LỤC C — Checklist trước khi lên trình bày", 1)

h("Kỹ thuật", 2)
bullet("Máy tính đã sạc, chế độ không ngủ, tắt thông báo.")
bullet("Mở sẵn 2 tab: tab trình bày (file .pptx/.pdf hoặc các ảnh monitoring PNG) và tab Explorer ở results/.")
bullet("Kiểm tra: 5 ảnh trong results/monitoring/ mở được bằng trình xem ảnh.")
bullet("Kiểm tra: results/eda/eda_report.html mở được offline bằng double-click.")
bullet("Cài sẵn Python + torch để chạy demo: python -m src.models.smoke_test (in ra độ trễ và MAE).")

h("Nội dung", 2)
bullet("Mỗi người đọc lại phần của mình 2 lần, có đồng hồ đếm giây.")
bullet("Người 1 đọc mục 1–4; Người 2 đọc mục 6–11. Mục 5 là đoạn chuyển người.")
bullet("Chuẩn bị sẵn câu trả lời cho 7 câu hỏi ở slide 11.3.")
bullet("Thống nhất trước: con số “chính thức” nào sẽ nói trước (khuyến nghị: MAE 1,708 °C của lần chạy 15 epoch, và nói rõ bất cập quá khớp của lần chạy 30 epoch).")

h("Rủi ro cần tránh", 2)
bullet("Không đọc slide — nhìn khách, tay chỉ vào bảng.")
bullet("Không nói quá 3 con số khi giải thích một bảng; con số còn lại để trong slide và trong phụ lục.")
bullet("Không giấu chuyện lần chạy 30 epoch tệ hơn 15 epoch — giảng viên đã đọc progress_status.md, chắc chắn sẽ hỏi.")
bullet("Không nói “mô hình đạt yêu cầu” khi chưa đạt 4 ngưỡng tuyệt đối — nói “đã vượt cả hai đường cơ sở, còn 2 ngưỡng tuyệt đối chưa đạt”.")
bullet("Nếu bị hỏi ngoài phạm vi, không bịa — trả lời “phần đó chúng tôi đã ghi trong docs/progress_status.md mục Câu hỏi còn mở”.")

doc.save(OUT)
print(f"Đã tạo: {OUT}")
print(f"Dung lượng: {OUT.stat().st_size / 1024:.1f} KB")
