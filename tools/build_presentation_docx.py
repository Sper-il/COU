# -*- coding: utf-8 -*-
"""Sinh file Word: KỊCH BẢN THUYẾT TRÌNH DỄ NÓI (15 phút, 2 người).

Nguồn số liệu: results/*.csv + results/final_metrics.json
Nguồn nội dung hiển thị: results/report_project.html (điều hướng theo #s1..#s9)

Nguyên tắc: mỗi phần có đúng 1 câu "Nói thẳng" (đọc được nguyên văn),
kèm tối đa 3 con số cần chỉ tay, và 1–2 câu hỏi dự đoán + cách trả lời.
"""
from pathlib import Path

import json

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "KICH_BAN_15P_2_NGUOI.docx"

# ------------------------------------------------------------------ số liệu
M = json.loads((ROOT / "results" / "final_metrics.json").read_text(encoding="utf-8"))
CMP = pd.read_csv(ROOT / "results" / "compare_architectures.csv")
LAT = pd.read_csv(ROOT / "results" / "latency.csv")
SWEEP = pd.read_csv(ROOT / "results" / "sweep_results.csv")


def f(x, n=3):
    """Định dạng kiểu Việt Nam: 1,7077"""
    return f"{x:.{n}f}".replace(".", ",")


MAE, RMSE = f(M["mae"], 4), f(M["rmse"], 4)
H1, H24, H72, H144 = (f(M[f"mae_h{i}"], 3) for i in (1, 24, 72, 144))
PERS, SEAS = f(M["persistence_mae"], 4), f(M["seasonal_naive_mae"], 4)
PERS24 = f(M["persistence_mae_h24"], 3)
SEAS1 = f(M["seasonal_naive_mae_h1"], 3)

best = CMP.loc[CMP["mae"].idxmin()]
ATT = CMP[CMP["arch"] == "lstm_attention"].iloc[0]
TRF = CMP[CMP["arch"] == "mini_transformer"].iloc[0]
L_LSTM = f(LAT[LAT["arch"] == "lstm_s2s"]["latency_ms"].iloc[0], 2)
L_ATT = f(LAT[LAT["arch"] == "lstm_attention"]["latency_ms"].iloc[0], 2)
L_TRF = f(LAT[LAT["arch"] == "mini_transformer"]["latency_ms"].iloc[0], 2)

BEST_SWEEP = SWEEP.sort_values("val_mae").iloc[0]

# ------------------------------------------------------------------ styles
doc = Document()

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15

for name, size, color in (
    ("Heading 1", 17, RGBColor(0x1F, 0x3A, 0x5F)),
    ("Heading 2", 13, RGBColor(0x1F, 0x3A, 0x5F)),
    ("Heading 3", 11.5, RGBColor(0x2E, 0x59, 0x84)),
):
    st = doc.styles[name]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = color
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")

for s in doc.sections:
    s.top_margin = Cm(1.8)
    s.bottom_margin = Cm(1.8)
    s.left_margin = Cm(2.0)
    s.right_margin = Cm(2.0)


# ------------------------------------------------------------------ helpers
def para(text, bold=False, italic=False, size=11, align=None, space_after=6, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(text, bold_prefix=None, level=0):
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


def callout(title, lines, fill="FFF4E5", title_color=None):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    c.text = ""
    p = c.paragraphs[0]
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(10.5)
    if title_color:
        r.font.color.rgb = title_color
    for ln in lines:
        p2 = c.add_paragraph()
        r2 = p2.add_run(ln)
        r2.font.size = Pt(10)
        p2.paragraph_format.space_after = Pt(2)
    shade(c, fill)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def script(paragraphs):
    """Khung 'Lời thoại' — đọc thẳng được, không cần chỉnh lại."""
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    c.text = ""
    head = c.paragraphs[0]
    hr = head.add_run("LỜI THOẠI — đọc thẳng")
    hr.bold = True
    hr.font.size = Pt(10)
    hr.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    for txt in paragraphs:
        p = c.add_paragraph()
        r = p.add_run(txt)
        r.font.size = Pt(11)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.left_indent = Cm(0.2)
    shade(c, "EAF1F8")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def numbers(items):
    """3 con số cần chỉ tay."""
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    c.text = ""
    head = c.paragraphs[0]
    hr = head.add_run("CHỈ VÀO 3 CON SỐ NÀY")
    hr.bold = True
    hr.font.size = Pt(10)
    hr.font.color.rgb = RGBColor(0x2E, 0x59, 0x84)
    for txt in items:
        p = c.add_paragraph()
        r = p.add_run("• " + txt)
        r.font.size = Pt(10.5)
        p.paragraph_format.space_after = Pt(2)
    shade(c, "F4F8FC")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def qa(pairs):
    table(["Câu hỏi dự đoán", "Trả lời trong 1 câu"], pairs,
          widths=[6.5, 10.0], font_size=9.5, bold_col0=True)


def part_header(no, title, who, time, anchor):
    doc.add_heading(f"{no}. {title}", level=1)
    table(
        ["Người nói", "Thời lượng", "Mở mục trong report_project.html"],
        [[who, time, anchor]],
        widths=[3.0, 3.0, 10.5], zebra=False, font_size=9.5,
    )


# ==================================================================
# BÌA
# ==================================================================
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("KỊCH BẢN THUYẾT TRÌNH — 15 PHÚT — 2 NGƯỜI")
r.bold = True
r.font.size = Pt(19)
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("DỰ BÁO NHIỆT ĐỘ 24 GIỜ TỚI — Seq2Seq trên dữ liệu khí hậu Jena")
r.bold = True
r.font.size = Pt(14)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Mở file: results/report_project.html  ·  bấm menu 1–9 ở đầu trang để nhảy mục")
r.font.size = Pt(10.5)
r.italic = True
r.font.color.rgb = RGBColor(0x2E, 0x59, 0x84)

doc.add_paragraph()

# ------------------------------------------------------------------ trọng tâm
doc.add_heading("CÂU MỞ ĐẦU — nói 1 trong 3 câu này", level=1)
callout(
    "Chọn câu ngắn nhất mà bạn tự tin nhất. Nói xong im lặng 2 giây.",
    [
        "“Chúng tôi dự báo nhiệt độ ngày mai ở Jena từ dữ liệu 24 giờ quá khứ, dùng mô hình seq2seq. "
        "Ba kiến trúc đã được so sánh, và mô hình đã vượt cả hai đường cơ sở.”",
        "“Bài toán: dự báo nhiệt độ 24 giờ tới từ 24 giờ quan trắc. Chúng tôi dùng seq2seq, "
        "và phần lớn thời gian hôm nay dành cho phần đánh giá kết quả.”",
        "“Dữ liệu Jena 2009–2016, mô hình LSTM seq2seq, và ba câu hỏi chính: "
        "mô hình có tốt không, so với cơ sở thì sao, và ở đâu còn yếu.”",
    ],
    fill="E8F1E4",
)

# ------------------------------------------------------------------ bản đồ thời gian
doc.add_heading("BẢN ĐỒ THỜI GIAN — ai nói gì, lúc nào", level=1)
table(
    ["#", "Nội dung", "Người", "Mục HTML", "Thời lượng"],
    [
        ["1", "Bài toán + cấu trúc project", "NGƯỜI 1", "#s1, #s2", "2:00"],
        ["2", "Dữ liệu & xử lý", "NGƯỜI 1", "#s3", "1:30"],
        ["3", "Mô hình: 3 kiến trúc + ý tưởng neo", "NGƯỜI 1", "#s4", "2:00"],
        ["4", "Cách huấn luyện + tìm siêu tham số", "NGƯỜI 2", "#s5", "2:30"],
        ["5", "KẾT QUẢ & ĐÁNH GIÁ (trọng tâm)", "NGƯỜI 2", "#s6, #s7", "4:30"],
        ["6", "Hạn chế + hướng đi + kết luận", "NGƯỜI 2", "#s8, #s9", "2:30"],
    ],
    widths=[1.0, 7.2, 2.2, 2.6, 2.0], bold_col0=True,
)
callout(
    "Nguyên tắc phân vai",
    [
        "NGƯỜI 1 nói phần ĐẦU (bài toán → dữ liệu → mô hình). Nói ngắn, nhanh, không đọc số.",
        "NGƯỜI 2 nói phần SAU (huấn luyện → kết quả → hạn chế). Đây là phần giảng viên chấm điểm.",
        "Chỗ chuyển tiếp: NGƯỜI 1 nói “Phần này Người 2 sẽ nói tiếp” rồi NGƯỜI 2 bắt đầu bằng "
        "“Về cách huấn luyện…” — không im lặng giữa hai người.",
    ],
    fill="F0F4F8",
)

doc.add_page_break()

# ==================================================================
# PHẦN 1
# ==================================================================
part_header("PHẦN 1", "Bài toán + cấu trúc project", "NGƯỜI 1", "2:00", "#s1 và #s2")
script([
    "“Bài toán của chúng tôi rất cụ thể: dự báo nhiệt độ của 24 giờ ngày mai, "
    "chỉ dùng dữ liệu quan trắc của 24 giờ hôm nay. Dữ liệu là Jena Climate, ghi mỗi 10 phút, "
    "từ 2009 đến 2016 — hơn 420 nghìn dòng.”",
    "“Vì sao là seq2seq? Vì đầu vào và đầu ra đều là một chuỗi: 144 bước vào, 144 bước ra. "
    "Nên chúng tôi dùng encoder nén 24 giờ quá khứ thành một vector ngữ cảnh, "
    "rồi decoder sinh lần lượt 144 nhiệt độ.”",
    "“Project chia bốn tầng: dữ liệu, mô hình, huấn luyện, đánh giá. "
    "Điểm em muốn nhấn là mọi thứ đều chạy được bằng một lệnh, có 25 unit test, "
    "và không có một con số nào trong báo cáo là gõ tay — tất cả đều sinh tự động từ file kết quả.”",
])
numbers([
    "144 bước = 24 giờ × 6 lần/giờ (mỗi bước 10 phút)",
    "15 đặc trưng đầu vào (14 biến gốc + tách hướng gió thành sin/cos)",
    "Tập kiểm thử = năm 2016, 359 mẫu — đánh giá đúng 1 lần cuối",
])
qa([
    ["Tại sao chia theo năm mà không chia ngẫu nhiên?",
     "Vì đây là bài toán theo thời gian: chia ngẫu nhiên sẽ để tháng 1/2016 rò rỉ vào tập huấn luyện "
     "và mọi con số trên tập kiểm thử trở nên vô nghĩa."],
    ["Cấu trúc project có ý nghĩa gì khi thuyết trình?",
     "Nó chứng minh đây là một pipeline thật, tái lập được, chứ không phải một notebook gõ tay."],
])

# ==================================================================
# PHẦN 2
# ==================================================================
part_header("PHẦN 2", "Dữ liệu & xử lý", "NGƯỜI 1", "1:30", "#s3")
script([
    "“Dữ liệu có một chỗ rất dễ sai, và đó là bài toán chính của phần này: hướng gió. "
    "Gió 359 độ và gió 1 độ là hai hướng gần như đối lập, nhưng về số thì cách nhau 358. "
    "Nếu đưa thẳng số độ vào mô hình, mạng sẽ học một ranh giới phi vật lý ngay tại 0 độ. "
    "Nên chúng tôi tách nó thành sin và cos — biến nó thành một điểm trên đường tròn, liên tục ở mọi góc. "
    "Đó là lý do con số 15 đặc trưng xuất hiện.”",
    "“Còn ba việc nữa: mã thiếu quy ước −9999 chỉ chiếm 0,005% dòng nên nội suy là xong; "
    "rồi chuẩn hóa — và đây là điểm em cần nhấn: StandardScaler chỉ được fit trên tập huấn luyện 2009–2014, "
    "không bao giờ chạm vào val hay test.”",
    "“Cuối cùng là cách chia cửa sổ. Ở tập huấn luyện, cửa sổ trượt 144 bước với bước trượt 12 — "
    "tức là các mẫu lệch nhau 2 giờ, để tận dụng hết dữ liệu. "
    "Còn ở tập đánh giá, bước trượt là 144: mỗi mẫu là một ngày trọn vẹn khác nhau, không trùng lặp.”",
])
numbers([
    "F = 15: 14 biến gốc + wd_sin, wd_cos (thay cho wd (deg))",
    "Chia tập: train 2009–2014 (26.192 mẫu) · val 2015 (364) · test 2016 (359)",
    "Scaler fit CHỈ trên train — rò rỉ rẻ nhất mà có giá trị nhất",
])
qa([
    ["Có bao nhiêu dữ liệu bị mất?",
     "Chỉ 38 dòng trên 420.551 (0,005%) có mã −9999, đã nội suy. Cửa sổ nào chứa khoảng trống "
     "quá 15 phút thì bị loại — vì vậy tập kiểm thử có 359 ngày thay vì 365."],
    ["Vì sao không bỏ dòng thiếu mà nội suy?",
     "Bỏ dòng sẽ phá vỡ tính liên tục của cửa sổ 144 bước, và chỉ 38 dòng thì không đáng."],
])

# ==================================================================
# PHẦN 3
# ==================================================================
part_header("PHẦN 3", "Mô hình: 3 kiến trúc + ý tưởng neo", "NGƯỜI 1", "2:00", "#s4")
script([
    "“Chúng tôi dùng ba kiến trúc, theo đúng ba mức trong đề: LSTM seq2seq là bắt buộc, "
    "Attention là nên có, và Mini Transformer để đối chiếu.”",
    "“Điều em muốn trình bày kỹ nhất là ý tưởng dùng chung cho cả ba mô hình. "
    "Mô hình không xuất nhiệt độ trực tiếp, mà xuất một phần dư so với một cái neo. "
    "Có hai cái neo: nhiệt độ cuối ngày hôm qua — mạnh ở tầng 10 phút đầu — "
    "và nhiệt độ cùng giờ hôm qua — mạnh ở tầng 24 giờ. "
    "Mô hình học một cổng trộn để chọn tỉ lệ giữa hai cái theo từng bước. "
    "Còn 1 bước dự báo thì cổng đóng về phía lặp lại giá trị cuối, "
    "144 bước thì đóng về phía cùng giờ hôm qua.”",
    "“Vì sao làm vậy? Vì nếu để Transformer xuất thẳng giá trị, nó phải học từ đầu cả đường cong "
    "nhiệt độ 24 giờ, trong khi LSTM đã có sẵn ưu thế cấu trúc này — "
    "so sánh sẽ không công bằng. Nên cả ba dùng chung một công thức, cùng bộ siêu tham số.”",
])
numbers([
    "Công thức: y = w · neo_hôm_qua + (1−w) · neo_cùng_giờ + phần_dư",
    "LSTM: 2 lớp encoder 15→128, 2 lớp decoder · Attention: cộng Bahdanau · Transformer: d_model 64, 4 head",
    "Transformer chỉ 105.489 tham số — nhẹ hơn LSTM 4,5 lần",
])
qa([
    ["Neo là gì, giải thích lại giúp em.",
     "Ở mỗi bước dự báo, mô hình có hai lựa chọn tham chiếu: giá trị cuối cùng của 24 giờ quá khứ, "
     "hoặc giá trị của cùng thời điểm đó trong 24 giờ quá khứ. Nó học một hệ số trộn hai cái, "
     "và cộng thêm phần dư do mạng dự đoán."],
    ["Ba kiến trúc khác nhau ở chỗ nào?",
     "Ở cách nén lịch sử: LSTM nén tuần tự, Attention chủ động truy xuất từng phần lịch sử liên quan, "
     "Transformer xử lý song song toàn bộ 144 bước trong một lượt."],
])

doc.add_page_break()

# ==================================================================
# PHẦN 4
# ==================================================================
part_header("PHẦN 4", "Cách huấn luyện + tìm siêu tham số", "NGƯỜI 2", "2:30", "#s5")
script([
    "“Phần này em nói về cách huấn luyện. Nếu phải chọn một kỹ thuật để nói thì đó là "
    "teacher forcing giảm dần về 0.”",
    "“Ý tưởng: lúc huấn luyện, decoder luôn được đưa đáp án đúng — gọi là teacher forcing. "
    "Nhưng lúc dùng thật thì không có đáp án, mô hình phải tự dựa vào dự báo của chính nó. "
    "Hai tình huống lệch nhau, nên nếu lúc nào cũng dạy bằng đáp án, mô hình sẽ hỏng khi tự đi. "
    "Chúng tôi bắt đầu ở 0,5 rồi giảm tuyến tính về 0 trong 10 epoch. "
    "Và với chuỗi dài 144 bước, sai số tích luỹ theo cấp số nhân — một sai số nhỏ ở bước 10 "
    "sẽ bị nhân lên ở bước 100, nên chuyện này đặc biệt quan trọng.”",
    "“Trong quá trình đó chúng tôi cũng tìm ra một lỗi off-by-one: teacher_input bị tra lệch 1 bước, "
    "làm cho hiệu quả teacher forcing không khớp với lúc suy luận. "
    "Sửa xong, val loss epoch đầu giảm từ 0,26253 xuống 0,16659 — giảm 36% chỉ nhờ sửa đúng lệch 1 bước.”",
    "“Cuối cùng chúng tôi chạy sweep 16 cấu hình để tìm siêu tham số tốt, "
    "chỉ trên tập kiểm định 2015 — tập kiểm thử 2016 giữ lại đánh giá đúng một lần cuối. "
    "Cấu hình tốt nhất là teacher forcing 0,5 với learning rate 0,001.”",
])
numbers([
    "Teacher forcing: 0,5 → 0,0 tuyến tính trong 10 epoch",
    "Sửa lệch 1 bước: val loss 0,26253 → 0,16659 (−36%)",
    "Sweep 16 cấu hình × 15 epoch, chỉ trên val 2015 · cấu hình tốt nhất: tf 0,5, lr 0,001",
])
qa([
    ["Vì sao bắt đầu teacher forcing ở 0,5 chứ không phải 1,0 hay 0?",
     "0 cho mô hình chưa học được hình dạng đầu ra thì hỏng; 1 thì quá lệch với lúc suy luận. "
     "Sweep của chúng tôi cũng cho thấy 0,3 — trông an toàn — lại là giá trị tệ nhất."],
    ["Còn bao nhiêu thời gian train?",
     "Khoảng 1,4–2,5 giây mỗi epoch trên GPU Colab T4; cả sweep 16 cấu hình mất khoảng 1 giờ."],
])

# ==================================================================
# PHẦN 5
# ==================================================================
part_header("PHẦN 5", "KẾT QUẢ & ĐÁNH GIÁ — trọng tâm", "NGƯỜI 2", "4:30", "#s6 và #s7")
script([
    "“Đây là phần em muốn nói lâu nhất. Đầu tiên, mốc để so sánh: chúng tôi dựng hai đường cơ sở. "
    "Một là persistence — lặp lại nhiệt độ cuối ngày hôm qua cho cả 144 bước. "
    "Hai là seasonal-naive — lấy nhiệt độ cùng giờ hôm qua. "
    "Hai cái này hình dạng rất khác nhau: persistence cực chính xác ở 10 phút đầu "
    "rồi tệ dần, còn seasonal-naive tệ ngay từ đầu nhưng phẳng suốt 24 giờ. "
    "Chính hình dạng này là lý do chúng tôi cần cái cổng trộn hai neo.”",
    "“Kết quả lần chạy chính 30 epoch: MAE 2,1032 độ, RMSE 2,8016 độ. "
    "Ở các tầm: 10 phút là 0,238 độ, 4 giờ là 1,600 độ, 12 giờ là 2,653 độ, 24 giờ là 2,474 độ.”",
    "“So với cơ sở: persistence 2,8150 độ, seasonal-naive 2,4747 độ. "
    "Nghĩa là mô hình đã vượt cả hai đường cơ sở. "
    "Nhưng em nói thẳng: nó chưa đạt 4 ngưỡng tuyệt đối trong đề — "
    "MAE ≤ 1,5, RMSE ≤ 2,0, MAE@24 ≤ 1,2 và MAE@144 ≤ 2,2 độ. "
    "Ngưỡng nào cũng chưa đạt, và em không giấu chuyện này.”",
    "“Ở tầng ngắn thì mô hình thua persistence — 1,600 so với 0,946 độ ở tầng 4 giờ. "
    "Lý do là cổng trộn hai neo chưa học tốt ở tầm ngắn; đây là hướng cải thiện rõ ràng nhất.”",
    "“Cuối cùng là so sánh ba kiến trúc, cùng điều kiện huấn luyện. "
    "Kết quả: LSTM seq2s thắng tổng MAE 1,708 độ. "
    "Attention thắng ở tầm xa nhất — MAE@144 là 2,043 độ, thấp nhất, đúng như lý thuyết "
    "vì Attention giúp decoder không quên đầu ngày; nhưng độ trễ 97,55 mili giây, sát ngưỡng 100. "
    "Mini Transformer thắng ở tầm 4 giờ — MAE@24 là 0,977 độ, thấp hơn LSTM 16% — "
    "và nhanh gấp 58 lần, chỉ 1,10 mili giây, nhẹ gấp 4,5 lần. "
    "Tổng kết: với chuỗi ngắn 144 bước thì LSTM và Transformer ngang nhau về độ chính xác "
    "— chỉ chênh 1,8% — nên nếu cần tốc độ thì chọn Transformer.”",
])
numbers([
    f"Mô hình: MAE {MAE} °C, RMSE {RMSE} °C",
    f"Cơ sở: persistence {PERS} °C, seasonal-naive {SEAS} °C → mô hình vượt cả hai",
    f"MAE@1 / @24 / @72 / @144 = {H1} / {H24} / {H72} / {H144} °C",
    f"Ba kiến trúc (15 epoch): LSTM {f(best['mae'],3)} · Attention {f(ATT['mae'],3)} · "
    f"Transformer {f(TRF['mae'],3)} °C",
    f"Độ trễ: LSTM {L_LSTM} ms · Attention {L_ATT} ms · Transformer {L_TRF} ms (đề yêu cầu ≤ 100 ms)",
])
qa([
    ["Tại sao MAE lần chạy 30 epoch lại tệ hơn lần chạy 15 epoch?",
     "Ở lần 30 epoch mô hình quá khớp: MAE 2,103 độ so với 1,708 độ ở lần 15 epoch. "
     "Early stopping với patience = 5 chưa kích hoạt kịp. Đây là hạn chế em đã ghi rõ và là hướng sửa đầu tiên."],
    ["Vì sao lấy kết quả 15 epoch để so sánh kiến trúc?",
     "Vì 15 epoch là cấu hình đã được sweep chọn và chạy công bằng cho cả ba kiến trúc; "
     "lần 30 epoch chỉ chạy cho mô hình chính và bị quá khớp nên không dùng để so sánh."],
    ["Mô hình có vượt persistence ở mọi tầm không?",
     "Không. Ở tầng 10 phút persistence có 0,119 độ (vì chỉ cách 10 phút), mô hình 0,238 độ. "
     "Mô hình vượt tổng thể và vượt rõ ở tầm xa."],
    ["Có rò rỉ dữ liệu không?",
     "Không: chia theo năm, scaler chỉ fit trên train, và tập kiểm thử 2016 chỉ được đánh giá một lần cuối cùng."],
])

# ==================================================================
# PHẦN 6
# ==================================================================
part_header("PHẦN 6", "Hạn chế + hướng đi + kết luận", "NGƯỜI 2", "2:30", "#s8 và #s9")
script([
    "“Em tóm tắt những hạn chế thật sự, và em nghĩ nói thẳng còn tốt hơn giấu.”",
    "“Một: lần chạy 30 epoch bị quá khớp, MAE kém hơn lần 15 epoch — early stopping chưa kịp kích hoạt. "
    "Hai: chưa đạt 4 ngưỡng tuyệt đối trong đề. "
    "Ba: thua persistence ở tầm 4 giờ. "
    "Bốn: chỉ 359 mẫu kiểm thử và một hạt giống, nên chưa biết chênh lệch 1,708 với 1,739 độ "
    "có ý nghĩa thống kê hay không. "
    "Năm: biến Tpot tương quan 0,997 với nhiệt độ mục tiêu — chúng tôi chưa làm ablation "
    "để chứng minh mô hình không đọc đáp án qua biến đó. "
    "Sáu: mới chỉ dự báo một ngày, một địa điểm, một biến — đề có mức Could là dự báo đa ngày.”",
    "“Hướng đi: chạy lại với early stopping theo val MAE và lịch giảm learning rate; "
    "chạy nhiều hạt giống để có ước lượng sai số; làm ablation loại bỏ Tpot; "
    "và mở rộng ra dự báo 2–3 ngày.”",
    "“Kết luận: với dữ liệu quan trắc 10 phút của một địa điểm, "
    "mô hình seq2seq dự báo được 24 giờ nhiệt độ tới với MAE 2,1 độ, "
    "đã vượt cả hai đường cơ sở, và chưa đạt được ngưỡng tuyệt đối. "
    "Ba kiến trúc cho thấy một điều: trên chuỗi ngắn, LSTM đơn giản là đủ; "
    "Transformer thắng khi cần tốc độ và chạy nhiều mẫu. "
    "Cảm ơn thầy.”",
])
numbers([
    "4 ngưỡng tuyệt đối trong đề: MAE ≤ 1,5 · RMSE ≤ 2,0 · MAE@24 ≤ 1,2 · MAE@144 ≤ 2,2 °C",
    "3 việc sẽ làm tiếp: early stopping + nhiều hạt giống · ablation Tpot · dự báo đa ngày",
    "Kết luận 1 câu: đã vượt 2 đường cơ sở, còn 4 ngưỡng tuyệt đối chưa đạt",
])
qa([
    ["Nếu được thêm thời gian, em sẽ làm gì trước?",
     "Chạy lại có early stopping theo val MAE và giảm learning rate, kèm nhiều hạt giống — "
     "vì đó là chỗ làm chênh lệch giữa 2,103 và 1,708 độ, và cũng là chỗ còn thiếu ước lượng sai số."],
    ["Tại sao chưa làm ablation Tpot?",
     "Vì thời gian huấn luyện giới hạn trong khuôn khổ đề; nhưng em nhận ra đây là rủi ro thật "
     "vì Tpot gần như chứa sẵn nhiệt độ, và đã ghi vào phần bất cập để không giấu."],
    ["Em có tự tin vào kết quả không?",
     "Ở phần so sánh với cơ sở thì có — vượt cả hai ở tập kiểm thử chưa từng dùng để tinh chỉnh. "
     "Còn so sánh giữa ba kiến trúc thì chưa, vì chỉ có một hạt giống."],
])

doc.add_page_break()

# ==================================================================
# PHỤ LỤC
# ==================================================================
doc.add_heading("PHỤ LỤC A — Bảng số liệu dính kèm (in ra, đưa giảng viên xem)", level=1)

doc.add_heading("A1. Mô hình chính (30 epoch) vs 2 đường cơ sở — tập kiểm thử 2016, 359 mẫu", level=2)
table(
    ["Phương pháp", "MAE", "MAE@1", "MAE@24", "MAE@72", "MAE@144"],
    [
        ["Persistence", PERS, f(M["persistence_mae_h1"], 3), PERS24,
         f(M["persistence_mae_h72"], 3), PERS],
        ["Seasonal-naive", SEAS, SEAS1, f(M["seasonal_naive_mae_h24"], 3),
         f(M["seasonal_naive_mae_h72"], 3), SEAS],
        ["★ Seq2Seq LSTM (30 epoch)", MAE, H1, H24, H72, H144],
    ],
    widths=[5.0, 2.4, 2.3, 2.3, 2.3, 2.3], bold_col0=True,
)

doc.add_heading("A2. So sánh 3 kiến trúc (15 epoch, cùng điều kiện) + độ trễ", level=2)
rows = []
for _, r in CMP.iterrows():
    lat = f(LAT[LAT["arch"] == r["arch"]]["latency_ms"].iloc[0], 2)
    rows.append([
        f"{r['arch']}{'  ★' if r['arch'] == best['arch'] else ''}",
        f(r["mae"], 3), f(r["rmse"], 3), f(r["mae_h1"], 3), f(r["mae_h24"], 3),
        f(r["mae_h72"], 3), f(r["mae_h144"], 3), f"{int(r['params']):,}".replace(",", "."),
        f"{lat} ms",
    ])
table(
    ["Kiến trúc", "MAE", "RMSE", "@1", "@24", "@72", "@144", "Tham số", "Độ trễ"],
    rows,
    widths=[4.0, 1.8, 1.8, 1.6, 1.6, 1.6, 1.6, 2.0, 1.6], font_size=9, bold_col0=True,
)

doc.add_heading("A3. Ngưỡng nghiệm thu trong đề — đạt / chưa đạt", level=2)
table(
    ["Chỉ số", "Kết quả", "Ngưỡng đề", "Trạng thái"],
    [
        ["MAE toàn tầm", f"{MAE} °C", "≤ 1,50 °C", "CHƯA ĐẠT"],
        ["RMSE toàn tầm", f"{RMSE} °C", "≤ 2,00 °C", "CHƯA ĐẠT"],
        ["MAE @ 24 bước (4 giờ)", f"{H24} °C", "≤ 1,20 °C", "CHƯA ĐẠT"],
        ["MAE @ 144 bước (24 giờ)", f"{H144} °C", "≤ 2,20 °C", "CHƯA ĐẠT"],
        ["So với persistence", f"{MAE} < {PERS} °C", "phải vượt", "ĐẠT"],
        ["So với seasonal-naive", f"{MAE} < {SEAS} °C", "phải vượt", "ĐẠT"],
        ["Độ trễ suy luận", f"{L_LSTM} / {L_ATT} / {L_TRF} ms", "≤ 100 ms", "ĐẠT"],
    ],
    widths=[5.5, 4.2, 3.2, 3.7], bold_col0=True,
)

doc.add_heading("A4. 5 cấu hình tốt nhất trong sweep 16 cấu hình (trên val 2015)", level=2)
rows = []
for _, r in SWEEP.sort_values("val_mae").head(5).iterrows():
    rows.append([
        r["name"], r["group"], f"{r['value']:g}",
        f(r["val_mae"], 4), f(r["val_rmse"], 4),
        f(r["val_mae_h24"], 4), f(r["val_mae_h144"], 4),
        int(r["best_epoch"]), f"{r['train_time_s']:,.0f}".replace(",", "."),
    ])
table(
    ["Cấu hình", "Nhóm", "Giá trị", "Val MAE", "Val RMSE", "MAE@24", "MAE@144", "Epoch tốt", "Tổng 15 ep (s)"],
    rows,
    widths=[3.4, 2.4, 1.6, 1.9, 1.9, 1.9, 1.9, 1.5, 2.1], font_size=8.5, bold_col0=True,
)

doc.add_heading("A5. Chia tập", level=2)
table(
    ["Tập", "Năm", "Bước trượt", "Số mẫu", "Vai trò"],
    [
        ["Huấn luyện", "2009–2014", "12", "26.192", "Huấn luyện mô hình"],
        ["Kiểm định", "2015", "144", "364", "Chọn cấu hình trong sweep"],
        ["Kiểm thử", "2016", "144", "359", "Đánh giá đúng 1 lần cuối"],
    ],
    widths=[3.2, 3.0, 2.6, 2.6, 5.2], bold_col0=True,
)

doc.add_heading("A6. Siêu tham số cố định", level=2)
table(
    ["Tham số", "Giá trị", "Ghi chú"],
    [
        ["Optimizer", "Adam", "lr 0,001 · weight decay 1e-5"],
        ["Batch size", "64", "410 lô/epoch ở tập train"],
        ["Hàm mất mát", "MSE", "Đánh giá bằng MAE/RMSE trên °C gốc"],
        ["Teacher forcing", "0,5 → 0", "Giảm tuyến tính trong 10 epoch"],
        ["Gradient clipping", "1,0", "Chống gradient nổ"],
        ["Early stopping", "patience = 5", "Theo val loss"],
        ["Seed", "42", "Tái lập được"],
    ],
    widths=[4.2, 3.6, 8.8], bold_col0=True,
)

doc.add_page_break()

doc.add_heading("PHỤ LỤC B — Từ vựng (in ra đọc trước, tránh vấp khi nói)", level=1)
table(
    ["Từ", "Nghĩa", "Cách nói khi trình bày"],
    [
        ["Encoder / Decoder", "Bộ nén lịch sử / bộ sinh dự báo", "“Phần nén 24 giờ quá khứ” / “phần sinh 144 bước”"],
        ["Teacher forcing", "Đưa đáp án đúng vào decoder lúc huấn luyện", "“Lúc huấn luyện, decoder được đưa sẵn đáp án”"],
        ["Exposure bias", "Lệch giữa lúc học có đáp án và lúc tự dự báo", "“Học một đằng, dùng một nẻo”"],
        ["Persistence", "Lặp lại giá trị cuối cùng", "“Cứ lặp lại số cuối cùng”"],
        ["Seasonal-naive", "Lấy giá trị cùng giờ hôm qua", "“Lấy số cùng giờ ở hôm qua”"],
        ["Cửa sổ trượt", "Cách cắt chuỗi thành mẫu vào/ra", "“Trượt cửa sổ 144 bước trên dữ liệu”"],
        ["Anchor / neo", "Giá trị tham chiếu mà mô hình dựa vào", "“Hai cái neo: số cuối ngày hôm qua và số cùng giờ hôm qua”"],
        ["Phần dư (residual)", "Phần mô hình phải tự dự đoán thêm", "“Mô hình chỉ cần dự đoán phần chênh lệch”"],
        ["Sweep", "Chạy thử nhiều cấu hình để tìm cấu hình tốt", "“Chạy 16 cấu hình để chọn”"],
        ["Hạt giống (seed)", "Số cố định để kết quả lặp lại được", "“Cố định seed 42”"],
    ],
    widths=[3.4, 5.6, 7.6], font_size=9.5, bold_col0=True,
)

doc.add_heading("PHỤ LỤC C — Trả lời khi bị hỏi (dự đoán 12 câu)", level=1)
qa([
    ["Bài toán này dùng thực tế ở đâu?",
     "Dự báo nhiệt độ theo ngày phục vụ nông nghiệp, điều độ năng lượng và cảnh báo thời tiết cực đoan."],
    ["Tại sao dùng 10 phút mà không dùng 1 giờ?",
     "Vì đó là chu kỳ gốc của dữ liệu Jena và đề yêu cầu; giữ nguyên cũng giữ được mọi biến động trong ngày."],
    ["Chuẩn hóa có làm mất thông tin không?",
     "Không — đây là phép biến đổi đơn điệu, inverse-transform trả lại đúng giá trị gốc °C trước khi tính chỉ số."],
    ["Vì sao 359 mẫu mà không phải 365?",
     "Có một khoảng trống 3 ngày trong tháng 10/2016; mọi cửa sổ cắt qua đoạn đó bị loại để tránh nối 2 đoạn không liên tục."],
    ["Sai số ở tầng 24 giờ là 2,474 °C — có chấp nhận được không?",
     "Ở bối cảnh độ lệch nhiệt độ trong ngày ở Jena (biên −23 đến 37 °C, trung bình 9,45 °C), "
     "2,47 °C ở tầng 24 giờ là mức tương đối tốt và đã tốt hơn cả hai đường cơ sở."],
    ["Ba kiến trúc khác nhau bao nhiêu?",
     "Chỉ 1,8% MAE tổng thể (1,708 so với 1,738 °C) — trên chuỗi 144 bước, LSTM đơn giản đã gần bằng Transformer."],
    ["Transformer có tốt hơn không?",
     "Không về MAE tổng thể, có về MAE@24 (0,977 so với 1,164 °C) và về tốc độ (1,10 so với 63,83 ms)."],
    ["Mô hình có bị overfit không?",
     "Có ở lần chạy 30 epoch — đó là lý do kết quả chính em trình bày là lần 15 epoch cho phần so sánh kiến trúc, "
     "và em ghi rõ hạn chế này ở phần 8."],
    ["Nếu thêm 1 biến nữa thì sao?",
     "Có thể, nhưng phải kiểm tra rò rỉ — với Tpot tương quan 0,997 với T, việc ablation là bắt buộc."],
    ["Đã thử mô hình nào khác chưa?",
     "Chưa — khuôn khổ đề giới hạn ở 3 kiến trúc; hướng mở rộng tự nhiên là GRU và biến thể encoder-decoder đa tầng."],
    ["File kết quả ở đâu?",
     "results/final_metrics.json (chỉ số chính), results/compare_architectures.csv (3 kiến trúc), "
     "results/latency.csv (độ trễ), results/sweep_results.csv (16 cấu hình)."],
    ["Có thể tái lập kết quả không?",
     "Có: seed 42, cấu hình trong YAML, mọi số liệu sinh tự động bằng script, có 25 unit test."],
])

doc.add_heading("PHỤ LỤC D — Checklist 5 phút trước khi lên trình bày", level=1)
for item in [
    "Mở sẵn results/report_project.html, bấm F11 (full màn hình). Kiểm tra menu 1–9 bấm được.",
    "Mở sẵn tab Explorer ở thư mục results/ để giảng viên hỏi con số nào là mở ngay.",
    "In Phụ lục A (bảng số liệu) — đưa giảng viên xem khi hỏi.",
    "Đọc lại Phụ lục B (từ vựng) một lần — tránh vấp từ chuyên môn.",
    "Tắt thông báo, sạc máy, không để máy ngủ.",
    "Nhớ 3 câu: (1) đã vượt cả 2 đường cơ sở, (2) chưa đạt 4 ngưỡng tuyệt đối, (3) lần 30 epoch bị quá khớp.",
    "Không đọc slide. Nhìn giảng viên, tay chỉ vào bảng.",
    "Không nói quá 3 con số khi giải thích một bảng.",
]:
    bullet(item)

doc.add_paragraph()
callout(
    "Nếu bị hỏi câu không trả lời được",
    [
        "“Em chưa kiểm chứng điểm đó, nên em không dám khẳng định. "
        "Theo cách em hiểu thì …” — rồi dừng lại, đừng đoán bừa.",
        "Ghi nhận lại rồi hứa gửi kết quả sau. Giảng viên đánh giá cao sự trung thực hơn sự bịa.",
    ],
    fill="FFF4E5",
)

try:
    doc.save(OUT)
except PermissionError:
    # File đang được Word mở khóa — ghi sang tên phụ rồi thông báo cho người dùng đóng Word.
    alt = OUT.with_name(OUT.stem + "_MOI.docx")
    doc.save(alt)
    print(f"[!] '{OUT.name}' đang bị Word khóa. Đã ghi bản mới tại: {alt}")
    print(f"    Đóng Word (không lưu) rồi chạy lại lệnh này để ghi đè bản gốc.")
    raise SystemExit(0)
print(f"Đã ghi {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")