"""TokenPack tez savunma sunumu ureticisi.

Kullanim:
    python thesis/build_presentation.py

Cikti: presentation/TokenPack_Sunum.pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation" / "TokenPack_Sunum.pptx"

NAVY = RGBColor(0x0F, 0x2A, 0x44)
NAVY_SOFT = RGBColor(0x1B, 0x3E, 0x60)
TEAL = RGBColor(0x0E, 0x7C, 0x86)
AMBER = RGBColor(0xC2, 0x7C, 0x0E)
GRAY = RGBColor(0x5B, 0x67, 0x73)
LIGHT = RGBColor(0xF2, 0xF6, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ROW_ALT = RGBColor(0xEC, 0xF2, 0xF8)

FONT = "Segoe UI"
W = Inches(13.333)
H = Inches(7.5)

prs = Presentation()
prs.slide_width = W
prs.slide_height = H
BLANK = prs.slide_layouts[6]


def add_rect(slide, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE):
    shp = slide.shapes.add_shape(shape, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_text(slide, x, y, w, h, text, *, size=18, color=NAVY, bold=False,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False,
             spacing=1.0, font=FONT):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        paragraph = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        paragraph.alignment = align
        paragraph.line_spacing = spacing
        run = paragraph.add_run()
        run.text = line
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return box


def content_slide(title, kicker=None):
    slide = prs.slides.add_slide(BLANK)
    add_rect(slide, 0, 0, W, Inches(1.15), NAVY)
    add_rect(slide, 0, Inches(1.15), W, Inches(0.06), TEAL)
    add_text(slide, Inches(0.62), Inches(0.24), Inches(11.6), Inches(0.72),
             title, size=28, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    if kicker:
        add_text(slide, Inches(0.62), Inches(0.78), Inches(11.6), Inches(0.3),
                 kicker, size=12, color=RGBColor(0xB8, 0xCC, 0xDD))
    add_text(slide, Inches(0.62), Inches(7.02), Inches(11), Inches(0.3),
             "TokenPack · Lisans Bitirme Tezi · 2026", size=9, color=GRAY)
    add_text(slide, Inches(12.1), Inches(7.02), Inches(0.7), Inches(0.3),
             f"{len(prs.slides)}", size=9, color=GRAY, align=PP_ALIGN.RIGHT)
    return slide


def bullets(slide, items, *, x=Inches(0.75), y=Inches(1.55), w=Inches(11.9),
            h=Inches(5.2), size=18, gap=10):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_top = 0
    first = True
    for item in items:
        level = 0
        if isinstance(item, tuple):
            item, level = item
        paragraph = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        paragraph.level = level
        paragraph.space_after = Pt(gap if level == 0 else 4)
        paragraph.line_spacing = 1.08
        indent_emu = int(Inches(0.34 + 0.3 * level))
        p_pr = paragraph._p.get_or_add_pPr()
        p_pr.set("marL", str(indent_emu))
        p_pr.set("indent", str(-indent_emu))
        marker = "▸  " if level == 0 else "–  "
        run = paragraph.add_run()
        run.text = marker + item
        run.font.name = FONT
        run.font.size = Pt(size - 2 if level else size)
        run.font.color.rgb = NAVY if level == 0 else GRAY
        run.font.bold = level == 0
    return box


def add_table(slide, data, *, x=Inches(0.8), y=Inches(1.65), w=Inches(11.7),
              col_widths=None, header_size=12, body_size=12, row_h=Inches(0.36),
              highlight_rows=(), align_right_from=1):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, x, y, w, row_h * rows)
    table = shape.table
    if col_widths:
        total = sum(col_widths)
        for idx, cw in enumerate(col_widths):
            table.columns[idx].width = Emu(int(w * cw / total))
    for r in range(rows):
        table.rows[r].height = row_h
        for c in range(cols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = NAVY_SOFT
            elif r in highlight_rows:
                cell.fill.fore_color.rgb = RGBColor(0xDD, 0xEF, 0xF1)
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else ROW_ALT
            tf = cell.text_frame
            tf.word_wrap = True
            paragraph = tf.paragraphs[0]
            paragraph.alignment = (
                PP_ALIGN.LEFT if c < align_right_from else PP_ALIGN.CENTER
            )
            run = paragraph.add_run()
            run.text = str(data[r][c])
            run.font.name = FONT
            run.font.size = Pt(header_size if r == 0 else body_size)
            run.font.bold = r == 0 or r in highlight_rows
            run.font.color.rgb = WHITE if r == 0 else NAVY
    return table


def stat_row(slide, stats, *, y=Inches(5.55), x=Inches(0.8), w=Inches(11.7)):
    count = len(stats)
    gap = Inches(0.18)
    card_w = Emu(int((w - gap * (count - 1)) / count))
    for idx, (value, label, color) in enumerate(stats):
        cx = Emu(int(x + idx * (card_w + gap)))
        add_rect(slide, cx, y, card_w, Inches(1.15), LIGHT)
        add_rect(slide, cx, y, Inches(0.07), Inches(1.15), color)
        add_text(slide, Emu(cx + Inches(0.22)), Emu(y + Inches(0.14)),
                 Emu(card_w - Inches(0.4)), Inches(0.5), value, size=26,
                 color=color, bold=True)
        add_text(slide, Emu(cx + Inches(0.22)), Emu(y + Inches(0.66)),
                 Emu(card_w - Inches(0.4)), Inches(0.4), label, size=11, color=GRAY)


# ---------------------------------------------------------------- 1. Kapak
slide = prs.slides.add_slide(BLANK)
add_rect(slide, 0, 0, W, H, NAVY)
add_rect(slide, 0, 0, Inches(0.22), H, TEAL)
add_rect(slide, Inches(8.9), Inches(1.2), Inches(3.9), Inches(3.9),
         NAVY_SOFT, MSO_SHAPE.OVAL)
add_text(slide, Inches(0.9), Inches(0.85), Inches(8.0), Inches(0.4),
         "T.C. MANİSA CELAL BAYAR ÜNİVERSİTESİ", size=12,
         color=RGBColor(0x9F, 0xB8, 0xCE), bold=True)
add_text(slide, Inches(0.9), Inches(1.22), Inches(8.0), Inches(0.35),
         "Hasan Ferdi Turgutlu Teknoloji Fakültesi · Yazılım Mühendisliği",
         size=12, color=RGBColor(0x9F, 0xB8, 0xCE))
add_text(slide, Inches(0.9), Inches(2.05), Inches(8.3), Inches(1.9),
         "TokenPack", size=64, color=WHITE, bold=True)
add_text(slide, Inches(0.9), Inches(3.15), Inches(8.3), Inches(1.3),
         "0/1 Sırt Çantası Problemi ile\nLLM Bağlam Penceresi Seçimi",
         size=27, color=RGBColor(0xBF, 0xE3, 0xE7), spacing=1.12)
add_rect(slide, Inches(0.9), Inches(4.75), Inches(2.2), Inches(0.05), TEAL)
add_text(slide, Inches(0.9), Inches(5.0), Inches(4.4), Inches(0.9),
         "Metehan KIZILCIK\n232803055", size=16, color=WHITE, bold=True)
add_text(slide, Inches(5.6), Inches(5.0), Inches(4.4), Inches(0.9),
         "Danışman\nErsin ASLAN", size=16, color=WHITE, bold=True)
add_text(slide, Inches(0.9), Inches(6.35), Inches(6.0), Inches(0.4),
         "Manisa · 2026", size=13, color=RGBColor(0x9F, 0xB8, 0xCE))
add_text(slide, Inches(9.4), Inches(2.7), Inches(3.0), Inches(1.2),
         "LİSANS\nBİTİRME TEZİ", size=20, color=WHITE, bold=True,
         align=PP_ALIGN.CENTER, spacing=1.2)

# ---------------------------------------------------------------- 2. Gündem
slide = content_slide("Gündem", "Sunum akışı")
agenda = [
    ("Problem", "Sınırlı bağlam penceresi ve bağlam maliyeti"),
    ("Kuramsal çerçeve", "0/1 sırt çantası soyutlaması"),
    ("Algoritmalar", "Kesin ve sezgisel yöntemler"),
    ("TokenPack", "İşlem hattı ve profil tasarımı"),
    ("Değerlendirme", "QASPER ve LongBench-v2"),
    ("Ana bulgu", "Verimlilik + parity"),
    ("Sınırlar", "İddia sınırı ve geçerlilik tehditleri"),
]
card_w, card_h, gap_y = Inches(5.7), Inches(1.0), Inches(0.16)
for idx, (head, desc) in enumerate(agenda):
    col, row = divmod(idx, 4)
    x = Inches(0.8) + col * (card_w + Inches(0.3))
    y = Inches(1.55) + row * (card_h + gap_y)
    add_rect(slide, x, y, card_w, card_h, LIGHT)
    add_rect(slide, x, y, Inches(0.07), card_h, TEAL)
    add_text(slide, x + Inches(0.25), y + Inches(0.24), Inches(0.55), Inches(0.5),
             f"{idx + 1:02d}", size=20, color=TEAL, bold=True)
    add_text(slide, x + Inches(0.95), y + Inches(0.15), Inches(4.5), Inches(0.32),
             head, size=15, color=NAVY, bold=True)
    add_text(slide, x + Inches(0.95), y + Inches(0.52), Inches(4.5), Inches(0.4),
             desc, size=12, color=GRAY)

# ---------------------------------------------------------------- 3. Problem
slide = content_slide("Problem", "Neden bağlam seçimi bir optimizasyon problemidir?")
bullets(slide, [
    "Uzun belgeler modelin bağlam penceresini aşar; tüm içeriği vermek maliyetli ve gürültülüdür.",
    "Sabit top-k seçimi parça uzunluğunu yok sayar; bütçeyi verimsiz kullanır.",
    "Yalnızca en kısa parçaları seçmek ise anlamlı kanıtları kaçırır.",
    "Amaç: token kapasitesi altında sorguya en çok katkı sağlayan parçaları seçmek.",
    "Bu, kapasite kısıtlı bir seçim problemidir — klasik 0/1 sırt çantası.",
], size=19, gap=14)
add_rect(slide, Inches(0.8), Inches(5.5), Inches(11.7), Inches(1.15), LIGHT)
add_text(slide, Inches(1.1), Inches(5.7), Inches(11.1), Inches(0.8),
         "Temel soru: \"Pencere ne kadar büyük olmalı?\" değil, \"Pencere hangi bilgiyle doldurulmalı?\"",
         size=17, color=TEAL, bold=True, italic=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 4. Knapsack
slide = content_slide("0/1 Sırt Çantası Soyutlaması", "Klasik problem → LLM bağlam seçimi")
add_rect(slide, Inches(0.8), Inches(1.6), Inches(5.5), Inches(2.5), LIGHT)
add_text(slide, Inches(1.1), Inches(1.78), Inches(5.0), Inches(0.4),
         "Matematiksel formülasyon", size=13, color=TEAL, bold=True)
add_text(slide, Inches(1.1), Inches(2.2), Inches(5.0), Inches(1.7),
         "max  Σ vᵢ xᵢ\nkısıt:  Σ wᵢ xᵢ ≤ C\nxᵢ ∈ {0, 1}",
         size=21, color=NAVY, bold=True, spacing=1.35)
add_text(slide, Inches(6.8), Inches(1.6), Inches(5.7), Inches(0.4),
         "Birebir eşleme", size=13, color=TEAL, bold=True)
mapping = [
    ["Sırt çantası", "LLM bağlam seçimi"],
    ["Nesne", "Belge parçası (chunk)"],
    ["Ağırlık wᵢ", "Parçanın token sayısı"],
    ["Değer vᵢ", "Sorguya göre kanıt skoru"],
    ["Kapasite C", "Kullanılabilir bağlam bütçesi"],
]
add_table(slide, mapping, x=Inches(6.8), y=Inches(2.05), w=Inches(5.7),
          col_widths=[1, 1.35], header_size=12, body_size=12, row_h=Inches(0.42))
add_text(slide, Inches(0.8), Inches(4.5), Inches(11.7), Inches(1.3),
         "Kesirli sırt çantasından farkı: parçalar bölünemez. Bu yüzden değer yoğunluğuna göre sıralamak\n"
         "her zaman optimumu garanti etmez — ama pratikte çok yakın kalır.",
         size=16, color=GRAY, spacing=1.3)
add_rect(slide, Inches(0.8), Inches(5.95), Inches(11.7), Inches(0.85), LIGHT)
add_rect(slide, Inches(0.8), Inches(5.95), Inches(0.07), Inches(0.85), TEAL)
add_text(slide, Inches(1.15), Inches(6.1), Inches(11.1), Inches(0.55),
         "Bu eşleme, bağlam seçimini ölçülebilir ve karşılaştırılabilir bir optimizasyon problemine dönüştürür.",
         size=15, color=TEAL, bold=True, italic=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 5. Algoritmalar
slide = content_slide("Karşılaştırılan Algoritmalar", "Aynı örnekler üzerinde eşleşmiş değerlendirme")
algo = [
    ["Algoritma", "Temel fikir", "Karmaşıklık", "Rol"],
    ["DP exact", "Durum uzayıyla optimum", "O(nC)", "Kesin baseline"],
    ["Greedy density", "vᵢ / wᵢ sırası", "O(n log n)", "Güçlü pratik sezgisel"],
    ["Greedy value", "Yalnızca vᵢ sırası", "O(n log n)", "Zayıf baseline"],
    ["Greedy lightest", "Küçük wᵢ önceliği", "O(n log n)", "Token minimizasyonu"],
    ["Random feasible", "Rastgele uygulanabilir", "O(n)", "Alt sınır baseline"],
    ["Simulated annealing", "Komşu çözüm keşfi", "Örneklemeye bağlı", "Meta-sezgisel"],
    ["Budget-top-k", "Skor sırasına göre doldur", "O(n log n)", "Üretim seçicisi"],
]
add_table(slide, algo, col_widths=[2.0, 3.0, 1.7, 2.6], highlight_rows=(7,),
          header_size=13, body_size=12, row_h=Inches(0.5))
add_rect(slide, Inches(0.8), Inches(5.95), Inches(11.7), Inches(0.85), LIGHT)
add_rect(slide, Inches(0.8), Inches(5.95), Inches(0.07), Inches(0.85), TEAL)
add_text(slide, Inches(1.15), Inches(6.1), Inches(11.1), Inches(0.55),
         "Üretim yolu budget-top-k; knapsack ise analitik çerçeve ve güçlü bir alternatif olarak konumlanıyor.",
         size=14, color=NAVY, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 6. Sentetik
slide = content_slide("Sentetik Sonuç: N = 1000", "100 eşleşmiş koşu")
syn = [
    ["Algoritma", "Ort. değer", "Süre (ms)", "Sapma (%)", "Hızlanma"],
    ["DP exact", "111281,2", "56,644", "0,00", "—"],
    ["Greedy density", "111252,4", "0,209", "0,03", "271,3×"],
    ["Simulated annealing", "111252,4", "3,784", "0,03", "15,0×"],
    ["Greedy lightest", "95924,7", "0,150", "13,84", "376,4×"],
    ["Greedy value", "40785,1", "0,147", "63,30", "386,4×"],
    ["Random feasible", "20897,2", "0,173", "81,20", "326,8×"],
]
add_table(slide, syn, y=Inches(1.5), col_widths=[2.6, 1.8, 1.6, 1.6, 1.6],
          highlight_rows=(1, 2), header_size=12, body_size=12, row_h=Inches(0.44))
add_text(slide, Inches(0.8), Inches(4.65), Inches(11.7), Inches(1.6),
         "DP optimumu garanti eder ama en yavaş yöntemdir. Değer yoğunluklu açgözlü seçim\n"
         "271 kat hızlanırken ortalama sapması yalnızca %0,03'tür.",
         size=16, color=GRAY, spacing=1.3)
stat_row(slide, [
    ("271×", "DP'ye göre hızlanma", TEAL),
    ("%0,03", "Ortalama sapma", TEAL),
    ("%63,3", "Değer açgözlü sapma", AMBER),
], y=Inches(5.75))

# ---------------------------------------------------------------- 7. DP scaling
slide = content_slide("DP Ölçeklenmesi ve Timeout", "O(nC) karmaşıklığının pratik sınırı")
dp = [
    ["N", "Kapasite", "nC durum sayısı", "Timeout oranı"],
    ["100", "500", "50.000", "0,00"],
    ["500", "750", "375.000", "0,00"],
    ["1000", "1000", "1.000.000", "0,00"],
    ["5000", "1500", "7.500.000", "1,00"],
    ["10000", "2000", "20.000.000", "1,00"],
]
add_table(slide, dp, y=Inches(1.55), col_widths=[1.2, 1.4, 2.2, 1.6],
          highlight_rows=(4, 5), header_size=13, body_size=13, row_h=Inches(0.46))
add_text(slide, Inches(0.8), Inches(4.85), Inches(11.7), Inches(1.8),
         "1.000.000 durum sayısına kadar kesin çözüm mümkün; 7.500.000 ve üzerinde timeout.\n"
         "Tasarım sonucu: önce gömme ile aday havuzunu küçült, sonra seçimi bu havuzda çalıştır.",
         size=16, color=GRAY, spacing=1.3)

# ---------------------------------------------------------------- 8. Pipeline
slide = content_slide("TokenPack İşlem Hattı", "Belgeden kanıt yoğun bağlama")
steps = [
    ("1", "Girdi", "Metin, PDF, Office, veri ve kod dosyaları"),
    ("2", "Parçalama", "Yapı farkındalıklı anlamsal parçalama"),
    ("3", "Gömme", "all-MiniLM-L6-v2 vektör uzayı"),
    ("4", "Skorlama", "Evidence-hybrid değer skoru"),
    ("5", "Seçim", "Bütçe denetimli knapsack / top-k"),
    ("6", "Render", "Kaynak veya skor sırasıyla bağlam"),
    ("7", "Sıkıştırma", "İsteğe bağlı LLMLingua aşaması"),
]
for idx, (num, head, desc) in enumerate(steps):
    col = idx % 4
    row = idx // 4
    x = Inches(0.8 + col * 3.05)
    y = Inches(1.7 + row * 2.3)
    add_rect(slide, x, y, Inches(2.8), Inches(1.9), LIGHT)
    add_rect(slide, x, y, Inches(2.8), Inches(0.08), TEAL)
    add_text(slide, x + Inches(0.22), y + Inches(0.2), Inches(0.5), Inches(0.4),
             num, size=20, color=TEAL, bold=True)
    add_text(slide, x + Inches(0.22), y + Inches(0.62), Inches(2.4), Inches(0.35),
             head, size=15, color=NAVY, bold=True)
    add_text(slide, x + Inches(0.22), y + Inches(1.02), Inches(2.4), Inches(0.8),
             desc, size=11, color=GRAY, spacing=1.15)
add_rect(slide, Inches(0.8), Inches(6.2), Inches(11.7), Inches(0.75), NAVY)
add_text(slide, Inches(1.05), Inches(6.32), Inches(11.2), Inches(0.5),
         "Seçim öncelikli yaklaşım: önce doğru parçaları seç, gerekirse sonra sıkıştır.",
         size=14, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 9. Chunking
slide = content_slide("Parçalama Ablasyonu", "Çözücü ve skor sabit, yalnızca parçalayıcı değişti")
chunk = [
    ["Parçalayıcı", "Bütçe", "Parça", "Terim recall", "Tam kanıt"],
    ["semantic-threshold", "%1", "1332", "0,798", "0,583"],
    ["structure-aware", "%1", "639", "0,979", "0,958"],
    ["semantic-threshold", "%3", "1332", "0,854", "0,625"],
    ["structure-aware", "%3", "639", "1,000", "1,000"],
    ["semantic-threshold", "%5", "1332", "0,894", "0,750"],
    ["structure-aware", "%5", "639", "1,000", "1,000"],
]
add_table(slide, chunk, y=Inches(1.55), col_widths=[2.6, 1.1, 1.1, 1.6, 1.5],
          highlight_rows=(2, 4, 6), header_size=12, body_size=12, row_h=Inches(0.44))
add_text(slide, Inches(0.8), Inches(5.3), Inches(11.7), Inches(1.5),
         "%1 bütçede structure-aware 0,979 recall ve 0,958 tam kanıt oranına ulaşırken\n"
         "semantic-threshold 0,798 / 0,583 düzeyinde kalıyor. Parçalama, seçiciden bağımsız olarak belirleyici.",
         size=16, color=GRAY, spacing=1.3)

# ---------------------------------------------------------------- 10. Value fn
slide = content_slide("Değer Fonksiyonu Ablasyonu", "Aynı knapsack çözücü, farklı skorlar")
val = [
    ["Skor", "Bütçe", "Terim recall", "Tam kanıt"],
    ["cosine", "%1", "0,410", "0,083"],
    ["hybrid", "%1", "0,588", "0,333"],
    ["evidence-hybrid", "%1", "0,979", "0,958"],
    ["knapsack-aware", "%1", "0,826", "0,708"],
    ["evidence-hybrid", "%3", "1,000", "1,000"],
    ["knapsack-aware", "%3", "1,000", "1,000"],
]
add_table(slide, val, y=Inches(1.55), col_widths=[2.4, 1.1, 1.8, 1.6],
          highlight_rows=(3, 5), header_size=12, body_size=12, row_h=Inches(0.44))
add_rect(slide, Inches(0.8), Inches(5.05), Inches(11.7), Inches(1.4), LIGHT)
add_text(slide, Inches(1.1), Inches(5.22), Inches(11.1), Inches(1.05),
         "\"Daha iyi çözücü\" ile \"daha iyi değer modeli\" ayrı şeylerdir.\n"
         "Aynı çözücü altında cosine %1 bütçede 0,410 recall'da kalırken evidence-hybrid 0,979'a çıkıyor.",
         size=16, color=NAVY, bold=True, spacing=1.3)

# ---------------------------------------------------------------- 11. QASPER selector
slide = content_slide("QASPER Seçici Sonuçları", "861 soru · 276 makale · sabit parçalama ve skor")
qas = [
    ["Seçici", "Bütçe", "Kanıt recall", "Tam kanıt"],
    ["budget-top-k", "%20", "0,771", "0,525"],
    ["knapsack", "%20", "0,750", "0,476"],
    ["Prod-RAG", "%20", "0,758", "0,515"],
    ["budget-top-k", "%50", "0,936", "0,865"],
    ["knapsack", "%50", "0,936", "0,856"],
    ["Prod-RAG", "%50", "0,931", "0,852"],
]
add_table(slide, qas, y=Inches(1.55), col_widths=[2.2, 1.1, 1.8, 1.6],
          highlight_rows=(1, 4), header_size=12, body_size=12, row_h=Inches(0.44))
add_text(slide, Inches(0.8), Inches(5.3), Inches(11.7), Inches(1.5),
         "Knapsack için temiz bir üstünlük yok. Mevcut değer fonksiyonu altında budget-top-k,\n"
         "en yüksek veya en yükseklerden biri. Knapsack rekabetçi ama evrensel üstün değil.",
         size=16, color=GRAY, spacing=1.3)

# ---------------------------------------------------------------- 12. Compression
slide = content_slide("Seçim mi, Sıkıştırma mı?", "QASPER sıkıştırma karşılaştırması · 200 soru / 77 makale")
comp = [
    ["Yöntem", "Tasarruf", "Kanıt kapsamı", "Coverage ≥ 0,80"],
    ["Only LLMLingua-2-0.50", "%50,6", "0,713", "0,120"],
    ["Only TokenPack", "%51,1", "0,934", "0,870"],
    ["TP + LLMLingua-2-0.50", "%75,9", "0,632", "0,035"],
    ["TP + LLMLingua-2-0.75", "%63,5", "0,792", "0,635"],
    ["TP + LLMLingua-2-0.85", "%58,4", "0,851", "0,800"],
]
add_table(slide, comp, y=Inches(1.55), col_widths=[3.2, 1.4, 1.8, 1.9],
          highlight_rows=(2,), header_size=12, body_size=12, row_h=Inches(0.44))
add_text(slide, Inches(0.8), Inches(5.3), Inches(11.7), Inches(1.5),
         "Yaklaşık aynı tasarrufta (%51,1 ve %50,6) TokenPack 0,934 kanıt kapsamı sağlarken\n"
         "LLMLingua-2 0,713'te kalıyor. Sıkıştırma gereksiz değil; seçimle tamamlayıcı.",
         size=16, color=GRAY, spacing=1.3)

# ---------------------------------------------------------------- 13. 180-case
slide = content_slide("LongBench-v2 180-case Ana Sonuç", "Tezin birincil uçtan uca kanıtı")
lb = [
    ["Yöntem", "Doğru", "Doğruluk (%95 GA)", "Context token", "Tasarruf"],
    ["full-context", "74/180", "%41,11", "43.727", "%0,00"],
    ["production-rag-50", "60/180", "%33,33", "24.565", "%43,82"],
    ["tokenpack-50", "72/180", "%40,00", "24.334", "%44,35"],
]
add_table(slide, lb, y=Inches(1.5), col_widths=[2.5, 1.2, 2.1, 1.7, 1.4],
          highlight_rows=(3,), header_size=13, body_size=13, row_h=Inches(0.56))
add_text(slide, Inches(0.8), Inches(4.0), Inches(11.7), Inches(1.2),
         "TokenPack, tam bağlama nokta tahmininde çok yakın kalırken context token'larında %44,35,\n"
         "prompt token'larında %42,59 tasarruf sağlıyor.",
         size=16, color=GRAY, spacing=1.3)
stat_row(slide, [
    ("72/180", "TokenPack doğru", TEAL),
    ("74/180", "Tam bağlam doğru", NAVY),
    ("60/180", "Production RAG", AMBER),
    ("%44,35", "Context tasarrufu", TEAL),
], y=Inches(5.35))

# ---------------------------------------------------------------- 14. Paired
slide = content_slide("Eşleşmiş Karşılaştırmalar", "McNemar exact testi + Holm düzeltmesi")
pair = [
    ["Karşılaştırma", "Birinci", "İkinci", "Fark (pp)", "McNemar p", "Holm p"],
    ["TP vs full-context", "18", "20", "−1,11", "0,8714", "0,8714"],
    ["RAG vs full-context", "12", "26", "−7,78", "0,0336", "0,0869"],
    ["TP vs production-RAG", "19", "7", "+6,67", "0,0290", "0,0869"],
]
add_table(slide, pair, y=Inches(1.55), col_widths=[2.7, 1.2, 1.2, 1.3, 1.4, 1.3],
          highlight_rows=(3,), header_size=12, body_size=12, row_h=Inches(0.5))
add_rect(slide, Inches(0.8), Inches(3.95), Inches(11.7), Inches(2.15), LIGHT)
add_text(slide, Inches(1.1), Inches(4.12), Inches(11.1), Inches(0.45),
         "Nasıl okunmalı?", size=15, color=TEAL, bold=True)
bullets(slide, [
    "TP vs RAG: +6,67 pp, düzeltmesiz p=0,029 → Holm sonrası p=0,0869. Umut verici, doğrulayıcı değil.",
    "TP vs full: −1,11 pp, p=0,8714. Pratik olarak küçük; ama eşdeğerlik/non-inferiority kanıtı değil.",
    "Non-inferiority marjı önceden tanımlanmadığı için bu iddia kurulmuyor.",
], x=Inches(1.1), y=Inches(4.62), w=Inches(11.1), h=Inches(1.35), size=15, gap=8)

# ---------------------------------------------------------------- 15. Other results
slide = content_slide("Destekleyici ve Negatif Sonuçlar", "83-case pilot · 36-case XGB")
add_text(slide, Inches(0.8), Inches(1.45), Inches(5.6), Inches(0.4),
         "83-case pilot (exploratory)", size=14, color=TEAL, bold=True)
p83 = [
    ["Yöntem", "Doğru"],
    ["Full context", "32/83"],
    ["Prod-RAG-50", "34/83"],
    ["TP-HG-50", "37/83"],
    ["LLL-0.50", "30/83"],
]
add_table(slide, p83, x=Inches(0.8), y=Inches(1.9), w=Inches(5.4),
          col_widths=[2.4, 1.0], highlight_rows=(3,), header_size=12,
          body_size=12, row_h=Inches(0.44))
add_text(slide, Inches(6.9), Inches(1.45), Inches(5.6), Inches(0.4),
         "36-case XGB (negatif)", size=14, color=AMBER, bold=True)
xgb = [
    ["Kol", "Yöntem", "Doğru"],
    ["A", "Full context", "20/36"],
    ["B", "RRF control", "18/36"],
    ["C", "Frozen XGB", "18/36"],
]
add_table(slide, xgb, x=Inches(6.9), y=Inches(1.9), w=Inches(5.4),
          col_widths=[0.7, 2.2, 1.0], header_size=12, body_size=12, row_h=Inches(0.44))
add_text(slide, Inches(0.8), Inches(4.55), Inches(11.7), Inches(1.4),
         "83-case pilotta TokenPack en yüksek doğrulukta ama örneklem küçük (±0,11) → hipotez üretici.\n"
         "36-case deneyde B ve C arasında sıfır discordant outcome var → XGB cevap düzeyinde avantaj sağlamıyor,\n"
         "bu yüzden varsayılan yapılmadı.",
         size=15, color=GRAY, spacing=1.35)
add_rect(slide, Inches(0.8), Inches(5.95), Inches(11.7), Inches(0.85), LIGHT)
add_rect(slide, Inches(0.8), Inches(5.95), Inches(0.07), Inches(0.85), AMBER)
add_text(slide, Inches(1.15), Inches(6.1), Inches(11.1), Inches(0.55),
         "Negatif sonuç da bir bulgudur: daha karmaşık seçici, cevap düzeyinde ölçülebilir avantaj üretmedi.",
         size=14, color=NAVY, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 16. Engineering
slide = content_slide("Mühendislik Katkıları", "Artefaktı üretime yaklaştıran kararlar")
add_text(slide, Inches(0.8), Inches(1.45), Inches(5.6), Inches(0.4),
         "İki açık profil", size=14, color=TEAL, bold=True)
prof = [
    ["Parametre", "production", "paper-180"],
    ["Chunk hedefi", "250", "650"],
    ["Aday havuzu", "250", "300"],
    ["Bağlam sırası", "source", "score"],
    ["Kullanım", "Günlük", "180-case"],
]
add_table(slide, prof, x=Inches(0.8), y=Inches(1.9), w=Inches(5.4),
          col_widths=[1.5, 1.1, 1.2], header_size=11, body_size=11, row_h=Inches(0.42))
bullets(slide, [
    "Varsayılanlar sessizce değiştirilmedi; profiller açıkça tanımlandı.",
    "MCP çıktı yolu workspace dışına taşmıyor; kök için .tokenpack/out/ kullanılıyor.",
    "MCP cevabı kompakt: yol + metrik; tam metin read_packed_context ile dilimleniyor.",
    "rendered_context_tokens ve estimated_prompt_tokens metadata'da raporlanıyor.",
    "Tam test suite: 260 passed.",
], x=Inches(6.9), y=Inches(1.9), w=Inches(5.6), h=Inches(4.0), size=14, gap=10)
add_rect(slide, Inches(0.8), Inches(5.95), Inches(11.7), Inches(0.85), LIGHT)
add_rect(slide, Inches(0.8), Inches(5.95), Inches(0.07), Inches(0.85), TEAL)
add_text(slide, Inches(1.15), Inches(6.1), Inches(11.1), Inches(0.55),
         "Araştırma sonuçları ile üretim varsayılanları açıkça ayrıldı; aynı sayıların farklı konfigürasyonlardan gelmesi engellendi.",
         size=14, color=NAVY, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 17. Claim boundary
slide = content_slide("İddia Sınırı", "Ne iddia ediyoruz, ne iddia etmiyoruz?")
add_rect(slide, Inches(0.8), Inches(1.5), Inches(5.7), Inches(4.9), RGBColor(0xE6, 0xF4, 0xF1))
add_text(slide, Inches(1.1), Inches(1.68), Inches(5.1), Inches(0.45),
         "✓  İddia ediyoruz", size=16, color=RGBColor(0x0B, 0x6B, 0x5A), bold=True)
bullets(slide, [
    "Knapsack, bütçe kısıtlı bağlam seçimi için doğru soyutlamadır.",
    "TokenPack, 180-case örneklemde tam bağlama yakın doğruluk korurken context maliyetini ~%44 azaltır.",
    "Seçim öncelikli yaklaşım, eşleşmiş tasarrufta LLMLingua-2'den daha yüksek sözlüksel kanıt koruması sağlar.",
    "Çözücü kalitesi ile değer fonksiyonu kalitesi ayrı değerlendirilmelidir.",
], x=Inches(1.1), y=Inches(2.15), w=Inches(5.1), h=Inches(4.0), size=13, gap=10)
add_rect(slide, Inches(6.85), Inches(1.5), Inches(5.7), Inches(4.9), RGBColor(0xFB, 0xEE, 0xE2))
add_text(slide, Inches(7.15), Inches(1.68), Inches(5.1), Inches(0.45),
         "✗  İddia etmiyoruz", size=16, color=AMBER, bold=True)
bullets(slide, [
    "LongBench-v2'nin tamamında (503 soru) performans.",
    "Full-context veya RAG'a karşı istatistiksel üstünlük.",
    "XGB, knapsack veya LLMLingua'nın varsayılan olarak daha iyi olduğunu.",
    "Uçtan uca gecikme avantajı.",
    "İnsan değerlendirmesiyle doğrulanmış cevap kalitesi.",
], x=Inches(7.15), y=Inches(2.15), w=Inches(5.1), h=Inches(4.0), size=13, gap=10)

# ---------------------------------------------------------------- 18. Threats
slide = content_slide("Geçerlilik Tehditleri", "Sonuçların okunma sınırları")
bullets(slide, [
    ("İç geçerlilik: deneyler arasında model, prompt ve bütçe tanımları değişebilir; 180-case konfigürasyonu task_report.json'da kayıtlı.", 0),
    ("Dış geçerlilik: 180-case örneklem 8k–100k token ve official short/medium ile sınırlı; official long dışlandı.", 0),
    ("Yapı geçerliliği: QASPER lexical coverage, anlamsal kanıt korumasının tam karşılığı değil.", 0),
    ("Sonuç geçerliliği: 83-case ve 36-case hipotez üretici; 180-case tek çalıştırma ve tek model ailesi.", 0),
    ("Alt grup analizleri küçük ve descriptive; doğrulayıcı değil.", 0),
], size=17, gap=14)
add_rect(slide, Inches(0.8), Inches(5.6), Inches(11.7), Inches(1.0), LIGHT)
add_text(slide, Inches(1.1), Inches(5.75), Inches(11.1), Inches(0.7),
         "Belirsizliği açıkça raporlamak, küçük örneklemde aşırı iddia üretmekten daha savunulabilirdir.",
         size=15, color=TEAL, bold=True, italic=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 19. Conclusion
slide = content_slide("Sonuç", "Verimlilik + parity")
bullets(slide, [
    "Knapsack, klasik algoritma analizi ile LLM bağlam seçimi arasında çalışan bir köprü.",
    "DP optimum verir ama O(nC) nedeniyle büyük durum uzaylarında pratik değil.",
    "Değer yoğunluklu açgözlü seçim 271× hızlı ve optimuma %0,03 yakın.",
    "Parçalama ve değer fonksiyonu, çözücü seçiminden bağımsız olarak sonucu belirliyor.",
    "180-case: TokenPack 72/180, tam bağlam 74/180, RAG 60/180; %44,35 context tasarrufu.",
    "Nihai iddia: tam bağlama yakın doğruluk, belirgin maliyet azaltımı.",
], size=17, gap=11)
add_rect(slide, Inches(0.8), Inches(5.9), Inches(11.7), Inches(0.95), NAVY)
add_text(slide, Inches(1.15), Inches(6.05), Inches(11.1), Inches(0.65),
         "Verimlilik + parity: aynı doğruluk bandında yaklaşık yarı yarıya bağlam maliyeti.",
         size=16, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 20. Future
slide = content_slide("Gelecek Çalışmalar", "Bu tezin açtığı sorular")
bullets(slide, [
    "Daha büyük ve çok modelli LongBench-v2 örneklemiyle 180-case sonucunun doğrulanması.",
    "Non-inferiority marjı önceden tanımlanmış bir eşdeğerlik çalışması.",
    "Evidence-hybrid katsayılarının held-out veri üzerinde kalibrasyonu.",
    "Parçalama stratejisi ve chunk boyutu için duyarlılık analizi.",
    "Token-level sıkıştırma aileleriyle ve KV-cache budama yöntemleriyle karşılaştırma.",
    "İnsan değerlendirmesiyle cevap kalitesi ve kanıt yeterliliği analizi.",
], size=17, gap=13)
add_rect(slide, Inches(0.8), Inches(5.85), Inches(11.7), Inches(0.95), LIGHT)
add_text(slide, Inches(1.15), Inches(6.0), Inches(11.1), Inches(0.65),
         "Öncelik: 180-case bulgusunu daha büyük örneklem ve çok modelli kurulumla doğrulamak.",
         size=15, color=TEAL, bold=True, italic=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 21. Kapanış
slide = prs.slides.add_slide(BLANK)
add_rect(slide, 0, 0, W, H, NAVY)
add_rect(slide, 0, 0, Inches(0.22), H, TEAL)
add_text(slide, Inches(0.9), Inches(2.35), Inches(11.5), Inches(1.0),
         "Teşekkürler", size=54, color=WHITE, bold=True)
add_rect(slide, Inches(0.9), Inches(3.45), Inches(2.0), Inches(0.05), TEAL)
add_text(slide, Inches(0.9), Inches(3.75), Inches(11.5), Inches(1.2),
         "Sorular ve tartışma", size=22, color=RGBColor(0xBF, 0xE3, 0xE7))
add_text(slide, Inches(0.9), Inches(5.4), Inches(11.5), Inches(1.2),
         "Metehan KIZILCIK · 232803055\nDanışman: Ersin ASLAN\nManisa Celal Bayar Üniversitesi · 2026",
         size=14, color=RGBColor(0x9F, 0xB8, 0xCE), spacing=1.4)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"yazildi: {OUT}")
print(f"slayt: {len(prs.slides)}")
