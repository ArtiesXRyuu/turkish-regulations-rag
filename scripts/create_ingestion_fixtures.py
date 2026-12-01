"""Create tiny, fictional parser fixtures using the bundled authoring runtime."""

import io
import json
import os
import zipfile
from datetime import date
from pathlib import Path

from docx import Document
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "ingestion"
OUT.mkdir(exist_ok=True)
font_override = os.environ.get("RAG_FIXTURE_FONT")
if font_override:
    FONT = Path(font_override)
elif os.name == "nt":
    FONT = Path(os.environ["WINDIR"]) / "Fonts" / "arial.ttf"
else:
    raise SystemExit("Set RAG_FIXTURE_FONT to a licensed local TrueType font before regenerating fixtures")
pdfmetrics.registerFont(TTFont("FixtureTurkish", str(FONT)))

pdf = Canvas(str(OUT / "sample.pdf"), invariant=True)
pdf.setFont("FixtureTurkish", 12)
pdf.drawString(60, 760, "KURGUSAL TEST BELGESİ")
pdf.drawString(60, 735, "MADDE 1 — İpek, Işık ve ölçüm")
for x in (60, 185, 310):
    pdf.line(x, 640, x, 700)
for y in (640, 670, 700):
    pdf.line(60, y, 310, y)
for x, y, text in ((65, 680, "Başlık"), (190, 680, "Değer"), (65, 650, "Çizelge"), (190, 650, "2")):
    pdf.drawString(x, y, text)
pdf.showPage()
pdf.showPage()
pdf.setFont("FixtureTurkish", 12)
pdf.drawString(60, 740, "EK MADDE 2 — Örnek hükümler")
pdf.save()

image = Image.new("RGB", (320, 80), "white")
ImageDraw.Draw(image).text((10, 20), "Kurgusal tarama: İpek", font=ImageFont.truetype(str(FONT), 18), fill="black")
pdf = Canvas(str(OUT / "scan.pdf"), invariant=True)
pdf.drawImage(ImageReader(image), 40, 680)
pdf.save()
pdf = Canvas(str(OUT / "locked.pdf"), invariant=True, encrypt=StandardEncryption("fictional-test-only"))
pdf.drawString(40, 720, "Synthetic encrypted test input")
pdf.save()
(OUT / "broken.pdf").write_bytes(b"%PDF-1.7\nfixture truncated before cross-reference\n")

doc = Document()
doc.add_heading("KURGUSAL TEST BELGESİ", 1)
doc.add_heading("BİRİNCİ BÖLÜM — Örnek hükümler", 2)
doc.add_paragraph("MADDE 1 — Başvuru")
doc.add_paragraph("(1) Bu Yönetmeliğin 7 nci maddesinin ikinci fıkrası kurgusaldır.")
doc.add_paragraph("a) İpek ve Işık örnekleri.")
table = doc.add_table(rows=2, cols=2)
for row, values in zip(table.rows, (("Başlık", "Değer"), ("Ölçüm", "2")), strict=True):
    for cell, value in zip(row.cells, values, strict=True):
        cell.text = value
doc.add_paragraph("GEÇİCİ MADDE 2 — Son")
doc.save(OUT / "sample.docx")
(OUT / "duplicate.docx").write_bytes((OUT / "sample.docx").read_bytes())
Document().save(OUT / "empty.docx")
with zipfile.ZipFile(OUT / "broken.docx", "w") as archive:
    archive.writestr("word/document.xml", "<broken")

wb = Workbook()
sheet = wb.active
sheet.title = "Kurgusal Ölçüm"
sheet.append(("Başlık", "Değer", "Tarih", "İşlem"))
sheet.append(("İpek", 2, date(2026, 1, 1), "=B2+3"))
sheet.append(("Çizelge", None, None, "=B2+4"))
sheet.merge_cells("A4:B4")
sheet["A4"] = "Kurgusal birleşim"
wb.create_sheet("Boş")
other = wb.create_sheet("İkinci")
other.append(("Kurgusal başlık", "Sayı"))
other.append(("Işık", 6))
buf = io.BytesIO()
wb.save(buf)
with zipfile.ZipFile(buf) as source, zipfile.ZipFile(OUT / "sample.xlsx", "w", zipfile.ZIP_DEFLATED) as dest:
    for member in source.namelist():
        data = source.read(member)
        if member == "xl/worksheets/sheet1.xml":
            data = data.replace(b"<f>B2+3</f><v></v>", b"<f>B2+3</f><v>5</v>")
        dest.writestr(member, data)
with zipfile.ZipFile(OUT / "broken.xlsx", "w") as archive:
    archive.writestr("xl/workbook.xml", "<broken")
Workbook().save(OUT / "empty.xlsx")

texts = {
    "version-one.txt": "MADDE 1 — Kurgusal eski hüküm.",
    "version-two.txt": "MADDE 1 — Kurgusal farklı hüküm.",
    "privacy.txt": "Kurgusal form. Kimlik numarası alanı doldurulmamıştır. İmza yok.",
    "future.txt": "MADDE 4 — Kurgusal gelecek hükmü.",
    "unknown.txt": "MADDE 5 — Kurgusal belirsiz hüküm.",
    "other.txt": "MADDE 6 — Kurgusal farklı kurum örneği.",
}
for name, body in texts.items():
    (OUT / name).write_text("KURGUSAL TEST BELGESİ\n" + body + "\n", encoding="utf-8")
common = {"synthetic": True, "institution": "Synthetic"}
reviews = {name: {**common, "title": f"Fictional {name}"} for name in ("sample.pdf", "sample.docx", "duplicate.docx", "sample.xlsx")}
for name, number, start in (("version-one.txt", "1", "2025-01-01"), ("version-two.txt", "2", "2025-06-01")):
    reviews[name] = {**common, "title": "Fictional shared title", "family_id": "fixture-family", "version": number,
                     "status": "ACTIVE", "effective_from": start, "effective_evidence": "Fictional review"}
reviews["privacy.txt"] = {**common, "title": "Fictional privacy risk"}
reviews["future.txt"] = {**common, "title": "Fictional future", "status": "ACTIVE",
                         "effective_from": "2027-01-01", "effective_evidence": "Fictional review"}
reviews["other.txt"] = {"institution": "Fictional Other Institution", "title": "Fictional institution mismatch",
                       "institution_verified": True}
(OUT / "reviews.json").write_text(json.dumps(reviews, sort_keys=True, indent=2) + "\n", encoding="utf-8")
