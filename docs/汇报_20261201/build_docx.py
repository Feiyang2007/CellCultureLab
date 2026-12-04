"""汇报.md -> 汇报.docx（A4、图片钉宽度、目录域打开时自动重算）。只在本目录读写。"""
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Emu

HERE = Path(__file__).resolve().parent
MD = HERE / "汇报.md"
DOCX = HERE / "汇报.docx"
REF = Path(
    "C:/Users/17690/Documents/FeiyangChen/20-学业/课程/02-大二上（2026-2027-1）"
    "/网络攻防实战探索/实验报告/build/ref_cn.docx"
)
IMG_WIDTH_CM = 15.5


def scale_images(doc, width_cm):
    w = Cm(width_cm)
    for sh in doc.inline_shapes:
        sh.height = Emu(round(sh.height * int(w) / int(sh.width)))
        sh.width = w


def set_page(doc):
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.5)
    s.top_margin = s.bottom_margin = Cm(2.2)
    fp = s.footer.paragraphs[0] if s.footer.paragraphs else s.footer.add_paragraph()
    fp.alignment = 1  # center
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), " PAGE ")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    (fp.runs[0]._element.addprevious(fld) if fp.runs else fp._element.append(fld))


def force_field_update_on_open(doc):
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        el = OxmlElement("w:updateFields")
        el.set(qn("w:val"), "true")
        el.set(qn("w:dirty"), "true")
        settings.append(el)


def main():
    subprocess.run(
        ["pandoc", str(MD), "-o", str(DOCX),
         "--from", "gfm+raw_html", "--to", "docx",
         "--reference-doc", str(REF),
         "--resource-path", str(HERE),
         "--dpi", "300",
         "--toc", "--toc-depth=2"],
        check=True,
    )
    doc = Document(str(DOCX))
    set_page(doc)
    scale_images(doc, IMG_WIDTH_CM)
    force_field_update_on_open(doc)
    doc.save(str(DOCX))
    print("built:", DOCX.name, DOCX.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
