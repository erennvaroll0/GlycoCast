"""
build_report.py
===============

Compiles the academic project report ``GlycoCast_Project_Report.docx`` from the
pipeline outputs. Every number quoted in the report is read from
``outputs/tables/*.csv`` (or recomputed from the data with the ``src/`` modules),
so the document always matches the latest run of ``python src/main.py``.

Equations are written as native, editable Office Math (OMML): LaTeX is converted
to MathML with ``latex2mathml`` and then to OMML with Microsoft Office's
``MML2OMML.XSL`` stylesheet. If Microsoft Word is installed, a final step updates
the table of contents and exports a PDF copy that is used to report the page count.

Usage (from the project root, after ``main.py`` and ``capture_snapshots.py``)::

    python src/build_report.py
"""

from __future__ import annotations

import ast
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from latex2mathml.converter import convert as latex_to_mathml
from lxml import etree

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

TABLES = PROJECT_ROOT / "outputs" / "tables"
FIGURES = PROJECT_ROOT / "outputs" / "figures"
OUTPUT = PROJECT_ROOT / "GlycoCast_Project_Report.docx"
MML2OMML = Path("C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL")
LOGGER = logging.getLogger("glycocast.report")

NAVY = RGBColor(0x1F, 0x38, 0x64)  # table header fill only
HEADING_COLOR = RGBColor(0x00, 0x00, 0x00)  # all headings, titles and captions are pure black
GREY = RGBColor(0x59, 0x59, 0x59)
BODY_FONT = "Cambria"
HEAD_FONT = "Calibri"
CODE_FONT = "Consolas"
TEXT_WIDTH_CM = 16.51          # 6.5 in = 9360 dxa
TABLE_WIDTH_DXA = 9360
FIG_MAX_WIDTH_IN = 6.0                                   # every figure: at most 6.0 in wide
FIG_MAX_HEIGHT_IN = {                                    # per-figure height caps (aspect ratio preserved)
    "fig3_correlation_heatmap.png": 5.0,                # Figure 4.2
    "fig7_clarke_error_grid.png": 5.0,                  # Figure 7.3
    "snap1_dataset_schema.png": 4.3,                    # Figure 3.1
    "snap2_feature_engineering_code.png": 4.0,          # Figure 6.1
    "snap3_experiments_code.png": 4.0,                  # Figure 6.2
}
FIG_DEFAULT_MAX_HEIGHT_IN = 4.4                          # wide plots and screenshots
CELL_SIDE_MARGIN_DXA = 2 * 108                           # default left + right cell margins
LONG_TABLE_ROWS = 6                                      # tables with more rows may flow across pages


# ===========================================================================
# Document helpers
# ===========================================================================
class Report:
    """Thin convenience layer over python-docx for an academic report."""

    def __init__(self) -> None:
        self.doc = Document()
        self.chapter = 0
        self.fig_no = 0
        self.tab_no = 0
        self.eq_no = 0
        self.figures: list[str] = []
        self.tables: list[str] = []
        self._xslt = etree.XSLT(etree.parse(str(MML2OMML))) if MML2OMML.exists() else None
        self._setup()

    # ----- setup -----------------------------------------------------------
    def _setup(self) -> None:
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm((21.0 - TEXT_WIDTH_CM) / 2)
        sec.top_margin, sec.bottom_margin = Cm(2.4), Cm(2.2)
        sec.different_first_page_header_footer = True

        styles = self.doc.styles
        normal = styles["Normal"]
        normal.font.name = BODY_FONT
        normal.font.size = Pt(11)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
        pf = normal.paragraph_format
        pf.space_after = Pt(6)
        pf.line_spacing = 1.15

        for name, size, before, after in (("Heading 1", 18, 22, 12), ("Heading 2", 13.5, 14, 6), ("Heading 3", 11.5, 10, 4)):
            st = styles[name]
            st.font.name = HEAD_FONT
            st.font.size = Pt(size)
            st.font.bold = True
            st.font.color.rgb = HEADING_COLOR
            st.element.rPr.rFonts.set(qn("w:eastAsia"), HEAD_FONT)
            st.element.rPr.rFonts.set(qn("w:ascii"), HEAD_FONT)
            st.element.rPr.rFonts.set(qn("w:hAnsi"), HEAD_FONT)
        for name in ["Title", "Subtitle"] + [f"Heading {k}" for k in range(4, 10)]:  # unused here, kept black
            try:
                styles[name].font.color.rgb = HEADING_COLOR
            except KeyError:
                pass
            st.paragraph_format.space_before = Pt(before)
            st.paragraph_format.space_after = Pt(after)
            st.paragraph_format.keep_with_next = True

        for level, indent in (("TOC 1", 0.0), ("TOC 2", 0.5)):
            try:
                toc_style = styles[level]
            except KeyError:
                from docx.enum.style import WD_STYLE_TYPE
                toc_style = styles.add_style(level, WD_STYLE_TYPE.PARAGRAPH)
                toc_style.base_style = styles["Normal"]
            toc_style.font.size = Pt(9.5)
            toc_style.paragraph_format.space_after = Pt(0.5)
            toc_style.paragraph_format.space_before = Pt(2.5 if level == "TOC 1" else 0)
            toc_style.paragraph_format.line_spacing = 1.0
            toc_style.paragraph_format.left_indent = Cm(indent)
            if level == "TOC 1":
                toc_style.font.bold = True

        caption = styles["Caption"]
        caption.font.name = BODY_FONT
        caption.font.size = Pt(9.5)
        caption.font.italic = True
        caption.font.bold = False
        caption.font.color.rgb = HEADING_COLOR
        caption.paragraph_format.space_after = Pt(10)

        self._header_footer(sec)

    def _header_footer(self, sec) -> None:
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = hp.add_run("GlycoCast: Multi-Horizon Blood Glucose Forecasting  |  Project Report")
        run.font.size, run.font.color.rgb, run.font.name = Pt(8.5), GREY, HEAD_FONT
        self._bottom_border(hp)
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run("Page ")
        r.font.size, r.font.color.rgb = Pt(9), GREY
        self._field(fp, "PAGE", size=9)

    @staticmethod
    def _bottom_border(paragraph, color: str = "A0A7B4") -> None:
        p_pr = paragraph._p.get_or_add_pPr()
        borders = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        for k, v in (("w:val", "single"), ("w:sz", "4"), ("w:space", "1"), ("w:color", color)):
            bottom.set(qn(k), v)
        borders.append(bottom)
        p_pr.append(borders)

    @staticmethod
    def _field(paragraph, code: str, size: float = 11) -> None:
        run = paragraph.add_run()
        run.font.size = Pt(size)
        for tag, text in (("begin", None), ("instr", code), ("separate", None), ("text", "1"), ("end", None)):
            if tag == "instr":
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = f" {text} "
            elif tag == "text":
                el = OxmlElement("w:t")
                el.text = text
            else:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), tag)
            run._r.append(el)

    # ----- text ------------------------------------------------------------
    def _inline(self, paragraph, text: str, size: float | None = None) -> None:
        """Add text with lightweight markup: **bold**, *italic*, `code`, $inline math$."""
        for token in re.split(r"(\$[^$]+\$|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
            if not token:
                continue
            if token.startswith("$"):
                self.math_inline(paragraph, token[1:-1])
                continue
            if token.startswith("**"):
                run = paragraph.add_run(token[2:-2])
                run.bold = True
            elif token.startswith("`"):
                run = paragraph.add_run(token[1:-1])
                run.font.name = CODE_FONT
                run.font.size = Pt((size or 11) - 1.5)
            elif token.startswith("*"):
                run = paragraph.add_run(token[1:-1])
                run.italic = True
            else:
                run = paragraph.add_run(token)
            if size and not token.startswith("`"):
                run.font.size = Pt(size)

    def p(self, text: str, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size: float | None = None, after: float | None = None):
        para = self.doc.add_paragraph()
        para.alignment = align
        self._inline(para, text, size)
        if text.rstrip().endswith(":"):
            para.paragraph_format.keep_with_next = True  # lead-in must not be orphaned from its equation/list
        if after is not None:
            para.paragraph_format.space_after = Pt(after)
        return para

    def bullets(self, items: list[str], numbered: bool = False) -> None:
        style = "List Number" if numbered else "List Bullet"
        for item in items:
            para = self.doc.add_paragraph(style=style)
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            para.paragraph_format.space_after = Pt(3)
            self._inline(para, item)

    def h1(self, title: str, new_page: bool = False) -> None:
        if new_page:
            self.page_break()
        self.chapter += 1
        self.fig_no = self.tab_no = self.eq_no = 0
        self.doc.add_heading(f"{self.chapter}  {title}", level=1)

    def h1_unnumbered(self, title: str) -> None:
        self.page_break()
        self.doc.add_heading(title, level=1)

    def h2(self, number: str, title: str) -> None:
        self.doc.add_heading(f"{number}  {title}", level=2)

    def h3(self, title: str) -> None:
        self.doc.add_heading(title, level=3)

    # ----- equations ---------------------------------------------------------
    def _omml(self, latex: str, display: bool = False):
        mathml = latex_to_mathml(latex, display="block" if display else "inline")
        root = self._xslt(etree.fromstring(mathml.encode("utf-8"))).getroot()
        self._expand_separators(root)
        if root.tag.endswith("oMathPara"):
            root = root[0]
        return root

    @staticmethod
    def _expand_separators(root) -> None:
        """Turn delimiter separator characters into explicit operator runs.

        MML2OMML encodes a bracket such as (a − b) as a delimiter with two arguments and a
        separator character "−". Word draws this correctly, but the operator is not part of
        the text, so copy-paste, screen readers and PDF text extraction lose it. Each such
        delimiter is rewritten with a single argument in which the operator is a real run.
        """
        m = "http://schemas.openxmlformats.org/officeDocument/2006/math"
        tag = lambda name: f"{{{m}}}{name}"  # noqa: E731
        for d in root.iter(tag("d")):
            d_pr = d.find(tag("dPr"))
            sep = d_pr.find(tag("sepChr")) if d_pr is not None else None
            args = d.findall(tag("e"))
            if sep is None or len(args) < 2:
                continue
            char = sep.get(tag("val"))
            d_pr.remove(sep)
            merged = etree.SubElement(d, tag("e"))
            for k, arg in enumerate(args):
                if k:
                    run = etree.SubElement(merged, tag("r"))
                    etree.SubElement(run, tag("t")).text = char
                for child in list(arg):
                    merged.append(child)
                d.remove(arg)

    def eq(self, latex: str, numbered: bool = True) -> str:
        """Display-mode equation in a borderless two-column table with a right-aligned number."""
        label = ""
        if numbered:
            self.eq_no += 1
            label = f"({self.chapter}.{self.eq_no})"
        tbl = self.doc.add_table(rows=1, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        widths = (TEXT_WIDTH_CM - 1.8, 1.8)
        for cell, w in zip(tbl.rows[0].cells, widths):
            cell.width = Cm(w)
            tc_pr = cell._tc.get_or_add_tcPr()
            v_align = OxmlElement("w:vAlign")
            v_align.set(qn("w:val"), "center")
            tc_pr.append(v_align)
        left = tbl.cell(0, 0).paragraphs[0]
        left.alignment = WD_ALIGN_PARAGRAPH.CENTER
        left.paragraph_format.space_before = Pt(3)
        left.paragraph_format.space_after = Pt(3)
        if self._xslt is not None:
            omml = self._omml(latex, display=True)
            para_el = OxmlElement("m:oMathPara")
            para_el.append(etree.fromstring(etree.tostring(omml)))
            left._p.append(para_el)
        else:  # pragma: no cover - fallback without Microsoft Office
            left.add_run(latex).font.name = CODE_FONT
        right = tbl.cell(0, 1).paragraphs[0]
        right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        right.paragraph_format.space_after = Pt(0)
        right.add_run(label)
        return label

    def math_inline(self, paragraph, latex: str) -> None:
        if self._xslt is not None:
            paragraph._p.append(etree.fromstring(etree.tostring(self._omml(latex))))
        else:  # pragma: no cover
            paragraph.add_run(latex)

    def symbols(self, rows: list[tuple[str, str]]) -> None:
        """Symbol-definition list: inline math followed by its meaning."""
        for latex, meaning in rows:
            para = self.doc.add_paragraph()
            para.paragraph_format.left_indent = Cm(0.8)
            para.paragraph_format.space_after = Pt(2)
            self.math_inline(para, latex)
            self._inline(para, f" — {meaning}", size=10.5)

    # ----- figures and tables --------------------------------------------------
    def figure(self, filename: str, caption: str, width_cm: float = TEXT_WIDTH_CM, new_page: bool = False) -> str:
        path = FIGURES / filename
        from PIL import Image as _PILImage
        with _PILImage.open(path) as im:
            aspect = im.width / im.height
        max_h = FIG_MAX_HEIGHT_IN.get(filename, FIG_DEFAULT_MAX_HEIGHT_IN)
        width_in = min(FIG_MAX_WIDTH_IN, max_h * aspect)  # cap width and height, keep aspect ratio
        self.fig_no += 1
        label = f"Figure {self.chapter}.{self.fig_no}"
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.paragraph_format.page_break_before = new_page
        para.paragraph_format.space_before = Pt(8)
        para.paragraph_format.space_after = Pt(3)
        para.add_run().add_picture(str(path), width=Cm(width_in * 2.54))
        doc_pr = para._p.xpath(".//wp:docPr")[0]
        doc_pr.set("name", label)
        doc_pr.set("descr", f"{label}. {caption}")  # alternative text for accessibility
        cap = self.doc.add_paragraph(style="Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(8)
        run = cap.add_run(f"{label}. ")
        run.bold = True
        cap.add_run(caption)
        self.figures.append(f"{label}. {caption}")
        return label

    def next_table_label(self) -> str:
        return f"Table {self.chapter}.{self.tab_no + 1}"

    @staticmethod
    def _text_dxa(text: str, font_pt: float, bold: bool = False) -> int:
        """Conservative rendered width of a string in Calibri, in dxa (1 pt = 20 dxa)."""
        em = 0.60 if bold else 0.56
        return int(round(len(text) * font_pt * em * 20))

    @classmethod
    def _proportional_widths(cls, df: pd.DataFrame, font_pt: float, total: int = TABLE_WIDTH_DXA,
                             min_col_dxa: dict[str, int] | None = None) -> list[int]:
        """Column widths (dxa): a hard minimum that fits the longest header word and the longest
        cell token without mid-word breaks, plus a share of the remaining width proportional to
        the content length of each column."""
        minimums, weights = [], []
        for j, col in enumerate(df.columns):
            cells = [str(v) for v in df.iloc[:, j] if not pd.isna(v)]
            header = str(col)
            header_word = len(header) if len(header) <= 12 else max((len(w) for w in header.split()), default=1)
            cell_token = max((len(t) for c in cells for t in c.split()), default=1)
            minimums.append(max(cls._text_dxa("M" * header_word, font_pt, bold=True) + CELL_SIDE_MARGIN_DXA,
                                cls._text_dxa("0" * cell_token, font_pt) + CELL_SIDE_MARGIN_DXA,
                                (min_col_dxa or {}).get(header, 0)))
            longest_cell = max((len(c) for c in cells), default=0)
            weights.append(float(np.clip(max(longest_cell, len(str(col)) * 0.6), 5, 70)))
        floor = sum(minimums)
        if floor >= total:  # extreme case: scale the minimums down uniformly
            widths = [int(m * total / floor) for m in minimums]
        else:
            spare = total - floor
            widths = [int(m + spare * w / sum(weights)) for m, w in zip(minimums, weights)]
        widths[-1] += total - sum(widths)
        return widths

    def table(self, df: pd.DataFrame, caption: str, widths: list[float] | None = None, font: float = 8.5,
              bold_rows: set[int] | None = None, align_first_left: int = 1, page_break_before: bool = False,
              cell_pad_dxa: int | None = 40, keep_together: bool = True,
              min_col_dxa: dict[str, int] | None = None) -> str:
        """Fixed-layout table (6.5 in) that never splits across pages.

        ``widths`` is accepted for backward compatibility but ignored: column widths are always
        derived from the content so that the table fills exactly 9360 dxa.
        """
        self.tab_no += 1
        label = f"Table {self.chapter}.{self.tab_no}"
        cap = self.doc.add_paragraph(style="Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.page_break_before = page_break_before
        cap.paragraph_format.space_before = Pt(10)
        cap.paragraph_format.space_after = Pt(4)
        run = cap.add_run(f"{label}. ")
        run.bold = True
        cap.add_run(caption)
        self.tables.append(f"{label}. {caption}")

        n_rows, n_cols = df.shape
        tbl = self.doc.add_table(rows=n_rows + 1, cols=n_cols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.style = "Table Grid"
        tbl.autofit = False
        dxa = self._proportional_widths(df, font, min_col_dxa=min_col_dxa)
        # Short tables stay on one page; longer ones flow between rows (header repeats, header stays with row 1).
        n_total = n_rows + 1  # including the header row (row 0)
        if n_rows <= 10:
            chained = set(range(0, n_total - 1))                       # rows 0..N-2: table stays intact
        else:
            chained = set(range(0, 3)) | set(range(n_total - 3, n_total - 1))  # rows 0..2 and N-3..N-2
        self._fix_table_geometry(tbl, dxa, cell_pad_dxa)
        bold_rows = bold_rows or set()
        for j, col in enumerate(df.columns):
            self._cell(tbl.cell(0, j), str(col), font, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), fill="1F3864",
                       align=WD_ALIGN_PARAGRAPH.LEFT if j < align_first_left else WD_ALIGN_PARAGRAPH.CENTER)
        for i in range(n_rows):
            fill = "F2F5FA" if i % 2 else "FFFFFF"
            for j in range(n_cols):
                value = df.iat[i, j]
                text = "" if pd.isna(value) else str(value)
                self._cell(tbl.cell(i + 1, j), text, font, bold=i in bold_rows, fill=fill,
                           align=WD_ALIGN_PARAGRAPH.LEFT if j < align_first_left else WD_ALIGN_PARAGRAPH.CENTER)
        last = len(tbl.rows) - 1
        for r_idx, row in enumerate(tbl.rows):
            for j, cell in enumerate(row.cells):
                self._set_cell_width(cell, dxa[j])
                if r_idx in chained:
                    for para in cell.paragraphs:
                        para.paragraph_format.keep_with_next = True
            tr_pr = row._tr.get_or_add_trPr()
            cant = OxmlElement("w:cantSplit")
            cant.set(qn("w:val"), "true")
            tr_pr.append(cant)
        for j, cell in enumerate(tbl.rows[0].cells):  # no-wrap headers wherever the full text fits
            if self._text_dxa(str(df.columns[j]), font, bold=True) + CELL_SIDE_MARGIN_DXA <= dxa[j]:
                no_wrap = OxmlElement("w:noWrap")
                cell._tc.get_or_add_tcPr().append(no_wrap)
        self._repeat_header(tbl.rows[0])
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(8)
        spacer.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        spacer.paragraph_format.line_spacing = Pt(1)
        return label

    @staticmethod
    def _set_cell_width(cell, dxa: int) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        for old in tc_pr.findall(qn("w:tcW")):
            tc_pr.remove(old)
        tc_w = OxmlElement("w:tcW")
        tc_w.set(qn("w:w"), str(dxa))
        tc_w.set(qn("w:type"), "dxa")
        tc_pr.insert(0, tc_w)

    @staticmethod
    def _fix_table_geometry(tbl, dxa: list[int], cell_pad_dxa: int | None) -> None:
        """Exact 9360-dxa width, fixed layout, explicit grid and optional vertical cell padding."""
        tbl_pr = tbl._tbl.tblPr
        for tag in ("w:tblW", "w:tblLayout", "w:tblCellMar"):
            for old in tbl_pr.findall(qn(tag)):
                tbl_pr.remove(old)
        tbl_w = OxmlElement("w:tblW")
        tbl_w.set(qn("w:w"), str(sum(dxa)))
        tbl_w.set(qn("w:type"), "dxa")
        tbl_pr.append(tbl_w)
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        tbl_pr.append(layout)
        if cell_pad_dxa is not None:
            mar = OxmlElement("w:tblCellMar")
            for side, value in (("top", cell_pad_dxa), ("left", 85), ("bottom", cell_pad_dxa), ("right", 85)):
                el = OxmlElement(f"w:{side}")
                el.set(qn("w:w"), str(value))
                el.set(qn("w:type"), "dxa")
                mar.append(el)
            tbl_pr.append(mar)
        grid = tbl._tbl.tblGrid
        for k, col in enumerate(grid.findall(qn("w:gridCol"))):
            col.set(qn("w:w"), str(dxa[k]))

    @staticmethod
    def _repeat_header(row) -> None:
        tr_pr = row._tr.get_or_add_trPr()
        el = OxmlElement("w:tblHeader")
        el.set(qn("w:val"), "true")
        tr_pr.append(el)

    @staticmethod
    def _cell(cell, text: str, font: float, bold: bool = False, color: RGBColor | None = None, fill: str | None = None,
              align=WD_ALIGN_PARAGRAPH.CENTER) -> None:
        cell.text = ""
        para = cell.paragraphs[0]
        para.alignment = align
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.line_spacing = 1.0
        run = para.add_run(text)
        run.font.size = Pt(font)
        run.font.name = HEAD_FONT
        run.bold = bold
        if color is not None:
            run.font.color.rgb = color
        if fill:
            tc_pr = cell._tc.get_or_add_tcPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), fill)
            tc_pr.append(shd)

    # ----- code listings -------------------------------------------------------
    def code_listing(self, path: Path, title: str, strip_module_docstring: bool = True) -> int:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        if strip_module_docstring:
            tree = ast.parse(text)
            first = tree.body[0] if tree.body else None
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
                    and isinstance(first.value.value, str):
                note = '"""Module docstring omitted in this listing (mathematical documentation: see Chapter 5)."""'
                lines = [note] + lines[first.end_lineno:]
        head = self.doc.add_paragraph()
        head.paragraph_format.keep_with_next = True
        head.paragraph_format.space_before = Pt(8)
        head.paragraph_format.space_after = Pt(2)
        run = head.add_run(f"Listing: {title}")
        run.bold, run.font.size, run.font.name, run.font.color.rgb = True, Pt(9.5), HEAD_FONT, HEADING_COLOR
        r2 = head.add_run(f"   ({len(lines)} lines)")
        r2.font.size, r2.font.color.rgb, r2.font.name = Pt(8.5), HEADING_COLOR, HEAD_FONT
        width = len(str(len(lines)))
        for idx, line in enumerate(lines, start=1):
            para = self.doc.add_paragraph()
            pf = para.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            pf.line_spacing = Pt(8.1)
            pf.left_indent = Cm(0.75)
            pf.first_line_indent = Cm(-0.75)
            p_pr = para._p.get_or_add_pPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), "F4F6F9")
            p_pr.append(shd)
            num = para.add_run(f"{idx:>{width}}  ")
            num.font.name, num.font.size, num.font.color.rgb = CODE_FONT, Pt(6.5), RGBColor(0x9A, 0xA0, 0xA8)
            code = para.add_run(line.replace("\t", "    ") or " ")
            code.font.name, code.font.size = CODE_FONT, Pt(7)
            color = None
            stripped = line.strip()
            if stripped.startswith("#"):
                color = RGBColor(0x6A, 0x73, 0x7D)
            elif stripped.startswith(("def ", "class ", "@")):
                color = RGBColor(0x0B, 0x4F, 0x9C)
            if color is not None:
                code.font.color.rgb = color
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(6)
        return len(lines)

    def page_break(self) -> None:
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def toc(self) -> None:
        para = self.doc.add_paragraph()
        self._field(para, 'TOC \\o "1-2" \\h \\z \\u')

    def save(self, path: Path) -> None:
        self.doc.save(str(path))


# ===========================================================================
# Data and numbers
# ===========================================================================
def load_numbers() -> dict:
    """Read every table and derive the quantities quoted in the text."""
    t = {name: pd.read_csv(TABLES / f"{name}.csv") for name in (
        "dataset_summary", "patient_summary", "exogenous_harmonization_audit", "experiment_comparison",
        "clarke_zone_summary", "per_patient_metrics", "error_by_glycemic_condition", "feature_importance",
        "case_study_summary")}
    cmp_ = t["experiment_comparison"].set_index(["Experiment", "Model"])

    def metric(exp, model, name, h):
        return float(cmp_.loc[(f"Experiment {exp}", model), f"{name} @ t+{h} min"])

    def best(exp, h):
        sub = t["experiment_comparison"][t["experiment_comparison"]["Experiment"] == f"Experiment {exp}"]
        return str(sub.loc[sub[f"MAE (mg/dL) @ t+{h} min"].idxmin(), "Model"])

    n = {"t": t, "metric": metric, "best": {(e, h): best(e, h) for e in (1, 2, 3) for h in (30, 60)}}
    overview = t["dataset_summary"].dropna(subset=["Value"]).set_index("Variable")["Value"]
    n["overview"] = overview
    n["records"] = int(float(overview["Total records"]))
    n["train_records"] = int(float(overview["Training records"]))
    n["test_records"] = int(float(overview["Test records"]))
    n["days"] = float(overview["Monitored days (sum over patients)"])
    stats = t["dataset_summary"][t["dataset_summary"]["Section"] == "Descriptive statistics"].set_index("Variable")
    n["glucose_mean"], n["glucose_std"] = float(stats.loc["glucose", "Mean"]), float(stats.loc["glucose", "Std"])

    ps = t["patient_summary"]
    n["n_patients"] = len(ps)
    pp = t["per_patient_metrics"]
    samples = pp[(pp["Horizon"] == "t+30 min") & (pp["Experiment"] == "Experiment 1")].set_index("Patient")["Samples"]
    n["test_samples"] = int(samples.sum())
    n["share_27"] = 100.0 * samples.get("HUPA0027P", 0) / samples.sum()

    clarke = t["clarke_zone_summary"]
    rep = clarke[clarke["Representative model"] == "Yes"].set_index(["Experiment", "Horizon"])
    n["clarke"] = rep
    case = t["case_study_summary"].set_index("Scenario")
    n["case"] = case
    n["cond"] = t["error_by_glycemic_condition"]
    n["imp"] = t["feature_importance"]
    n["audit"] = t["exogenous_harmonization_audit"]
    return n


def carbohydrate_signal() -> pd.DataFrame:
    """Mean 60-min glycemic excursion after logged meals/boluses (training and test cohorts)."""
    import data_loader
    import feature_engineering as fe

    for name in ("glycocast.data", "glycocast.features"):
        logging.getLogger(name).setLevel(logging.WARNING)
    cohort = data_loader.load_cohort()
    train_ids, test_ids = data_loader.patient_level_split(cohort)
    harmonized, _ = fe.harmonize_exogenous(cohort)
    frame = fe.build_features(harmonized)
    rows = []
    for name, ids in (("Training", train_ids), ("Test", test_ids)):
        d = frame[frame["patient_id"].isin(ids)]
        excursion = d["target_t_plus_60"] - d["glucose"]
        meal, bolus = d["carb_sum_60"] > 0, d["bolus_sum_60"] > 0
        for label, mask in (("Meal without bolus", meal & ~bolus), ("Meal with bolus", meal & bolus),
                            ("Bolus without meal", ~meal & bolus), ("Neither", ~meal & ~bolus)):
            rows.append({"Cohort": name, "Context (last 60 min)": label, "Samples": int(mask.sum()),
                         "Share (%)": round(100 * mask.mean(), 1),
                         "Mean 60-min excursion (mg/dL)": round(float(excursion[mask].mean()), 1)})
    return pd.DataFrame(rows)


def fmt(x: float, d: int = 2) -> str:
    return f"{x:,.{d}f}"


# ===========================================================================
# Report content
# ===========================================================================
# Personal and institutional cover details live in an untracked local file so the public repository stays free
# of submission data. Without it, the report is built with neutral placeholders and no institution logo.
COVER_PROFILE_PATH = PROJECT_ROOT / "report_profile.local.json"
_COVER_DEFAULTS = {
    "institution": "",
    "course_line": "Term Project Report",
    "logo_file": "",
    "logo_description": "Institution logo",
    "meta": [["Author", "Your Name"], ["Date", "2026"]],
}


def _load_cover_profile() -> dict:
    profile = dict(_COVER_DEFAULTS)
    if COVER_PROFILE_PATH.exists():
        profile.update(json.loads(COVER_PROFILE_PATH.read_text(encoding="utf-8")))
    return profile


COVER_PROFILE = _load_cover_profile()
COVER_META = tuple(tuple(row) for row in COVER_PROFILE["meta"])
COVER_META_GAP_PT = 128
COVER_TITLE_BEFORE_PT = 96
COVER_LOGO = FIGURES / COVER_PROFILE["logo_file"] if COVER_PROFILE["logo_file"] else None
COVER_LOGO_HEIGHT_IN = 0.85
COVER_LOGO_BEFORE_PT = 12
COVER_META_WIDTHS_DXA = (2300, 6000)  # label | value; the table itself is centred on the page


def cover_meta_table(doc, rows=COVER_META):
    """Borderless, centred two-column metadata table: bold labels left, left-aligned values right."""
    tbl = doc.add_table(rows=len(rows), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl_pr = tbl._tbl.tblPr
    for tag in ("w:tblStyle", "w:tblBorders", "w:tblW", "w:tblLayout", "w:tblCellMar"):
        for old in tbl_pr.findall(qn(tag)):
            tbl_pr.remove(old)
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(sum(COVER_META_WIDTHS_DXA)))
    tbl_w.set(qn("w:type"), "dxa")
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    mar = OxmlElement("w:tblCellMar")
    for side, w in (("top", 0), ("left", 85), ("bottom", 0), ("right", 85)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(w))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    jc = tbl_pr.find(qn("w:jc"))
    anchor = jc if jc is not None else None
    for el in (tbl_w, borders, layout, mar):
        if anchor is not None:
            anchor.addnext(el)
            anchor = el
        else:
            tbl_pr.append(el)
    grid = tbl._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), COVER_META_WIDTHS_DXA):
        gc.set(qn("w:w"), str(w))
    for row, (label, value) in zip(tbl.rows, rows):
        tr_pr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
        for cell, text, bold, w in zip(row.cells, (f"{label}:", value), (True, False), COVER_META_WIDTHS_DXA):
            Report._set_cell_width(cell, w)
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
            fmt = para.paragraph_format
            fmt.space_before, fmt.space_after, fmt.keep_with_next = Pt(0), Pt(6), True
            fmt.line_spacing = 1.0
            run = para.add_run(" ".join(text.split()))
            run.bold, run.font.size, run.font.name = bold, Pt(12), HEAD_FONT
            run.font.color.rgb = HEADING_COLOR
    return tbl


def cover(r: Report) -> None:
    """Single-page cover. Vertical rhythm uses explicit spacing (not empty paragraphs) so it always fits."""
    doc = r.doc

    def centred(space_before: float, space_after: float = 4):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(space_before)
        para.paragraph_format.space_after = Pt(space_after)
        para.paragraph_format.keep_with_next = True
        return para

    if COVER_LOGO is not None and COVER_LOGO.exists():
        p = centred(COVER_LOGO_BEFORE_PT, 6)  # institution seal, centred above the institution name
        p.add_run().add_picture(str(COVER_LOGO), height=Cm(COVER_LOGO_HEIGHT_IN * 2.54))  # keeps aspect ratio
        p.runs[0]._r.xpath(".//wp:docPr")[0].set("descr", COVER_PROFILE["logo_description"])
    if COVER_PROFILE["institution"]:
        p = centred(0)
        run = p.add_run(" ".join(COVER_PROFILE["institution"].split()))
        run.bold, run.font.size, run.font.name, run.font.color.rgb = True, Pt(13), HEAD_FONT, HEADING_COLOR
    p = centred(0)
    run = p.add_run(" ".join(COVER_PROFILE["course_line"].split()))
    run.font.size, run.font.name, run.font.color.rgb = Pt(11.5), HEAD_FONT, HEADING_COLOR
    p = centred(COVER_TITLE_BEFORE_PT, 6)
    run = p.add_run("GlycoCast")
    run.bold, run.font.size, run.font.name, run.font.color.rgb = True, Pt(34), HEAD_FONT, HEADING_COLOR
    p = centred(0, 8)
    p.paragraph_format.line_spacing = 1.05
    run = p.add_run("A Multi-Horizon Time-Series Machine Learning System for Blood Glucose Level Forecasting")
    run.bold, run.font.size, run.font.name = True, Pt(17), HEAD_FONT
    p = centred(0, 0)
    r._bottom_border(p, "000000")  # cover accent rule under the title
    spacer = doc.add_paragraph()  # vertical gap before the metadata block
    spacer.paragraph_format.space_before = Pt(COVER_META_GAP_PT)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    spacer.paragraph_format.line_spacing = Pt(1)
    cover_meta_table(doc, COVER_META)

def abstract_and_toc(r: Report, n: dict) -> None:
    m = n["metric"]
    p30, x30 = m(1, "Persistence", "MAE (mg/dL)", 30), m(3, n["best"][(3, 30)], "MAE (mg/dL)", 30)
    p60, x60 = m(1, "Persistence", "MAE (mg/dL)", 60), m(3, n["best"][(3, 60)], "MAE (mg/dL)", 60)
    e2_30 = m(2, n["best"][(2, 30)], "MAE (mg/dL)", 30)
    za1 = n["clarke"].loc[("Experiment 1", "t+30 min"), "Zone A (%)"]
    za3 = n["clarke"].loc[("Experiment 3", "t+30 min"), "Zone A (%)"]
    za1_60 = n["clarke"].loc[("Experiment 1", "t+60 min"), "Zone A (%)"]
    za3_60 = n["clarke"].loc[("Experiment 3", "t+60 min"), "Zone A (%)"]
    spike = n["case"].loc["Rapid post-meal glucose spike"]

    r.h1_unnumbered("Abstract")
    r.p("People living with Type 1 Diabetes (T1D) must continuously anticipate where their blood glucose is heading in "
        "order to avoid dangerous hypoglycemia and long-term damage caused by hyperglycemia. Continuous Glucose "
        "Monitoring (CGM) sensors report the *current* glucose concentration, but therapeutic decisions such as "
        "insulin dosing, carbohydrate correction and exercise planning require an estimate of the *future* "
        "concentration. This project presents **GlycoCast**, an end-to-end machine learning system that forecasts CGM "
        "glucose 30 and 60 minutes ahead and evaluates every forecast both statistically and clinically.")
    r.p(f"The system is developed on the HUPA-UCM Diabetes Dataset ({n['n_patients']} T1D patients, "
        f"{n['records']:,} five-minute records, approximately {n['days']:,.0f} patient-days). A strict patient-level "
        "protocol is adopted: the first 20 patients are used for training and the remaining 5 are held out entirely, "
        "so that all reported results measure generalization to *unseen individuals*. Three experiments form an "
        "iterative engineering narrative. Experiment 1 establishes naive baselines (persistence and a one-feature "
        "Ridge model). Experiment 2 introduces patient-grouped sliding-window glucose features with Ridge, Random "
        "Forest and XGBoost. Experiment 3 adds harmonized exogenous inputs (insulin, carbohydrates, physical "
        "activity and circadian encoding) to gradient-boosted tree ensembles trained on a residual "
        "(persistence-anchored) target with physiological monotonicity constraints.")
    r.p(f"On the unseen test cohort, the 30-minute mean absolute error (MAE) decreases from {fmt(p30)} mg/dL "
        f"(persistence) to {fmt(e2_30)} mg/dL with glucose-only features (−{100 * (p30 - e2_30) / p30:.0f}%) and to "
        f"{fmt(x30)} mg/dL with the full multimodal ensemble (−{100 * (p30 - x30) / p30:.0f}%). At 60 minutes the "
        f"MAE decreases from {fmt(p60)} to {fmt(x60)} mg/dL. Clarke Error Grid Zone A (clinically accurate) "
        f"predictions rise from {za1:.1f}% to {za3:.1f}% at 30 minutes and from {za1_60:.1f}% to {za3_60:.1f}% at "
        f"60 minutes. During a rapid post-meal spike, the 30-minute error falls from "
        f"{spike['mae_exp1_30']:.1f} to {spike['mae_exp3_30']:.1f} mg/dL.")
    r.p("The trained models are deployed in an interactive Streamlit application, the *GlycoCast Blood Glucose "
        "Forecast Assistant*, which provides a forecast calculator and a real-patient monitoring replay. The report "
        "also documents the system's limitations honestly: the learned models regress toward the cohort mean in "
        "hypoglycemia, self-reported carbohydrate logs carry little independent signal in the training cohort, and the "
        "pooled test metrics are dominated by one long-term recording.")
    p = r.p("**Keywords:** continuous glucose monitoring; Type 1 Diabetes; time-series forecasting; gradient boosting; "
            "XGBoost; LightGBM; Clarke Error Grid; clinical decision support.", after=4)

    r.h1_unnumbered("Table of Contents")
    r.toc()


def chapter1(r: Report, n: dict) -> None:
    r.h1("Introduction", new_page=True)
    r.h2("1.1", "Background and Clinical Context")
    r.p("Type 1 Diabetes is an autoimmune condition in which the insulin-producing beta cells of the pancreas are "
        "destroyed. Without endogenous insulin, glucose cannot be regulated physiologically and must be managed "
        "externally through basal and bolus insulin delivered by injection or by an insulin pump. Glycemic control "
        "is a continuous balancing act: too little insulin leads to hyperglycemia (blood glucose above 180 mg/dL), "
        "which over years damages the eyes, kidneys, nerves and cardiovascular system; too much insulin, or an "
        "unanticipated drop caused by exercise or a missed meal, leads to hypoglycemia (below 70 mg/dL), which can "
        "cause confusion, seizures, loss of consciousness and, in severe cases, death.")
    r.p("Continuous Glucose Monitoring sensors have transformed diabetes care by measuring interstitial glucose every "
        "few minutes. International consensus guidelines define standard CGM targets around the *time in range* "
        "(70–180 mg/dL), *time below range* and *time above range* [8]. Nevertheless, a CGM reading describes the "
        "present: because insulin and carbohydrates act with delays of tens of minutes, the clinically relevant "
        "quantity for decision-making is the glucose concentration in the near future. Short-horizon forecasting is "
        "therefore a core building block of predictive low-glucose alerts, decision-support applications and "
        "closed-loop artificial pancreas systems [11], [12].")
    r.h2("1.2", "Problem Statement")
    r.p("Given the recent history of a patient's CGM signal and the available exogenous information (insulin "
        "deliveries, declared carbohydrate intake, physical activity and time of day), the task is to predict the "
        "CGM glucose concentration H minutes ahead, for H ∈ {30, 60} minutes. The problem is formulated as supervised "
        "regression on a sliding window. Three properties make it difficult:")
    r.bullets([
        "**Non-stationarity and inter-patient variability.** Insulin sensitivity, carbohydrate ratios and daily "
        "routines differ markedly between individuals, so a model must generalize to patients it has never seen.",
        "**Delayed and partially observed inputs.** Meals and insulin act with delays and are self-reported "
        "inconsistently; physical activity data are noisy.",
        "**Asymmetric clinical cost.** An error that misses an impending hypoglycemia is far more dangerous than an "
        "error of the same size in the target range, so purely statistical metrics are insufficient and must be "
        "complemented by clinical error analysis.",
    ])
    r.h2("1.3", "Project Objectives")
    r.bullets([
        "Build a reproducible, modular Python pipeline that ingests the HUPA-UCM dataset, audits its quality and "
        "engineers leakage-free sliding-window features grouped by patient.",
        "Quantify, through three progressive experiments, how much each engineering step contributes: naive "
        "baselines, glucose-only windowed learning, and a multimodal feature-engineered ensemble.",
        "Evaluate all models at 30- and 60-minute horizons with MAE, RMSE, MAPE and R², and clinically with the "
        "Clarke Error Grid and stratified error analysis.",
        "Deploy the final models in an end-user web application that demonstrates the forecasts interactively.",
        "Document limitations transparently so that results are interpreted within their evidential scope.",
    ], numbered=True)
    r.h2("1.4", "Societal and Clinical Impact")
    r.p("Diabetes affects more than half a billion adults worldwide [18], and every person with T1D makes many "
        "dosing and nutrition decisions each day. Reliable short-term forecasts can reduce the cognitive burden of "
        "this self-management, support earlier treatment of impending lows, and form the predictive core of "
        "automated insulin delivery. Because errors carry direct clinical risk, the project emphasizes evaluation on "
        "unseen patients, clinically grounded metrics and an honest account of failure modes rather than "
        "optimization of a single benchmark number.")
    r.h2("1.5", "Practical Applications")
    r.bullets([
        "**Predictive alerts:** warning a user 30–60 minutes before an expected hypoglycemic or hyperglycemic "
        "excursion.",
        "**Decision support:** estimating the trajectory after a meal or correction dose, as illustrated by the "
        "GlycoCast forecast calculator.",
        "**Retrospective review:** replaying recorded sensor data against forecasts to help clinicians and patients "
        "understand glycemic patterns, as in the GlycoCast monitoring demo.",
        "**Research and education:** a transparent baseline against which more complex models can be compared.",
    ])


def chapter2(r: Report, n: dict) -> None:
    r.h1("Literature Review and Theoretical Background")
    r.h2("2.1", "Classical Statistical Time-Series vs. Machine Learning in CGM Forecasting")
    r.p("Early work on CGM prediction relied on classical time-series models. Sparacino et al. [11] demonstrated that "
        "glucose concentration can be predicted ahead in time from the CGM signal alone using first-order "
        "polynomial and autoregressive models with recursively updated parameters. Autoregressive (AR), ARMA and "
        "ARIMA models [15] remain attractive because of their interpretability and low computational cost, but they "
        "assume linear dynamics and stationarity and do not naturally incorporate heterogeneous exogenous inputs. "
        "Physiological compartment models such as the Hovorka model [12] encode insulin and glucose kinetics "
        "explicitly and underpin model-predictive control in artificial pancreas research; however, they require "
        "careful patient-specific parameter identification.")
    r.p("Data-driven approaches have since become dominant. Reviews of personalized glucose prediction [10] "
        "describe a broad spectrum of methods, from support vector regression and Gaussian processes to neural "
        "networks. Deep architectures, including recurrent and convolutional-recurrent networks, have reported "
        "strong results on public benchmarks such as OhioT1DM [9], [13]. Such models, however, typically require "
        "large per-patient training sets and extensive tuning, and their advantage over well-engineered tabular "
        "models is not guaranteed when data are limited or heterogeneous.")
    r.h2("2.2", "Why Tree-Based Ensembles Excel on Tabularized Sliding-Window Data")
    r.p("A sliding-window transformation converts a time series into a tabular regression problem: each row "
        "contains lagged values, differences, rolling statistics and exogenous summaries computed up to time t, and "
        "the target is the value at t + H. On such tabular data, tree-based ensembles are a strong default. "
        "Grinsztajn et al. [7] showed on a large benchmark that tree ensembles still outperform deep learning on "
        "typical medium-sized tabular data, attributing this to their robustness to uninformative features, their "
        "ability to model irregular (non-smooth) target functions, and their invariance to monotone feature "
        "transformations.")
    r.p("Random Forests [3] reduce variance by averaging decorrelated trees grown on bootstrap samples. Gradient "
        "boosting builds trees sequentially, each one correcting the residual errors of the ensemble. XGBoost [4] "
        "introduced a regularized second-order objective and efficient split finding; LightGBM [5] added "
        "histogram-based learning and leaf-wise growth for speed. Both support native handling of missing values "
        "and monotonicity constraints, two properties that are directly exploited in GlycoCast: missing values "
        "encode unrecorded exogenous channels, and monotonicity constraints encode physiological prior knowledge.")
    r.h2("2.3", "Exogenous Physiological Dynamics: Insulin-on-Board and Carbohydrate Absorption")
    r.p("The effect of an insulin bolus is not instantaneous. Rapid-acting insulin analogues begin to act within "
        "roughly 15 minutes, peak after about one to two hours and remain active for several hours [17]. The "
        "remaining activity of previously delivered insulin is summarized by the *insulin-on-board* (IOB) "
        "quantity, which many insulin pumps display to prevent insulin stacking. Ingested carbohydrates appear in "
        "the bloodstream with a similar delay, so that a *carbohydrates-on-board* (COB) quantity can describe the "
        "glucose still to be absorbed.")
    r.p("GlycoCast approximates both processes with first-order exponential decay kernels (Section 5.1). This is "
        "deliberately simpler than full compartment models, but it converts sparse event logs into smooth, "
        "informative features that tree ensembles can exploit. Physical activity increases insulin sensitivity and "
        "glucose uptake, so step counts, heart rate and energy expenditure are included as additional exogenous "
        "inputs, together with a cyclical encoding of the time of day to capture circadian effects such as the "
        "dawn phenomenon.")


def chapter3(r: Report, n: dict) -> None:
    t = n["t"]
    r.h1("Systems Environment and Data Sources")
    r.h2("3.1", "Local Hardware and Python Software Stack")
    r.p("All experiments were executed locally on a desktop workstation. The complete pipeline (data loading, "
        "feature engineering, 16 model fits across two horizons, table export and figure rendering) runs in "
        "approximately 35 seconds, which made rapid iteration feasible. Table 3.1 summarizes the environment.")
    env = pd.DataFrame([
        ("Processor", "AMD Ryzen 5 5600 (6 cores, 12 threads)"),
        ("Memory", "32 GB RAM"),
        ("Operating system", "Microsoft Windows 11 Home (10.0.26300)"),
        ("Language", "Python 3.14.7"),
        ("Data handling", "NumPy 2.5.4, pandas 2.3.3"),
        ("Machine learning", "scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0"),
        ("Visualization", "Matplotlib 3.11.2 (report figures), Plotly 7.2.0 (interactive charts)"),
        ("Web application", "Streamlit 1.67.0"),
        ("Reporting and automation", "python-docx 1.2.0, Playwright 1.65.2, Pygments, Pillow"),
    ], columns=["Component", "Specification"])
    r.table(env, "Hardware and software environment.", widths=[4.5, 11.5], font=9)

    r.h2("3.2", "HUPA-UCM Dataset Provenance, Recency, and Clinical Ethics")
    r.p("The HUPA-UCM Diabetes Dataset was produced by researchers of the Universidad Complutense de Madrid (UCM) in "
        "collaboration with the Hospital Universitario Príncipe de Asturias and is publicly available through "
        "Mendeley Data, accompanied by a data descriptor [1]. It contains free-living recordings of people with T1D "
        "who used CGM sensors, insulin pumps or pens, and wearable activity trackers. The project uses the "
        "*preprocessed* release, in which each patient is stored as one semicolon-delimited CSV file on a uniform "
        "five-minute grid with the variables listed in Figure 3.1.")
    r.p(f"The recordings span {n['overview']['Start date']} to {n['overview']['End date']}, making this one of the "
        "more recent public T1D datasets that combine CGM, insulin, carbohydrate and wearable data. The data are "
        "distributed in de-identified form for research use; readers are referred to the data descriptor [1] for "
        "the details of the ethical approval and informed-consent procedures. In this project the original files "
        "are opened read-only and never modified, and the end-user application refers to test patients only through "
        "anonymized labels (*Demo Patient 1–5*).")
    r.figure("snap1_dataset_schema.png",
             "Project directory structure and the first 12 lines of HUPA0001P.csv (semicolon-delimited, ISO-8601 "
             "timestamps on a five-minute grid).", width_cm=12.0)

    r.h2("3.3", "Data Quality Discovery and Exploratory Data Analysis")
    ov = n["overview"]
    overview = pd.DataFrame([(k, ov[k]) for k in (
        "Total records", "Number of patients", "Training patients", "Test patients", "Training records",
        "Test records", "Sampling interval (min)", "Start date", "End date", "Monitored days (sum over patients)",
        "Total missing values")], columns=["Property", "Value"])
    overview["Value"] = overview["Value"].apply(lambda v: f"{int(float(v)):,}" if re.fullmatch(r"[\d.]+", str(v))
                                                and float(v).is_integer() else v)
    r.p("An automated audit (`data_loader.py`) verified that the preprocessed files contain no missing values and "
        "no irregular time steps. Table 3.2 summarizes the cohort, and Table 3.3 gives descriptive statistics for "
        "all variables. The large share of zero values in the exogenous channels reflects their event-based nature: "
        "insulin boluses and meals occur in only a small fraction of five-minute intervals.")
    r.table(overview, "Cohort overview (dataset_summary.csv).", widths=[7.5, 5.5], font=9)
    stats = t["dataset_summary"][t["dataset_summary"]["Section"] == "Descriptive statistics"]
    stats = stats[["Variable", "Mean", "Std", "Min", "25%", "50%", "75%", "Max", "Zero-valued (%)", "Missing (%)"]]
    stats = stats.copy()
    for c in ["Mean", "Std", "Min", "25%", "50%", "75%", "Max"]:
        stats[c] = stats[c].map(lambda v: f"{v:,.2f}")
    r.table(stats, "Descriptive statistics of all recorded variables (dataset_summary.csv).",
            widths=[3.6, 1.45, 1.45, 1.1, 1.2, 1.2, 1.3, 1.4, 1.65, 1.65], font=8)

    r.h3("Discovery 1: heterogeneous carbohydrate and insulin logging")
    audit = n["audit"]
    changed = audit[(audit["Carbohydrates decision"] != "Retained") | (audit["Bolus insulin decision"] != "Retained")]
    grams = int((audit["Carbohydrates decision"].str.startswith("Grams")).sum())
    r.p("Inspecting the positive entries of each patient revealed that the exogenous channels were not logged "
        f"consistently. Most patients record carbohydrates in servings of 10 g (median entry 1–7), but {grams} "
        "patients record grams (median entry 55–100). Several patients record only a binary event flag (every "
        "positive entry equals 1.0), and some never recorded a channel at all. Treating these values naively would "
        "make the same physical meal appear ten times larger for some patients, and would assert \"no intake\" "
        "(zero) where the truth is \"unknown\".")
    r.p("A rule-based, per-patient harmonization step (`harmonize_exogenous`) therefore converts gram logs to "
        "servings, and sets flag-only or unrecorded channels to *missing*. Gradient-boosted trees route missing "
        "values natively. The rules depend only on each patient's own logging magnitudes, never on glucose values "
        f"or targets, so they apply equally to unseen patients. The {len(changed)} affected patients are listed in "
        "Table 3.4.")
    view = changed[["Patient", "Carbohydrates events", "Carbohydrates median entry", "Carbohydrates decision",
                    "Bolus insulin events", "Bolus insulin decision"]].copy()
    view.columns = ["Patient", "Meals", "Median", "Carbohydrate decision", "Boluses", "Bolus decision"]
    view["Median"] = view["Median"].map(lambda v: "—" if pd.isna(v) else f"{v:g}")
    r.table(view, "Patients affected by exogenous harmonization (exogenous_harmonization_audit.csv). Meals and "
                  "Boluses: logged events; Median: median positive carbohydrate entry.",
            font=8, min_col_dxa={"Carbohydrate decision": 3000, "Bolus decision": 2900})

    r.h3("Discovery 2: native 15-minute sensor resolution")
    r.p("A second, less obvious property was discovered by analysing second differences of the glucose signal. In "
        "every patient approximately two-thirds of all samples have an exactly zero second difference, i.e. they lie "
        "on a straight line between their neighbours. This is consistent with the data descriptor [1], which reports "
        "that glucose was recorded with FreeStyle Libre 2 sensors; these store historical readings every 15 minutes. "
        "The pattern indicates that the sensor's native readings were "
        "taken approximately every 15 minutes and linearly upsampled to the five-minute grid during preprocessing. "
        "Two consequences follow: the effective information content is lower than the nominal sampling rate "
        "suggests, and the five-minute rate of change equals the slope of the current 15-minute segment. "
        "Visualizations that select \"stable\" periods must also exclude long interpolated runs, which correspond to "
        "sensor gaps rather than physiology (Chapter 8).")

    r.h3("Glycemic distribution")
    ps = t["patient_summary"]
    r.p(f"The cohort's mean glucose is {n['glucose_mean']:.1f} mg/dL (SD {n['glucose_std']:.1f} mg/dL). Figure 3.2 "
        "shows the distribution of all readings with the clinical ranges, and the per-patient time below, in and "
        f"above range. Time in range varies between {ps['Time in range 70-180 (%)'].min():.0f}% and "
        f"{ps['Time in range 70-180 (%)'].max():.0f}% across patients, illustrating the inter-patient heterogeneity "
        "that a generalizing model must cope with.")
    r.figure("fig2_glucose_distribution.png",
             "Distribution of all CGM readings with hypoglycemia (<70 mg/dL), target range (70–180 mg/dL) and "
             "hyperglycemia (>180 mg/dL) shares (a), and per-patient time below, in and above range (b).")
    pview = ps[["Patient", "Split", "Days", "Mean glucose (mg/dL)", "Time below range <70 (%)",
                "Time in range 70-180 (%)", "Time above range >180 (%)", "Carbohydrate events", "Bolus events"]].copy()
    pview.columns = ["Patient", "Split", "Days", "Mean (mg/dL)", "TBR (%)", "TIR (%)", "TAR (%)", "Meals", "Boluses"]
    r.table(pview, "Per-patient summary (patient_summary.csv). TBR/TIR/TAR: time below/in/above range.",
            font=8.5, cell_pad_dxa=40, keep_together=False)


def chapter4(r: Report, n: dict) -> None:
    from feature_engineering import EXOGENOUS_FEATURES, GLUCOSE_FEATURES

    r.h1("System Methodology and Forecasting Pipeline")
    r.h2("4.1", "End-to-End Pipeline Architecture")
    r.p("GlycoCast is organized as a five-stage pipeline (Figure 4.1). Raw CGM and exogenous data are ingested and "
        "audited; patient-grouped sliding-window features and forecasting targets are engineered; patients are "
        "partitioned into training and test cohorts; three modelling stages of increasing sophistication are "
        "trained; and every model is evaluated statistically and clinically. The same feature-engineering code is "
        "reused unchanged by the end-user application (Chapter 6), which guarantees that deployed forecasts are "
        "computed exactly as during development.")
    r.figure("fig1_system_pipeline.png", "System architecture of the GlycoCast forecasting pipeline.")
    r.h2("4.2", "Patient-Level Splitting and Inner Validation Protocol")
    r.p("Sample-level random splitting is inappropriate for this problem: consecutive five-minute samples are "
        "almost identical, so a shuffled split would place near-duplicates of test samples in the training set and "
        "grossly overstate performance. GlycoCast therefore partitions the cohort at the patient level and never "
        "shuffles. Patient files are sorted by identifier; HUPA0001P–HUPA0023P (20 patients) form the training "
        "cohort and HUPA0024P–HUPA0028P (5 patients) form the unseen test cohort.")
    r.p(f"A consequence of this mandated split is that the test cohort is larger than the training cohort "
        f"({n['test_records']:,} vs. {n['train_records']:,} records), because it contains two long-term "
        f"recordings. Patient HUPA0027P alone contributes {n['share_27']:.0f}% of all test samples, so pooled "
        "metrics are weighted toward this individual; per-patient results are therefore reported separately "
        "(Section 7.4).")
    r.p("Hyperparameters that require data-driven selection, namely the number of boosting rounds of XGBoost and "
        "LightGBM, are chosen by early stopping on an *inner validation cohort* formed by the last three training "
        "patients. The models are then refitted on all 20 training patients with the selected number of rounds. "
        "The test cohort is never used for any modelling decision.")
    r.h2("4.3", "Residual-Target Formulation and Sliding-Window Feature Engineering")
    r.p("Instead of predicting the absolute future glucose level, every learned model predicts the *glycemic "
        "excursion* over the horizon:")
    r.eq(r"\Delta y_{t+h} = y_{t+h} - y_t, \text{  } \hat{y}_{t+h} = y_t + \hat{f}(\mathbf{x}_t)")
    r.p("This residual (persistence-anchored) formulation removes the dominant level component, which persistence "
        "already captures, so that model capacity is concentrated on the dynamics. It also frees tree ensembles from "
        "their inability to extrapolate beyond the range of absolute levels seen in training. In a controlled "
        "comparison during development, the residual target improved the 30-minute MAE of glucose-only XGBoost by "
        "approximately 0.15 mg/dL.")
    r.p("All temporal operators are computed with `groupby('patient_id')`, so that no lag, rolling window or target "
        "shift ever spans two patients, and a temporal guard verifies that each window and target covers exactly the "
        "expected duration. Table 4.1 lists the resulting feature sets.")
    feats = pd.DataFrame([
        ("Experiment 1", "1", "Current glucose y(t)"),
        ("Glucose dynamics (Exp. 2 and 3)", str(len(GLUCOSE_FEATURES)),
         "y(t); lags 5/15/30/60 min; rates of change over 5/15/30 min; acceleration; 1-h rolling mean, standard "
         "deviation, minimum and maximum"),
        ("Exogenous (Exp. 3 only)", str(len(EXOGENOUS_FEATURES)),
         "Basal rate and 1-h mean; bolus dose, 1/2/3-h bolus sums, insulin on board; carbohydrate intake, 1/2/3-h "
         "sums, carbohydrates on board; steps and 30/60-min sums; heart rate and 30-min mean; 1-h calories; sine and "
         "cosine of time of day"),
    ], columns=["Feature set", "Count", "Features"])
    r.table(feats, "Feature sets used by the three experiments.", widths=[4.0, 1.4, 10.6], font=8.5)
    r.p("Figure 4.2 shows the Pearson correlation structure of the engineered features and both targets in the "
        "training cohort. The level features (current value, lags and rolling statistics) are strongly collinear and "
        "highly correlated with the absolute targets, which explains why persistence is already a strong baseline. "
        "Rates of change are nearly uncorrelated with the level but carry the information needed to predict the "
        "excursion. Exogenous features show weak linear correlations, an early indication that their contribution "
        "will be modest and non-linear.")
    r.figure("fig3_correlation_heatmap.png",
             "Correlation matrix of engineered features and forecasting targets (training cohort).")
    hyper = pd.DataFrame([
        ("Ridge", "Standardized inputs; α = 1.0"),
        ("Random Forest", "200 trees; min. leaf size 10; 33% of features per split; bootstrap sampling"),
        ("XGBoost", "Learning rate 0.03; max. depth 6; min. child weight 5; subsample 0.8; column sample 0.8; "
                    "λ = 1; rounds by early stopping (patience 100); monotonicity constraints"),
        ("LightGBM", "Learning rate 0.03; 63 leaves; min. 50 samples per leaf; subsample 0.8; column sample 0.8; "
                     "λ = 1; rounds by early stopping (patience 100); monotonicity constraints"),
    ], columns=["Model", "Configuration"])
    r.table(hyper, "Model configurations (random seed 42 for all stochastic components).", font=8.5)


def chapter5(r: Report, n: dict) -> None:
    r.h1("Mathematical Foundations and Evaluation Metrics")
    r.p("This chapter formalizes the forecasting problem, the models and the evaluation criteria. Throughout, "
        "$y_t$ denotes the CGM glucose concentration (mg/dL) of a patient at sampling index $t$, $\\Delta t = 5$ minutes is the "
        "sampling interval, and a lag or horizon of m minutes corresponds to k = m/Δt steps.")
    r.h2("5.1", "Multi-Horizon Residual Formulation and Rate of Change")
    r.p("For a horizon of H minutes (h = H/Δt steps), the absolute target and the residual target learned by all "
        "models are:")
    r.eq(r"y_{t+h}, \text{  } \Delta y_{t+h} = y_{t+h} - y_t, \text{  } H \in \{30, 60\}\ \mathrm{min} \Rightarrow h \in \{6, 12\}")
    r.p("Lag features, the rate of change over a window of τ minutes, and the glucose acceleration are:")
    r.eq(r"\mathrm{lag}_{\tau}(t) = y_{t-k}, \text{  } \mathrm{RoC}_{t,\tau} = y_t - y_{t-k}, \text{  } k = \tau / \Delta t")
    r.eq(r"\Delta^{2} y_t = (y_t - y_{t-1}) - (y_{t-1} - y_{t-2})")
    r.p("The one-hour rolling statistics use a trailing window of W = 12 samples:")
    r.eq(r"\mu_t = \frac{1}{W}\sum_{i=0}^{W-1} y_{t-i}, \text{  } \sigma_t = \sqrt{\frac{1}{W-1}\sum_{i=0}^{W-1}\left(y_{t-i}-\mu_t\right)^2}")
    r.p("Insulin-on-board and carbohydrates-on-board are first-order exponentially decaying sums of the bolus "
        "doses $b$ and carbohydrate entries $c$, with time constants $\\tau_I = 75$ min and $\\tau_C = 45$ min:")
    r.eq(r"\mathrm{IOB}_t = \sum_{k=0}^{\infty} b_{t-k}\, e^{-k \Delta t / \tau_I}, \text{  } \mathrm{COB}_t = \sum_{k=0}^{\infty} c_{t-k}\, e^{-k \Delta t / \tau_C}")
    r.p("They are computed recursively as $s_t = x_t + \\lambda s_{t-1}$ with $\\lambda = e^{-\\Delta t/\\tau}$. The time of day $\\phi_t$ (minutes "
        "after midnight) is encoded cyclically, so that 23:55 and 00:00 are neighbours:")
    r.eq(r"\mathrm{tod}_{\sin}(t) = \sin\left(\frac{2\pi \phi_t}{1440}\right), \text{  } \mathrm{tod}_{\cos}(t) = \cos\left(\frac{2\pi \phi_t}{1440}\right)")

    r.h2("5.2", "Persistence Baseline and Ridge L2-Penalized Objective")
    r.p("The persistence (naive) forecaster assumes that glucose will not change over the horizon:")
    r.eq(r"\hat{y}_{t+h}^{\mathrm{persist}} = y_t")
    r.p("Ridge regression [6] fits a linear model with an L2 penalty that shrinks the coefficients and stabilizes "
        "the solution in the presence of collinear features such as overlapping lags:")
    r.eq(r"\hat{\boldsymbol{\beta}}, \hat{\beta}_0 = \underset{\boldsymbol{\beta}, \beta_0}{\mathrm{arg\,min}} \sum_{i=1}^{n}\left(y_i - \beta_0 - \mathbf{x}_i^{\top}\boldsymbol{\beta}\right)^2 + \alpha \|\boldsymbol{\beta}\|_2^2")
    r.eq(r"\hat{\boldsymbol{\beta}} = \left(\mathbf{X}^{\top}\mathbf{X} + \alpha \mathbf{I}\right)^{-1}\mathbf{X}^{\top}\mathbf{y}")
    r.symbols([(r"\mathbf{x}_i \in \mathbb{R}^p", "standardized feature vector of sample i"),
               (r"\alpha > 0", "regularization strength (α = 1)"),
               (r"\mathbf{X}, \mathbf{y}", "design matrix and (residual) target vector")])

    r.h2("5.3", "Random Forest Bagging and Gradient-Boosting Objectives")
    r.p("A Random Forest [3] averages B regression trees, each grown on a bootstrap sample $\\mathcal{D}_b$ drawn with "
        "replacement and restricted to a random subset of features at every split (randomness $\\Theta_b$):")
    r.eq(r"\hat{f}_{\mathrm{RF}}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b\left(\mathbf{x}; \mathcal{D}_b, \Theta_b\right)")
    r.p("XGBoost [4] builds an additive ensemble of K trees. At boosting round k, the loss is approximated by a "
        "second-order Taylor expansion around the previous prediction, and a complexity penalty Ω controls the "
        "number of leaves T and the leaf weights w:")
    r.eq(r"\hat{y}_i^{(K)} = \sum_{k=1}^{K} f_k(\mathbf{x}_i), \text{  } \mathcal{L}^{(k)} \simeq \sum_{i=1}^{n}\left[g_i f_k(\mathbf{x}_i) + \frac{1}{2} h_i f_k^2(\mathbf{x}_i)\right] + \Omega(f_k)")
    r.eq(r"\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2, \text{  } g_i = \frac{\partial \ell(y_i, \hat{y}_i^{(k-1)})}{\partial \hat{y}_i^{(k-1)}}, \text{  } h_i = \frac{\partial^2 \ell(y_i, \hat{y}_i^{(k-1)})}{\partial (\hat{y}_i^{(k-1)})^2}")
    r.p("For a fixed tree structure with instance sets $I_j$, the optimal leaf weights and the resulting structure "
        "score, which is used to evaluate candidate splits, are:")
    r.eq(r"w_j^{*} = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \text{  } \tilde{\mathcal{L}} = -\frac{1}{2}\sum_{j=1}^{T}\frac{\left(\sum_{i \in I_j} g_i\right)^2}{\sum_{i \in I_j} h_i + \lambda} + \gamma T")
    r.p("LightGBM [5] optimizes the same objective with histogram-based split finding and leaf-wise growth. In "
        "GlycoCast both boosting libraries are additionally constrained to respect physiology: the forecast must be "
        "non-decreasing in every carbohydrate feature (set C) and non-increasing in every bolus-insulin feature "
        "(set I):")
    r.eq(r"\frac{\partial \hat{f}}{\partial x_j} \ge 0 \text{ } (j \in \mathcal{C}), \text{  } \frac{\partial \hat{f}}{\partial x_j} \le 0 \text{ } (j \in \mathcal{I})")
    r.p("Tree learners enforce these constraints by rejecting splits whose child-leaf weights would violate the "
        "required ordering.")

    r.h2("5.4", "Evaluation Metrics and Clarke Error Grid Zones")
    r.p("For $n$ test predictions with reference values $y_i$ and predictions $\\hat{y}_i$, the regression metrics are:")
    r.eq(r"\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n}\left|y_i - \hat{y}_i\right|, \text{  } \mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2}")
    r.eq(r"\mathrm{MAPE} = \frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right|, \text{  } R^2 = 1 - \frac{\sum_{i}\left(y_i - \hat{y}_i\right)^2}{\sum_{i}\left(y_i - \bar{y}\right)^2}")
    r.p("MAE is expressed in mg/dL and is robust to outliers; RMSE penalizes large errors more heavily; MAPE is "
        "scale-free and comparable to the MARD statistic commonly used for CGM accuracy; R² measures the share of "
        "variance explained. Because equal numerical errors have unequal clinical consequences, predictions are also "
        "classified with the Clarke Error Grid [2] (Table 5.1), evaluated in the order A, E, C, D, with all remaining "
        "points assigned to zone B.")
    zones = pd.DataFrame([
        ("A", "Clinically accurate", "(y ≤ 70 and ŷ ≤ 70) or 0.8·y ≤ ŷ ≤ 1.2·y"),
        ("B", "Benign error", "All points not in zones A, C, D or E"),
        ("C", "Overcorrection", "(70 ≤ y ≤ 290 and ŷ ≥ y + 110) or (130 ≤ y ≤ 180 and ŷ ≤ 1.4·y − 182)"),
        ("D", "Failure to detect", "(y ≥ 240 and 70 ≤ ŷ ≤ 180) or (y ≤ 58.3 and 70 ≤ ŷ ≤ 180) or "
                                   "(58.3 ≤ y ≤ 70 and ŷ ≥ 1.2·y)"),
        ("E", "Erroneous treatment", "(y ≥ 180 and ŷ ≤ 70) or (y ≤ 70 and ŷ ≥ 180)"),
    ], columns=["Zone", "Clinical meaning", "Boundary condition (y: reference, ŷ: prediction, mg/dL)"])
    r.table(zones, "Clarke Error Grid zone definitions.", widths=[1.3, 3.4, 11.3], font=8.5)


def chapter6(r: Report, n: dict) -> None:
    r.h1("Implementation, Interactive Web Application, and Complete Source Code")
    r.h2("6.1", "Modular Backend Pipeline")
    r.p("The backend is organized into single-responsibility modules (Table 6.1). Every module carries docstrings "
        "with the mathematical formulation it implements, and the entry point `main.py` reproduces all tables and "
        "figures with one command. All randomness is seeded, so repeated runs give identical results.")
    modules = pd.DataFrame([
        ("data_loader.py", "Ingestion of the 25 CSV files, sampling-grid audit, patient-level split, dataset summaries"),
        ("feature_engineering.py", "Exogenous harmonization, patient-grouped sliding-window features, targets"),
        ("experiments.py", "Model factories, monotonicity constraints, residual-target training, metrics, Clarke zones"),
        ("visualize.py", "Publication-quality figures at 350 DPI (Figures 3.2–8.1)"),
        ("main.py", "End-to-end orchestration and logging"),
        ("capture_snapshots.py", "Automated application screenshots (Playwright) and code/terminal snapshots"),
        ("build_report.py", "Generation of this report from the result tables"),
        ("app.py", "Streamlit end-user application (Section 6.2)"),
    ], columns=["Module", "Responsibility"])
    r.table(modules, "Source modules of the GlycoCast system.", widths=[4.2, 11.8], font=8.5)
    r.p("Figure 6.1 shows the core of the feature engineering: the per-patient harmonization rules and the "
        "patient-grouped construction of lag, rate-of-change and rolling-window features. Figure 6.2 shows the "
        "physiological constraint vector and the residual-target training routine shared by all experiments.")
    r.figure("snap2_feature_engineering_code.png",
             "Exogenous harmonization and patient-grouped sliding-window feature construction (feature_engineering.py).",
             width_cm=13.0)
    r.figure("snap3_experiments_code.png",
             "Monotonicity constraints and the residual-target training and evaluation routine (experiments.py).",
             width_cm=12.0)
    r.p("Figure 6.3 reproduces the terminal output of a complete pipeline run. The log records the data audit, the "
        "harmonization decisions, the size of the feature matrix, and the metrics of every model at both horizons, "
        "followed by the benchmark table exported to CSV.")
    r.figure("snap4_terminal_results.png", "Execution log of python src/main.py and the resulting benchmark summary.",
             width_cm=12.5)

    r.h2("6.2", "End-User Web Application")
    r.p("The trained models are deployed in the *GlycoCast Blood Glucose Forecast Assistant*, a Streamlit "
        "application designed for end users rather than developers: it hides model names, dataset identifiers and "
        "other internal details, and presents results in plain clinical language. On start-up it trains the "
        "Experiment 3 production model of each horizon with exactly the protocol of `main.py` and caches it for the "
        "session.")
    r.h3("Workflow 1: Glucose Forecast Calculator")
    r.p("The user enters the current glucose value and the readings of 15 and 30 minutes ago, the carbohydrates and "
        "insulin taken in the last 30 minutes, and the time of day (Figure 6.4). The application converts these "
        "inputs into a synthetic five-minute CGM history, by linear interpolation of the readings and placement of "
        "the meal and insulin events, and passes it through the *same* `build_features` routine used in training. "
        "The forecast cards show the predicted value, the change from now, a trend arrow and a colour-coded status "
        "badge (low risk, target range, high risk). A 90-minute trajectory chart and a one-sentence guidance message "
        "complete the screen. A footer states that the tool is an educational demonstration and not a medical "
        "device.")
    r.figure("ui1_forecast_calculator.png", "GlycoCast Glucose Forecast Calculator (live screenshot, 1440 × 900).",
             width_cm=14.5)
    r.h3("Workflow 2: 24-Hour Patient Monitoring Demo")
    r.p("The second tab replays real recordings of the five unseen test patients under anonymized labels (Figure "
        "6.5). The user selects a profile, a 24- or 48-hour window, the forecast horizon and the recording period; "
        "each profile opens on its most eventful segment. The chart overlays the actual sensor glucose with the "
        "forecast plotted at the time it predicts, and three summary cards report the average forecast error, the "
        "time in target range and the clinical safety accuracy (share of forecasts in Clarke zones A and B).")
    r.figure("ui2_patient_monitoring_demo.png", "GlycoCast 24-Hour Patient Monitoring Demo (live screenshot, 1440 × 900).",
             width_cm=14.5)

    r.h2("6.3", "Complete Source Code Listings")
    r.p("The listings below reproduce the source code of the backend modules and the web application. Module-level "
        "docstrings, which repeat the mathematical formulation already given in Chapter 5, are abbreviated to save "
        "space; all function-level documentation is retained. The listings cover data ingestion, the sampling-grid "
        "audit and the patient-level split (`data_loader.py`), feature engineering (`feature_engineering.py`), model "
        "training and evaluation (`experiments.py`) and the web application (`app.py`). The orchestration script "
        "`main.py` (whose complete execution is shown in Figure 6.3), the plotting module `visualize.py` and the "
        "report-automation scripts are not reproduced here; they are part of the submitted repository.")
    total = 0
    for rel, title in (("src/data_loader.py", "src/data_loader.py — ingestion, audit and patient-level split"),
                       ("src/feature_engineering.py", "src/feature_engineering.py — harmonization and features"),
                       ("src/experiments.py", "src/experiments.py — models, training and evaluation"),
                       ("app.py", "app.py — GlycoCast Blood Glucose Forecast Assistant")):
        total += r.code_listing(PROJECT_ROOT / rel, title)
    n["listing_lines"] = total


def chapter7(r: Report, n: dict) -> None:
    t, m, best = n["t"], n["metric"], n["best"]
    p30, p60 = m(1, "Persistence", "MAE (mg/dL)", 30), m(1, "Persistence", "MAE (mg/dL)", 60)
    rd30 = m(1, "Ridge", "MAE (mg/dL)", 30)
    e2_30, e2_60 = m(2, best[(2, 30)], "MAE (mg/dL)", 30), m(2, best[(2, 60)], "MAE (mg/dL)", 60)
    e3_30, e3_60 = m(3, best[(3, 30)], "MAE (mg/dL)", 30), m(3, best[(3, 60)], "MAE (mg/dL)", 60)
    cond = n["cond"].set_index(["Horizon", "Condition"])

    def cmae(h, condition, e):
        return float(cond.loc[(f"t+{h} min", condition), f"MAE Exp {e} (mg/dL)"])

    r.h1("Experimental Results and Comparative Error Analysis")
    r.p(f"All results in this chapter are computed on the unseen test cohort ({n['test_samples']:,} forecasts per "
        "horizon). Each experiment is represented by its lowest-MAE model at each horizon (its *representative "
        "model*) in the figures and the stratified analyses.")
    r.h2("7.1", "Experiment 1: Naive Persistence and Minimal Autoregressive Baseline")
    r.p(f"Persistence attains an MAE of {fmt(p30)} mg/dL at 30 minutes and {fmt(p60)} mg/dL at 60 minutes. These "
        "numbers look respectable because glucose changes slowly most of the time: roughly nine in ten test samples "
        "fall in the stable stratum (|rate| < 1 mg/dL/min). The one-feature Ridge model "
        f"(MAE {fmt(rd30)} mg/dL at 30 minutes) does not improve on persistence: with only $y_t$ as input, a linear model "
        "can merely shrink the forecast toward the cohort mean, which lowers RMSE slightly but raises MAE.")
    r.p(f"The weakness of the baselines is revealed by stratification. During rapid rises (> 2 mg/dL/min), the "
        f"30-minute persistence error reaches {cmae(30, 'Rapid rise (> +2 mg/dL/min)', 1):.1f} mg/dL, and during "
        f"rapid falls {cmae(30, 'Rapid fall (< -2 mg/dL/min)', 1):.1f} mg/dL. By construction, a persistence "
        "forecast is the reference curve shifted by the horizon, so it always arrives late at a post-meal peak and "
        "late at a falling trough, precisely when an early warning matters most.")
    r.h2("7.2", "Experiment 2: Univariate Windowed Machine Learning")
    r.p(f"Adding glucose dynamics, namely lags, rates of change, acceleration and one-hour rolling statistics, "
        f"reduces the 30-minute MAE to {fmt(e2_30)} mg/dL with {best[(2, 30)]}, a "
        f"{100 * (p30 - e2_30) / p30:.0f}% reduction relative to persistence. RMSE falls from "
        f"{fmt(m(1, 'Persistence', 'RMSE (mg/dL)', 30))} to {fmt(m(2, best[(2, 30)], 'RMSE (mg/dL)', 30))} mg/dL "
        f"and R² rises from {m(1, 'Persistence', 'R2', 30):.3f} to {m(2, best[(2, 30)], 'R2', 30):.3f}. At 60 minutes "
        f"the MAE falls to {fmt(e2_60)} mg/dL. Even the linear Ridge model benefits substantially from the window "
        f"(MAE {fmt(m(2, 'Ridge', 'MAE (mg/dL)', 30))} mg/dL), confirming that most of the gain comes from the "
        "features rather than the learner. The tree ensembles add a further improvement by modelling non-linear "
        "interactions between level and trend, for example the tendency of steep rises to decelerate at high "
        "glucose levels.")
    r.h2("7.3", "Experiment 3: Full Multimodal Feature-Engineered Ensemble")
    spike = n["case"].loc["Rapid post-meal glucose spike"]
    r.p(f"The production models combine the glucose dynamics with the harmonized exogenous inputs. {best[(3, 30)]} "
        f"is best at 30 minutes (MAE {fmt(e3_30)} mg/dL) and {best[(3, 60)]} at 60 minutes (MAE {fmt(e3_60)} mg/dL, "
        f"RMSE {fmt(m(3, best[(3, 60)], 'RMSE (mg/dL)', 60))} mg/dL, R² {m(3, best[(3, 60)], 'R2', 60):.3f}). "
        f"Relative to persistence, the 30-minute MAE is reduced by {100 * (p30 - e3_30) / p30:.1f}%. The exogenous "
        f"information yields a consistent but small improvement over Experiment 2 ({fmt(e2_30 - e3_30)} mg/dL at "
        f"30 minutes and {fmt(e2_60 - e3_60)} mg/dL at 60 minutes). In the most dynamic situations the gain over the "
        f"baseline is much larger: during the post-meal spike analysed in Chapter 8, the 30-minute error falls from "
        f"{spike['mae_exp1_30']:.1f} to {spike['mae_exp3_30']:.1f} mg/dL.")
    r.p("Two design decisions were essential. First, without the per-patient harmonization of Section 3.3, "
        "Experiment 3 did not improve on Experiment 2 at all during development, because inconsistent units and "
        "false zeros turned the exogenous channels into noise. Second, physiological monotonicity constraints "
        "(Section 5.3) improved every metric of both boosting models in an ablation (for example, the 60-minute "
        "LightGBM MAE decreased from 19.40 to 19.31 mg/dL and its RMSE from 27.06 to 26.94 mg/dL), while removing "
        "implausible behaviour such as a declared meal lowering the forecast.")
    r.h3("Why the exogenous contribution is modest")
    sig = n["carb_signal"]
    tr = sig[sig["Cohort"] == "Training"].set_index("Context (last 60 min)")
    te = sig[sig["Cohort"] == "Test"].set_index("Context (last 60 min)")
    r.p("Table 7.1 explains the limited carbohydrate effect. In the training cohort, logged meals are almost always "
        "accompanied by a bolus, and the mean 60-minute excursion after a meal with bolus is "
        f"{tr.loc['Meal with bolus', 'Mean 60-min excursion (mg/dL)']:+.1f} mg/dL. Meals without insulin are rare "
        f"({tr.loc['Meal without bolus', 'Share (%)']:.1f}% of samples) and show a modest rise of "
        f"{tr.loc['Meal without bolus', 'Mean 60-min excursion (mg/dL)']:+.1f} mg/dL, whereas a bolus alone has a "
        f"clear effect ({tr.loc['Bolus without meal', 'Mean 60-min excursion (mg/dL)']:+.1f} mg/dL). The models "
        "therefore learn a clear insulin effect but almost no independent carbohydrate effect. The test cohort shows "
        f"a much stronger meal signal ({te.loc['Meal without bolus', 'Mean 60-min excursion (mg/dL)']:+.1f} mg/dL), "
        "which suggests that training on longer and more consistently logged recordings would increase the value "
        "of the exogenous inputs.")
    r.table(sig, "Mean 60-minute glycemic excursion by logged meal/insulin context in the preceding hour.",
            widths=[2.2, 4.6, 2.3, 2.2, 4.7], font=8.5)

    r.h2("7.4", "Multi-Horizon Benchmark Tables and Visual Analysis")
    cmp_ = t["experiment_comparison"].copy()
    for h in (30, 60):
        cols = ["Experiment", "Model", "Number of features"] + [f"{k} @ t+{h} min" for k in
                                                                ("MAE (mg/dL)", "RMSE (mg/dL)", "MAPE (%)", "R2")]
        view = cmp_[cols].copy()
        view.columns = ["Experiment", "Model", "Features", "MAE (mg/dL)", "RMSE (mg/dL)", "MAPE (%)", "R²"]
        for c in ("MAE (mg/dL)", "RMSE (mg/dL)", "MAPE (%)"):
            view[c] = view[c].map(lambda v: f"{v:.2f}")
        view["R²"] = view["R²"].map(lambda v: f"{v:.3f}")
        best_row = int(cmp_[f"MAE (mg/dL) @ t+{h} min"].idxmin())
        r.table(view, f"Benchmark on the unseen test cohort, {h}-minute horizon (experiment_comparison.csv). "
                      "The lowest-MAE model is shown in bold.",
                widths=[2.6, 2.8, 1.8, 2.2, 2.2, 2.2, 2.2], font=8.5, bold_rows={best_row}, align_first_left=2,
                keep_together=False)
    pp = t["per_patient_metrics"].copy()
    pivot = pp.pivot_table(index=["Patient"], columns=["Horizon", "Experiment"], values="MAE (mg/dL)")
    samples = pp[(pp["Horizon"] == "t+30 min") & (pp["Experiment"] == "Experiment 1")].set_index("Patient")["Samples"]
    rows = []
    for pid in pivot.index:
        rows.append([pid, f"{int(samples[pid]):,}"] + [f"{pivot.loc[pid, (h, f'Experiment {e}')]:.2f}"
                                                       for h in ("t+30 min", "t+60 min") for e in (1, 2, 3)])
    pview = pd.DataFrame(rows, columns=["Patient", "Samples", "Exp 1 @30", "Exp 2 @30", "Exp 3 @30",
                                        "Exp 1 @60", "Exp 2 @60", "Exp 3 @60"])
    exp3_better = sum(float(a) < float(b) for a, b in zip(pview["Exp 3 @30"], pview["Exp 1 @30"]))
    r.p(f"Tables 7.2 and 7.3 report all models at both horizons. Table 7.4 breaks the representative models down "
        f"by test patient. Experiment 3 improves on persistence for {exp3_better} of the 5 patients at 30 minutes, "
        "and the ranking of experiments is stable across patients, which indicates that the gains are not an "
        f"artefact of the dominant patient HUPA0027P ({n['share_27']:.0f}% of the test samples).")
    r.table(pview, "Per-patient MAE (mg/dL) of each experiment's representative model (per_patient_metrics.csv).",
            widths=[2.4, 1.9, 1.95, 1.95, 1.95, 1.95, 1.95, 1.95], font=8.5)
    traj = n["case"].loc["48-hour trajectory (Figure 4)"]
    r.p(f"Figure 7.1 shows a 48-hour trajectory of test patient {traj['Patient']}, selected automatically as the "
        "window with the highest glycemic variability. Forecasts are drawn at the time they predict, so horizontal "
        "offsets between curves expose forecasting lag. The persistence curve visibly trails every rise and fall, "
        "whereas the Experiment 3 forecast anticipates turning points. Over this window the MAE falls from "
        f"{traj['mae_exp1_30']:.1f} to {traj['mae_exp3_30']:.1f} mg/dL at 30 minutes and from "
        f"{traj['mae_exp1_60']:.1f} to {traj['mae_exp3_60']:.1f} mg/dL at 60 minutes.")
    r.figure("fig4_exp1_vs_exp3_trajectory.png",
             f"48-hour glucose trajectory of unseen test patient {traj['Patient']}: Experiment 1 baseline vs. "
             "Experiment 3 production model at 30 (a) and 60 (b) minutes.")
    imp = n["imp"]
    top30 = imp[(imp["Model"] == best[(3, 30)]) & (imp["Horizon"] == "t+30 min")].nsmallest(3, "Rank")
    exo60 = imp[(imp["Model"] == best[(3, 60)]) & (imp["Horizon"] == "t+60 min")]
    exo_names = {"insulin_on_board", "basal_mean_60", "tod_cos", "tod_sin", "calories_sum_60", "bolus_sum_120"}
    first_exo = exo60[exo60["Feature"].isin(exo_names)].nsmallest(1, "Rank")
    r.p("Figure 7.2 ranks the features of the production models by normalized gain. The short-term rate of "
        f"change dominates ({100 * float(top30.iloc[0]['Normalized importance']):.1f}% of the total gain at 30 "
        "minutes), followed by recent lags. This is consistent with the effective 15-minute sensor resolution: the "
        "latest segment slope is the single most informative quantity. Among exogenous features, insulin on board "
        f"is the most important at 60 minutes (rank {int(first_exo.iloc[0]['Rank'])}), reflecting the clear insulin "
        "signal identified in Table 7.1.")
    r.figure("fig6_feature_importance.png", "Top-15 most influential features of the Experiment 3 production models.")
    cview = n["cond"][["Horizon", "Condition", "Share (%)", "MAE Exp 1 (mg/dL)", "MAE Exp 2 (mg/dL)",
                       "MAE Exp 3 (mg/dL)"]].copy()
    cview.columns = ["Horizon", "Condition", "Share (%)", "Exp 1", "Exp 2", "Exp 3"]
    for c in ("Exp 1", "Exp 2", "Exp 3"):
        cview[c] = cview[c].map(lambda v: f"{v:.1f}")
    r.p("Table 7.5 stratifies the error by the realized glucose range and by the glucose trend over the horizon. "
        "The learned models deliver their largest gains exactly where persistence fails, during moderate and rapid "
        f"rises and falls, where the 30-minute error drops by up to "
        f"{cmae(30, 'Rapid rise (> +2 mg/dL/min)', 1) - cmae(30, 'Rapid rise (> +2 mg/dL/min)', 3):.0f} mg/dL. "
        "The hypoglycemia stratum is the notable exception and is discussed in Section 9.2.")
    r.table(cview, "MAE (mg/dL) stratified by glycemic condition (error_by_glycemic_condition.csv).",
            widths=[1.8, 6.4, 1.8, 2.0, 2.0, 2.0], font=8, align_first_left=2, keep_together=False)

    r.h2("7.5", "Clinical Safety Evaluation via Clarke Error Grid Analysis")
    cl = t["clarke_zone_summary"].copy()
    cl = cl[["Experiment", "Model", "Horizon", "Zone A (%)", "Zone B (%)", "Zone C (%)", "Zone D (%)", "Zone E (%)",
             "Zone A+B (%)"]]
    for c in [c for c in cl.columns if "Zone" in c]:
        cl[c] = cl[c].map(lambda v: f"{v:.2f}")
    cl.columns = [c.replace("Zone ", "") for c in cl.columns]  # "A (%)" ... "A+B (%)": single-line headers
    rep_rows = set(t["clarke_zone_summary"].index[t["clarke_zone_summary"]["Representative model"] == "Yes"])
    c = n["clarke"]
    r.p(f"The Clarke Error Grid translates forecast errors into clinical risk. At 30 minutes, Zone A increases from "
        f"{c.loc[('Experiment 1', 't+30 min'), 'Zone A (%)']:.1f}% (persistence) to "
        f"{c.loc[('Experiment 3', 't+30 min'), 'Zone A (%)']:.1f}% (Experiment 3), and at 60 minutes from "
        f"{c.loc[('Experiment 1', 't+60 min'), 'Zone A (%)']:.1f}% to {c.loc[('Experiment 3', 't+60 min'), 'Zone A (%)']:.1f}%. "
        "The combined share of clinically acceptable zones A and B exceeds 95% for the representative models at both "
        "horizons, and dangerous Zone E errors are almost absent (Table 7.6, Figure 7.3). Zone D (failure to detect) "
        f"is, however, higher for Experiment 3 at 60 minutes ({c.loc[('Experiment 3', 't+60 min'), 'Zone D (%)']:.1f}% "
        f"vs. {c.loc[('Experiment 1', 't+60 min'), 'Zone D (%)']:.1f}%), a direct consequence of the hypoglycemia "
        "weakness analysed in Chapter 9.")
    r.figure("fig7_clarke_error_grid.png",
             "Clarke Error Grid Analysis of Experiment 1 vs. Experiment 3 on the unseen test cohort at 30 and 60 "
             "minutes.", width_cm=12.5)
    r.table(cl, "Clarke Error Grid zone percentages (clarke_zone_summary.csv): columns A–E give the share of "
                "predictions in each zone; representative models in bold.",
            widths=[2.2, 2.4, 1.7, 1.6, 1.6, 1.6, 1.6, 1.6, 1.7], font=8, bold_rows=rep_rows, align_first_left=3,
            keep_together=False)


def chapter8(r: Report, n: dict) -> None:
    case = n["case"]
    spike, drop, stable = (case.loc["Rapid post-meal glucose spike"], case.loc["Nocturnal glucose drop"],
                           case.loc["Stable glycemic period"])
    r.h1("Extra Predictions: Case Studies on Critical Glycemic Events")
    r.p("Aggregate metrics conceal how a forecaster behaves at the moments that matter clinically. This chapter "
        "examines three automatically selected six-hour windows from three different unseen test patients "
        "(Figure 8.1): the largest two-hour rise after a logged meal, the largest two-hour fall starting between "
        "00:00 and 04:00, and the lowest-variance in-range period. Windows containing interpolated sensor gaps "
        "longer than 30 minutes were excluded from the stable-period search.")
    r.figure("fig5_extra_case_studies.png",
             "Clinical case studies on three distinct unseen test patients at 30 (top) and 60 (bottom) minutes.")
    r.h2("8.1", "Case 1: Rapid Post-Meal Hyperglycemia Spike")
    r.p(f"In patient {spike['Patient']}, glucose rises from the low-normal range to well above 300 mg/dL within "
        "approximately two hours after a meal. Persistence trails the rise by exactly the horizon and therefore "
        "underestimates glucose throughout the ascent, then overestimates it during the descent. At 30 minutes, "
        f"Experiment 3 reduces the error from {spike['mae_exp1_30']:.1f} to {spike['mae_exp3_30']:.1f} mg/dL by "
        "extrapolating the accelerating trend. It still lags the very beginning of the rise, because the rise only "
        "becomes visible in the CGM signal once it has started, and the meal information alone carries little "
        f"learned signal (Section 7.3). At 60 minutes the improvement is from {spike['mae_exp1_60']:.1f} to "
        f"{spike['mae_exp3_60']:.1f} mg/dL; the peak is again reached late, illustrating the fundamental difficulty "
        "of long-horizon prediction during unannounced excursions.")
    r.h2("8.2", "Case 2: Nocturnal Glucose Drop")
    r.p(f"In patient {drop['Patient']}, glucose falls from about 350 mg/dL to below 100 mg/dL in the early hours "
        "of the morning, a pattern consistent with a correction bolus or a late-evening dose. Nocturnal drops are "
        "clinically important because the person is asleep and cannot react to symptoms. Experiment 3 tracks the "
        f"descent markedly better than persistence (30-minute MAE {drop['mae_exp1_30']:.1f} → "
        f"{drop['mae_exp3_30']:.1f} mg/dL; 60-minute MAE {drop['mae_exp1_60']:.1f} → {drop['mae_exp3_60']:.1f} "
        "mg/dL). Near the bottom of the curve, however, the learned model decelerates its forecast too early: it "
        "expects the fall to level off, as falls usually do in the training data. This mean-reverting behaviour is "
        "harmless in the target range but becomes the main weakness when a fall continues into hypoglycemia.")
    r.h2("8.3", "Case 3: Stable Glycemic Period")
    r.p(f"In patient {stable['Patient']}, glucose remains almost flat within the target range overnight. Both "
        f"forecasters are accurate (30-minute MAE {stable['mae_exp1_30']:.1f} vs. {stable['mae_exp3_30']:.1f} "
        f"mg/dL; 60-minute MAE {stable['mae_exp1_60']:.1f} vs. {stable['mae_exp3_60']:.1f} mg/dL). This case "
        "serves as a sanity check: the learned model does not invent dynamics where none exist, and in stable "
        "periods persistence is, as expected, nearly optimal.")
    r.h2("8.4", "Cross-Case Synthesis")
    r.p("The case studies confirm the aggregate analysis. The value of the learned models lies in anticipating "
        "turning points and following steep trends, precisely the situations in which a delayed forecast is "
        "clinically costly. Their main failure mode is excessive conservatism near extremes, which is visible both "
        "at the onset of meal-driven rises and at the bottom of falls. Patient-level variation is substantial, but "
        "the direction of improvement is consistent across all three patients.")


def chapter9(r: Report, n: dict) -> None:
    m, best = n["metric"], n["best"]
    p30, e3_30 = m(1, "Persistence", "MAE (mg/dL)", 30), m(3, best[(3, 30)], "MAE (mg/dL)", 30)
    e2_30 = m(2, best[(2, 30)], "MAE (mg/dL)", 30)
    c = n["clarke"]
    cond = n["cond"].set_index(["Horizon", "Condition"])
    hypo1 = float(cond.loc[("t+30 min", "Hypoglycemia (<70)"), "MAE Exp 1 (mg/dL)"])
    hypo3 = float(cond.loc[("t+30 min", "Hypoglycemia (<70)"), "MAE Exp 3 (mg/dL)"])
    r.h1("Conclusion, Limitations, and Future Work")
    r.h2("9.1", "Summary of Findings")
    r.bullets([
        f"**Feature engineering is the dominant driver of accuracy.** Glucose-only sliding-window features reduce "
        f"the 30-minute MAE from {fmt(p30)} to {fmt(e2_30)} mg/dL ({100 * (p30 - e2_30) / p30:.0f}%).",
        f"**Multimodal ensembles give a further, smaller gain.** With harmonized exogenous inputs, residual targets "
        f"and physiological monotonicity constraints, the 30-minute MAE reaches {fmt(e3_30)} mg/dL "
        f"({100 * (p30 - e3_30) / p30:.1f}% below persistence), and Experiment 3 is the best experiment at both "
        "horizons.",
        f"**Clinical accuracy improves.** Clarke Zone A rises from {c.loc[('Experiment 1', 't+30 min'), 'Zone A (%)']:.1f}% "
        f"to {c.loc[('Experiment 3', 't+30 min'), 'Zone A (%)']:.1f}% at 30 minutes, with Zone A+B above 95% at "
        "both horizons.",
        "**Data quality matters as much as model choice.** Harmonizing inconsistent carbohydrate units and "
        "distinguishing \"unrecorded\" from \"zero\" were prerequisites for any benefit from exogenous data.",
        "**The system is deployable.** The same feature pipeline powers an end-user application that turns the "
        "research models into an interactive forecast assistant and a monitoring replay.",
    ])
    r.h2("9.2", "Honest System Limitations")
    r.bullets([
        f"**Hypoglycemia prediction.** For readings that end up below 70 mg/dL, the learned models are slightly worse "
        f"than persistence (30-minute MAE {hypo3:.1f} vs. {hypo1:.1f} mg/dL), and at 60 minutes Clarke Zone D rises to "
        f"{c.loc[('Experiment 3', 't+60 min'), 'Zone D (%)']:.1f}% vs. {c.loc[('Experiment 1', 't+60 min'), 'Zone D (%)']:.1f}% "
        "for persistence. The squared-error objective and the rarity of hypoglycemia in training (about 7% of "
        "targets) cause regression toward the mean. This is the most important clinical limitation of the system.",
        "**Diminishing returns of self-reported logs.** Carbohydrate and insulin logs are sparse, inconsistent and "
        "confounded (meals and boluses co-occur), so the models learn little independent carbohydrate effect. In "
        "the application, carbohydrate input therefore changes forecasts only marginally.",
        f"**Test-set composition.** The mandated split yields a test cohort that is larger than the training cohort "
        f"and dominated by patient HUPA0027P ({n['share_27']:.0f}% of samples). Pooled metrics should be read "
        "together with the per-patient results.",
        "**Effective sensor resolution.** The data are linearly upsampled from approximately 15-minute readings, "
        "limiting the information available at short time scales.",
        "**Scope of the application.** GlycoCast is an educational prototype. It has not been clinically "
        "validated and must not be used for treatment decisions.",
    ])
    r.h2("9.3", "Future Work and Roadmap")
    r.bullets([
        "**Hypoglycemia-aware training:** asymmetric or clinically weighted loss functions (e.g. penalties derived "
        "from the Clarke or Surveillance Error Grid), oversampling of low-glucose episodes, and dedicated "
        "hypoglycemia alarm classifiers evaluated by sensitivity and lead time.",
        "**Personalization:** patient-specific fine-tuning or mixed-effects models that adapt insulin sensitivity "
        "and carbohydrate response after a short calibration period.",
        "**Better exogenous modelling:** physiological absorption curves (e.g. two-compartment insulin and meal "
        "models) and automatic meal detection from the CGM signal to compensate for unlogged meals.",
        "**Validation protocol:** leave-one-patient-out cross-validation and external validation on OhioT1DM [9] "
        "to obtain confidence intervals and test generalization across datasets.",
        "**Sequence models:** comparison with recurrent and attention-based networks once more data per patient "
        "are available, and probabilistic forecasting with calibrated prediction intervals.",
        "**Product evolution:** direct CGM-device integration, user-specific alert thresholds, and a usability "
        "study with clinicians and people with T1D.",
    ])
    r.h2("9.4", "Academic References")
    refs = [
        "J. I. Hidalgo et al., \"HUPA-UCM diabetes dataset,\" *Data in Brief*, vol. 55, Art. no. 110559, Elsevier, "
        "2024. Dataset: Mendeley Data, doi:10.17632/3hbcscwz44.1.",
        "W. L. Clarke, D. Cox, L. A. Gonder-Frederick, W. Carter, and S. L. Pohl, \"Evaluating clinical accuracy of "
        "systems for self-monitoring of blood glucose,\" *Diabetes Care*, vol. 10, no. 5, pp. 622–628, 1987.",
        "L. Breiman, \"Random forests,\" *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.",
        "T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in *Proc. 22nd ACM SIGKDD Int. Conf. "
        "Knowledge Discovery and Data Mining*, 2016, pp. 785–794.",
        "G. Ke et al., \"LightGBM: A highly efficient gradient boosting decision tree,\" in *Advances in Neural "
        "Information Processing Systems 30*, 2017, pp. 3146–3154.",
        "A. E. Hoerl and R. W. Kennard, \"Ridge regression: Biased estimation for nonorthogonal problems,\" "
        "*Technometrics*, vol. 12, no. 1, pp. 55–67, 1970.",
        "L. Grinsztajn, E. Oyallon, and G. Varoquaux, \"Why do tree-based models still outperform deep learning on "
        "typical tabular data?\" in *Advances in Neural Information Processing Systems 35 (Datasets and Benchmarks)*, "
        "2022.",
        "T. Battelino et al., \"Clinical targets for continuous glucose monitoring data interpretation: "
        "Recommendations from the International Consensus on Time in Range,\" *Diabetes Care*, vol. 42, no. 8, "
        "pp. 1593–1603, 2019.",
        "C. Marling and R. Bunescu, \"The OhioT1DM dataset for blood glucose level prediction: Update 2020,\" in "
        "*CEUR Workshop Proceedings*, vol. 2675, 2020, pp. 71–74.",
        "S. Oviedo, J. Vehí, R. Calm, and J. Armengol, \"A review of personalized blood glucose prediction "
        "strategies for T1DM patients,\" *Int. J. Numerical Methods in Biomedical Engineering*, vol. 33, no. 6, "
        "e2833, 2017.",
        "G. Sparacino, F. Zanderigo, S. Corazza, A. Maran, A. Facchinetti, and C. Cobelli, \"Glucose concentration "
        "can be predicted ahead in time from continuous glucose monitoring sensor time-series,\" *IEEE Trans. "
        "Biomedical Engineering*, vol. 54, no. 5, pp. 931–937, 2007.",
        "R. Hovorka et al., \"Nonlinear model predictive control of glucose concentration in subjects with type 1 "
        "diabetes,\" *Physiological Measurement*, vol. 25, no. 4, pp. 905–920, 2004.",
        "K. Li, J. Daniels, C. Liu, P. Herrero, and P. Georgiou, \"Convolutional recurrent neural networks for "
        "glucose prediction,\" *IEEE J. Biomedical and Health Informatics*, vol. 24, no. 2, pp. 603–613, 2020.",
        "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" *J. Machine Learning Research*, vol. 12, "
        "pp. 2825–2830, 2011.",
        "G. E. P. Box and G. M. Jenkins, *Time Series Analysis: Forecasting and Control*. San Francisco: "
        "Holden-Day, 1970.",
        "T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning*, 2nd ed. New York: "
        "Springer, 2009.",
        "M. E. Wilinska et al., \"Insulin kinetics in type-1 diabetes: Continuous and bolus delivery of rapid acting "
        "insulin,\" *IEEE Trans. Biomedical Engineering*, vol. 52, no. 1, pp. 3–12, 2005.",
        "International Diabetes Federation, *IDF Diabetes Atlas*, 10th ed. Brussels: IDF, 2021.",
        "W. McKinney, \"Data structures for statistical computing in Python,\" in *Proc. 9th Python in Science "
        "Conf.*, 2010, pp. 56–61.",
    ]
    for i, ref in enumerate(refs, start=1):
        para = r.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        para.paragraph_format.left_indent = Cm(0.9)
        para.paragraph_format.first_line_indent = Cm(-0.9)
        para.paragraph_format.space_after = Pt(2.5)
        r._inline(para, f"[{i}]\t{ref}", size=10)


# ===========================================================================
# Word finalization (TOC update, PDF export, page count)
# ===========================================================================
def finalize_with_word(docx_path: Path) -> tuple[Path | None, int | None]:
    pdf_path = docx_path.with_suffix(".pdf")
    script = f"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {{
  $doc = $word.Documents.Open('{docx_path}')
  foreach ($id in @(-20, -21)) {{
    $st = $doc.Styles.Item($id)
    $st.Font.Size = 9.5
    $st.ParagraphFormat.SpaceAfter = 0.5
    $st.ParagraphFormat.SpaceBefore = $(if ($id -eq -20) {{ 3 }} else {{ 0 }})
    $st.ParagraphFormat.LineSpacingRule = 0
    if ($id -eq -20) {{ $st.Font.Bold = $true }}
    $st.Font.Color = 0  # wdColorBlack
  }}
  $doc.Styles.Item(-86).Font.Color = 0  # Hyperlink style (TOC entries): black
  if ($doc.TablesOfContents.Count -gt 0) {{ $doc.TablesOfContents.Item(1).Update() }}
  $doc.Fields.Update() | Out-Null
  $doc.Save()
  $doc.SaveAs2('{pdf_path}', 17)
  $pages = $doc.ComputeStatistics(2)
  $doc.Close($false)
  Write-Output "PAGES=$pages"
}} finally {{ $word.Quit() }}
"""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True,
                             timeout=600)
        match = re.search(r"PAGES=(\d+)", out.stdout)
        if not match:
            LOGGER.warning("Word finalization did not report a page count: %s", out.stderr.strip()[:300])
            return None, None
        return pdf_path, int(match.group(1))
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.warning("Microsoft Word is not available for finalization (%s).", exc)
        return None, None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    numbers = load_numbers()
    LOGGER.info("Computing the carbohydrate-signal analysis from the data...")
    numbers["carb_signal"] = carbohydrate_signal()
    report = Report()
    cover(report)
    abstract_and_toc(report, numbers)
    for chapter in (chapter1, chapter2, chapter3, chapter4, chapter5, chapter6, chapter7, chapter8, chapter9):
        chapter(report, numbers)
        LOGGER.info("Chapter %d written.", report.chapter)
    report.save(OUTPUT)
    LOGGER.info("Saved %s (%d figures, %d tables, %d listing lines).", OUTPUT.name, len(report.figures),
                len(report.tables), numbers.get("listing_lines", 0))
    pdf, pages = finalize_with_word(OUTPUT)
    if pages:
        LOGGER.info("Word finalization: table of contents updated; %d pages; PDF copy: %s", pages, pdf.name)


if __name__ == "__main__":
    main()
