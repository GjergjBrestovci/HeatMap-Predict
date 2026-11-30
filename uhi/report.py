"""Report: build `docs/report.pdf` from `docs/report.md`.

Usage (from the repository root):
    pip install markdown weasyprint        # not needed by the analysis itself
    python -m uhi.report [--source docs/report.md] [--out docs/report.pdf] [--preview docs/report_page1.png]

The Markdown file is the report; this only lays it out on A4 pages. The fonts are
the DejaVu files that come with matplotlib, the same as in the figures, so the
pages break the same way on every machine. The PDF's keywords carry the SHA-256
of the Markdown it was built from; the tests use it to notice a PDF that was not
rebuilt after the text changed. `--preview` writes the first page as a PNG and
needs `pdftoppm` (poppler-utils); without it that step is skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

DIGEST_LABEL = "source-sha256:"
FONTS = {  # family, weight, style -> file in matplotlib's font folder
    ("Report Sans", "normal", "normal"): "DejaVuSans.ttf",
    ("Report Sans", "bold", "normal"): "DejaVuSans-Bold.ttf",
    ("Report Sans", "normal", "italic"): "DejaVuSans-Oblique.ttf",
    ("Report Sans", "bold", "italic"): "DejaVuSans-BoldOblique.ttf",
    ("Report Mono", "normal", "normal"): "DejaVuSansMono.ttf",
}

STYLE = """
@page {
  size: A4;
  margin: 17mm 18mm 19mm;
  @bottom-center { content: counter(page) " / " counter(pages); font: 7.5pt "Report Sans"; color: #6f6d68; }
}
html { font: 9.3pt/1.4 "Report Sans"; color: #0b0b0b; }
body { margin: 0; }
h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 2mm; }
h1 + p { color: #52514e; font-size: 8.6pt; margin: 0 0 5mm; }
h1 + p em { font-style: normal; }
h2 { font-size: 12.5pt; margin: 4.5mm 0 2mm; padding-top: 2.5mm; border-top: 0.4pt solid #c3c2b7; break-after: avoid; }
p { margin: 0 0 2.2mm; }
p.label { break-after: avoid; }
section:last-child { break-inside: avoid; }
ul, ol { margin: 0 0 2.2mm; padding-left: 5mm; }
li { margin-bottom: 0.9mm; }
li > p { margin: 0; }
a { color: #1c5cab; text-decoration: none; }
code { font: 8.4pt "Report Mono"; }
table { border-collapse: collapse; width: 100%; margin: 1.5mm 0 3.2mm; font-size: 8.3pt; line-height: 1.3; break-inside: avoid; }
th, td { padding: 1.1mm 2mm 1.1mm 0; text-align: left; vertical-align: top; border-bottom: 0.3pt solid #e1e0d9; }
th { border-bottom: 0.6pt solid #52514e; }
th:last-child, td:last-child { padding-right: 0; }
tr { break-inside: avoid; }
table.long { break-inside: auto; font-size: 7.9pt; table-layout: fixed; }
table.long th, table.long td { padding-top: 0.9mm; padding-bottom: 0.9mm; }
table.long th:nth-child(1) { width: 22%; }
table.long th:nth-child(2) { width: 23%; }
table.long th:nth-child(3) { width: 21%; }
table.long th:nth-child(4) { width: 17%; }
figure { margin: 3mm 0 3.5mm; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 90mm; }
figcaption { margin-top: 1.2mm; font-size: 8.1pt; line-height: 1.35; color: #52514e; text-align: left; }
"""


def source_digest(text: str) -> str:
    """SHA-256 of the Markdown, the same on every platform's line endings."""
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def figures(html: str) -> str:
    """An image followed by a paragraph in italics becomes a figure with its caption."""
    pattern = re.compile(r"<p>(<img [^>]*>)</p>\s*<p><em>(.*?)</em></p>", re.DOTALL)
    return pattern.sub(r"<figure>\1<figcaption>\2</figcaption></figure>", html)


def labels(html: str) -> str:
    """A paragraph that is only a bold label ("Limits."), or that leads into a table, stays with what follows."""
    html = re.sub(r"<p>(<strong>[^<]*</strong></p>)", r'<p class="label">\1', html)
    return re.sub(r"<p>((?:(?!</p>).)*</p>\s*<table)", r'<p class="label">\1', html, flags=re.DOTALL)


def sections(html: str) -> str:
    """Everything from one second-level heading to the next is a section, so that the last one can stay whole."""
    head, *parts = re.split(r"(?=<h2>)", html)
    return head + "".join(f"<section>{part}</section>" for part in parts)


def long_tables(html: str, rows: int = 8) -> str:
    """Tables with more than `rows` rows may continue on the next page; short ones stay whole."""
    mark = lambda found: found.group(0).replace("<table>", '<table class="long">', 1)
    return re.sub(r"<table>(?:(?!</table>).)*</table>", lambda f: mark(f) if f.group(0).count("<tr>") > rows else f.group(0), html, flags=re.DOTALL)


def title_of(text: str) -> str:
    found = re.search(r"^# (.+)$", text, re.MULTILINE)
    if not found:
        raise SystemExit("The report needs a first-level heading as its title.")
    return found.group(1).strip()


def to_html(text: str, font_dir: Path) -> str:
    """The whole document: the Markdown as HTML, with the page style and the fonts."""
    import markdown

    body = markdown.markdown(text, extensions=["tables", "sane_lists"], output_format="html")
    body = sections(long_tables(labels(figures(body))))
    faces = "".join(
        f'@font-face {{ font-family: "{family}"; font-weight: {weight}; font-style: {style}; '
        f'src: url("{(font_dir / name).as_uri()}"); }}\n'
        for (family, weight, style), name in FONTS.items()
    )
    title = title_of(text).replace("&", "&amp;").replace("<", "&lt;")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{title}</title>"
        f'<meta name="keywords" content="{DIGEST_LABEL}{source_digest(text)}">'
        f"<style>{faces}{STYLE}</style></head><body>{body}</body></html>"
    )


def pdf_facts(data: bytes) -> dict:
    """Page count and source digest of a PDF written by `build` (it is written uncompressed)."""
    digest = re.search(re.escape(DIGEST_LABEL.encode()) + rb"([0-9a-f]{64})", data)
    return {
        "pages": len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", data)),
        "source_sha256": digest.group(1).decode() if digest else None,
    }


def build(source: Path, out: Path) -> dict:
    """Write the PDF and return its page count and digest."""
    import matplotlib
    from weasyprint import HTML

    text = source.read_text(encoding="utf-8")
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    document = HTML(string=to_html(text, font_dir), base_url=source.resolve().parent.as_uri() + "/")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Page objects and the keywords stay readable as text, so that `pdf_facts` needs no PDF library.
    document.write_pdf(out, uncompressed_pdf=True)
    facts = pdf_facts(out.read_bytes())
    if facts["source_sha256"] != source_digest(text) or not facts["pages"]:
        raise SystemExit(f"{out} was written, but its page count or source digest cannot be read back: {facts}")
    return facts


def first_page(pdf: Path, png: Path, dpi: int = 80) -> bool:
    """The first page as a PNG, if `pdftoppm` is installed."""
    if not shutil.which("pdftoppm"):
        print(f"pdftoppm not found (poppler-utils): {png} not written")
        return False
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-f", "1", "-l", "1", "-singlefile", str(pdf), str(png.with_suffix(""))],
        check=True,
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, default=Path("docs/report.md"))
    parser.add_argument("--out", type=Path, default=Path("docs/report.pdf"))
    parser.add_argument("--preview", type=Path, default=None, help="also write the first page as a PNG")
    args = parser.parse_args()
    facts = build(args.source, args.out)
    print(f"{args.out}: {facts['pages']} pages, {args.out.stat().st_size / 1e6:.2f} MB")
    if args.preview:
        first_page(args.out, args.preview)


if __name__ == "__main__":
    main()
