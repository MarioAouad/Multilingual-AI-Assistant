"""Extract layout-aware evidence. All bounding boxes use top-left PDF points."""
import hashlib
import re
import shutil
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium

PILOTS = {
    "79608ce59a78bc5f4f9466d463702d08c932cfe2c860b0cc5f6d2c689b46804a":
        ("clouds", "Practical Meteorology · Clouds", 26),
    "b839b9373d32e7b72d7291dc14344e09c2f7f6818345c5b3521f6aff44c646a9":
        ("astro", "OpenStax Astronomy 2e", 74),
}
# These drawings consist of PDF paths and labels. Bind coordinates to the file hash.
# PDF page (one-based), left, top, right, bottom.
CLOUD_FIGURES = {
    1: (2, 43, 66, 278, 222), 2: (2, 43, 539, 278, 693),
    3: (3, 333, 604, 571, 710), 4: (4, 43, 66, 278, 248),
    5: (5, 333, 66, 571, 218), 6: (6, 43, 544, 284, 721),
    7: (7, 333, 66, 571, 228), 8: (8, 43, 66, 278, 227),
    9: (9, 350, 606, 571, 725), 10: (12, 291, 564, 532, 727),
    11: (13, 333, 297, 571, 428), 12: (14, 42, 66, 277, 312),
    13: (17, 333, 66, 571, 229), 14: (18, 43, 66, 278, 220),
    15: (19, 333, 66, 571, 216),
}
SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compact(text):
    return " ".join(re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text).split())


def locator(book, n):
    if book == "astro":
        return n + (98 if n <= 40 else 460)
    return n + 158 if book == "clouds" else n


def inside(char, box):
    x, y = (char["x0"] + char["x1"]) / 2, (char["top"] + char["bottom"]) / 2
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def regions(page, book, n):
    assets = []
    words = page.extract_words(extra_attrs=["fontname", "size"])
    for w in words:
        kind, x, y = w["text"], w["x0"], w["top"]
        if kind != "Figure" or "Bold" not in w["fontname"] or w["size"] > 10.1:
            continue
        right = 286 if book == "clouds" and x < 285 else page.width
        caption = page.crop((x - 1, y - 1, right, min(page.height, y + 44))).extract_text() or ""
        match = re.match(r"Figure\s+(\d+\.\d+)\b", caption)
        if not match:
            continue
        ref = match[1]
        if book == "clouds":
            expected, *box = CLOUD_FIGURES[int(ref.split(".")[1])]
            if n != expected:
                raise ValueError(f"Unexpected page for Figure {ref}")
        else:
            candidates = [im for im in page.images if abs(im["bottom"] - y) < 12
                          or book == "astro" and n in (1, 41)]
            if not candidates:
                continue
            im = max(candidates, key=lambda i: i["width"])
            box = [max(0, im["x0"]), max(0, im["top"]),
                   min(page.width, im["x1"]), min(page.height, im["bottom"])]
        cap_lines = []
        for line in caption.splitlines():
            if cap_lines and (line.startswith(("Sample Application", "Chapter Outline"))
                              or re.search(r"[.)]$", cap_lines[-1])):
                break
            cap_lines.append(line)
        assets.append(dict(kind="Figure", ref=ref, box=box, caption=compact("\n".join(cap_lines))))

    split = (326 if locator(book, n) % 2 else 286) if book == "clouds" else page.width
    tables = sorted(page.find_tables(), key=lambda t: (0 if t.bbox[0] < split else 1, t.bbox[1]))
    for table in tables:
        x, y, r, b = table.bbox
        cells = [[compact(cell or "") for cell in row] for row in table.extract()]
        if not cells:
            continue
        title = cells[0][0]
        from_below = False
        if not title.startswith("Table"):
            if b + 1 >= page.height:
                continue
            title = page.crop((max(0, x - 2), b, r, min(page.height, b + 22))).extract_text() or ""
            from_below = True
        match = re.match(r"Table\s+(\d+[.\-–]\d+)", title)
        if match:
            caption = compact(title)
            if from_below and y > 60:
                above = compact(page.crop((x, max(45, y - 24), r, y)).extract_text() or "")
                if above and "•" not in above:
                    caption = f"{caption}. {above}"
            assets.append(dict(kind="Table", ref=match[1].replace("–", "-"),
                               box=[x, y, r, b], caption=caption, cells=cells))
    return assets


def page_record(page, book, n, title, filename):
    printed = locator(book, n)
    if book == "astro":
        # Keep powers of ten and squared/cubed units intact in structured cells.
        for c in page.chars:
            if c["top"] > 50 and abs(c["size"] - 7.5) < .05 and c["text"].isdigit():
                if n in (42, 43) and (n == 43 and c["top"] < 514 or n == 42 and 622 < c["top"] < 702):
                    c["text"] = c["text"].translate(SUPERSCRIPT)
    assets = regions(page, book, n)
    top = (150 if n == 1 else 62) if book == "clouds" else 45 if book == "astro" else 0
    bottom = 753 if book == "clouds" else 741 if book == "astro" else page.height
    split = (326 if printed % 2 else 286) if book == "clouds" else page.width
    blocks, headings = [], []
    for left, right in [(0, split), (split, page.width)]:
        if left == right:
            continue
        area = (left, top, right, bottom)
        chars = [c for c in page.chars if inside(c, area)
                 and not any(inside(c, a["box"]) for a in assets)]
        lines = pdfplumber.utils.extract_text(chars, x_tolerance=2, y_tolerance=3)
        large = [c for c in chars if c["size"] >= 11.9]
        headings.extend(pdfplumber.utils.extract_text(large).splitlines())
        blocks.append(lines)
    text = "\n".join(blocks)
    for a in assets:
        if "cells" in a:
            text += "\nTable " + a["ref"] + "\n" + "\n".join(
                " | ".join(row) for row in a["cells"])
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text).strip()
    return dict(id=f"{book}-{n}", book=book, title=title, filename=filename,
                pdf=n, printed=printed, text=text, headings=headings, assets=assets)


def extract(directory, target):
    pages, sources, errors = [], [], []
    seen = set()
    for path in sorted(Path(directory).glob("*.pdf")):
        sha = digest(path)
        if sha in seen:
            continue
        seen.add(sha)
        book, title, count = PILOTS.get(sha, (sha[:12], path.stem, None))
        copy = target / (book + ".pdf")
        shutil.copyfile(path, copy)
        if digest(copy) != sha:
            raise ValueError(f"File changed during indexing: {path.name}")
        with pdfplumber.open(copy) as pdf:
            print(f"Reading {path.name} ({len(pdf.pages)} pages)", flush=True)
            if count and len(pdf.pages) != count:
                raise ValueError("Pilot page count mismatch")
            sources.append(dict(book=book, title=title, filename=path.name,
                                sha256=sha, count=len(pdf.pages)))
            for n, page in enumerate(pdf.pages, 1):
                record = page_record(page, book, n, title, path.name)
                if not record["text"]:
                    errors.append(f"{path.name} page {n} has no extractable text")
                pages.append(record)
                page.close()
    if not pages or not any(p["text"] for p in pages):
        raise ValueError("No searchable PDF text found. Check the directory or OCR the scans.")
    return dict(pages=pages, sources=sources, errors=errors)


def render(folder, page, asset, scale=2.5):
    with pdfium.PdfDocument(folder / (page["book"] + ".pdf")) as doc:
        pdf_page = doc[page["pdf"] - 1]
        x, y, r, b = asset["box"]
        bitmap = pdf_page.render(scale=scale, crop=(x, pdf_page.get_height() - b,
                                                   pdf_page.get_width() - r, y))
        return bitmap.to_pil().convert("RGB").copy()
