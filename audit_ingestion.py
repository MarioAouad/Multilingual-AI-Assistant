"""Render and inventory the source figures and tables in the active index."""
import argparse
import time
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont, ImageStat

from assistant.corpus import render
from assistant.index import Index, ROOT
from benchmark import csv_file


def contact_sheets(items, output, name, columns, rows):
    tile_width, tile_height = 420, 350
    font = ImageFont.load_default(16)
    for start in range(0, len(items), columns * rows):
        sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (label, image) in enumerate(items[start:start + columns * rows]):
            x = (i % columns) * tile_width
            y = (i // columns) * tile_height
            thumbnail = image.copy()
            thumbnail.thumbnail((tile_width - 16, tile_height - 42))
            draw.rectangle((x, y, x + tile_width - 1, y + tile_height - 1), outline="#c6ccd3")
            draw.text((x + 8, y + 7), label, font=font, fill="#15293d")
            sheet.paste(thumbnail, (x + (tile_width - thumbnail.width) // 2, y + 36))
        sheet.save(output / f"{name}-{start // (columns * rows) + 1:02}.png")


def audit(index, output):
    index.check_sources()
    output.mkdir(parents=True, exist_ok=False)
    assets = []
    previews = {"Figure": [], "Table": []}
    sizes = {}
    for source in index.data["sources"]:
        book = source["book"]
        with pdfium.PdfDocument(index.folder / f"{book}.pdf") as document:
            for n, page in enumerate(document, 1):
                sizes[f"{book}-{n}"] = page.get_size()
                page.close()

    for page, asset in index.assets:
        kind, ref = asset["kind"], asset["ref"]
        width, height = sizes[page["id"]]
        x, y, right, bottom = asset["box"]
        in_bounds = 0 <= x < right <= width and 0 <= y < bottom <= height
        cells = asset.get("cells", [])
        rows_in_text = all(" | ".join(row).strip() in page["text"] for row in cells)
        status, pixel_width, pixel_height = "ok", 0, 0
        try:
            if not in_bounds:
                raise ValueError("Crop outside source page")
            crop = render(index.folder, page, asset)
            pixel_width, pixel_height = crop.size
            if max(ImageStat.Stat(crop).stddev) < 1:
                status = "blank crop"
            previews[kind].append((f"{page['book']} {kind} {ref} | p. {page['printed']}", crop))
        except (OSError, ValueError, RuntimeError) as exc:
            status = str(exc)
        assets.append(dict(book=page["book"], kind=kind, reference=ref,
                           printed_page=page["printed"], pdf_page=page["pdf"], box=str(asset["box"]),
                           bounds_ok=in_bounds, render_status=status, width=pixel_width,
                           height=pixel_height, caption=asset["caption"], rows=len(cells),
                           rows_in_page_text=rows_in_text if cells else "",
                           cells="\n".join(" | ".join(row) for row in cells)))

    csv_file(output / "assets.csv", assets)
    contact_sheets(previews["Figure"], output, "figures", 3, 3)
    contact_sheets(previews["Table"], output, "tables", 3, 2)
    print(f"Rendered {len(previews['Figure'])} figure and {len(previews['Table'])} table regions")
    print(f"Crop issues: {sum(row['render_status'] != 'ok' for row in assets)}")
    print(f"Table regions missing extracted rows in page text: {sum(row['rows_in_page_text'] is False for row in assets)}")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / time.strftime("asset-audit-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    audit(Index(mode="bm25"), args.output)


if __name__ == "__main__":
    main()
