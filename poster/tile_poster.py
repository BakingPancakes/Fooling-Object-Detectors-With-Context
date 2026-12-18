"""Splits the 36 x 24 in poster into a 2 x 2 grid of US Letter sheets (landscape) for home printing.

Each quarter of poster.html is scaled by the same factor onto its own sheet, with cut marks at its corners.
Taped together, the four sheets make one poster of 20 x 13.3 in. Chrome prints it, as for the poster itself.

    python poster/tile_poster.py            # needs poster/poster.html (from build_poster.py) and Chrome or Edge
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
POSTER_W, POSTER_H = 36.0, 24.0          # in, as in build_poster.py
SHEET_W, SHEET_H = 11.0, 8.5             # in, US Letter landscape
MARGIN = 0.5                             # in, kept clear so the cut marks print on any printer
SCALE = min((SHEET_W - 2 * MARGIN) / (POSTER_W / 2), (SHEET_H - 2 * MARGIN) / (POSTER_H / 2))
TILE_W, TILE_H = SCALE * POSTER_W / 2, SCALE * POSTER_H / 2
LEFT, TOP = (SHEET_W - TILE_W) / 2, (SHEET_H - TILE_H) / 2
MARK_GAP, MARK_LEN, MARK_PT = 0.06, 0.3, 0.5   # in, in, pt

# (sheet number, row, column, what to trim); a trimmed edge is laid over the neighbouring sheet's margin
SHEETS = [(1, 0, 0, "cut off the right and bottom margins at the marks"),
          (2, 0, 1, "cut off the bottom margin at the marks"),
          (3, 1, 0, "cut off the right margin at the marks"),
          (4, 1, 1, "no cutting")]
PLACE = {(0, 0): "top left", (0, 1): "top right", (1, 0): "bottom left", (1, 1): "bottom right"}


def marks():
    """Cut marks just outside the tile's four corners."""
    t = MARK_PT / 72
    out = []
    for x in (LEFT, LEFT + TILE_W):
        for y0 in (TOP - MARK_GAP - MARK_LEN, TOP + TILE_H + MARK_GAP):
            out.append((x - t / 2, y0, t, MARK_LEN))
    for y in (TOP, TOP + TILE_H):
        for x0 in (LEFT - MARK_GAP - MARK_LEN, LEFT + TILE_W + MARK_GAP):
            out.append((x0, y - t / 2, MARK_LEN, t))
    return "".join(f'<div class="mark" style="left:{x:.4f}in;top:{y:.4f}in;width:{w:.4f}in;height:{h:.4f}in"></div>'
                   for x, y, w, h in out)


def sheet(n, row, col, trim):
    ox, oy = col * POSTER_W / 2, row * POSTER_H / 2
    # the note sits in the margin that the sheet above covers or that is trimmed away
    note_top = TOP + TILE_H + 0.18 if row == 0 else 0.18
    return f"""<section class="sheet">
  <div class="tile"><iframe src="poster.html" scrolling="no"
       style="transform: scale({SCALE:.6f}) translate(-{ox}in, -{oy}in)"></iframe></div>
  {marks()}
  <div class="note" style="top:{note_top:.3f}in">Sheet {n} of 4 ({PLACE[(row, col)]}). {trim[0].upper() + trim[1:]}.</div>
</section>"""


def tiles_html():
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Poster, 4 letter sheets</title>
<style>
@page {{ size: {SHEET_W}in {SHEET_H}in; margin: 0; }}
html, body {{ margin: 0; padding: 0; }}
.sheet {{ position: relative; width: {SHEET_W}in; height: {SHEET_H}in; overflow: hidden; break-after: page; }}
.sheet:last-child {{ break-after: auto; }}
.tile {{ position: absolute; left: {LEFT:.4f}in; top: {TOP:.4f}in; width: {TILE_W:.4f}in; height: {TILE_H:.4f}in;
         overflow: hidden; }}
.tile iframe {{ position: absolute; left: 0; top: 0; width: {POSTER_W}in; height: {POSTER_H}in; border: 0;
                transform-origin: 0 0; }}
.mark {{ position: absolute; background: #000; }}
.note {{ position: absolute; left: {LEFT + 0.2:.4f}in; font: 9pt "Segoe UI", Arial, sans-serif; color: #888; }}
</style></head><body>
{"".join(sheet(*s) for s in SHEETS)}
</body></html>"""


def find_browser():
    for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("msedge")]:
        if p and Path(p).exists():
            return p
    raise FileNotFoundError("Chrome or Edge is needed to print the tiles to PDF")


def main():
    if not (OUT / "poster.html").exists():
        raise FileNotFoundError("poster/poster.html is missing: run build_poster.py first")
    page = OUT / "poster_tiles.html"
    page.write_text(tiles_html(), encoding="utf-8")
    pdf = OUT / "poster_letter_4_sheets.pdf"
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
                    f"--print-to-pdf={pdf}", page.as_uri()],
                   check=True, capture_output=True, timeout=180)
    print(f"wrote {pdf} (scale {SCALE:.3f}, assembled poster {2 * TILE_W:.1f} x {2 * TILE_H:.1f} in)")


if __name__ == "__main__":
    main()
