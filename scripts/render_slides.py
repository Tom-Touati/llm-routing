"""Render deck slides to PNG on a server (keeps the workstation free).

  .venv_render/bin/python scripts/render_slides.py <deck_dir> <out_dir> [slide ids...]

<deck_dir> holds project/deck.css and project/slides/<id>.html (the Slides artifact layout). Each slide is wrapped
with the deck CSS and fonts, rendered at 1920x1080 with animations off, and saved as <out_dir>/<id>.png (half size).
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600;700'
         '&family=JetBrains+Mono:wght@400;600&display=swap">')
EXTRA = ("html,body{margin:0} section{width:1920px;height:1080px;position:relative;overflow:hidden} aside{display:none} "
         "x-connector{display:inline-block;height:3px;background:currentColor} table{border-collapse:collapse} "
         "td,th{padding:10px 14px;text-align:left;vertical-align:top} *{animation:none!important}")


def main():
    deck, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    css = (deck / "project" / "deck.css").read_text(encoding="utf-8")
    ids = sys.argv[3:] or [p.stem for p in sorted((deck / "project" / "slides").glob("*.html"))]
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=0.5)
        for sid in ids:
            body = (deck / "project" / "slides" / f"{sid}.html").read_text(encoding="utf-8")
            pg.set_content(f"<!doctype html><html><head><meta charset='utf-8'>{FONTS}<style>{css}{EXTRA}</style></head>"
                           f"<body>{body}</body></html>", wait_until="networkidle")
            over = pg.evaluate("() => { const s = document.querySelector('section'); return [s.scrollHeight, s.scrollWidth]; }")
            pg.screenshot(path=str(out / f"{sid}.png"))
            print(sid, "content height/width", over)
        b.close()


if __name__ == "__main__":
    main()
