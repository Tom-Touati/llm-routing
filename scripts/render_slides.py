"""Render deck slides to PNG, or the whole deck to one PDF, on a server (keeps the workstation free).

  .venv_render/bin/python scripts/render_slides.py <deck_dir> <out_dir> [slide ids...]
  .venv_render/bin/python scripts/render_slides.py <deck_dir> <out.pdf> --pdf     # order from project/deck.json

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


def page(css: str, body: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'>{FONTS}<style>{css}{EXTRA}</style></head><body>{body}</body></html>"


def render_pdf(deck: Path, out: Path) -> None:
    import json

    css = (deck / "project" / "deck.css").read_text(encoding="utf-8")
    order = json.loads((deck / "project" / "deck.json").read_text(encoding="utf-8"))["order"]
    body = "".join((deck / "project" / "slides" / f"{sid}.html").read_text(encoding="utf-8") for sid in order)
    print_css = "@page{size:1920px 1080px;margin:0} section{page-break-after:always;break-after:page}"
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1920, "height": 1080})
        pg.set_content(page(css + print_css, body), wait_until="networkidle")
        pg.pdf(path=str(out), width="1920px", height="1080px", print_background=True)
        b.close()
    print(f"{len(order)} slides -> {out}")


def main():
    if "--pdf" in sys.argv:
        args = [a for a in sys.argv[1:] if a != "--pdf"]
        return render_pdf(Path(args[0]), Path(args[1]))
    deck, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    css = (deck / "project" / "deck.css").read_text(encoding="utf-8")
    ids = sys.argv[3:] or [p.stem for p in sorted((deck / "project" / "slides").glob("*.html"))]
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=0.5)
        for sid in ids:
            body = (deck / "project" / "slides" / f"{sid}.html").read_text(encoding="utf-8")
            pg.set_content(page(css, body), wait_until="networkidle")
            over = pg.evaluate("() => { const s = document.querySelector('section'); return [s.scrollHeight, s.scrollWidth]; }")
            pg.screenshot(path=str(out / f"{sid}.png"))
            print(sid, "content height/width", over)
        b.close()


if __name__ == "__main__":
    main()
