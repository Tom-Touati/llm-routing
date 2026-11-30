#!/usr/bin/env bash
# Submission package, built on the research box (keeps the workstation free).
#   workstation:  git archive --format=tar HEAD | ssh <box> 'rm -rf ~/submission_src && mkdir ~/submission_src && tar xf - -C ~/submission_src'
#   box:          bash scripts/package_submission.sh <deck_dir>
# -> ~/llm_routing/reports/submission/{llm_routing.zip, slides.pdf}: every tracked file at HEAD plus the rendered deck
#    (models are downloaded by scripts/download_models.py, not shipped).
set -euo pipefail
SRC=~/submission_src
OUT=~/llm_routing/reports/submission
DECK=${1:?deck directory holding project/deck.json}
mkdir -p "$OUT"
~/llm_routing/.venv_render/bin/python ~/llm_routing/scripts/render_slides.py "$DECK" "$OUT/slides.pdf" --pdf
mkdir -p "$SRC/docs" && cp "$OUT/slides.pdf" "$SRC/docs/slides.pdf"
rm -f "$OUT/llm_routing.zip"
(cd "$SRC/.." && ~/llm_routing/.venv/bin/python - "$OUT/llm_routing.zip" "$(basename "$SRC")" <<'PY'
import os, sys, zipfile
out, root = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            z.write(p, os.path.join("llm_routing", os.path.relpath(p, root)))
PY
)
ls -la "$OUT"
