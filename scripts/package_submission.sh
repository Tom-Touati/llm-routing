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
(cd "$SRC" && zip -q -r -9 "$OUT/llm_routing.zip" .)
ls -la "$OUT"
