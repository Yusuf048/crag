#!/usr/bin/env bash
# Rebuild the revised manuscript .docx from main.tex. Data tables are editable
# Word tables; the 2 algorithms are embedded as exact LaTeX-rendered images.
# Captions are styled to the Gazi template (11-Tab/09-Fig Caption).
# Requires: tectonic, pdftoppm (poppler), pandoc, and python-docx in cragenv.
set -euo pipefail
cd "$(dirname "$0")"

PY="../../../cragenv/bin/python"          # repo-root/cragenv
REF_DOC="../Manuscript Template.docx"     # journal template -> inherits its styles
OUT="../A Comparative Analysis of Post-Retrieval Context Optimization Methods for Question Answering in Retrieval-Augmented Generation REVISED.docx"

# 1) Render tables + algorithms to high-DPI PNGs (exact LaTeX formatting).
"$PY" render_assets.py
# 2) Produce main_docx.tex with tables/algorithms swapped for the images
#    (captions + \label kept, so numbering and cross-references stay correct).
"$PY" build_docx.py
# 3) Convert LaTeX -> DOCX (Gazi styles from reference doc, APA citations).
pandoc main_docx.tex -o "$OUT" \
  --reference-doc="$REF_DOC" \
  --citeproc --bibliography=references.bib --csl=apa.csl \
  --resource-path=.
# 4) Add static "Table N." / "Figure N." caption labels.
"$PY" number_captions.py "$OUT"

echo "Built: $OUT"
