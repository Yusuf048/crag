#!/usr/bin/env bash
# Rebuild the revised manuscript .docx from main.tex.
# Requires: pandoc, and python-docx in the cragenv venv.
set -euo pipefail
cd "$(dirname "$0")"

NEW_PAPER=".."
REF_DOC="$NEW_PAPER/ORIGINAL_SUBMITTED_BACKUP.docx"
OUT="$NEW_PAPER/A Comparative Analysis of Post-Retrieval Context Optimization Methods for Question Answering in Retrieval-Augmented Generation REVISED.docx"
PY="../../../cragenv/bin/python"   # repo-root/cragenv

# 1) Convert LaTeX -> DOCX (Gazi styles from reference doc, APA citations).
pandoc main.tex -o "$OUT" \
  --reference-doc="$REF_DOC" \
  --citeproc --bibliography=references.bib --csl=apa.csl \
  --resource-path=.

# 2) Add static "Table N." / "Figure N." caption labels (pandoc leaves them blank).
"$PY" number_captions.py "$OUT"

echo "Built: $OUT"
