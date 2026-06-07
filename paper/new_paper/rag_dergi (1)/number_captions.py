#!/usr/bin/env python3
"""Post-process the pandoc-generated .docx to add static "Table N." / "Figure N."
labels to caption paragraphs (pandoc + Gazi reference-doc leaves captions unnumbered,
while in-text \\ref's are resolved to static numbers). Run after pandoc; see build_docx.sh.

Usage: python number_captions.py "<path-to.docx>"
"""
import sys
from docx import Document

# (caption-text prefix, type) in the order they appear in the document
CAPS = [
    ("Example reasoning chains", "Figure"),
    ("Comparison of the evaluation datasets", "Table"),
    ("Shared experimental configuration", "Table"),
    ("Implementation status of each method", "Table"),
    ("Model comparison (Gemma", "Table"),
    ("Answer quality across datasets", "Table"),
    ("Paired significance versus", "Table"),
    ("Precision/recall trade-offs", "Figure"),
    ("Time", "Table"),  # Time-performance analysis (en-dash after "Time")
    ("Representative cases where CRAG", "Table"),
]


def main(path):
    d = Document(path)
    idx = tN = fN = 0
    applied = []
    for p in d.paragraphs:
        if idx >= len(CAPS):
            break
        txt = p.text.strip()
        pref, typ = CAPS[idx]
        if txt.startswith(pref) and (pref != "Time" or "performance analysis" in txt):
            if not txt.startswith(("Table ", "Figure ")):
                if typ == "Table":
                    tN += 1; label = f"Table {tN}. "
                else:
                    fN += 1; label = f"Figure {fN}. "
                if p.runs:
                    p.runs[0].text = label + p.runs[0].text
                else:
                    p.add_run(label)
                applied.append(label + txt[:40])
            idx += 1
    d.save(path)
    print(f"Numbered {len(applied)} captions ({tN} tables, {fN} figures).")
    if idx < len(CAPS):
        print(f"WARNING: {len(CAPS) - idx} expected captions not matched.")


if __name__ == "__main__":
    main(sys.argv[1])
