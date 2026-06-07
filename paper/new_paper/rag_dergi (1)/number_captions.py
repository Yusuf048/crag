#!/usr/bin/env python3
"""Post-process the pandoc-generated .docx to format table/figure captions to the
Gazi template: prepend a BOLD "Table N." / "Figure N." label and apply the
template caption styles ("11-Tab Caption" / "09-Fig Caption", 11pt italic centered).
Captions are matched by text prefix in document order. Usage: python number_captions.py <docx>."""
import sys
from docx import Document

# (caption-text prefix, kind) in document order
CAPS = [
    ("Example reasoning chains", "Figure"),
    ("Comparison of the evaluation datasets", "Table"),
    ("Shared experimental configuration", "Table"),
    ("Implementation status of each method", "Table"),
    ("Model comparison (Gemma", "Table"),
    ("Answer quality across datasets", "Table"),
    ("Paired significance versus", "Table"),
    ("Precision/recall trade-offs", "Figure"),
    ("Time", "Table"),  # "Time-performance analysis" (en-dash)
    ("Representative cases where CRAG", "Table"),
]
STYLE = {"Table": "11-Tab Caption", "Figure": "09-Fig Caption"}


def add_bold_label(p, label):
    runs = list(p.runs)
    new = p.add_run(label)          # appended at end
    new.bold = True
    if runs:                        # move it before the first existing run
        runs[0]._r.addprevious(new._r)


def main(path):
    d = Document(path)
    idx = tN = fN = 0
    applied = []
    for p in d.paragraphs:
        if idx >= len(CAPS):
            break
        txt = p.text.strip()
        pref, kind = CAPS[idx]
        if (txt.startswith(pref) and (pref != "Time" or "performance analysis" in txt)
                and not txt.startswith(("Table ", "Figure "))):
            if kind == "Table":
                tN += 1; label = f"Table {tN}. "
            else:
                fN += 1; label = f"Figure {fN}. "
            add_bold_label(p, label)
            try:
                p.style = d.styles[STYLE[kind]]
            except KeyError:
                pass
            applied.append(label + txt[:35])
            idx += 1
    d.save(path)
    print(f"Formatted {len(applied)} captions ({tN} tables, {fN} figures).")
    if idx < len(CAPS):
        print(f"WARNING: {len(CAPS) - idx} expected captions not matched.")


if __name__ == "__main__":
    main(sys.argv[1])
