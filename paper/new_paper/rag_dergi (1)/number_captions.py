#!/usr/bin/env python3
"""Post-process the pandoc-generated .docx:
 1. Format table/figure captions to the Gazi template: bold "Table N."/"Figure N."
    label + the template caption styles ("11-Tab Caption" / "09-Fig Caption").
 2. Give every data table full single borders and fit it to the page width
    (pandoc emits borderless, auto-width tables). Figure image tables are skipped.
Usage: python number_captions.py <docx>."""
import sys
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

# (caption-text prefix, kind) in document order  (Tables 1-6, Figures 1-2)
CAPS = [
    ("Example reasoning chains", "Figure"),
    ("Comparison of the evaluation datasets", "Table"),
    ("Model comparison (Gemma", "Table"),
    ("Answer quality across datasets", "Table"),
    ("Paired comparison of each method", "Table"),
    ("Precision/recall trade-offs", "Figure"),
    ("Time", "Table"),  # "Time-performance trade-off" (en-dash)
    ("Representative cases where CRAG", "Table"),
]
STYLE = {"Table": "11-Tab Caption", "Figure": "09-Fig Caption"}


def add_bold_label(p, label):
    runs = list(p.runs)
    new = p.add_run(label)
    new.bold = True
    if runs:
        runs[0]._r.addprevious(new._r)


def _set(tblPr, tag, **attrs):
    for e in tblPr.findall(qn("w:" + tag)):
        tblPr.remove(e)
    el = OxmlElement("w:" + tag)
    for k, v in attrs.items():
        el.set(qn("w:" + k), v)
    tblPr.append(el)
    return el


def format_table(t):
    tblPr = t._element.tblPr
    _set(tblPr, "tblW", w="5000", type="pct")          # fit to page width
    borders = _set(tblPr, "tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement("w:" + edge)
        for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "auto")):
            e.set(qn("w:" + k), v)
        borders.append(e)
    _set(tblPr, "tblLayout", type="autofit")


def has_image(t):
    return len(t._element.findall(".//" + qn("w:drawing"))) > 0


import re

BACKMATTER = {"AUTHOR CONTRIBUTIONS", "ACKNOWLEDGEMENT", "ACKNOWLEDGEMENTS",
              "CONFLICT OF INTEREST", "REFERENCES", "DATA AVAILABILITY"}


def _set_heading(p, text):
    """Replace the heading text with a single English-tagged run (literal case,
    so Word's Turkish all-caps rule never turns 'i' into the dotted 'I')."""
    for r in list(p.runs)[1:]:
        r._element.getparent().remove(r._element)
    if not p.runs:
        p.add_run("")
    run = p.runs[0]
    run.text = text
    rPr = run._element.get_or_add_rPr()
    lang = rPr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang")
        rPr.append(lang)
    lang.set(qn("w:val"), "en-US")


def format_headings(d):
    """Number section headings (1., 1.1., …) and uppercase Heading 1 to match the
    Gazi template; back-matter headings stay uppercase but unnumbered."""
    h1 = h2 = n = 0
    for p in d.paragraphs:
        sn = p.style.name if p.style else ""
        t = re.sub(r"^\d+(\.\d+)*\.?\s*", "", p.text.strip())  # strip any existing number
        if sn == "Heading 1":
            if t.upper() in BACKMATTER:
                _set_heading(p, t.upper())
            else:
                h1 += 1; h2 = 0
                _set_heading(p, f"{h1}. {t.upper()}")
            n += 1
        elif sn == "Heading 2" and h1:
            h2 += 1
            _set_heading(p, f"{h1}.{h2}. {t}")
            n += 1
    return n


def style_references(d):
    """Add a 'REFERENCES' heading and apply the '13-Ref List' style to the
    bibliography (the trailing block after the conflict-of-interest statement)."""
    paras = d.paragraphs
    anchor = next((i for i, p in enumerate(paras)
                   if p.text.strip().startswith("The authors declare no conflict")), None)
    if anchor is None:
        return 0
    start = next((i for i in range(anchor + 1, len(paras)) if paras[i].text.strip()), None)
    if start is None:
        return 0
    if paras[start].text.strip() != "REFERENCES":
        paras[start].insert_paragraph_before("REFERENCES", style="Heading 1")
    n = 0
    for p in paras[start:]:
        if p.text.strip() and p.text.strip() != "REFERENCES":
            try:
                p.style = d.styles["13-Ref List"]
            except KeyError:
                pass
            n += 1
    return n


def main(path):
    d = Document(path)
    # captions
    idx = tN = fN = 0
    applied = []
    for p in d.paragraphs:
        if idx >= len(CAPS):
            break
        txt = p.text.strip()
        pref, kind = CAPS[idx]
        if (txt.startswith(pref) and (pref != "Time" or "performance" in txt)
                and not txt.startswith(("Table ", "Figure "))):
            label = f"Table {tN + 1}. " if kind == "Table" else f"Figure {fN + 1}. "
            if kind == "Table":
                tN += 1
            else:
                fN += 1
            add_bold_label(p, label)
            try:
                p.style = d.styles[STYLE[kind]]
            except KeyError:
                pass
            applied.append(label + txt[:32])
            idx += 1
    # table borders + width (skip figure-image tables)
    nb = 0
    for t in d.tables:
        if not has_image(t):
            format_table(t); nb += 1
    nr = style_references(d)
    nh = format_headings(d)
    d.save(path)
    print(f"Formatted {len(applied)} captions ({tN} tables, {fN} figures); "
          f"bordered {nb} data tables; styled {nr} reference entries; numbered {nh} headings.")
    if idx < len(CAPS):
        print(f"WARNING: {len(CAPS) - idx} expected captions not matched.")


if __name__ == "__main__":
    main(sys.argv[1])
