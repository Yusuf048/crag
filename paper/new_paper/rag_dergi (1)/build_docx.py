#!/usr/bin/env python3
"""Produce main_docx.tex from main.tex by swapping ONLY the 2 algorithm blocks
for their rendered PNGs (exact LaTeX formatting). Data tables are left as native
LaTeX tabulars (-> editable Word tables) and table/figure cross-references are
left as \\ref (resolved by pandoc). Run render_assets.py first."""
import os, re, struct

F = os.path.dirname(os.path.abspath(__file__))


def cm(png, cap=15.0):
    with open(os.path.join(F, png), "rb") as f:
        f.read(16); w = struct.unpack(">I", f.read(4))[0]
    return min(w / 400 * 2.54, cap)


src = open(os.path.join(F, "main.tex")).read()
out = src
for i in (1, 2):
    img = f"algo{i}.png"
    pat = re.compile(r"\\begin\{center\}\\textbf\{Algorithm " + str(i) + r":.*?\\end\{verbatim\}", re.DOTALL)
    repl = f"\\begin{{center}}\\includegraphics[width={cm(img):.1f}cm]{{{img}}}\\end{{center}}"
    out, n = pat.subn(lambda m: repl, out)
    assert n == 1, f"algorithm {i} block not uniquely found (n={n})"

open(os.path.join(F, "main_docx.tex"), "w").write(out)
print("wrote main_docx.tex (algorithms as images; tables kept editable)")
