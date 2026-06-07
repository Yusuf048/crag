#!/usr/bin/env python3
"""Produce main_docx.tex from main.tex by swapping the 8 tables and 2 algorithms
for their rendered PNGs (exact LaTeX formatting).

For tables we emit: caption paragraph (above) + centered image, instead of a
table float, because pandoc drops the \\caption when a table float contains an
image. Table cross-references (\\ref{tab:...}) are therefore hardcoded to their
numbers (document order is fixed). Figure floats are left intact (pandoc keeps
their captions and resolves \\ref{fig:...}). Caption numbers ("Table N." /
"Figure N.") are added afterwards by number_captions.py. Run render_assets.py first."""
import os, re, struct

F = os.path.dirname(os.path.abspath(__file__))

# table floats in document order -> their numbers / labels
TAB_LABELS = ["dataset_comparison_rewrite", "config", "reimpl", "model_comparison_all",
              "main_results", "significance", "time_performance_detailed", "qualitative"]


def png_w(png):
    with open(os.path.join(F, png), "rb") as f:
        f.read(16); return struct.unpack(">I", f.read(4))[0]


def cm(png, cap=17.0):
    return min(png_w(png) / 400 * 2.54, cap)


def brace_arg(s, brace_pos):
    """Return content of a {...} group starting at s[brace_pos]=='{'."""
    depth = 0
    for j in range(brace_pos, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[brace_pos + 1:j]
    raise ValueError("unbalanced braces")


src = open(os.path.join(F, "main.tex")).read()
out = src

# --- table floats -> caption paragraph + centered image ---
active = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith("%"))
floats = re.findall(r"\\begin\{table\}.*?\\end\{table\}", active, re.DOTALL)
assert len(floats) == 8, f"expected 8 table floats, found {len(floats)}"
for i, fl in enumerate(floats, 1):
    cpos = fl.find("\\caption")
    cap = brace_arg(fl, fl.index("{", cpos))
    img = f"table{i}.png"
    repl = (f"{cap}\n\n"
            f"\\begin{{center}}\n"
            f"\\includegraphics[width={cm(img):.1f}cm]{{{img}}}\n"
            f"\\end{{center}}\n")
    assert out.count(fl) == 1, f"table float {i} not uniquely found"
    out = out.replace(fl, repl)

# --- algorithms (center+verbatim) -> centered image ---
for i in (1, 2):
    img = f"algo{i}.png"
    pat = re.compile(r"\\begin\{center\}\\textbf\{Algorithm " + str(i) + r":.*?\\end\{verbatim\}", re.DOTALL)
    repl = f"\\begin{{center}}\\includegraphics[width={cm(img):.1f}cm]{{{img}}}\\end{{center}}"
    out, n = pat.subn(lambda m: repl, out)
    assert n == 1, f"algorithm {i} block not uniquely found"

# --- hardcode table cross-references (float labels removed) ---
for n, lab in enumerate(TAB_LABELS, 1):
    out = out.replace("\\ref{tab:" + lab + "}", str(n))

open(os.path.join(F, "main_docx.tex"), "w").write(out)
print("wrote main_docx.tex (tables+algorithms as images; table refs hardcoded)")
