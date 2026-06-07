#!/usr/bin/env python3
"""Render the 8 tables and 2 algorithms of main.tex to high-DPI PNGs with exact
LaTeX formatting (tectonic + pdftoppm). Outputs table1..table8.png, algo1.png,
algo2.png into this folder, for inclusion in the DOCX build (see build_docx.sh)."""
import os, re, shutil, subprocess, sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("RENDER_WORK", "/tmp/crag_render")
os.makedirs(WORK, exist_ok=True)

TABLE_PRE = r"""\documentclass[border=4pt,varwidth=18cm]{standalone}
\usepackage[T1]{fontenc}\usepackage{mathptmx}
\usepackage{amsmath}\usepackage{amssymb}
\usepackage{booktabs}\usepackage{array}\usepackage{tabularx}
\begin{document}\small
"""
ALGO_PRE = r"""\documentclass[border=4pt,varwidth=15cm]{standalone}
\usepackage[T1]{fontenc}\usepackage{mathptmx}
\usepackage{amsmath}\usepackage{amssymb}
\usepackage{algpseudocode}
\begin{document}
"""

def render(name, body, preamble, dpi=400):
    open(os.path.join(WORK, name + ".tex"), "w").write(preamble + body + "\n\\end{document}\n")
    r = subprocess.run(["tectonic", "-X", "compile", os.path.join(WORK, name + ".tex"),
                        "--outdir", WORK], capture_output=True, text=True)
    if r.returncode != 0:
        r = subprocess.run(["tectonic", os.path.join(WORK, name + ".tex")],
                           cwd=WORK, capture_output=True, text=True)
    if not os.path.exists(os.path.join(WORK, name + ".pdf")):
        print(f"FAIL {name}:\n{r.stderr[-1800:]}"); return False
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile",
                    os.path.join(WORK, name + ".pdf"), os.path.join(WORK, name)], check=True)
    shutil.copy(os.path.join(WORK, name + ".png"), os.path.join(FOLDER, name + ".png"))
    print(f"OK  {name}.png")
    return True

# ---- tables: extract the 8 tabular blocks from main.tex (active lines only) ----
src = open(os.path.join(FOLDER, "main.tex")).read()
active = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith("%"))
blocks = re.findall(r"\\begin\{tabularx?\}.*?\\end\{tabularx?\}", active, re.DOTALL)
assert len(blocks) == 8, f"expected 8 tables, found {len(blocks)}"
ok = True
for i, b in enumerate(blocks, 1):
    b = b.replace(r"\columnwidth", "17cm").replace(r"\textwidth", "17cm")
    ok &= render(f"table{i}", b, TABLE_PRE)

# ---- algorithms (algpseudocode source kept here) ----
ALG1 = r"""\noindent\rule{\linewidth}{0.9pt}\par\smallskip
\noindent\textbf{Algorithm 1}\quad Naive RAG\par\smallskip
\noindent\rule{\linewidth}{0.4pt}
\begin{algorithmic}[1]
\Require User query $Q$, vector database $\mathcal{V}$, generator $\mathcal{G}_{LLM}$, retriever $Ret(\cdot)$
\Ensure Answer $A$
\State $v_q \leftarrow \text{Encode}(Q)$ \Comment{vector embedding of the query}
\State $\mathcal{D}_{raw} \leftarrow Ret(\mathcal{V}, v_q, k)$ \Comment{retrieve top-$k$ document chunks}
\State $C_{naive} \leftarrow \text{Concatenate}(\mathcal{D}_{raw})$ \Comment{directly use the raw text}
\State $A \leftarrow \mathcal{G}_{LLM}(Q, C_{naive})$ \Comment{create the final answer}
\State \Return $A$
\end{algorithmic}
\noindent\rule{\linewidth}{0.9pt}"""
ALG2 = r"""\noindent\rule{\linewidth}{0.9pt}\par\smallskip
\noindent\textbf{Algorithm 2}\quad Context-Optimized Retrieval-Augmented Generation\par\smallskip
\noindent\rule{\linewidth}{0.4pt}
\begin{algorithmic}[1]
\Require Query $Q$; vector DB $\mathcal{V}$; retriever $Ret(\cdot)$; generator $\mathcal{G}$; top-$k$; budget $B$; context optimizer $\mathcal{O}$
\Ensure Answer $A$
\Statex \textbf{Phase 1: Retrieval (shared across all variants)}
\State $v_q \leftarrow \text{Encode}(Q)$ \Comment{vector embedding of the query}
\State $\mathcal{D}_{raw} \leftarrow Ret(\mathcal{V}, v_q, k)$ \Comment{top-$k$ retrieved chunks}
\Statex \textbf{Phase 2: Context Optimization (varies by method)}
\State $\mathcal{C}_{opt} \leftarrow \mathcal{O}(\mathcal{D}_{raw}, Q;\, B)$ \Comment{transform into a high-density context}
\Statex \textbf{Phase 3: Generation (shared across all variants)}
\State $I \leftarrow \text{ConstructPrompt}(Q, \mathcal{C}_{opt})$ \Comment{create the prompt}
\State $A \leftarrow \mathcal{G}(I)$ \Comment{create the final answer}
\State \Return $A$
\end{algorithmic}
\noindent\rule{\linewidth}{0.9pt}"""
ok &= render("algo1", ALG1, ALGO_PRE)
ok &= render("algo2", ALG2, ALGO_PRE)
sys.exit(0 if ok else 1)
