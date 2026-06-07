#!/usr/bin/env python3
"""Render the 2 algorithms of the paper to high-DPI PNGs with exact LaTeX
formatting (tectonic + pdftoppm). Data tables are kept as editable Word tables,
so only the algorithms are rendered as images. Outputs algo1.png, algo2.png."""
import os, shutil, subprocess, sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("RENDER_WORK", "/tmp/crag_render")
os.makedirs(WORK, exist_ok=True)

ALGO_PRE = r"""\documentclass[border=4pt,varwidth=15cm]{standalone}
\usepackage[T1]{fontenc}\usepackage{mathptmx}
\usepackage{amsmath}\usepackage{amssymb}
\usepackage{algpseudocode}
\begin{document}
"""


def render(name, body, preamble, dpi=400):
    open(os.path.join(WORK, name + ".tex"), "w").write(preamble + body + "\n\\end{document}\n")
    r = subprocess.run(["tectonic", os.path.join(WORK, name + ".tex")],
                       cwd=WORK, capture_output=True, text=True)
    if not os.path.exists(os.path.join(WORK, name + ".pdf")):
        print(f"FAIL {name}:\n{r.stderr[-1800:]}"); return False
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile",
                    os.path.join(WORK, name + ".pdf"), os.path.join(WORK, name)], check=True)
    shutil.copy(os.path.join(WORK, name + ".png"), os.path.join(FOLDER, name + ".png"))
    print(f"OK  {name}.png")
    return True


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

ok = render("algo1", ALG1, ALGO_PRE) & render("algo2", ALG2, ALGO_PRE)
sys.exit(0 if ok else 1)
