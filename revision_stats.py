#!/usr/bin/env python3
"""
Revision statistics for the major-revision round.

Produces, from the per-question result CSVs (gpt-oss-20b, n=200/dataset):
  1. Mean +/- std and bootstrap 95% CIs (F1, EM) per method/dataset      [R1.8, R2.2]
  2. Paired significance vs Regular_RAG baseline on shared question_ids:
     paired t-test + Wilcoxon (F1), McNemar (EM), Cohen's d, Cliff's
     delta, with Holm-Bonferroni correction.                            [R1.8, R2.2]
  3. Corrected time-performance table from logged total_time            [R1.6,R1.11,R2.4,R2.5]
  4. Output-length token proxy per method                               [R1.6]
  5. Qualitative examples: CRAG fails but compressors succeed           [R1.12, R2.7]

Outputs LaTeX tables + a JSON/text summary under results/revision_analysis/.
Reproducible: fixed bootstrap/permutation RNG seed (42).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
N_BOOT = 10000
BASE = "Regular_RAG"
DATA_ROOT = Path("results/test_new_metrics")
OUT = Path("results/revision_analysis")
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "HotpotQA": "hotpot_allnohyde_200",
    "2WikiMultihopQA": "wiki_allno_200",
    "MuSiQue": "musique_all_200",
}
# Display + ordering of methods (HyDE excluded per revision decision)
METHOD_ORDER = ["Regular_RAG", "CRAG", "CompAct", "RECOMP", "AutoCompressor"]


def load(ds_dir: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_ROOT / ds_dir / "raw_results.csv")
    df["method"] = df["method"].replace("REAR", "CompAct")  # REAR == CompAct
    df = df[df["method"] != "HyDE"]                          # drop HyDE
    return df


def boot_ci(x: np.ndarray, rng: np.random.Generator, stat=np.mean,
            n=N_BOOT, level=0.95):
    """Percentile bootstrap CI for a 1-D sample."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(x), size=(n, len(x)))
    reps = stat(x[idx], axis=1)
    lo, hi = np.percentile(reps, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta effect size (a vs b); paired arrays treated as samples."""
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((ai > b).sum() for ai in a)
    lt = sum((ai < b).sum() for ai in a)
    return (gt - lt) / (len(a) * len(b))


def cohens_d_paired(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else float("nan")


def mcnemar_exact(base_correct: np.ndarray, meth_correct: np.ndarray):
    """Exact/continuity McNemar on paired binary outcomes. Returns (b, c, p)."""
    base_correct = np.asarray(base_correct).astype(bool)
    meth_correct = np.asarray(meth_correct).astype(bool)
    b = int((base_correct & ~meth_correct).sum())   # base right, method wrong
    c = int((~base_correct & meth_correct).sum())   # base wrong, method right
    nd = b + c
    if nd == 0:
        return b, c, 1.0
    if nd < 25:                                     # exact binomial
        p = float(stats.binomtest(min(b, c), nd, 0.5).pvalue)
    else:                                           # chi-square w/ continuity
        chi2 = (abs(b - c) - 1) ** 2 / nd
        p = float(stats.chi2.sf(chi2, 1))
    return b, c, p


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(running, 1.0)
    return adj


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def main():
    rng = np.random.default_rng(SEED)
    data = {name: load(d) for name, d in DATASETS.items()}
    report = {}

    # ---------- 1. Descriptives + bootstrap CIs ----------
    desc_rows = []
    for ds, df in data.items():
        for m in METHOD_ORDER:
            sub = df[df["method"] == m]
            if sub.empty:
                continue
            f1, em = sub["answer_f1"].values, sub["answer_em"].values
            f1_lo, f1_hi = boot_ci(f1, rng)
            em_lo, em_hi = boot_ci(em, rng)
            desc_rows.append({
                "dataset": ds, "method": m, "n": len(sub),
                "f1_mean": f1.mean() * 100, "f1_std": f1.std(ddof=1) * 100,
                "f1_ci_lo": f1_lo * 100, "f1_ci_hi": f1_hi * 100,
                "em_mean": em.mean() * 100, "em_std": em.std(ddof=1) * 100,
                "em_ci_lo": em_lo * 100, "em_ci_hi": em_hi * 100,
                "rouge_l": sub["rouge_l_f"].mean(), "sacrebleu": sub["sacrebleu"].mean(),
                "bert": sub["bert_score"].mean(),
                "time_mean": sub["total_time"].mean(), "time_std": sub["total_time"].std(ddof=1),
                "out_words": sub["predicted"].astype(str).str.split().apply(len).mean(),
            })
    desc = pd.DataFrame(desc_rows)
    report["descriptives"] = desc.to_dict(orient="records")

    # ---------- 2. Paired significance vs baseline ----------
    sig_rows = []
    for ds, df in data.items():
        base = df[df["method"] == BASE].set_index("question_id")
        comps = [m for m in METHOD_ORDER if m != BASE and m in df["method"].unique()]
        t_p, w_p, mc_p = [], [], []
        per = []
        for m in comps:
            meth = df[df["method"] == m].set_index("question_id")
            ids = base.index.intersection(meth.index)
            bf, mf = base.loc[ids, "answer_f1"].values, meth.loc[ids, "answer_f1"].values
            be, me = base.loc[ids, "answer_em"].values, meth.loc[ids, "answer_em"].values
            diff = mf - bf
            tp = stats.ttest_rel(mf, bf).pvalue if np.any(diff) else 1.0
            try:
                wp = stats.wilcoxon(mf, bf).pvalue if np.any(diff) else 1.0
            except ValueError:
                wp = 1.0
            b, c, mp = mcnemar_exact(be, me)
            t_p.append(tp); w_p.append(wp); mc_p.append(mp)
            per.append({
                "dataset": ds, "method": m, "n": len(ids),
                "df1": diff.mean() * 100, "cohen_d": cohens_d_paired(diff),
                "cliffs": cliffs_delta(mf, bf),
                "t_p_raw": tp, "wilcoxon_p_raw": wp,
                "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p_raw": mp,
            })
        # Holm correction within dataset (per test family)
        for r, ta, wa, ma in zip(per, holm(t_p), holm(w_p), holm(mc_p)):
            r["t_p_holm"], r["wilcoxon_p_holm"], r["mcnemar_p_holm"] = ta, wa, ma
        sig_rows.extend(per)
    sig = pd.DataFrame(sig_rows)
    report["significance"] = sig.to_dict(orient="records")

    # ---------- 3. Timing / efficiency ----------
    desc["f1_per_time"] = desc["f1_mean"] / desc["time_mean"]

    # ---------- 4. Qualitative: CRAG fails, compressors win (same qid) ----------
    qual = {}
    for ds in ["HotpotQA", "MuSiQue", "2WikiMultihopQA"]:
        df = data[ds]
        piv = df.pivot_table(index="question_id", columns="method",
                             values="answer_f1", aggfunc="first")
        need = [c for c in ["CRAG", "AutoCompressor", "RECOMP", "Regular_RAG"] if c in piv.columns]
        piv = piv.dropna(subset=need)
        cand = piv[(piv["CRAG"] <= 0.10) & (piv["AutoCompressor"] >= 0.5) & (piv["RECOMP"] >= 0.5)]
        cand = cand.assign(gain=cand["AutoCompressor"] + cand["RECOMP"] - 2 * cand["CRAG"]) \
                   .sort_values("gain", ascending=False)
        ex = []
        for qid in cand.head(5).index:
            rows = df[df["question_id"] == qid]
            rec = {"question_id": str(qid),
                   "question": rows["question"].iloc[0],
                   "ground_truth": rows["ground_truth"].iloc[0]}
            for m in METHOD_ORDER:
                mr = rows[rows["method"] == m]
                if not mr.empty:
                    rec[f"{m}_pred"] = str(mr["predicted"].iloc[0])[:300]
                    rec[f"{m}_f1"] = round(float(mr["answer_f1"].iloc[0]), 3)
            ex.append(rec)
        qual[ds] = ex
    report["qualitative"] = qual

    # ---------- Write LaTeX tables ----------
    _write_main_table(desc)
    _write_significance_table(sig)
    _write_timing_table(desc)
    _write_proxy_table(desc)

    desc.to_csv(OUT / "descriptives.csv", index=False)
    sig.to_csv(OUT / "significance.csv", index=False)
    with open(OUT / "revision_summary.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    _write_qual_text(qual)

    # ---------- Console digest ----------
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== DESCRIPTIVES (F1 %, EM %, time s, F1/Time) ===")
    print(desc[["dataset", "method", "n", "f1_mean", "f1_std", "f1_ci_lo", "f1_ci_hi",
                "em_mean", "time_mean", "time_std", "f1_per_time", "out_words"]]
          .round(2).to_string(index=False))
    print("\n=== PAIRED SIGNIFICANCE vs Regular_RAG (Holm-adjusted) ===")
    print(sig[["dataset", "method", "n", "df1", "cohen_d", "cliffs",
               "wilcoxon_p_holm", "mcnemar_p_holm"]].round(4).to_string(index=False))
    print(f"\nWrote LaTeX tables + summary to {OUT}/")


def _fmt(p_holm):
    if p_holm < 0.001:
        return "$<$0.001" + stars(p_holm)
    return f"{p_holm:.3f}" + stars(p_holm)


def _write_main_table(desc):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Answer quality across datasets and methods on $n{=}200$ questions per dataset "
             r"(F1 with bootstrap 95\% CI; 10{,}000 resamples). Best per dataset in bold.}",
             r"\label{tab:main_results}",
             r"\begin{tabular}{|l|l|c|c|c|c|c|}", r"\hline",
             r"Dataset & Method & EM (\%) & F1 (\%) [95\% CI] & ROUGE-L & SacreBLEU (\%) & BERTScore \\",
             r"\hline"]
    for ds in DATASETS:
        block = desc[desc.dataset == ds]
        best = block["f1_mean"].max()
        for _, r in block.iterrows():
            f1 = f"\\textbf{{{r.f1_mean:.1f}}}" if abs(r.f1_mean - best) < 1e-6 else f"{r.f1_mean:.1f}"
            lines.append(
                f"{ds if r.method==block.iloc[0].method else ''} & {r.method.replace('_',chr(92)+'_')} & "
                f"{r.em_mean:.1f} & {f1} [{r.f1_ci_lo:.1f}, {r.f1_ci_hi:.1f}] & "
                f"{r.rouge_l:.3f} & {r.sacrebleu:.1f} & {r.bert:.3f} \\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table}"]
    (OUT / "table_main_results.tex").write_text("\n".join(lines))


def _write_significance_table(sig):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Paired significance vs the Regular RAG baseline on shared questions. "
             r"$\Delta$F1 in points; Cohen's $d$ and Cliff's $\delta$ on paired F1; "
             r"Wilcoxon signed-rank ($p$, F1) and McNemar ($p$, EM), Holm-corrected. "
             r"$^{*}p{<}0.05$, $^{**}p{<}0.01$, $^{***}p{<}0.001$.}",
             r"\label{tab:significance}",
             r"\begin{tabular}{|l|l|c|c|c|c|c|}", r"\hline",
             r"Dataset & Method & $\Delta$F1 & Cohen's $d$ & Cliff's $\delta$ & Wilcoxon $p$ & McNemar $p$ \\",
             r"\hline"]
    for ds in DATASETS:
        block = sig[sig.dataset == ds]
        first = block.iloc[0].method if not block.empty else None
        for _, r in block.iterrows():
            lines.append(
                f"{ds if r.method==first else ''} & {r.method.replace('_',chr(92)+'_')} & "
                f"{r.df1:+.1f} & {r.cohen_d:.2f} & {r.cliffs:.2f} & "
                f"{_fmt(r.wilcoxon_p_holm)} & {_fmt(r.mcnemar_p_holm)} \\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table}"]
    (OUT / "table_significance.tex").write_text("\n".join(lines))


def _write_timing_table(desc):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Time--performance analysis by dataset: mean wall-clock latency per "
             r"question (s, $\pm$ std), Answer F1 (\%), and efficiency (F1 points per second). "
             r"Best F1 and best efficiency per dataset in bold.}",
             r"\label{tab:time_performance_detailed}",
             r"\begin{tabular}{|l|l|c|c|c|}", r"\hline",
             r"Dataset & Method & Time (s) & F1 (\%) & F1/Time \\", r"\hline"]
    for ds in DATASETS:
        block = desc[desc.dataset == ds].sort_values("f1_mean", ascending=False)
        bf, be = block["f1_mean"].max(), block["f1_per_time"].max()
        for _, r in block.iterrows():
            f1 = f"\\textbf{{{r.f1_mean:.1f}}}" if abs(r.f1_mean-bf) < 1e-6 else f"{r.f1_mean:.1f}"
            ef = f"\\textbf{{{r.f1_per_time:.2f}}}" if abs(r.f1_per_time-be) < 1e-6 else f"{r.f1_per_time:.2f}"
            lines.append(
                f"{ds if r.method==block.iloc[0].method else ''} & {r.method.replace('_',chr(92)+'_')} & "
                f"{r.time_mean:.2f}$\\pm${r.time_std:.1f} & {f1} & {ef} \\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table}"]
    (OUT / "table_timing.tex").write_text("\n".join(lines))


def _write_proxy_table(desc):
    lines = [r"% Output-length proxy (mean words in generated answer); true I/O token counts were not logged.",
             r"\begin{tabular}{|l|l|c|}", r"\hline",
             r"Dataset & Method & Mean output length (words) \\", r"\hline"]
    for ds in DATASETS:
        for _, r in desc[desc.dataset == ds].iterrows():
            lines.append(f"{ds} & {r.method.replace('_',chr(92)+'_')} & {r.out_words:.1f} \\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}"]
    (OUT / "table_output_length_proxy.tex").write_text("\n".join(lines))


def _write_qual_text(qual):
    out = []
    for ds, exs in qual.items():
        out.append("=" * 70)
        out.append(f"{ds}: CRAG fails (F1<=0.10) but AutoCompressor & RECOMP succeed (F1>=0.5)")
        out.append("=" * 70)
        for e in exs:
            out.append(f"\n[qid {e['question_id']}]  Q: {e['question']}")
            out.append(f"  GOLD: {e['ground_truth']}")
            for m in METHOD_ORDER:
                if f"{m}_pred" in e:
                    out.append(f"  {m:15s} F1={e[f'{m}_f1']:.3f} | {e[f'{m}_pred']}")
    (OUT / "qualitative_examples.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
