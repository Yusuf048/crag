# Draft "Statistical Analysis" paragraph (NOT yet inserted into REVISED(3))

This is for your review only. If you approve it, it would go at the **end of
Section 5.3 (Implementation, Configuration, and Reproducibility)**, right after
the sentence about the fixed analysis seed and bootstrap resamples — i.e. as the
paragraph that introduces Tables 3 and 4.

---

## Version A — full paragraph (recommended for the manuscript)

> **Statistical analysis.** Because the same 200 questions are answered by every
> pipeline, all comparisons are *paired*: we analyse the per-question difference
> between a method and the Regular RAG baseline rather than treating the two as
> independent groups. Uncertainty on each reported metric is quantified with
> percentile bootstrap 95% confidence intervals (10,000 resamples over the
> per-question scores, fixed analysis seed). To test whether the observed
> differences are reliable rather than artefacts of a finite sample, we use the
> test appropriate to each metric: the paired Wilcoxon signed-rank test for the
> graded Answer-F1 score (non-parametric, since F1 is bounded and skewed and
> therefore violates the normality assumption of a paired *t*-test) and
> McNemar's test for the binary Exact-Match outcome. Because several methods and
> datasets are compared, we control the family-wise error rate with the
> Holm–Bonferroni correction. Statistical significance alone does not convey
> magnitude, so for every comparison we additionally report two effect sizes —
> Cohen's *d* (standardised mean paired difference) and Cliff's *δ*
> (non-parametric, assumption-free) — so that reliability and practical
> importance are reported separately and small differences are not
> over-interpreted. This protocol follows standard recommendations for
> statistical testing in natural-language-processing system comparisons
> (Dror et al., 2018).

## Version B — compact (2 sentences, if space is tight)

> **Statistical analysis.** All comparisons are paired on the shared 200
> questions: we report percentile bootstrap 95% confidence intervals (10,000
> resamples, fixed seed) and, against the Regular RAG baseline, paired Wilcoxon
> signed-rank tests for Answer F1 and McNemar tests for Exact Match, with
> Holm–Bonferroni correction for multiple comparisons. Alongside each
> *p*-value we report Cohen's *d* and Cliff's *δ* effect sizes so that the
> magnitude of a difference — not only its significance — is clear.

---

## One-line sentence for the rebuttal letter (replies R1.8 / R2.2)

> "Following standard practice for system comparison in NLP (Dror et al., 2018),
> we report paired significance tests appropriate to each metric (Wilcoxon for
> graded F1, McNemar for binary EM), accompanied by effect sizes (Cohen's d,
> Cliff's δ) and family-wise Holm correction, so that reliability and magnitude
> are reported separately and small differences are not over-interpreted."

---

## Citations to add to references.bib (if you adopt Version A)

- **Dror, Baumer, Shlomov & Reichart (2018)** — *The Hitchhiker's Guide to
  Testing Statistical Significance in Natural Language Processing.* ACL 2018,
  pp. 1383–1392. (Standard reference for paired significance testing in NLP.)
- *(optional, only if a reviewer asks for primary sources)*
  Dietterich (1998) for McNemar; Holm (1979) for the correction;
  Efron & Tibshirani (1993) for the bootstrap; Cohen (1988) for effect sizes.

> Note: I have **not** edited REVISED(3) or references.bib. Tell me which
> version you want and I will insert it and add the citation.
