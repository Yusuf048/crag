# new_paper — pending tasks

## 1. CompAct-7B native-model comparison (optional; would harden R1.5 / §5.3)

- **What:** Run the authors' released finetuned CompAct model (`cwyoon99_-_compact-7b`,
  Mistral-7B based, quantized GGUF) as the **compressor** on a full ~200-question set
  (start with HotpotQA), with the rest of the pipeline unchanged (shared gpt-oss-20b
  generator, top-k = 20 retrieval). Compare Answer F1 / EM against our shared-backbone
  CompAct re-implementation.
- **Why:** §5.3 (re-implementation paragraph) and reply **R1.5** currently state
  *qualitatively* that the native CompAct-7B did **not** outperform our re-implementation
  (attributed to its smaller, quantized 7B compressor vs. the shared 20B generator).
  A full 200-q run would let us replace the qualitative claim with a concrete number,
  hardening the rebuttal against a "by how much / on what data?" follow-up.
- **Status (2026-06-10):** qualitative claim is in the paper (REVISED(4) §5.3) and the
  rebuttal (reply R1.5). **No saved 200-q CompAct-7B results exist** — checked all result
  dirs; the compressor model is never recorded, and the two "CompAct"-labelled 200-q runs
  are the Gemma model-selection run (Table 2) and a prompt-variant run, both shared-generator.
- **Code:** `cleanCode/rear_integration_module*.py` already wires `cwyoon99_-_compact-7b`
  (GGUF path noted in source: `RichardErkhov/cwyoon99_-_CompAct-7b-gguf/CompAct-7b.Q4_K_S.gguf`).
- **If run:** update the qualitative sentence in §5.3 + reply R1.5 with the measured result.

## 2. Generation-variance repeatability check (optional; would harden the "no inference seed" limitation)

- **What:** Re-run the 200-question evaluation ~3–5× for the **temperature-0.3 methods only**
  (AutoCompressor, RECOMP, CompAct) on one dataset (HotpotQA is cheapest). Baseline and CRAG
  run at temperature 0 (deterministic) — no need to rerun them. Report run-to-run mean F1/EM
  and the standard deviation across reps, or simply confirm the rankings are stable.
- **Why:** The bootstrap CIs (`revision_stats.py` `boot_ci`, seed 42, 10,000 resamples)
  capture only **question-sampling** variance — they resample one fixed set of saved
  predictions and therefore cannot see **generation** randomness. Because no global inference
  seed was fixed and the compression methods generate at temperature 0.3, their reported
  numbers are a single stochastic draw. A few reruns would measure that variance directly and
  convert the Limitations admission ("we didn't seed, so there is variance") into a measured
  claim ("the variance is small relative to the gaps").
- **Note:** This does **not** replace the bootstrap — reruns stack on top of it. Table 4 CIs
  stay as-is even if this is run.
- **Cost:** ~200 q × 3 stochastic methods × 3–5 reps ≈ several thousand LLM calls; only worth
  running if a reviewer presses on reproducibility / the unseeded-generation point.
- **Status (2026-06-13):** not run. The limitation is currently disclosed honestly in §5.3 /
  the Limitations paragraph.
