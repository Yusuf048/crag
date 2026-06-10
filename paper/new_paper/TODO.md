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
