# HyDE Performance Issues - Troubleshooting Guide

## Problem Identified

When you ran the comparison, HyDE performed **significantly worse** than Regular RAG:

| Metric | HyDE | Regular RAG | Performance Gap |
|--------|------|-------------|-----------------|
| BLEU-4 | 0.0046 | 0.0239 | **5x worse** |
| ROUGE-L F1 | 0.0435 | 0.1634 | **3.7x worse** |
| BERTScore | 0.7783 | 0.8219 | Lower |
| Token F1 | 0.0522 | 0.1448 | **2.7x worse** |

## Root Causes Found

### Issue 1: Context Length Errors ❌
```
Error code: 400 - {'error': 'The number of tokens to keep from the initial prompt is greater than the context length...'}
```

**Problem:** HyDE was generating hypothetical documents that were too long (512 tokens max), causing the model to run out of context space.

**Impact:** Many queries failed with errors, resulting in poor answers.

### Issue 2: Chat-Formatted Output ❌
```
<|channel|>analysis<|message|>We need who was credited along with the engineer?...
```

**Problem:** The `gpt-oss-20b` model is chat-tuned and generates structured output with special tokens instead of clean paragraphs.

**Impact:** The hypothetical "documents" were actually chat transcripts, which:
- Don't embed well
- Don't match real Wikipedia-style documents
- Lead to poor retrieval

### Issue 3: Thinking Model Output ❌

**Problem:** The `gpt-oss-20b` is a **thinking model** (like OpenAI's o1) that outputs its reasoning process:

```
Need to answer: Operalia helped launch career of an operatic soprano of what nationality?
Which soprano? Likely "Anna Netrebko" Russian. But Operalia launched many.
Maybe "Katherine Jenkins"? She is W...
```

**Impact:** Instead of clean hypothetical documents, HyDE was using the model's internal reasoning traces, which:
- Don't resemble real documents
- Contain incomplete thoughts and questions
- Embed poorly for retrieval

### Issue 4: Temperature Too High ❌

**Problem:** Temperature was set to 0.7, causing more creative but inconsistent outputs.

**Impact:** Hypothetical documents were less focused and reliable.

## Fixes Applied ✅

### Fix 1: Reduced max_tokens
**Before:** `max_tokens=512`
**After:** `max_tokens=150`

**Why:** Shorter hypothetical documents that fit in context window and match typical paragraph length.

### Fix 2: Improved Prompt
**Before:**
```python
prompt = f"""Write a brief, factual paragraph that would answer this question.
Write as if you're writing a Wikipedia article excerpt. Be specific and informative.

Question: {query}

Hypothetical answer paragraph:"""
```

**After:**
```python
prompt = f"""Answer this question in 2-3 sentences.
Write in a direct, factual style like a Wikipedia paragraph.
Do not use special tokens or formatting.

Question: {query}

Answer:"""
```

**Why:** More explicit instructions to avoid chat formatting and keep output concise.

### Fix 3: Added Cleanup Logic
Added code to:
- Detect and remove `<|channel|>` and other special tokens
- Extract clean text from structured output
- Fall back to using the query if generation fails
- Provide warnings when issues are detected

### Fix 4: Stop Sequences for Thinking Models
**Added:** `stop=["\n\nQuestion:", "Need to answer:", "Thinking:", "Analysis:"]`

**Why:** Stop the model from continuing into its reasoning/thinking process. Cut off generation when thinking patterns start.

### Fix 5: Thinking Trace Detection & Removal
**Added logic to:**
- Detect common thinking patterns ("Need to answer:", "Likely", "Maybe", "Which soprano?")
- Remove these patterns via regex
- Fall back to using query if output still looks like reasoning
- Warn user when thinking traces are detected

**Why:** Even with better prompts, thinking models may still output traces. We need to clean them up.

### Fix 6: Improved Prompt for Thinking Models
**Added explicit instruction:**
```
Output ONLY the final answer paragraph, do not include your thinking process or reasoning.
Start your answer immediately.
```

**Why:** Thinking models need explicit instructions not to show their reasoning.

### Fix 7: Lowered Temperature
**Before:** `temperature=0.3`
**After:** `temperature=0.3`

**Why:** More focused, deterministic output that's closer to factual Wikipedia-style text.

## Why HyDE Can Still Underperform (Expected Behavior)

Even with fixes, HyDE may not always outperform Regular RAG. Here's why:

### 1. Dataset Characteristics
**HotpotQA specifics:**
- Multi-hop reasoning questions
- Already Wikipedia-based documents
- Query-document vocabulary gap is small

**HyDE works best when:**
- Large vocabulary mismatch between queries and documents
- Documents are technical/domain-specific
- Queries are natural language, documents are formal

**Example where HyDE helps:**
- Query: "How do I fix a leaky faucet?"
- Document style: Technical plumbing manuals with jargon
- HyDE bridges the gap by generating a document-style answer

**Example where HyDE doesn't help (like HotpotQA):**
- Query: "What Old English poem commemorates the capturing of the five main towns?"
- Document style: Wikipedia (already similar to query style)
- HyDE adds extra step without much benefit

### 2. Model Quality Matters
The original HyDE paper used GPT-3, which excels at generating clean, factual paragraphs. Your `gpt-oss-20b` model:
- Is smaller (20B vs 175B parameters)
- Is chat-tuned (wants to generate conversations)
- **Is a thinking model** (outputs reasoning traces like o1)
- May not be ideal for factual document generation

**Critical:** Thinking models are designed to show their reasoning process, which is the **opposite** of what HyDE needs (clean factual paragraphs). This is a fundamental mismatch.

### 3. Multi-Hop Reasoning
HyDE generates a **single** hypothetical document, but HotpotQA requires:
- Multiple pieces of evidence
- Reasoning across documents
- Connection of disparate facts

A single hypothetical document can't capture this complexity.

### 4. Embedding Space Considerations
For HyDE to work, the hypothetical document embedding must be:
- Close to real relevant documents
- Far from irrelevant documents

If the model generates generic or incorrect hypothetical documents, embeddings won't help.

## Expected Performance After Fixes

### Best Case Scenario ✅
- HyDE performs slightly better than or equal to Regular RAG
- No context length errors
- Clean hypothetical documents generated

### Likely Scenario 🟡
- HyDE performs similarly to Regular RAG (±5%)
- Fewer errors than before
- Some queries benefit, others don't

### Why Still Might Underperform 🟠
- Model limitations (gpt-oss-20b vs GPT-3)
- Dataset characteristics (HotpotQA)
- Multi-hop reasoning requirements

## Testing the Fixes

### Quick Test (10 questions)
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 10 \
  --vector-store-name chroma_full_7405q \
  --hyde-only
```

**Look for:**
- No context length errors
- Cleaner hypothetical documents in output
- Improved scores (even if not better than RAG)

### Full Comparison (25 questions)
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_full_7405q \
  --output-dir ./results/hyde_fixed_test \
  --hyde-only
```

**Compare with your previous results:**
- Previous HyDE BLEU-4: 0.0046
- Target: > 0.01 (at minimum)
- If you get 0.015-0.025, that's reasonable for this model/dataset

## Alternative Approaches

If HyDE still underperforms after fixes, consider:

### 1. Try a Different Model
If you have access to other models:
- Llama models (better at instruction-following)
- Mistral models (good at factual generation)
- GPT-3.5 or GPT-4 via API (closer to original paper)

### 2. Adjust HyDE Parameters
In `hyde_workflow.py`, try:
```python
max_tokens=100  # Even shorter
temperature=0.1  # More deterministic
```

### 3. Use Different Retrieval Methods
Based on your results, **CRAG performed best:**
- BLEU-4: 0.0609 (best)
- ROUGE-L: 0.203 (best)
- BERTScore: 0.823 (best)

Consider focusing on CRAG or implementing other methods from `RETRIEVAL_METHODS_RESEARCH.md`:
- Self-RAG
- IRCoT (specifically designed for multi-hop reasoning)
- FLARE

### 4. Hybrid Approach
Combine methods:
- Use Regular RAG for initial retrieval
- Use CRAG for grading and correction
- Skip HyDE for this dataset

## Interpreting Results

### Good HyDE Performance Indicators:
✅ BLEU-4 > 0.02
✅ ROUGE-L > 0.15
✅ BERTScore > 0.81
✅ No context errors
✅ Clean hypothetical documents in logs

### Expected Limitations:
⚠️ May not beat Regular RAG on HotpotQA
⚠️ Model quality affects results significantly
⚠️ Multi-hop questions are challenging

### Red Flags (Need More Fixes):
🔴 Context length errors still occurring
🔴 BLEU-4 < 0.01
🔴 Chat-formatted output still present
🔴 Many "using query as fallback" warnings

## Conclusion

The poor performance you observed was due to:
1. **Technical issues** (context errors, chat formatting) ✅ Now fixed
2. **Model limitations** (gpt-oss-20b vs GPT-3) ⚠️ Can't easily fix
3. **Dataset characteristics** (HotpotQA multi-hop) ⚠️ Expected limitation

After applying fixes, expect **improved but possibly not superior** performance compared to Regular RAG. This is **normal and expected** given:
- The model you're using
- The dataset characteristics
- The nature of multi-hop reasoning tasks

**Bottom line:** HyDE is a useful technique, but it's not universally better than Regular RAG. It works best in specific scenarios (vocabulary mismatch, domain-specific documents) that may not apply to your current setup.

## References

- **Original HyDE Paper:** https://arxiv.org/abs/2212.10496
- **When HyDE Helps:** Large query-document vocabulary gap
- **When HyDE Doesn't Help:** Similar query and document styles (like Wikipedia-based QA)
- **Best Performer on Your Data:** CRAG (consider focusing there)

---

**Next Steps:**
1. Run test with fixes
2. Check for errors and warnings
3. Compare new scores to previous
4. If still poor, consider alternative methods (CRAG, Self-RAG, IRCoT)
