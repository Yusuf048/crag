# MuSiQue Dataset Usage Guide

## Overview

MuSiQue (Multi-hop Questions via Single-hop Question Composition) is a multi-hop question answering dataset similar to HotpotQA. The dataset has been successfully downloaded and integrated into your comparison framework.

## Dataset Location

```
/Users/yalpdemir/Dev/crag/musique/data/
```

## Available Files

### MuSiQue-Answerable (All questions have answers)
- **Train**: `musique_ans_v1.0_train.jsonl` (19,938 questions, 230MB)
- **Dev**: `musique_ans_v1.0_dev.jsonl` (2,417 questions, 29MB)
- **Test**: `musique_ans_v1.0_test.jsonl` (2,459 questions, 27MB)

### MuSiQue-Full (Includes unanswerable questions)
- **Train**: `musique_full_v1.0_train.jsonl` (39,876 questions, 455MB)
- **Dev**: `musique_full_v1.0_dev.jsonl` (4,834 questions, 57MB)
- **Test**: `musique_full_v1.0_test.jsonl` (4,918 questions, 53MB)

## Dataset Format

### JSONL Structure
Each line is a JSON object with the following structure:

```json
{
  "id": "2hop__460946_294723",
  "question": "Who is the spouse of the Green performer?",
  "question_decomposition": [
    {
      "id": 460946,
      "question": "Green >> performer",
      "answer": "Steve Hillage",
      "paragraph_support_idx": 10
    },
    {
      "id": 294723,
      "question": "#1 >> spouse",
      "answer": "Miquette Giraudy",
      "paragraph_support_idx": 5
    }
  ],
  "paragraphs": [
    {
      "idx": 0,
      "title": "Grant's First Stand",
      "paragraph_text": "Grant's First Stand is the debut album...",
      "is_supporting": false
    },
    ...
  ],
  "answer": "Miquette Giraudy",
  "answer_aliases": [],
  "answerable": true
}
```

### Key Fields

- **id**: Unique identifier for the question
- **question**: The multi-hop question to answer
- **question_decomposition**: Shows the reasoning steps (very useful for analysis!)
- **paragraphs**: List of context paragraphs with supporting information
  - **title**: Title of the document/paragraph
  - **paragraph_text**: The actual text content
  - **is_supporting**: Whether this paragraph is needed to answer the question
- **answer**: The ground truth answer
- **answerable**: Whether the question can be answered (only in Full version)

## Comparison with HotpotQA

| Feature | HotpotQA | MuSiQue |
|---------|----------|---------|
| **Format** | JSON | JSONL (one JSON per line) |
| **Question Types** | Multi-hop | Multi-hop (2-4 hops) |
| **Paragraph Structure** | Title + sentences list | Title + full paragraph text |
| **Question Decomposition** | ❌ Not provided | ✅ Explicitly provided |
| **Unanswerable Questions** | ❌ No | ✅ Yes (in Full version) |
| **Dev Set Size** | 7,405 questions | 2,417 (Ans) / 4,834 (Full) |

## Using MuSiQue with Your Comparison Framework

**Important:** Always activate the `rear-env` conda environment before running comparisons:

```bash
conda activate rear-env
cd /Users/yalpdemir/Dev/crag
```

### Quick Test (5 questions)

```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 5 \
  --vector-store-name chroma_musique_test \
  --output-dir ./results/musique_test_5 \
  --force-recreate-vector-store
```

### Small Test (25 questions)

```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/musique_comparison_25 \
  --force-recreate-vector-store
```

### Medium Test (100 questions - Recommended)

```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 100 \
  --vector-store-name chroma_musique_100 \
  --output-dir ./results/musique_comparison_100 \
  --force-recreate-vector-store
```

### Test Specific Methods

**HyDE only:**
```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/musique_hyde_test \
  --hyde-only \
  --force-recreate-vector-store
```

**CRAG only:**
```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/musique_crag_test \
  --crag-only \
  --force-recreate-vector-store
```

## Auto-Detection

The dataset loader automatically detects MuSiQue files from the filename:

```python
# These will be automatically detected as MuSiQue:
- musique/data/musique_ans_v1.0_dev.jsonl
- musique/data/musique_full_v1.0_dev.jsonl
- any file containing "musique" in the path
```

You can also explicitly specify:

```bash
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --dataset-name musique \
  ...
```

## Vector Store Considerations

### Storage Requirements

Each question in MuSiQue has **20 paragraphs** on average (vs 10 in HotpotQA):

- **25 questions**: ~500 documents → ~50MB vector store
- **100 questions**: ~2,000 documents → ~200MB vector store
- **500 questions**: ~10,000 documents → ~1GB vector store

### Creating Dedicated Vector Stores

For best results, create separate vector stores for different datasets:

```bash
# HotpotQA vector store
python run_comparison.py --hotpotqa dev_500_recomp.json --max-questions 100 \
  --vector-store-name chroma_hotpotqa_100 ...

# MuSiQue vector store
python run_comparison.py --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 100 --vector-store-name chroma_musique_100 ...
```

## Expected Performance Differences

MuSiQue is considered **more challenging** than HotpotQA:

### Why MuSiQue is Harder

1. **Longer reasoning chains**: 2-4 hops (vs 2 hops in HotpotQA)
2. **More distractors**: 20 paragraphs per question (vs 10 in HotpotQA)
3. **Complex composition**: Questions are composed from multiple single-hop questions
4. **Less lexical overlap**: Question and answer may have fewer shared words

### Expected Score Ranges

Based on the original MuSiQue paper benchmarks:

| Method | Expected Answer F1 | Expected Support F1 |
|--------|-------------------|---------------------|
| **Baseline RAG** | 0.30-0.35 | 0.45-0.50 |
| **CRAG** | 0.35-0.42 | 0.50-0.55 |
| **HyDE** | 0.28-0.35 | 0.42-0.48 |
| **REAR** | 0.32-0.38 | 0.48-0.52 |

Compare these to your HotpotQA results:
- Regular RAG achieved BLEU-4: 0.0239 on HotpotQA
- CRAG achieved BLEU-4: 0.0609 on HotpotQA

**Expect ~20-30% lower scores on MuSiQue** due to increased difficulty.

## Analyzing Results

### Key Metrics to Watch

1. **Answer F1**: How well the predicted answer matches ground truth
2. **BLEU/ROUGE**: Text similarity metrics
3. **BERTScore**: Semantic similarity
4. **Support F1**: How well supporting facts are identified

### Question Decomposition Analysis

MuSiQue provides explicit reasoning steps. You can analyze:

```python
# Example: Check if your method retrieved the supporting paragraphs
for question in questions:
    decomposition = question['question_decomposition']
    for step in decomposition:
        support_idx = step['paragraph_support_idx']
        # Check if this paragraph was retrieved
```

## Advantages of MuSiQue for Your Research

1. **Explicit reasoning paths**: `question_decomposition` shows the intended steps
2. **Better evaluation**: Can evaluate intermediate reasoning, not just final answer
3. **Challenging dataset**: Better differentiates between methods
4. **Clean dataset**: Carefully constructed to avoid annotation artifacts
5. **Unanswerable questions**: Test robustness (Full version)

## Recommended Testing Strategy

### Phase 1: Small-Scale Test (5-25 questions)
Test that everything works:
```bash
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_test \
  --output-dir ./results/musique_initial_test
```

**Expected runtime**: ~30-60 minutes for all methods

### Phase 2: Medium-Scale Comparison (100 questions)
Get reliable metrics:
```bash
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 100 \
  --vector-store-name chroma_musique_100 \
  --output-dir ./results/musique_comparison_100
```

**Expected runtime**: ~2-3 hours for all methods

### Phase 3: Full Dev Set (2,417 questions)
For publication-ready results (if needed):
```bash
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 2417 \
  --vector-store-name chroma_musique_full \
  --output-dir ./results/musique_full_dev
```

**Expected runtime**: ~20-30 hours for all methods
**Note**: Run overnight or in the background

## Troubleshooting

### Issue: "Retrieved 0 documents" / Empty vector store

**Symptoms:**
- `[HyDE] Retrieved 0 documents`
- Vector store file is only 160KB (should be several MB)
- Errors like "Empty candidate sentence detected"

**Root Cause:** Empty or corrupted vector store (not properly populated with documents)

**Solution 1: Force recreate the vector store**
```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/musique_test \
  --force-recreate-vector-store
```

**Solution 2: Delete the corrupted vector store and create new one**
```bash
conda activate rear-env

# Delete corrupted store
rm -rf vector_stores/chroma_musique_dev_ans_25

# Create new one
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25_new \
  --output-dir ./results/musique_test
```

**Verify the fix:**
```bash
# Check vector store size (should be several MB, not KB)
ls -lh vector_stores/chroma_musique_25/chroma.sqlite3

# Should see something like:
# -rw-r--r--  1 user  staff   15M Nov 26 01:00 chroma.sqlite3
# NOT: 160K
```

### Issue: "No such file or directory"

**Solution**: Use absolute path:
```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa /Users/yalpdemir/Dev/crag/musique/data/musique_ans_v1.0_dev.jsonl \
  ...
```

### Issue: Wrong conda environment

**Symptoms:**
- `ModuleNotFoundError: No module named 'langchain_chroma'`
- Import errors

**Solution**: Activate `rear-env`
```bash
conda activate rear-env
# Verify
which python
# Should show: /Users/yalpdemir/anaconda3/envs/rear-env/bin/python
```

### Issue: Out of memory

**Solution**: Reduce max_questions or use smaller vector stores:
```bash
conda activate rear-env

# Try fewer questions at a time
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 10 \
  --vector-store-name chroma_musique_10 \
  --output-dir ./results/musique_small \
  --force-recreate-vector-store
```

### Issue: Slow performance

**Solution**:
- Use the Answerable version (smaller than Full)
- Create smaller test sets first
- Use dedicated vector stores
- Test with `--hyde-only` first (faster than all methods)

## Comparing HotpotQA vs MuSiQue

Run both and compare:

```bash
# HotpotQA
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_hotpot_50 \
  --output-dir ./results/hotpot_comparison_50

# MuSiQue
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 50 \
  --vector-store-name chroma_musique_50 \
  --output-dir ./results/musique_comparison_50

# Compare results
diff results/hotpot_comparison_50/summary.csv results/musique_comparison_50/summary.csv
```

## References

- **Paper**: [MuSiQue: Multi-hop Questions via Single-hop Question Composition](https://arxiv.org/pdf/2108.00573.pdf)
- **Leaderboard**:
  - [MuSiQue-Answerable](https://leaderboard.allenai.org/musique_ans)
  - [MuSiQue-Full](https://leaderboard.allenai.org/musique_full)
- **License**: CC BY 4.0

## Next Steps

1. ✅ **Test with 5 questions** to ensure everything works
2. ✅ **Run 25-question comparison** to get initial metrics
3. 📊 **Analyze results** - compare with HotpotQA performance
4. 🔬 **Deep dive**: Use `question_decomposition` to analyze reasoning
5. 📈 **Scale up**: Run 100+ questions for publication-ready results

---

**Ready to test?** Start with:

```bash
cd /Users/yalpdemir/Dev/crag

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/musique_test_25
```

This will create a vector store and test all four methods (Regular RAG, CRAG, REAR, HyDE) on 25 MuSiQue questions.
