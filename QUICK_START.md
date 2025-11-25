# Quick Start Guide - Vector Store Creation

## TL;DR - Running on Full Dataset

### Step 1: Create Vector Store (Run Once - Takes Time)

```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_7405 \
  --create-vector-store-only
```

**This will:**
- Load all 7,405 questions from HotPotQA
- Extract all unique documents
- Create embeddings using LM Studio
- Save to `./vector_stores/chroma_full_7405/`
- Exit (no evaluations run)

**Time:** May take several hours depending on your machine.

---

### Step 2: Run Evaluations (Fast - Can Repeat)

Once vector store is created, run any method as many times as you want:

**REAR:**
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_7405 \
  --rear-only \
  --rear-top-k 20 \
  --rear-top-n 15
```

**CRAG:**
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_7405 \
  --crag-only \
  --crag-top-k 20
```
```bash
python run_comparison.py \
  --hotpotqa data/compact_data/retrieval/contriever-msmarco_HotpotQA/dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_full_7405 \
  --crag-only \
  --crag-top-k 20
```

**Regular RAG:**
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_7405 \
  --regular-only \
  --regular-top-k 20
```
```bash
python run_comparison.py \
  --hotpotqa data/compact_data/retrieval/contriever-msmarco_HotpotQA/dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_full_7405 \
  --regular-only \
  --regular-top-k 20
```

---

## Key Parameters Explained

| Parameter | What It Does | Example |
|-----------|--------------|---------|
| `--create-vector-store-only` | Only create vector store, don't run evaluations | Required for Step 1 |
| `--vector-store-name` | Name for your vector store (keeps multiple stores separate) | `chroma_full_7405` |
| `--max-questions` | Number of questions to process | `7405` for full dataset |
| `--rear-only` | Run only REAR method | Use in Step 2 |
| `--crag-only` | Run only CRAG method | Use in Step 2 |
| `--regular-only` | Run only Regular RAG method | Use in Step 2 |

---

## Why Use This Approach?

✅ **Create vector store once** - Takes hours for full dataset
✅ **Run evaluations many times** - Only takes minutes
✅ **Safe to interrupt** - Vector store persists
✅ **Experiment freely** - Try different parameters without rebuilding
✅ **Parallel execution** - Run different methods simultaneously

---

## Testing with Small Dataset First

**Recommended:** Test with 50 questions first to ensure everything works:

**Step 1: Create test vector store**
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_test_50 \
  --create-vector-store-only
```

**Step 2: Test REAR**
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_test_50 \
  --rear-only
```

---

## Important Notes

1. **Keep vector store names unique** to avoid overwriting
2. **Use same `--max-questions`** value in Step 1 and Step 2
3. **Use same `--vector-store-name`** in Step 1 and Step 2
4. **No `--max-articles` needed** - automatically processes all documents from selected questions
5. **Make sure LM Studio is running** with required models loaded

---

## Your Vector Stores

After creating vector stores, you'll have:

```
vector_stores/
├── chroma_test_50/          # 50 questions (for testing)
├── chroma_full_7405/        # Full 7,405 questions
└── chroma_comparison/       # Default name (if used)
```

Each vector store is independent and can be used separately.

---

## Full Documentation

See [USAGE_GUIDE.md](USAGE_GUIDE.md) for complete documentation with all options and examples.
