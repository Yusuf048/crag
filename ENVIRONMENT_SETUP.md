# Environment Setup Guide

## Active Environment: `rear-env`

All experiments and comparisons should be run in the `rear-env` conda environment.

## Activating the Environment

```bash
conda activate rear-env
```

## Quick Start

### 1. Activate Environment
```bash
cd /Users/yalpdemir/Dev/crag
conda activate rear-env
```

### 2. Verify Environment
```bash
which python
# Should show: /Users/yalpdemir/anaconda3/envs/rear-env/bin/python

python --version
# Should show Python version used in rear-env
```

### 3. Run Comparisons

**Force recreate the MuSiQue vector store** (fixes the 0 documents issue):

```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/musique_test_25 \
  --force-recreate-vector-store
```

## Common Issues

### Issue: "0 documents retrieved"

**Cause:** Empty or corrupted vector store

**Solution:** Force recreate the vector store
```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25_NEW \
  --output-dir ./results/musique_test \
  --force-recreate-vector-store
```

### Issue: "ModuleNotFoundError"

**Cause:** Wrong environment activated

**Solution:**
```bash
conda activate rear-env
# Then run your command again
```

### Issue: Vector store from different dataset

**Cause:** Reusing vector store name from HotpotQA for MuSiQue

**Solution:** Use a unique name for each dataset
```bash
# HotpotQA
--vector-store-name chroma_hotpot_25

# MuSiQue
--vector-store-name chroma_musique_25

# 2WikiMultihopQA
--vector-store-name chroma_2wiki_25
```

## Testing Different Datasets

### HotpotQA (your original dataset)
```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/hotpot_test_25
```

### MuSiQue (newly added)
```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/musique_test_25 \
  --force-recreate-vector-store
```

## Quick Test (5 questions, HyDE only)

Fast test to verify everything works:

```bash
conda activate rear-env

python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 5 \
  --vector-store-name chroma_musique_5_test \
  --output-dir ./results/musique_quick_test \
  --hyde-only \
  --force-recreate-vector-store
```

**Expected output:**
- "Creating new vector store..."
- "Vector store created with ~100 documents" (5 questions × ~20 docs each)
- "[HyDE] Retrieved N documents" where N > 0
- No "Retrieved 0 documents" errors

## Environment Information

**Environment name:** `rear-env`
**Location:** `/Users/yalpdemir/anaconda3/envs/rear-env`
**Python:** Check with `python --version` in environment

## Installed Packages (Key Dependencies)

These should be installed in `rear-env`:
- langchain
- langchain-core
- langchain-chroma
- langchain-openai
- chromadb
- openai
- torch
- transformers
- bert-score
- rouge-score
- nltk

To verify a package is installed:
```bash
conda activate rear-env
pip show langchain-chroma
```

## Workflow Summary

```bash
# 1. Activate environment
conda activate rear-env

# 2. Navigate to project
cd /Users/yalpdemir/Dev/crag

# 3. Run comparison
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/musique_test_25 \
  --force-recreate-vector-store

# 4. Check results
ls -lh results/musique_test_25/
cat results/musique_test_25/summary.csv
```

## Debugging

If you encounter issues, run this diagnostic:

```bash
conda activate rear-env
cd /Users/yalpdemir/Dev/crag

# Test dataset loading
python -c "
from dataset_loaders import DatasetLoader
loader = DatasetLoader()
questions, documents = loader.load_dataset(
    'musique',
    'musique/data/musique_ans_v1.0_dev.jsonl',
    max_questions=5
)
print(f'Loaded {len(questions)} questions, {len(documents)} documents')
"
```

**Expected output:**
```
================================================================================
Loading MUSIQUE dataset
File: musique/data/musique_ans_v1.0_dev.jsonl
Max questions: 5
Max articles: unlimited
================================================================================

[MuSiQue] Loaded 5 questions, 97 unique documents
Loaded 5 questions, 97 documents
```

If you see this, the dataset loader is working correctly and the issue is with the vector store creation.

## Next Steps

1. **Delete the corrupted vector store:**
   ```bash
   rm -rf vector_stores/chroma_musique_dev_ans_25
   ```

2. **Run with force recreate:**
   ```bash
   conda activate rear-env

   python run_comparison.py \
     --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
     --max-questions 25 \
     --vector-store-name chroma_musique_25 \
     --output-dir ./results/musique_test_25 \
     --force-recreate-vector-store
   ```

3. **Verify vector store size:**
   ```bash
   ls -lh vector_stores/chroma_musique_25/chroma.sqlite3
   ```

   Should be **several MB** (not 160KB like the corrupted one)

4. **Check retrieval works:**
   Look for "[HyDE] Retrieved N documents" where N > 0 in the output
