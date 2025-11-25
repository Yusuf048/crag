# RAG Methods Comparison - Complete Usage Guide

## Overview
This guide explains how to run comparisons between REAR, CRAG, and Regular RAG methods with full control over dataset size, vector stores, and method selection.

---

## Key Changes Made

### 1. **Article Processing (FIXED)**
- **OLD**: `--max-articles` limited which questions' documents were processed
- **NEW**: All selected questions' documents are processed; `--max-articles` now limits total unique documents
- **Default**: `--max-articles 0` means **unlimited** (processes all documents from selected questions)

### 2. **Multiple Vector Stores**
- Use `--vector-store-name` to create/use different vector stores
- Keeps your existing vector stores safe
- Different datasets = different vector stores

### 3. **Separate Vector Store Creation**
- Use `--create-vector-store-only` to **only** create the vector store
- No evaluations run - saves time for large datasets
- Create vector store once, run evaluations later (multiple times if needed)

---

## Quick Start Examples

### 1. Run REAR Only (50 questions, all documents)
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --rear-only \
  --rear-top-k 20 \
  --rear-top-n 15
```

### 2. Run All Methods (with existing vector store)
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --use_compact \
  --rear-top-k 20 \
  --rear-top-n 15 \
  --crag-top-k 20 \
  --regular-top-k 20
```

### 3. Create New Vector Store Without Overwriting Old One
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 100 \
  --vector-store-name chroma_100q \
  --force-recreate \
  --rear-only
```

---

## Creating Vector Store Separately (RECOMMENDED for Large Datasets)

For large datasets (hundreds or thousands of questions), it's **highly recommended** to create the vector store separately first. This way, you can:
- Run the time-consuming vector store creation once
- Run evaluations multiple times without recreating the vector store
- Interrupt evaluations without losing vector store progress

### Step 1: Create Vector Store Only

**For Full Dataset (7,405 questions):**
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_dataset \
  --create-vector-store-only
```

This will:
- Load all 7,405 questions
- Extract and deduplicate all documents
- Create embeddings and store in ChromaDB
- Exit without running any evaluations

**For Test Dataset (50 questions):**
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_test \
  --create-vector-store-only
```

### Step 2: Run Evaluations (Fast, Can Run Multiple Times)

Once the vector store is created, run evaluations as many times as you want:

**Run REAR:**
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_dataset \
  --rear-only \
  --use_compact \
  --rear-top-k 20 \
  --rear-top-n 15 \
  --output-dir ./results_rear
```

**Run CRAG:**
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_dataset \
  --crag-only \
  --crag-top-k 20 \
  --output-dir ./results_crag
```

**Run Regular RAG:**
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_dataset \
  --regular-only \
  --regular-top-k 20 \
  --output-dir ./results_regular
```

### Benefits:
- ✅ Vector store creation happens once (may take hours for full dataset)
- ✅ Each evaluation is fast (only runs the RAG method)
- ✅ Can experiment with different parameters without recreating vectors
- ✅ Can run methods in parallel on different machines
- ✅ If evaluation fails, just restart - vector store is already there

---

## Running on Full Dataset

### Full HotPotQA Dev Set (7,405 questions)

#### Option 1: Run All Methods
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_dev \
  --output-dir ./results_full_dev \
  --use_compact \
  --rear-top-k 20 \
  --rear-top-n 15 \
  --crag-top-k 20 \
  --regular-top-k 20
```

#### Option 2: Run REAR Only (Faster)
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_dev \
  --output-dir ./results_rear_full \
  --rear-only \
  --use_compact \
  --rear-top-k 20 \
  --rear-top-n 15
```

#### Option 3: Run CRAG Only
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_dev \
  --output-dir ./results_crag_full \
  --crag-only \
  --crag-top-k 20
```

#### Option 4: Run Regular RAG Only
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_dev \
  --output-dir ./results_regular_full \
  --regular-only \
  --regular-top-k 20
```

---

## Understanding `--max-articles`

### What It Does NOW (After Fix):
1. Processes **ALL** documents from your selected questions
2. Deduplicates by document title
3. If `--max-articles 0` (default): **No limit** - uses all unique documents
4. If `--max-articles N`: Stops after N unique documents (useful for testing)

### Examples:

**Process ALL documents from 100 questions:**
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 100
  # max-articles defaults to 0 = unlimited
```

**Process only first 500 unique documents:**
```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 100 \
  --max-articles 500
```

---

## Managing Multiple Vector Stores

### Why Use Different Vector Stores?
- Different dataset sizes (50 questions vs 7405 questions)
- Different document sources
- Keep test vs production separate
- Experiment without losing existing data

### Creating a New Vector Store
```bash
# Small test set
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_test_50 \
  --force-recreate

# Medium set
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_dev_500 \
  --force-recreate

# Full set
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_7405 \
  --force-recreate
```

### Using Existing Vector Stores
```bash
# Use test set vector store
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_test_50 \
  --rear-only

# Use full set vector store
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full_7405 \
  --crag-only
```

### Your Vector Stores Will Look Like This:
```
vector_stores/
├── chroma_test_50/         # 50 questions
├── chroma_dev_500/         # 500 questions
├── chroma_full_7405/       # All 7405 questions
└── chroma_comparison/      # Default name
```

---

## Complete Parameter Reference

### Required Parameters
- `--hotpotqa PATH`: Path to HotPotQA dataset JSON/JSONL file

### Data Selection
- `--max-questions N`: Number of questions to evaluate (default: 50, use 7405 for full)
- `--max-articles N`: Max unique documents (default: 0 = unlimited)

### Method Selection (choose one or run all)
- `--rear-only`: Run only REAR
- `--crag-only`: Run only CRAG
- `--regular-only`: Run only Regular RAG
- *(omit all three to run all methods)*

### Vector Store Management
- `--vector-store-dir DIR`: Base directory for vector stores (default: ./vector_stores)
- `--vector-store-name NAME`: Subdirectory name for this vector store (default: chroma_comparison)
- `--no-use-existing`: Don't use existing vector store, create new one
- `--force-recreate`: Force recreate even if exists

### Retrieval Parameters
- `--rear-top-k N`: REAR retrieval count before reranking (default: 5)
- `--rear-top-n N`: REAR final count after reranking (default: 3)
- `--crag-top-k N`: CRAG retrieval count (default: 8)
- `--regular-top-k N`: Regular RAG retrieval count (default: 8)

### Model Options
- `--use_compact`: Use CompAct compression for REAR (requires compact model in LM Studio)

### Output
- `--output-dir DIR`: Results directory (default: ./comparison_results)

---

## Workflow Examples

### Scenario 1: Quick Test (50 questions)
```bash
# Create test vector store
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_test \
  --force-recreate \
  --rear-only

# Test passes, now try other methods
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_test \
  --crag-only
```

### Scenario 2: Medium Scale (500 questions)
```bash
# Create medium vector store
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_500q \
  --force-recreate \
  --output-dir ./results_500q

# Run all methods (will reuse vector store)
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_500q \
  --output-dir ./results_500q \
  --use_compact \
  --rear-top-k 20 \
  --rear-top-n 15 \
  --crag-top-k 20 \
  --regular-top-k 20
```

### Scenario 3: Full Production Run
```bash
# Step 1: Create full vector store (do once)
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_production \
  --force-recreate \
  --output-dir ./results_init \
  --rear-only

# Step 2: Run each method separately (can do in parallel on different machines)
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_production \
  --rear-only \
  --use_compact \
  --output-dir ./results_rear

python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_production \
  --crag-only \
  --output-dir ./results_crag

python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_production \
  --regular-only \
  --output-dir ./results_regular
```

---

## Important Notes

### Dataset Files
- **Small test**: `dev_500_recomp.json` (500 questions max)
- **Full dev set**: `hotpotqa_dev_fullwiki.json` (7,405 questions)

### Vector Store Behavior
- First run with a vector store name: **Creates** the vector store
- Subsequent runs with same name: **Reuses** existing vector store (fast)
- Use `--force-recreate` to rebuild from scratch

### Performance Considerations
- **7,405 questions** will take significant time (hours)
- Run methods individually (`--rear-only`, etc.) to parallelize
- Use `--use_compact` for REAR to reduce memory usage
- Monitor memory usage - full dataset requires substantial RAM

### BERTScore
- The comparison now uses **BERTScore F1** instead of Exact Match
- Provides better semantic similarity measurement
- Appears in graphs and summary statistics

---

## Troubleshooting

### "Vector store empty" error
- Make sure vector store was created first
- Check `--vector-store-name` matches between runs

### Memory issues
- Reduce `--max-questions`
- Use `--max-articles` to limit documents
- Run methods individually

### Want to start fresh
```bash
# Delete old vector stores
rm -rf ./vector_stores/chroma_*

# Or delete specific one
rm -rf ./vector_stores/chroma_test
```

---

## Summary

**To process ALL documents from your questions:**
```bash
# Just omit --max-articles (defaults to 0 = unlimited)
python run_comparison.py --hotpotqa YOUR_FILE.json --max-questions N
```

**To maintain multiple vector stores:**
```bash
# Use different --vector-store-name for each dataset
python run_comparison.py ... --vector-store-name chroma_test_50
python run_comparison.py ... --vector-store-name chroma_full_7405
```

**To run full dataset:**
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev_fullwiki.json \
  --max-questions 7405 \
  --vector-store-name chroma_full \
  --output-dir ./results_full
```
