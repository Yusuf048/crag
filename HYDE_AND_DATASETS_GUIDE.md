# HyDE and Multiple Datasets Integration Guide

## Overview

This guide explains the new features added to the RAG comparison framework:
1. **HyDE (Hypothetical Document Embeddings)** retrieval method
2. **Support for multiple datasets** (HotpotQA, MuSiQue, 2WikiMultihopQA)

## What is HyDE?

HyDE (Hypothetical Document Embeddings) is a zero-shot dense retrieval method that improves retrieval quality by:

1. Taking your query (e.g., "What is the capital of France?")
2. Generating a hypothetical document (e.g., "Paris is the capital and largest city of France...")
3. Embedding the hypothetical document instead of the query
4. Using that embedding to search the vector store

**Why this works better:** Document embeddings and query embeddings often have different distributions. By searching with a document-like embedding, we find more relevant matches.

**Paper:** "Precise Zero-Shot Dense Retrieval without Relevance Labels" (2022)
**ArXiv:** https://arxiv.org/abs/2212.10496

## New Files Added

```
crag/
├── RETRIEVAL_METHODS_RESEARCH.md    # Comprehensive research documentation
├── hyde_workflow.py                  # HyDE implementation
├── dataset_loaders.py                # Unified dataset loader
└── HYDE_AND_DATASETS_GUIDE.md       # This file
```

## Quick Start

### 1. Run HyDE with Existing HotpotQA Dataset

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_test_50 \
  --hyde-only
```

### 2. Run HyDE with MuSiQue Dataset

First, download MuSiQue:
```bash
# Clone the MuSiQue repository
git clone https://github.com/StonyBrookNLP/musique.git
cd musique
# Follow their instructions to download data
```

Then run:
```bash
python run_comparison.py \
  --hotpotqa path/to/musique_dev.json \
  --dataset musique \
  --max-questions 50 \
  --vector-store-name chroma_musique_50 \
  --hyde-only
```

### 3. Run HyDE with 2WikiMultihopQA Dataset

First, download 2WikiMultihopQA:
```bash
# Clone the 2WikiMultihopQA repository
git clone https://github.com/Alab-NII/2wikimultihop.git
cd 2wikimultihop
# Follow their instructions to download data
```

Then run:
```bash
python run_comparison.py \
  --hotpotqa path/to/2wikimultihopqa_dev.json \
  --dataset 2wikimultihopqa \
  --max-questions 50 \
  --vector-store-name chroma_2wiki_50 \
  --hyde-only
```

### 4. Compare All Methods (Including HyDE)

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_test_50
```

This will run REAR, CRAG, Regular RAG, and HyDE together.

## Command Line Arguments

### New Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--hyde-top-k` | int | 8 | Number of documents HyDE retrieves |
| `--hyde-only` | flag | False | Run only HyDE method |
| `--dataset` | str | None | Dataset type: `hotpotqa`, `musique`, or `2wikimultihopqa` |

### Usage Examples

**Auto-detect dataset type:**
```bash
python run_comparison.py \
  --hotpotqa hotpotqa_dev.json \
  --max-questions 100
# Will auto-detect as 'hotpotqa' from filename
```

**Explicitly specify dataset:**
```bash
python run_comparison.py \
  --hotpotqa my_dataset.json \
  --dataset musique \
  --max-questions 100
```

**Compare CRAG vs HyDE:**
```bash
# Run CRAG only
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 100 \
  --vector-store-name chroma_100 \
  --crag-only

# Run HyDE only (reusing same vector store)
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 100 \
  --vector-store-name chroma_100 \
  --hyde-only
```

## Dataset Formats

### HotpotQA Format
```json
{
  "_id": "5a8b57f25542995d1e6f1371",
  "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
  "answer": "yes",
  "context": [
    ["Scott Derrickson", ["Scott Derrickson is an American director..."]],
    ["Ed Wood", ["Edward Davis Wood Jr. was an American filmmaker..."]]
  ],
  "supporting_facts": [
    ["Scott Derrickson", 0],
    ["Ed Wood", 0]
  ]
}
```

### MuSiQue Format
```json
{
  "id": "2hop__123456_789012",
  "paragraphs": [
    {
      "idx": 0,
      "title": "Example Title",
      "paragraph_text": "Example text...",
      "is_supporting": true
    }
  ],
  "question": "Example question?",
  "question_decomposition": [...],
  "answer": "Example answer",
  "answerable": true
}
```

### 2WikiMultihopQA Format
```json
{
  "_id": "123",
  "question": "Example question?",
  "answer": "Example answer",
  "context": [
    ["Title1", ["Paragraph 1", "Paragraph 2"]],
    ["Title2", ["Paragraph 1"]]
  ],
  "supporting_facts": [
    ["Title1", 0],
    ["Title2", 0]
  ],
  "evidences": ["step1", "step2"],
  "evidences_id": [...]
}
```

## Dataset Loader API

If you want to use the dataset loader in your own code:

```python
from dataset_loaders import DatasetLoader

# Initialize loader
loader = DatasetLoader()

# Load HotpotQA
questions, documents = loader.load_dataset(
    'hotpotqa',
    'path/to/hotpotqa.json',
    max_questions=100
)

# Load MuSiQue
questions, documents = loader.load_dataset(
    'musique',
    'path/to/musique.json',
    max_questions=100
)

# Auto-detect dataset type
dataset_name = loader.auto_detect_dataset('hotpotqa_dev.json')
print(dataset_name)  # Output: 'hotpotqa'

# Get supported datasets
print(loader.get_supported_datasets())
# Output: ['hotpotqa', 'musique', '2wikimultihopqa']
```

## HyDE Workflow API

If you want to use HyDE directly:

```python
from hyde_workflow import HyDEWorkflow

# Initialize HyDE
hyde = HyDEWorkflow(
    chroma_persist_dir='./vector_stores/chroma_comparison',
    llm_model_name='gemma-3-12b-it-dwq',
    embed_model_name='text-embedding-nomic-embed-text-v1.5',
    api_base='http://127.0.0.1:1234/v1',
    retriever_top_k=5,
    temperature=0.7
)

# Query
result = hyde.query("What is the capital of France?")

print("Answer:", result['response'])
print("Hypothetical Doc:", result['hypothetical_document'])
print("Retrieved Docs:", len(result['documents']))
```

## Complete Workflow Example

### Step 1: Create Vector Store

```bash
# For HotpotQA
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_hotpot_500 \
  --create-vector-store-only

# For MuSiQue
python run_comparison.py \
  --hotpotqa path/to/musique_dev.json \
  --dataset musique \
  --max-questions 500 \
  --vector-store-name chroma_musique_500 \
  --create-vector-store-only
```

### Step 2: Run Each Method

```bash
# Test REAR
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_hotpot_500 \
  --rear-only \
  --output-dir ./results/hotpot_rear

# Test CRAG
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_hotpot_500 \
  --crag-only \
  --output-dir ./results/hotpot_crag

# Test HyDE
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_hotpot_500 \
  --hyde-only \
  --output-dir ./results/hotpot_hyde

# Test Regular RAG
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 500 \
  --vector-store-name chroma_hotpot_500 \
  --regular-only \
  --output-dir ./results/hotpot_regular
```

### Step 3: Compare Results

Each run creates:
- `raw_results.csv` - Detailed results for each question
- `summary.csv` - Aggregated statistics
- `performance_comparison.png` - Visual comparison
- `comparison_report.txt` - Text report

Compare the summaries:
```bash
# View summaries
cat ./results/hotpot_rear/summary.csv
cat ./results/hotpot_crag/summary.csv
cat ./results/hotpot_hyde/summary.csv
cat ./results/hotpot_regular/summary.csv
```

## Testing Your Setup

### Quick Test (10 questions)

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 10 \
  --vector-store-name chroma_test_10 \
  --hyde-only
```

### Test HyDE Directly

```bash
python hyde_workflow.py ./vector_stores/chroma_comparison
```

### Test Dataset Loader

```bash
# Test HotpotQA loading
python dataset_loaders.py dev_500_recomp.json hotpotqa

# Test auto-detection
python dataset_loaders.py dev_500_recomp.json
```

## Performance Tips

1. **Vector Store Reuse:** Create the vector store once, then run multiple methods:
   ```bash
   # Create once
   python run_comparison.py --hotpotqa data.json --max-questions 1000 \
     --vector-store-name chroma_1k --create-vector-store-only

   # Run many times
   python run_comparison.py --hotpotqa data.json --max-questions 1000 \
     --vector-store-name chroma_1k --hyde-only
   ```

2. **Parallel Runs:** Run different methods in parallel (different terminals):
   ```bash
   # Terminal 1
   python run_comparison.py ... --rear-only --output-dir ./results/rear

   # Terminal 2 (simultaneously)
   python run_comparison.py ... --hyde-only --output-dir ./results/hyde
   ```

3. **Incremental Testing:** Start small, scale up:
   ```bash
   # Test with 10 questions
   python run_comparison.py ... --max-questions 10

   # If works, try 50
   python run_comparison.py ... --max-questions 50

   # Then full dataset
   python run_comparison.py ... --max-questions 7405
   ```

## Troubleshooting

### Error: "Cannot auto-detect dataset type"

**Solution:** Specify dataset explicitly:
```bash
python run_comparison.py --hotpotqa mydata.json --dataset hotpotqa ...
```

### Error: "HyDE initialization failed"

**Possible causes:**
1. LM Studio not running
2. Wrong model name
3. API base URL incorrect

**Solution:**
```bash
# Check LM Studio is running at http://127.0.0.1:1234
# Check model name matches what's loaded in LM Studio
```

### Error: "FileNotFoundError: Dataset file not found"

**Solution:** Use absolute path or check file exists:
```bash
python run_comparison.py --hotpotqa /full/path/to/dataset.json ...
```

### HyDE generates poor hypothetical documents

**Solution:** Adjust temperature:
```python
# In hyde_workflow.py, line 383
temperature=0.7  # Try values between 0.5-1.0
# Lower = more focused, Higher = more creative
```

## Understanding Results

### Metrics Explained

- **BLEU-1/2/3/4:** N-gram overlap (higher is better)
- **ROUGE-L F1:** Longest common subsequence (higher is better)
- **BERTScore:** Semantic similarity (higher is better)
- **Token F1:** Token-level precision and recall (higher is better)
- **Total Time:** Response time in seconds (lower is better)

### When HyDE Works Best

HyDE typically excels when:
- Questions require factual, document-style answers
- The vector store contains informational text (like Wikipedia)
- Query-document vocabulary mismatch exists

HyDE may underperform when:
- Questions are very short or abstract
- Answers require multi-hop reasoning steps
- The hypothetical document leads to semantic drift

## Next Steps

1. **Compare with existing methods:** Run all methods on the same dataset
2. **Try different datasets:** Test generalization across HotpotQA, MuSiQue, and 2WikiMultihopQA
3. **Tune parameters:** Experiment with `--hyde-top-k`, temperature, etc.
4. **Analyze errors:** Look at `raw_results.csv` to understand failure modes

## Additional Resources

- **Full Research Documentation:** See `RETRIEVAL_METHODS_RESEARCH.md`
- **Original CRAG/REAR Guide:** See `USAGE_GUIDE.md` and `QUICK_START.md`
- **HyDE Paper:** https://arxiv.org/abs/2212.10496
- **MuSiQue Paper:** https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00475/110996
- **2WikiMultihopQA Paper:** https://arxiv.org/abs/2011.01060

## Support

For issues or questions:
1. Check this guide
2. Check `RETRIEVAL_METHODS_RESEARCH.md` for method details
3. Review the paper for theoretical background
4. Check GitHub issues on the original repos
