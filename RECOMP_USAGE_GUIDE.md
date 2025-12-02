# RECOMP Usage Guide

## Overview

RECOMP (Retrieval Compression) is a document compression method for RAG pipelines. It compresses retrieved documents before feeding them to the LLM, reducing token usage while preserving relevant information.

**Paper**: [RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation](https://arxiv.org/abs/2310.04408)

## Key Features

### 1. Extractive Compressor
- Selects the most relevant sentences from retrieved documents
- Uses dual-encoder architecture (similar to Contriever)
- Scores sentences by similarity to the query
- Fast and preserves original wording

### 2. Abstractive Compressor
- Generates summaries synthesizing information from multiple documents
- More coherent output but slower
- Can achieve higher compression rates

### 3. Selective Augmentation
- Automatically detects when retrieved documents aren't helpful
- Returns empty context when documents below relevance threshold
- Prevents "polluting" the LLM with irrelevant information

## Quick Start

### Run RECOMP Only (Extractive)

```bash
conda activate rear-env
cd /Users/yalpdemir/Dev/crag

python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/recomp_test \
  --recomp-only
```

### Run RECOMP with Abstractive Compression

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/recomp_abstractive \
  --recomp-only \
  --recomp-compressor abstractive
```

### Run RECOMP with Both Compressors

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/recomp_both \
  --recomp-only \
  --recomp-compressor both
```

## Configuration Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--recomp-only` | False | Run only RECOMP method |
| `--recomp-top-k` | 8 | Number of documents to retrieve |
| `--recomp-compressor` | extractive | Compressor type: `extractive`, `abstractive`, or `both` |
| `--recomp-sentence-top-k` | 5 | Number of sentences to keep (extractive only) |

## Compressor Types Explained

### Extractive (`--recomp-compressor extractive`)
- **How it works**: Scores each sentence by semantic similarity to query, keeps top-k
- **Pros**: Fast, preserves exact wording, good for factual QA
- **Cons**: May lose context between sentences
- **Best for**: Quick tests, fact-based questions

### Abstractive (`--recomp-compressor abstractive`)
- **How it works**: LLM generates a summary focused on query-relevant info
- **Pros**: More coherent, higher compression rates
- **Cons**: Slower, may introduce minor errors
- **Best for**: Complex questions needing synthesis

### Both (`--recomp-compressor both`)
- **How it works**: First extractive selection, then abstractive refinement
- **Pros**: Best quality compression
- **Cons**: Slowest option
- **Best for**: Production use where quality matters most

## Testing with Different Datasets

### HotpotQA

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/recomp_hotpot \
  --recomp-only \
  --force-recreate
```

### MuSiQue

```bash
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/recomp_musique \
  --recomp-only \
  --force-recreate
```

### 2WikiMultihopQA

```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_25 \
  --output-dir ./results/recomp_2wiki \
  --recomp-only \
  --force-recreate
```

## Comparing RECOMP with Other Methods

### All Methods Comparison

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/all_methods_comparison
```

This runs: Regular RAG, CRAG, REAR, HyDE, and RECOMP

### RECOMP vs HyDE (Both Focus on Query Enhancement)

```bash
# Run HyDE
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_hotpot_50 \
  --output-dir ./results/hyde_50 \
  --hyde-only

# Run RECOMP
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_hotpot_50 \
  --output-dir ./results/recomp_50 \
  --recomp-only

# Compare results
diff results/hyde_50/summary.csv results/recomp_50/summary.csv
```

## Expected Performance

Based on the RECOMP paper:

| Metric | Typical Range | Notes |
|--------|---------------|-------|
| Compression Rate | 6-25% | Lower is more compressed |
| Answer F1 | 0.35-0.45 | On HotpotQA-style datasets |
| Token Savings | 70-90% | Compared to full retrieval |

### Comparison with Other Methods

| Method | Speed | Quality | Token Usage |
|--------|-------|---------|-------------|
| Regular RAG | Fast | Baseline | High |
| CRAG | Medium | Better relevance | Medium |
| HyDE | Medium | Better retrieval | High |
| REAR | Slow | Best relevance | Medium |
| **RECOMP** | Fast-Medium | Good | **Lowest** |

## Programmatic Usage

```python
from recomp_workflow import RECOMPWorkflow
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# Setup vector store
embeddings = OpenAIEmbeddings(
    model="text-embedding-nomic-embed-text-v1.5",
    openai_api_base="http://127.0.0.1:1234/v1",
    openai_api_key="lm-studio"
)
vectorstore = Chroma(
    persist_directory="./vector_stores/my_store",
    embedding_function=embeddings
)

# Initialize RECOMP
recomp = RECOMPWorkflow(
    vector_store=vectorstore,
    llm_model_name="openai/gpt-oss-20b",
    api_base="http://127.0.0.1:1234/v1",
    compressor_type='extractive',  # or 'abstractive' or 'both'
    sentence_top_k=5,
    enable_selective_augmentation=True
)

# Query
result = recomp.query("What is machine learning?")
print(result['response'])
print(f"Compression stats: {result['metadata']['compression_stats']}")
```

## Selective Augmentation in Action

When RECOMP detects that retrieved documents aren't helpful:

```
[RECOMP] Processing: 'What is the capital of Mars?'
  [RECOMP] Retrieved 8 documents
  [RECOMP] Applying extractive compression...
  [RECOMP] Relevance score: 0.15
  [RECOMP] Below threshold (0.4), skipping context
  [RECOMP] Using LLM knowledge (no relevant context)
```

This prevents feeding irrelevant documents to the LLM, improving answer quality.

## Troubleshooting

### Issue: Low Compression Rate

**Cause**: Documents are short or very relevant

**Solutions**:
- Increase `--recomp-sentence-top-k` for more selective compression
- Use `--recomp-compressor abstractive` for higher compression

### Issue: Poor Answer Quality

**Cause**: Over-compression losing key information

**Solutions**:
- Increase `--recomp-sentence-top-k`
- Reduce relevance threshold
- Use `--recomp-compressor both`

### Issue: Slow Performance

**Cause**: Abstractive compression is computationally expensive

**Solutions**:
- Use `--recomp-compressor extractive`
- Reduce `--recomp-top-k` to retrieve fewer documents

## References

- **RECOMP Paper**: https://arxiv.org/abs/2310.04408
- **Official Implementation**: https://github.com/carriex/recomp
- **Pre-trained Models**: https://huggingface.co/fangyuan

## Next Steps

1. Test RECOMP on your dataset with extractive compression
2. Compare results with other methods
3. Try abstractive compression for higher quality
4. Tune `sentence_top_k` and `relevance_threshold` for your use case
