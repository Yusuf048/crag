# RAG Compression Methods

This folder contains implementations of document compression methods for RAG (Retrieval-Augmented Generation) pipelines.

## Overview

Document compression reduces the token count of retrieved documents while preserving relevant information for answering queries. This is particularly useful for:

- Reducing API costs (fewer tokens = lower cost)
- Fitting more context within model limits
- Improving response quality by filtering noise
- Speeding up inference time

## Available Methods

### 1. RECOMP (recomp.py)

**Paper**: [RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation](https://arxiv.org/abs/2310.04408)

RECOMP provides two compression strategies:

- **Extractive Compression**: Selects the most relevant sentences using dual-encoder similarity scoring
- **Abstractive Compression**: Generates query-focused summaries using an LLM
- **Selective Augmentation**: Returns empty context when retrieved documents aren't helpful

**Best for**: Fast sentence-level selection, preserving original wording

```bash
# Run RECOMP with extractive compression
python run_comparison.py --hotpotqa dev.json --recomp-only --recomp-compressor extractive
```

### 2. AutoCompressors (autocompressor.py)

**Paper**: [Adapting Language Models to Compress Contexts](https://arxiv.org/abs/2305.14788)

AutoCompressors uses segment-based compression with context accumulation:

- **Segment Compression**: Splits documents into fixed-size segments and compresses each
- **Context Accumulation**: Uses previous summaries as context for subsequent compression
- **Flexible Modes**: LLM-based (default) or native model compression

**Best for**: Long documents, maintaining coherence across segments

```bash
# Run AutoCompressor with default settings
python run_comparison.py --hotpotqa dev.json --autocompressor-only
```

## Method Comparison

| Feature | RECOMP | AutoCompressor |
|---------|--------|----------------|
| **Compression Type** | Sentence selection / Summary | Segment summaries |
| **Speed** | Fast (extractive) | Medium |
| **Coherence** | Medium | High (with accumulation) |
| **GPU Required** | No | No (LLM mode) |
| **Compression Rate** | 10-25% | 5-15% |
| **Best For** | Short queries, fact lookup | Long documents, synthesis |

## Quick Start

### Using the Module

```python
from compressors import RECOMPWorkflow, AutoCompressorWorkflow

# RECOMP
recomp = RECOMPWorkflow(
    vector_store=vectorstore,
    compressor_type='extractive'  # or 'abstractive', 'both'
)
result = recomp.query("What is machine learning?")

# AutoCompressor
ac = AutoCompressorWorkflow(
    vector_store=vectorstore,
    segment_size=512,
    accumulate_context=True
)
result = ac.query("What is machine learning?")
```

### Using the CLI

```bash
# Compare all methods
python run_comparison.py \
  --hotpotqa dev.json \
  --max-questions 50 \
  --output-dir ./results/compression_comparison

# RECOMP only (extractive)
python run_comparison.py --hotpotqa dev.json --recomp-only --recomp-compressor extractive

# AutoCompressor only
python run_comparison.py --hotpotqa dev.json --autocompressor-only
```

## Configuration Options

### RECOMP

| Option | Default | Description |
|--------|---------|-------------|
| `--recomp-compressor` | extractive | Type: extractive, abstractive, both |
| `--recomp-top-k` | 8 | Documents to retrieve |
| `--recomp-sentence-top-k` | 5 | Sentences to keep (extractive) |

### AutoCompressor

| Option | Default | Description |
|--------|---------|-------------|
| `--autocompressor-segment-size` | 512 | Words per segment |
| `--autocompressor-summary-size` | 50 | Target words per summary |
| `--autocompressor-top-k` | 8 | Documents to retrieve |
| `--autocompressor-no-accumulate` | False | Disable context accumulation |

## File Structure

```
compressors/
├── __init__.py              # Package exports
├── README.md                # This file
├── recomp.py                # RECOMP implementation
├── autocompressor.py        # AutoCompressor implementation
├── RECOMP_USAGE_GUIDE.md    # Detailed RECOMP documentation
└── AUTOCOMPRESSOR_USAGE_GUIDE.md  # Detailed AutoCompressor documentation
```

## References

- **RECOMP**: https://arxiv.org/abs/2310.04408
- **AutoCompressors**: https://arxiv.org/abs/2305.14788
- **CompAct** (related): https://arxiv.org/abs/2407.09014
