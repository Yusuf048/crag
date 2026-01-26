# AutoCompressors Usage Guide

## Overview

AutoCompressors is a document compression method for RAG pipelines based on the paper "Adapting Language Models to Compress Contexts" (arXiv:2305.14788). The method compresses long contexts into compact summary vectors that can be used as soft prompts for language models.

**Paper**: [Adapting Language Models to Compress Contexts](https://arxiv.org/abs/2305.14788)

**Authors**: Alexis Chevalier, Alexander Wettig, Anirudh Ajith, Danqi Chen (Princeton NLP)

**Official Implementation**: [GitHub - princeton-nlp/AutoCompressors](https://github.com/princeton-nlp/AutoCompressors)

## Key Features

### 1. Segment-Based Compression
- Documents are split into fixed-size segments (default: 512 words)
- Each segment is compressed into a summary
- Summaries can be accumulated across segments (like soft prompts)

### 2. Context Accumulation
- Previous segment summaries inform compression of subsequent segments
- Mimics the "summary vectors as soft prompts" approach from the paper
- Can be disabled for independent segment compression

### 3. Two Compression Modes

#### LLM-Based Compression (Default)
- Uses your local LLM to generate segment summaries
- No GPU required
- Works with any LM Studio model
- Good for systems without specialized hardware

#### Native Model Compression (Experimental)
- Uses pre-trained AutoCompressor models from HuggingFace
- Requires GPU with significant memory (7B+ model)
- Models: `princeton-nlp/AutoCompressor-Llama-2-7b-6k`
- Generates actual summary vectors

## Quick Start

### Run AutoCompressor Only

```bash
conda activate rear-env
cd /Users/yalpdemir/Dev/crag

python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/autocompressor_test \
  --autocompressor-only
```

### Custom Segment and Summary Sizes

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/autocompressor_custom \
  --autocompressor-only \
  --autocompressor-segment-size 256 \
  --autocompressor-summary-size 30
```

### Disable Context Accumulation

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/autocompressor_noaccum \
  --autocompressor-only \
  --autocompressor-no-accumulate
```

## Configuration Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--autocompressor-only` | False | Run only AutoCompressor method |
| `--autocompressor-top-k` | 8 | Number of documents to retrieve |
| `--autocompressor-segment-size` | 512 | Words per segment |
| `--autocompressor-summary-size` | 50 | Target words per segment summary |
| `--autocompressor-no-accumulate` | False | Disable context accumulation across segments |

## How It Works

### Compression Process

1. **Retrieve Documents**: Fetch top-k documents from vector store
2. **Segment Documents**: Split combined documents into fixed-size word segments
3. **Compress Segments**: For each segment:
   - Generate query-focused summary using LLM
   - Optionally use previous summaries as context (accumulation)
4. **Combine Summaries**: Concatenate all segment summaries
5. **Generate Answer**: Use compressed context for final answer generation

### Context Accumulation (Default)

When enabled, the compression maintains context across segments:

```
Segment 1 -> Summary 1
Segment 2 + Summary 1 -> Summary 2
Segment 3 + Summary 1-2 -> Summary 3
...
Final Context = Summary 1 + Summary 2 + Summary 3 + ...
```

This mimics how the original AutoCompressor uses summary vectors as soft prompts for subsequent processing.

### Without Accumulation

Each segment is compressed independently:

```
Segment 1 -> Summary 1
Segment 2 -> Summary 2
Segment 3 -> Summary 3
...
Final Context = Summary 1 + Summary 2 + Summary 3 + ...
```

Faster but may lose inter-segment context.

## Testing with Different Datasets

### HotpotQA

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_hotpot_25 \
  --output-dir ./results/autocompressor_hotpot \
  --autocompressor-only \
  --force-recreate
```

### MuSiQue

```bash
python run_comparison.py \
  --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 25 \
  --vector-store-name chroma_musique_25 \
  --output-dir ./results/autocompressor_musique \
  --autocompressor-only \
  --force-recreate
```

### 2WikiMultihopQA

```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_25 \
  --output-dir ./results/autocompressor_2wiki \
  --autocompressor-only \
  --force-recreate
```

## Comparing with Other Compression Methods

### AutoCompressor vs RECOMP

```bash
# Run AutoCompressor
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_hotpot_50 \
  --output-dir ./results/autocompressor_50 \
  --autocompressor-only

# Run RECOMP (extractive)
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_hotpot_50 \
  --output-dir ./results/recomp_50 \
  --recomp-only

# Compare results
diff results/autocompressor_50/summary.csv results/recomp_50/summary.csv
```

### All Compression Methods Comparison

Run all methods on the same dataset to compare:

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --vector-store-name chroma_hotpot_50 \
  --output-dir ./results/all_methods_comparison
```

This runs: Regular RAG, CRAG, REAR, HyDE, RECOMP, and AutoCompressor

## Expected Performance

Based on the AutoCompressors paper:

| Metric | Typical Range | Notes |
|--------|---------------|-------|
| Compression Rate | 5-15% | Lower is more compressed |
| Perplexity Improvement | 10-20% | Better than truncation |
| Token Savings | 80-95% | Compared to full context |

### Comparison with Other Methods

| Method | Speed | Quality | Token Usage |
|--------|-------|---------|-------------|
| Regular RAG | Fast | Baseline | High |
| CRAG | Medium | Better relevance | Medium |
| HyDE | Medium | Better retrieval | High |
| RECOMP | Fast-Medium | Good | Low |
| **AutoCompressor** | Medium | Good | **Lowest** |

## Programmatic Usage

```python
from compressors import AutoCompressorWorkflow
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

# Initialize AutoCompressor
ac = AutoCompressorWorkflow(
    vector_store=vectorstore,
    llm_model_name="openai/gpt-oss-20b",
    api_base="http://127.0.0.1:1234/v1",
    segment_size=512,  # Words per segment
    summary_size=50,   # Target words per summary
    accumulate_context=True  # Use context accumulation
)

# Query
result = ac.query("What is machine learning?")
print(result['response'])
print(f"Compression stats: {result['metadata']['compression_stats']}")
```

## Segment Compression in Action

Example output during compression:

```
[AutoCompressor] Processing: 'Who is the spouse of the Green performer?'
  [AutoCompressor] Retrieved 8 documents
  [AutoCompressor] Applying segment-based compression...
  [SegmentCompressor] Split into 4 segments
  [AutoCompressor] Compression: 12.5% chars, 15.0% words
  [AutoCompressor] Generating answer...
```

## Troubleshooting

### Issue: Slow Compression

**Cause**: Large segment size or many segments

**Solutions**:
- Reduce `--autocompressor-segment-size` (e.g., 256)
- Reduce `--autocompressor-top-k` to retrieve fewer documents
- Use `--autocompressor-no-accumulate` for parallel segment compression

### Issue: Poor Answer Quality

**Cause**: Over-compression or lost context

**Solutions**:
- Increase `--autocompressor-summary-size` (e.g., 100)
- Ensure `--autocompressor-no-accumulate` is NOT set
- Increase `--autocompressor-top-k` for more context

### Issue: Memory Errors (Native Model)

**Cause**: Native AutoCompressor models require significant GPU memory

**Solutions**:
- Use LLM-based compression (default, no GPU required)
- Ensure you have at least 16GB VRAM for the 7B model
- Use smaller segment lengths

## Differences from Original Paper

Our implementation differs from the original AutoCompressor in several ways:

| Aspect | Original Paper | Our Implementation |
|--------|----------------|-------------------|
| **Summary Vectors** | Learned embeddings | LLM-generated text summaries |
| **Model Required** | Fine-tuned OPT/Llama | Any local LLM |
| **GPU Required** | Yes (for inference) | No (for LLM mode) |
| **Compression Type** | Soft prompts | Text summaries |
| **Context Passing** | Vector concatenation | Text concatenation |

The LLM-based approach provides similar benefits (context compression) while being more accessible for users without specialized hardware.

## References

- **AutoCompressors Paper**: https://arxiv.org/abs/2305.14788
- **Official Implementation**: https://github.com/princeton-nlp/AutoCompressors
- **Pre-trained Models**: https://huggingface.co/princeton-nlp

## Next Steps

1. Test AutoCompressor on your dataset with default settings
2. Tune segment size for your document lengths
3. Compare results with RECOMP and other methods
4. Try disabling accumulation for faster processing
5. Experiment with summary size for quality vs speed tradeoff
