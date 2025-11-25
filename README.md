# RAG Methods Comparison Framework

A comprehensive framework for comparing advanced Retrieval-Augmented Generation (RAG) methods on multi-hop question answering tasks.

## Overview

This project compares multiple RAG retrieval methods:
- **REAR** (Rewrite-Retrieve-Read with Entity Augmentation and Reranking)
- **CRAG** (Corrective RAG with document grading and web search)
- **Regular RAG** (Baseline retrieval-augmented generation)
- **HyDE** ⭐ **NEW** - Hypothetical Document Embeddings

Tested on multiple datasets:
- **HotpotQA** - Multi-hop reasoning over Wikipedia
- **MuSiQue** ⭐ **NEW** - Multi-hop via single-hop composition
- **2WikiMultihopQA** ⭐ **NEW** - Multi-hop with reasoning paths

## Quick Start

### 1. Setup Environment

```bash
# Activate your conda environment
source cragenv/bin/activate

# Ensure LM Studio is running with required models:
# - LLM: gemma-3-12b-it-dwq
# - Embeddings: text-embedding-nomic-embed-text-v1.5
```

### 2. Run a Quick Test

```bash
# Test HyDE on 10 questions
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 10 \
  --vector-store-name chroma_test_10 \
  --hyde-only
```

### 3. Compare All Methods

```bash
# Create vector store once
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 100 \
  --vector-store-name chroma_100 \
  --create-vector-store-only

# Run all methods (REAR, CRAG, Regular RAG, HyDE)
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 100 \
  --vector-store-name chroma_100
```

## New Features (Recently Added)

### HyDE (Hypothetical Document Embeddings)

Zero-shot retrieval method that generates hypothetical documents for queries:
- **File:** `hyde_workflow.py`
- **Paper:** https://arxiv.org/abs/2212.10496
- **Usage:** `--hyde-only` or `--hyde-top-k 8`

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 50 \
  --hyde-only
```

### Multi-Dataset Support

Unified loader for multiple datasets:
- **File:** `dataset_loaders.py`
- **Datasets:** HotpotQA, MuSiQue, 2WikiMultihopQA
- **Usage:** `--dataset musique` or auto-detection

```bash
# Explicitly specify dataset
python run_comparison.py \
  --hotpotqa path/to/musique_dev.json \
  --dataset musique \
  --max-questions 50

# Auto-detect from filename
python run_comparison.py \
  --hotpotqa hotpotqa_dev.json \
  --max-questions 50
```

## Key Command Line Arguments

### Method Selection
- `--rear-only` - Run only REAR
- `--crag-only` - Run only CRAG
- `--regular-only` - Run only Regular RAG
- `--hyde-only` - Run only HyDE ⭐ **NEW**

### Dataset Options
- `--hotpotqa <path>` - Path to dataset file (any supported format)
- `--dataset <type>` - Dataset type: `hotpotqa`, `musique`, `2wikimultihopqa` ⭐ **NEW**
- `--max-questions <N>` - Number of questions to evaluate

### Retrieval Parameters
- `--rear-top-k <N>` - REAR retrieval count (default: 5)
- `--rear-top-n <N>` - REAR rerank count (default: 3)
- `--crag-top-k <N>` - CRAG retrieval count (default: 8)
- `--regular-top-k <N>` - Regular RAG retrieval count (default: 8)
- `--hyde-top-k <N>` - HyDE retrieval count (default: 8) ⭐ **NEW**

### Vector Store Options
- `--vector-store-name <name>` - Name for vector store (default: `chroma_comparison`)
- `--create-vector-store-only` - Only create vector store, don't run evaluation
- `--force-recreate` - Force recreation of existing vector store

## Project Structure

```
crag/
├── README.md                          # This file
├── RETRIEVAL_METHODS_RESEARCH.md      # ⭐ Comprehensive research documentation
├── HYDE_AND_DATASETS_GUIDE.md         # ⭐ Detailed HyDE and dataset guide
├── QUICK_START.md                     # Original quick start guide
├── USAGE_GUIDE.md                     # Original usage guide
├── CLAUDE.md                          # Project instructions for Claude Code
│
├── run_comparison.py                  # ✏️ Main comparison script (UPDATED)
├── hyde_workflow.py                   # ⭐ HyDE implementation (NEW)
├── dataset_loaders.py                 # ⭐ Unified dataset loader (NEW)
│
├── langgraph_crag_module.py          # CRAG implementation
├── manage_vector_store.py            # Vector store utilities
├── compare_rag_methods.py            # Comparison metrics
│
├── cleanCode/
│   ├── integrated_rear_workflow.py   # REAR implementation
│   └── rear_integration_module_optimized.py
│
├── vector_stores/                    # Persistent vector stores
└── comparison_results/               # Evaluation results
```

**Legend:**
- ⭐ **NEW** - Recently added files
- ✏️ **UPDATED** - Modified to support new features

## Documentation

### Quick References
- **New User?** Start with `QUICK_START.md`
- **Using HyDE?** See `HYDE_AND_DATASETS_GUIDE.md`
- **Research Background?** See `RETRIEVAL_METHODS_RESEARCH.md`
- **Full Details?** See `USAGE_GUIDE.md`

### What Each Document Contains

| Document | Content |
|----------|---------|
| `README.md` | This overview and quick start |
| `RETRIEVAL_METHODS_RESEARCH.md` | All retrieval methods with papers, implementations, and datasets |
| `HYDE_AND_DATASETS_GUIDE.md` | Complete guide to HyDE and multi-dataset support |
| `QUICK_START.md` | Original quick start for REAR/CRAG |
| `USAGE_GUIDE.md` | Original comprehensive usage guide |
| `CLAUDE.md` | Instructions for Claude Code assistant |

## Example Workflows

### Workflow 1: Test New Method (HyDE) on Existing Data

```bash
# Step 1: Use existing vector store
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 100 \
  --vector-store-name existing_chroma_100 \
  --hyde-only \
  --output-dir ./results/hyde_test

# Step 2: Compare with CRAG
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 100 \
  --vector-store-name existing_chroma_100 \
  --crag-only \
  --output-dir ./results/crag_test

# Step 3: Analyze results
cat ./results/hyde_test/summary.csv
cat ./results/crag_test/summary.csv
```

### Workflow 2: Evaluate on New Dataset (MuSiQue)

```bash
# Step 1: Download MuSiQue dataset
# (Follow instructions in HYDE_AND_DATASETS_GUIDE.md)

# Step 2: Create vector store
python run_comparison.py \
  --hotpotqa path/to/musique_dev.json \
  --dataset musique \
  --max-questions 500 \
  --vector-store-name chroma_musique_500 \
  --create-vector-store-only

# Step 3: Run all methods
python run_comparison.py \
  --hotpotqa path/to/musique_dev.json \
  --dataset musique \
  --max-questions 500 \
  --vector-store-name chroma_musique_500 \
  --output-dir ./results/musique_all
```

### Workflow 3: Full Comparison Across Methods and Datasets

```bash
# For each dataset: HotpotQA, MuSiQue, 2WikiMultihopQA
# For each method: REAR, CRAG, Regular RAG, HyDE
# Run systematic evaluation

# Example for one dataset-method combination:
python run_comparison.py \
  --hotpotqa hotpotqa_dev.json \
  --dataset hotpotqa \
  --max-questions 500 \
  --vector-store-name chroma_hotpot_500 \
  --hyde-only \
  --hyde-top-k 10 \
  --output-dir ./results/hotpot_hyde_k10
```

## Evaluation Metrics

The framework computes comprehensive metrics:

- **BLEU (1-4):** N-gram precision
- **ROUGE-L:** Longest common subsequence
- **SacreBLEU:** Standardized BLEU
- **BERTScore:** Semantic similarity using BERT embeddings
- **Token F1:** Token-level precision, recall, and F1
- **Response Time:** Query processing time

## Output Files

Each evaluation run generates:

```
output_dir/
├── raw_results.csv              # Per-question detailed results
├── summary.csv                  # Aggregated statistics
├── performance_comparison.png   # Visual comparison charts
├── score_distributions.png      # Box plots of score distributions
└── comparison_report.txt        # Text report with best performers
```

## Requirements

- Python 3.11+
- LM Studio running locally with:
  - LLM model (e.g., Gemma3:12b)
  - Embedding model (e.g., Nomic-embed-text)
- ChromaDB for vector storage
- LangChain ecosystem (langchain, langchain-core, langchain-community, etc.)

See `CLAUDE.md` for complete dependency list.

## Tips & Best Practices

### Performance
1. **Reuse vector stores:** Create once, run many evaluations
2. **Start small:** Test with 10-50 questions before full runs
3. **Parallel execution:** Run different methods simultaneously (different output dirs)

### Debugging
1. **Check LM Studio:** Ensure it's running at `http://127.0.0.1:1234`
2. **Verify models:** Model names must match what's loaded in LM Studio
3. **Use small tests:** `--max-questions 5` for quick debugging

### Comparison Strategy
1. **Same vector store:** Ensure fair comparison by using the same documents
2. **Multiple seeds:** Run each method multiple times if non-deterministic
3. **Document parameters:** Note retrieval parameters for reproducibility

## Advanced Usage

### Custom HyDE Temperature

Edit `run_comparison.py` line 383:
```python
temperature=0.7  # Adjust between 0.5-1.0
```

### Custom Dataset Loader

```python
from dataset_loaders import DatasetLoader

loader = DatasetLoader()
questions, documents = loader.load_dataset(
    'hotpotqa',
    'path/to/data.json',
    max_questions=100
)
```

### Direct HyDE API

```python
from hyde_workflow import HyDEWorkflow

hyde = HyDEWorkflow(
    chroma_persist_dir='./vector_stores/chroma',
    retriever_top_k=5
)

result = hyde.query("Your question here")
print(result['response'])
```

## Troubleshooting

### Common Issues

1. **"Cannot auto-detect dataset type"**
   - Solution: Use `--dataset <type>` explicitly

2. **"HyDE initialization failed"**
   - Check: LM Studio is running
   - Check: Model names are correct

3. **"Vector store not found"**
   - Solution: Run with `--create-vector-store-only` first

4. **Poor HyDE performance**
   - Try: Adjusting `--hyde-top-k` or temperature
   - Try: Different datasets or question types

See `HYDE_AND_DATASETS_GUIDE.md` for detailed troubleshooting.

## Citation

If you use this framework, please cite the original papers:

**CRAG:**
```bibtex
@article{crag2024,
  title={Corrective Retrieval Augmented Generation},
  author={...},
  year={2024}
}
```

**HyDE:**
```bibtex
@article{gao2022hyde,
  title={Precise Zero-Shot Dense Retrieval without Relevance Labels},
  author={Gao, Luyu and Ma, Xueguang and Lin, Jimmy and Callan, Jamie},
  journal={arXiv preprint arXiv:2212.10496},
  year={2022}
}
```

## Contributing

This is a research project. Feel free to:
- Add new retrieval methods (see `RETRIEVAL_METHODS_RESEARCH.md` for candidates)
- Add new datasets
- Improve evaluation metrics
- Optimize performance

## License

See project license file.

## Acknowledgments

- Original CRAG and REAR implementations
- HyDE paper authors (Gao et al., 2022)
- LangChain community
- HotpotQA, MuSiQue, and 2WikiMultihopQA dataset creators

---

**Last Updated:** November 24, 2025

For questions or issues, refer to the documentation files listed above.
