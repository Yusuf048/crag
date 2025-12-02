# 2WikiMultihopQA Dataset Usage Guide

## Overview

2WikiMultihopQA is a multi-hop question answering dataset similar to HotpotQA, designed for comprehensive evaluation of reasoning steps. The dataset has been downloaded and integrated into your comparison framework.

## Dataset Location

```
/Users/yalpdemir/Dev/crag/2wikimultihopqa/data/
```

## Available Files

| File | Questions | Size |
|------|-----------|------|
| **train.json** | ~167,454 | 681MB |
| **dev.json** | 12,576 | 55MB |
| **test.json** | 12,576 | 53MB |

## Dataset Format

### JSON Structure
Each file is a JSON array containing question objects:

```json
{
  "_id": "8813f87c0bdd11eba7f7acde48001122",
  "type": "compositional",
  "question": "Who is the mother of the director of film Polish-Russian War (Film)?",
  "context": [
    ["Title 1", ["Sentence 1.", "Sentence 2.", ...]],
    ["Title 2", ["Sentence 1.", "Sentence 2.", ...]],
    ...
  ],
  "supporting_facts": [
    ["Title", sent_id],
    ...
  ],
  "evidences": [
    ["subject", "relation", "object"],
    ...
  ],
  "answer": "Answer text"
}
```

### Key Fields

- **_id**: Unique identifier for each question
- **type**: Question type (comparison, inference, compositional, bridge-comparison)
- **question**: The multi-hop question to answer
- **context**: List of `[title, [sentences]]` pairs - paragraphs with context
- **supporting_facts**: List of `[title, sent_id]` pairs indicating which sentences support the answer
- **evidences**: Knowledge triples `[subject, relation, object]` showing reasoning path
- **answer**: Ground truth answer

### Question Types

1. **comparison**: Compare two entities (e.g., "Who lived longer, A or B?")
2. **inference**: Infer information (e.g., "Where was X born?")
3. **compositional**: Multi-step reasoning (e.g., "Who is the mother of the director of X?")
4. **bridge-comparison**: Combination of bridge and comparison

## Comparison with Other Datasets

| Feature | HotpotQA | MuSiQue | 2WikiMultihopQA |
|---------|----------|---------|-----------------|
| **Format** | JSON | JSONL | JSON |
| **Dev Set Size** | 7,405 | 2,417 | 12,576 |
| **Paragraphs/Q** | ~10 | ~20 | ~10 |
| **Question Types** | 2 (bridge, comparison) | Multi-hop | 4 types |
| **Reasoning Evidence** | No | Decomposition | Knowledge triples |
| **Difficulty** | Medium | Hard | Medium-Hard |

## Using 2WikiMultihopQA with Your Comparison Framework

### Quick Test (5 questions)

```bash
cd /Users/yalpdemir/Dev/crag

python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 5 \
  --vector-store-name chroma_2wiki_test \
  --output-dir ./results/2wiki_test_5 \
  --force-recreate
```

### Small Test (25 questions)

```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_25 \
  --output-dir ./results/2wiki_comparison_25 \
  --force-recreate
```

### Medium Test (100 questions)

```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 100 \
  --vector-store-name chroma_2wiki_100 \
  --output-dir ./results/2wiki_comparison_100 \
  --force-recreate
```

### Test Specific Methods

**HyDE only:**
```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_25 \
  --output-dir ./results/2wiki_hyde_test \
  --hyde-only \
  --force-recreate
```

**CRAG only:**
```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_25 \
  --output-dir ./results/2wiki_crag_test \
  --crag-only \
  --force-recreate
```

**REAR only:**
```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_25 \
  --output-dir ./results/2wiki_rear_test \
  --rear-only \
  --force-recreate
```

### Explicit Dataset Specification

You can explicitly specify the dataset type:

```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --dataset 2wikimultihopqa \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_25 \
  --output-dir ./results/2wiki_test
```

## Auto-Detection

The dataset loader automatically detects 2WikiMultihopQA files from the filename:

```python
# These will be automatically detected as 2WikiMultihopQA:
- 2wikimultihopqa/data/dev.json
- any file containing "2wiki" or "twowiki" in the path
```

## Vector Store Considerations

### Storage Requirements

Each question in 2WikiMultihopQA has **~10 paragraphs** on average:

- **25 questions**: ~250 documents → ~25MB vector store
- **100 questions**: ~1,000 documents → ~100MB vector store
- **500 questions**: ~5,000 documents → ~500MB vector store

### Creating Dedicated Vector Stores

For best results, create separate vector stores for different datasets:

```bash
# HotpotQA vector store
python run_comparison.py --hotpotqa dev_500_recomp.json --max-questions 100 \
  --vector-store-name chroma_hotpotqa_100 ...

# MuSiQue vector store
python run_comparison.py --hotpotqa musique/data/musique_ans_v1.0_dev.jsonl \
  --max-questions 100 --vector-store-name chroma_musique_100 ...

# 2WikiMultihopQA vector store
python run_comparison.py --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 100 --vector-store-name chroma_2wiki_100 ...
```

## Expected Performance

### Why 2WikiMultihopQA is Challenging

1. **Multiple reasoning types**: 4 different question types require different reasoning
2. **Knowledge triple evidence**: Requires entity relation understanding
3. **Compositional questions**: Chain multiple facts together
4. **Bridge-comparison**: Combines bridge reasoning with comparison

### Expected Score Ranges

Based on the original 2WikiMultihopQA paper benchmarks:

| Method | Expected Answer F1 | Expected Support F1 |
|--------|-------------------|---------------------|
| **Baseline RAG** | 0.35-0.40 | 0.50-0.55 |
| **CRAG** | 0.40-0.48 | 0.55-0.60 |
| **HyDE** | 0.33-0.40 | 0.48-0.53 |
| **REAR** | 0.38-0.45 | 0.52-0.58 |

## Analyzing Results

### Key Metrics to Watch

1. **Answer F1**: How well the predicted answer matches ground truth
2. **BLEU/ROUGE**: Text similarity metrics
3. **BERTScore**: Semantic similarity
4. **Token F1**: Token-level precision/recall

### Question Type Analysis

You can analyze performance by question type:

```python
# Example: Group results by question type
import pandas as pd

df = pd.read_csv('results/2wiki_comparison_100/raw_results.csv')

# Load original questions to get types
import json
with open('2wikimultihopqa/data/dev.json') as f:
    questions = json.load(f)

# Map question_id to type
type_map = {q['_id']: q['type'] for q in questions}
df['question_type'] = df['question_id'].map(type_map)

# Analyze by type
print(df.groupby(['method', 'question_type'])['token_f1'].mean())
```

## Recommended Testing Strategy

### Phase 1: Small-Scale Test (5-25 questions)
Test that everything works:
```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_test \
  --output-dir ./results/2wiki_initial_test \
  --force-recreate
```

**Expected runtime**: ~30-60 minutes for all methods

### Phase 2: Medium-Scale Comparison (100 questions)
Get reliable metrics:
```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 100 \
  --vector-store-name chroma_2wiki_100 \
  --output-dir ./results/2wiki_comparison_100 \
  --force-recreate
```

**Expected runtime**: ~2-3 hours for all methods

### Phase 3: Full Dev Set (12,576 questions)
For publication-ready results:
```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 12576 \
  --vector-store-name chroma_2wiki_full \
  --output-dir ./results/2wiki_full_dev \
  --force-recreate
```

**Expected runtime**: ~50+ hours for all methods
**Note**: Run overnight or in the background

## Troubleshooting

### Issue: "Retrieved 0 documents" / Empty vector store

**Symptoms:**
- `Retrieved 0 documents`
- Vector store file is very small (should be several MB)

**Solution: Force recreate the vector store**
```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_25 \
  --output-dir ./results/2wiki_test \
  --force-recreate
```

### Issue: Out of memory

**Solution**: Reduce max_questions or use smaller vector stores:
```bash
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 10 \
  --vector-store-name chroma_2wiki_10 \
  --output-dir ./results/2wiki_small \
  --force-recreate
```

### Issue: "No such file or directory"

**Solution**: Use absolute path:
```bash
python run_comparison.py \
  --hotpotqa /Users/yalpdemir/Dev/crag/2wikimultihopqa/data/dev.json \
  ...
```

## Comparing All Three Datasets

Run all datasets and compare:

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

# 2WikiMultihopQA
python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 50 \
  --vector-store-name chroma_2wiki_50 \
  --output-dir ./results/2wiki_comparison_50

# Compare results
diff results/hotpot_comparison_50/summary.csv results/2wiki_comparison_50/summary.csv
```

## References

- **Paper**: [Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps](https://aclanthology.org/2020.coling-main.580.pdf) (COLING 2020)
- **GitHub**: [https://github.com/Alab-NII/2wikimultihop](https://github.com/Alab-NII/2wikimultihop)
- **License**: CC BY-SA 4.0

## Next Steps

1. **Test with 5 questions** to ensure everything works
2. **Run 25-question comparison** to get initial metrics
3. **Analyze results** - compare with HotpotQA and MuSiQue performance
4. **Deep dive**: Analyze by question type (comparison, inference, compositional, bridge-comparison)
5. **Scale up**: Run 100+ questions for publication-ready results

---

**Ready to test?** Start with:

```bash
cd /Users/yalpdemir/Dev/crag

python run_comparison.py \
  --hotpotqa 2wikimultihopqa/data/dev.json \
  --max-questions 25 \
  --vector-store-name chroma_2wiki_25 \
  --output-dir ./results/2wiki_test_25 \
  --force-recreate
```

This will create a vector store and test all four methods (Regular RAG, CRAG, REAR, HyDE) on 25 2WikiMultihopQA questions.
