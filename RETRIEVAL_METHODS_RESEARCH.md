# Advanced Retrieval Methods Research Documentation

This document contains research findings on advanced RAG retrieval methods with published papers and open-source implementations, compiled for comparison with existing REAR and CRAG implementations.

**Date:** November 24, 2025
**Project:** CRAG Comparison Framework
**Current Methods:** REAR, CRAG, Regular RAG
**Primary Dataset:** HotpotQA

---

## Table of Contents

1. [Recommended Retrieval Methods](#recommended-retrieval-methods)
2. [Implementation Priority](#implementation-priority)
3. [Datasets for Comparison](#datasets-for-comparison)
4. [Additional Resources](#additional-resources)

---

## Recommended Retrieval Methods

### 1. Self-RAG (Self-Reflective Retrieval-Augmented Generation)

**Overview:**
Self-RAG enhances language model quality and factuality through adaptive retrieval and self-reflection. The framework trains a single LM that adaptively retrieves passages on-demand and generates/reflects on retrieved passages using special reflection tokens.

**Performance:**
- Significantly outperforms ChatGPT and retrieval-augmented Llama2-chat on open-domain QA
- Shows major gains in improving factuality and citation accuracy for long-form generations
- Tested successfully on HotpotQA, fact verification, and reasoning tasks

**Resources:**
- **Paper:** "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection" (October 2023)
- **ArXiv:** https://arxiv.org/abs/2310.11511
- **GitHub:** https://github.com/AkariAsai/self-rag
- **Official Website:** https://selfrag.github.io/
- **HuggingFace:** https://huggingface.co/papers/2310.11511

**Key Features:**
- Pre-trained models available (7B and 13B parameter versions based on Llama2)
- On-demand retrieval functionality
- Works with Wikipedia corpus
- Includes evaluation scripts for short-form and long-form generation

**Why Compare:**
- Direct applicability to HotpotQA
- Available pre-trained models reduce implementation complexity
- State-of-the-art performance on multi-hop QA tasks

---

### 2. IRCoT (Interleaving Retrieval with Chain-of-Thought)

**Overview:**
IRCoT interleaves chain-of-thought (CoT) generation and knowledge retrieval steps to guide retrieval with CoT reasoning and vice-versa. Specifically designed for multi-hop reasoning tasks.

**Performance:**
- Up to 21 points improvement in retrieval quality
- Up to 15 points improvement in downstream QA performance
- Tested on HotpotQA, 2WikiMultihopQA, MuSiQue, and IIRC
- Works with both large models (GPT-3) and smaller models (Flan-T5-large)
- Strong out-of-distribution (OOD) performance

**Resources:**
- **Paper:** "Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions" (ACL 2023)
- **ArXiv:** https://arxiv.org/abs/2212.10509
- **GitHub:** https://github.com/StonyBrookNLP/ircot
- **ACL Anthology:** https://aclanthology.org/2023.acl-long.557.pdf

**Key Features:**
- Step-by-step retrieval guided by reasoning
- Supports multiple model sizes
- Includes data for all major multi-hop QA datasets

**Why Compare:**
- Purpose-built for multi-hop reasoning (matches your use case)
- Proven strong performance on HotpotQA
- Can work without additional training

---

### 3. FLARE (Forward-Looking Active REtrieval)

**Overview:**
FLARE actively decides when and what to retrieve throughout the generation process. It iteratively uses prediction of upcoming sentences to anticipate future content, retrieving relevant documents when low-confidence tokens are detected.

**Performance:**
- Superior or competitive performance on all tested tasks
- Tested on 4 long-form knowledge-intensive generation tasks/datasets
- Dynamic retrieval improves response quality

**Resources:**
- **Paper:** "Active Retrieval Augmented Generation" (EMNLP 2023)
- **ArXiv:** https://arxiv.org/abs/2305.06983
- **GitHub:** https://github.com/jzbjyb/FLARE
- **ACL Anthology:** https://aclanthology.org/2023.emnlp-main.495/
- **OpenReview:** https://openreview.net/forum?id=WLZX3et7VT

**Key Features:**
- Generic retrieval-augmented generation method
- Iterative prediction and refinement
- Available through LangChain (FlareChain)

**Why Compare:**
- Active retrieval strategy differs from CRAG's approach
- Can handle long-form generation
- LangChain integration for easier deployment

---

### 4. HyDE (Hypothetical Document Embeddings) ⭐ **PRIORITY**

**Overview:**
HyDE is a zero-shot dense retrieval method that generates a hypothetical answer document for a query, then uses that document's embedding (rather than the query embedding) to search for similar real documents in the vector store.

**Performance:**
- Zero-shot approach - no training required
- Improved retrieval quality without labeled data
- Works seamlessly with existing vector stores

**Resources:**
- **Paper:** "Precise Zero-Shot Dense Retrieval without Relevance Labels" (December 2022)
- **ArXiv:** https://arxiv.org/abs/2212.10496
- **Official GitHub:** https://github.com/texttron/hyde
- **LangChain Implementation:** https://github.com/langchain-ai/langchain/blob/master/cookbook/hypothetical_document_embeddings.ipynb
- **RAG Techniques:** https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/HyDe_Hypothetical_Document_Embedding.ipynb
- **Haystack Docs:** https://docs.haystack.deepset.ai/docs/hypothetical-document-embeddings-hyde

**Key Features:**
- Zero-shot (no fine-tuning needed)
- Works with existing ChromaDB vector store
- Simple to implement
- Proven effective across domains

**Why Compare:**
- **EASIEST TO IMPLEMENT** - minimal changes to existing code
- Zero-shot approach means no training overhead
- Direct compatibility with your ChromaDB setup
- Different retrieval paradigm from REAR/CRAG

**Implementation Priority: HIGH** - Start with this method

---

### 5. RAG-Fusion (Reciprocal Rank Fusion)

**Overview:**
RAG-Fusion generates multiple query variations from the original query, retrieves documents for each variation, then uses Reciprocal Rank Fusion (RRF) to re-rank and merge results from multiple searches.

**Performance:**
- Improved retrieval recall through query diversity
- Better handling of ambiguous queries
- Robust re-ranking through RRF algorithm

**Resources:**
- **Main GitHub:** https://github.com/Raudaschl/rag-fusion
- **LangChain Implementation:** https://github.com/kzhisa/rag-fusion
- **RRF Implementation:** https://gist.github.com/srcecde/eec6c5dda268f9a58473e1c14735c7bb
- **Hybrid Search Example:** https://github.com/carloodq/rrf
- **Code Examples:** https://github.com/Surya893/RAGandRAGFusionPracticalExamples

**Key Features:**
- Multiple query generation
- Reciprocal Rank Fusion re-ranking
- Works with existing vector stores
- Simple mathematical foundation

**Why Compare:**
- Different approach - query expansion vs. document processing
- Can work alongside other methods
- Easy to understand and implement
- Good for baseline comparisons

---

### 6. ColBERT (Late Interaction Retrieval)

**Overview:**
ColBERT uses a late interaction architecture that independently encodes queries and documents using BERT, then performs fine-grained token-level similarity matching. Creates multi-vector representations for more precise retrieval.

**Performance:**
- State-of-the-art neural retrieval performance
- Superior to traditional dense retrieval
- Efficient at scale with PLAID engine

**Resources:**
- **Paper:** "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT" (SIGIR 2020)
- **ArXiv:** https://arxiv.org/abs/2004.12832
- **Official GitHub:** https://github.com/stanford-futuredata/ColBERT
- **PyLate Library:** https://github.com/lightonai/pylate (easier implementation)
- **Papers with Code:** https://paperswithcode.com/paper/colbertv2-effective-and-efficient-retrieval

**Key Features:**
- Token-level late interaction
- Multi-vector representations
- ColBERTv2 improvements
- RAGatouille library for easy integration

**Why Compare:**
- Fundamentally different retrieval mechanism
- Best-in-class retrieval quality
- Can replace or augment embedding-based retrieval
- Well-supported with multiple libraries

**Note:** Requires reindexing your vector store, more complex integration

---

### 7. Additional Query Rewriting Methods (2024)

#### DMQR-RAG (Diverse Multi-Query Rewriting)

**Overview:**
General-purpose multi-query rewriting with adaptive strategy selection to retrieve diverse documents with high recall.

**Resources:**
- **Paper:** "Diverse Multi-Query Rewriting for Retrieval-Augmented Generation" (November 2024)
- **ArXiv:** https://arxiv.org/abs/2411.13154
- **OpenReview:** https://openreview.net/forum?id=lz936bYmb3

**Key Features:**
- Four rewriting strategies at different information levels
- Adaptive strategy selection
- Minimizes unnecessary rewrites

#### RaFe (Ranking Feedback for Query Rewriting)

**Overview:**
Framework for training query rewriting models using reranker feedback without annotation.

**Resources:**
- **Paper:** "Ranking Feedback Improves Query Rewriting for RAG" (EMNLP 2024)
- **ACL Anthology:** https://aclanthology.org/2024.findings-emnlp.49/

**Key Features:**
- Online and offline training support
- Ranking feedback alignment
- No annotation required

---

## Implementation Priority

### Phase 1: Easy Integration (Start Here)
1. **HyDE** ⭐ - Zero-shot, minimal code changes, works with existing setup
2. **RAG-Fusion** - Simple query expansion + RRF re-ranking

### Phase 2: Moderate Complexity
3. **Self-RAG** - Pre-trained models available, requires integration layer
4. **IRCoT** - Strong multi-hop performance, more integration work

### Phase 3: Advanced Methods
5. **FLARE** - Active retrieval requires generation pipeline modification
6. **ColBERT** - Best retrieval quality but requires reindexing

---

## Datasets for Comparison

### Current Dataset
- **HotpotQA** - Your primary benchmark (7,405 questions in dev set)
  - Format: JSON with context, question, answer, supporting_facts
  - Already integrated into your pipeline

### Recommended Additional Datasets

#### 1. MuSiQue ⭐ **PRIORITY**

**Overview:**
Multi-hop questions via single-hop question composition. Designed specifically to avoid reasoning shortcuts.

**Resources:**
- **Paper:** "MuSiQue: Multihop Questions via Single-hop Question Composition" (TACL 2022)
- **GitHub:** https://github.com/StonyBrookNLP/musique
- **MIT Press:** https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00475/110996/

**Dataset Details:**
- Size: 25,000 questions (2-4 hops)
- Format: Similar to HotpotQA
- Variants: MuSiQue-Ans, MuSiQue-Full
- Subsets: HotpotQA-20K, 2WikiMultihopQA-20K also available

**Why Use:**
- Tests multi-hop reasoning without shortcuts
- Different reasoning patterns from HotpotQA
- Well-documented and maintained
- **EASY TO INTEGRATE** - similar format to HotpotQA

---

#### 2. 2WikiMultihopQA ⭐ **PRIORITY**

**Overview:**
Multi-hop QA dataset with explicit reasoning paths and evidence information.

**Resources:**
- **Paper:** "Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps" (COLING 2020)
- **ArXiv:** https://arxiv.org/abs/2011.01060
- **GitHub:** https://github.com/Alab-NII/2wikimultihop
- **Papers with Code:** https://paperswithcode.com/dataset/2wikimultihopqa

**Dataset Details:**
- Size: 430,225 passages
- Format: HotpotQA-compatible
- Includes: Structured reasoning paths
- Data: Wikipedia-based

**Why Use:**
- Includes reasoning path annotations (great for error analysis)
- Similar format to HotpotQA
- Tests different reasoning types
- **EASY TO INTEGRATE** - follows HotpotQA format

---

#### 3. IIRC (Information Interaction in Reading Comprehension)

**Overview:**
Open-domain QA with unanswerable questions identified through crowdsourcing.

**Resources:**
- Available through IRCoT repository
- Paper: Ferguson et al., 2020

**Dataset Details:**
- Size: 1,882,415 passages
- Focus: Open-domain with unanswerable detection
- Challenge: Requires knowing when not to answer

**Why Use:**
- Tests robustness (unanswerable questions)
- Large-scale dataset
- Different challenge profile

**Note:** More complex integration

---

### Recent Benchmarks (2024-2025)

#### MEQA (Multi-hop Event-centric QA)
- **Conference:** NeurIPS 2024
- **Size:** 2,243 questions
- **Focus:** Event-centric reasoning
- **Resource:** https://neurips.cc/virtual/2024/poster/97474

#### MINTQA (Multi-hop on New/Tail Knowledge)
- **Year:** 2025
- **Focus:** New and long-tail knowledge
- **Challenge:** Tests retrieval on less common information

#### MMQA (Multi-table Multi-hop QA)
- **Date:** October 2024
- **Focus:** Multi-table reasoning
- **Challenge:** Requires understanding table relationships

---

## Dataset Integration Strategy

### Recommended Approach:

1. **Keep HotpotQA** as primary benchmark
   - You already have infrastructure
   - Widely used for comparisons
   - Good baseline

2. **Add MuSiQue**
   - Similar format = easy integration
   - Different reasoning patterns
   - Prevents overfitting to HotpotQA quirks

3. **Add 2WikiMultihopQA**
   - Reasoning path annotations
   - Error analysis capability
   - Additional data diversity

4. **Later: IIRC** (if needed)
   - Tests unanswerable question handling
   - More complex integration

---

## Additional Resources

### Comprehensive RAG Resources

1. **RAG Techniques Repository**
   - https://github.com/NirDiamant/RAG_Techniques
   - Showcases various advanced RAG techniques with implementations

2. **Awesome RAG Reasoning (EMNLP 2025)**
   - https://github.com/DavidZWZ/Awesome-RAG-Reasoning
   - Curated resources bridging RAG and reasoning in LLMs

3. **RAG Survey Repository**
   - https://github.com/hymie122/RAG-Survey
   - Comprehensive taxonomy of RAG foundations and enhancements

4. **GraphRAG Resources**
   - https://github.com/DEEP-PolyU/Awesome-GraphRAG
   - Graph-based retrieval-augmented generation methods

5. **RAG Retrieval Fine-tuning**
   - https://github.com/NovaSearch-Team/RAG-Retrieval
   - Unified fine-tuning of embedding, ColBERT, and reranker models

### Key Survey Papers

1. **"A Systematic Review of Key RAG Systems" (2024)**
   - https://arxiv.org/html/2507.18910v1
   - Comprehensive overview of progress, gaps, and future directions

2. **"RAG for AI-Generated Content: A Survey"**
   - Covers foundations, enhancements, and applications

3. **"Graph Retrieval-Augmented Generation: A Survey" (August 2024)**
   - https://arxiv.org/abs/2408.08921
   - Formalized GraphRAG workflow and methods

### Implementation Guides

1. **LangChain RAG Tutorial**
   - https://python.langchain.com/docs/tutorials/rag/

2. **Prompt Engineering Guide - RAG**
   - https://www.promptingguide.ai/techniques/rag

3. **2025 Guide to RAG**
   - https://www.edenai.co/post/the-2025-guide-to-retrieval-augmented-generation-rag

---

## Summary Recommendations

### For Your Project:

**Immediate Actions:**
1. ✅ Implement HyDE (easiest, high impact)
2. ✅ Add MuSiQue dataset (easy integration)
3. ✅ Add 2WikiMultihopQA dataset (easy integration)

**Next Phase:**
4. Implement RAG-Fusion
5. Implement Self-RAG
6. Run comprehensive comparison across 3 datasets

**Advanced Phase:**
7. Implement IRCoT for multi-hop comparison
8. Consider ColBERT for retrieval quality improvements
9. Explore FLARE for active retrieval scenarios

### Evaluation Metrics:
Keep your existing metrics (BLEU, ROUGE, BERTScore, Token F1, etc.) as they provide comprehensive evaluation across multiple dimensions.

---

## References

All papers, repositories, and resources are linked throughout this document. Key repositories to star/watch:

- https://github.com/NirDiamant/RAG_Techniques
- https://github.com/AkariAsai/self-rag
- https://github.com/StonyBrookNLP/ircot
- https://github.com/jzbjyb/FLARE
- https://github.com/texttron/hyde
- https://github.com/stanford-futuredata/ColBERT
- https://github.com/StonyBrookNLP/musique
- https://github.com/Alab-NII/2wikimultihop

---

**Last Updated:** November 24, 2025
**Next Review:** After implementing HyDE and additional datasets
