# Related Papers: RAG Compression Methods Comparison

This document compiles papers that conduct similar comparative analyses of RAG compression methods, focusing on retrieval compression and efficiency/accuracy trade-offs.

---

## Most Similar Papers (Direct Comparisons)

### 1. CompAct: Compressing Retrieved Documents Actively for Question Answering (EMNLP 2024)

**Resources:**
- GitHub: https://github.com/dmis-lab/CompAct
- arXiv: https://arxiv.org/abs/2407.09014
- ResearchGate: https://www.researchgate.net/publication/382251381_CompAct_Compressing_Retrieved_Documents_Actively_for_Question_Answering

**Why it's similar to our work:**
- Evaluates on the **same datasets**: HotpotQA, MuSiQue, 2WikiMultihopQA
- Compares compression methods including **RECOMP** and **AutoCompressor**
- Focuses on multi-hop QA with compression
- Achieves **47x compression** while improving performance
- Uses LLaMA3-8b as the reader with top-30 retrieved documents

**Key details:**
- Proposes an "active strategy to condense extensive documents without losing key information"
- Particularly effective for multi-hop question-answering scenarios where single-step filtering proves insufficient
- Acts as "a cost-efficient plug-in module with various off-the-shelf retrievers or readers"
- Performs zero-shot evaluation on datasets outside its training subset of HotpotQA

**Key difference from our work**: They propose a new method (CompAct) rather than purely benchmarking existing methods.

---

### 2. ECoRAG: Evidentiality-guided Compression for Long Context RAG (ACL 2025 Findings)

**Resources:**
- GitHub: https://github.com/ldilab/ECoRAG
- arXiv: https://arxiv.org/abs/2506.05167
- OpenReview: https://openreview.net/forum?id=0YNZZCVokv
- Hugging Face Papers: https://huggingface.co/papers/2506.05167

**Why it's similar:**
- Direct comparison of **RECOMP** (extractive) vs their method
- Evaluates compression efficiency vs. accuracy trade-offs
- Compares CompAct (abstractive) vs RECOMP (extractive) vs ECoRAG
- Focuses on optimal compression ratios for different contexts

**Key findings:**
- "For long context, the LLM-based abstractive compressor CompAct took longer than the 'standard RAG' setting, whereas the extractive compressors RECOMP and ECoRAG were faster"
- "ECoRAG had similar speed to RECOMP but achieved better performance by retaining only the information necessary to generate the correct answer"
- Uses a lightweight evaluator that generates only a single token per iteration
- Addresses challenges: presence of irrelevant information (distractors) and difficulty of determining optimal compression ratio

**Core concept:** Guides compression using "evidentiality" - whether information is necessary and non-interfering for an LLM to generate the correct answer.

---

### 3. xRAG: Extreme Context Compression for Retrieval-augmented Generation (NeurIPS 2024)

**Resources:**
- GitHub: https://github.com/Hannibal046/xRAG
- arXiv: https://arxiv.org/abs/2405.13792
- HTML: https://arxiv.org/html/2405.13792v2
- OpenReview: https://openreview.net/forum?id=6pTlXqrO0p

**Why it's similar:**
- Provides a comprehensive **comparison table** of compression methods
- Evaluates across 6 knowledge-intensive tasks
- Compares FLOPs reduction vs accuracy trade-offs

**Compression Method Comparison Table:**

| Method | Compression Rate | Plug-and-Play | Memory Efficient |
|--------|------------------|---------------|------------------|
| AutoCompressor | 15x | No | No |
| GIST | 26x | No | No |
| ICAE | 8x | Yes | No |
| LLMLingua | 20x | Yes | Yes |
| RECOMP | 16.6x | Yes | Yes |
| xRAG | 178x | Yes | Yes |

**Key findings:**
- "Adding just one document token could lead to over a 10% improvement across six knowledge-intensive tasks, significantly surpassing previous compression methods"
- "xRAG not only significantly outperforms previous context compression methods but also matches the performance of uncompressed models on several datasets"
- Reduces overall FLOPs by a factor of 3.53
- Reinterprets document embeddings as features from the retrieval modality
- Only trainable component is the modality bridge; retriever and LLM remain frozen

---

## Survey Papers (Comprehensive Overviews)

### 4. Contextual Compression in Retrieval-Augmented Generation for Large Language Models: A Survey (September 2024)

**Resources:**
- arXiv: https://arxiv.org/abs/2409.13385
- HTML: https://arxiv.org/html/2409.13385v1
- ResearchGate: https://www.researchgate.net/publication/384245721_Contextual_Compression_in_Retrieval-Augmented_Generation_for_Large_Language_Models_A_Survey

**Author:** Sourav Verma

**Taxonomy proposed:**

1. **Semantic Compression** - Five sub-approaches:
   - Context Distillation
   - Prompting (soft prompts, prompt compression, task-agnostic variants)
   - Efficient Attention Operations
   - Extrapolation and Interpolation
   - Context Window Extension

2. **Pre-Trained Language Models** - Four specialized methods:
   - AutoCompressors
   - LongNET
   - In-Context Auto-Encoders (ICAE)
   - RECOMP

3. **Retrievers** - Three implementation strategies:
   - LLMChainExtractor
   - EmbeddingsFilter
   - DocumentCompressorPipeline

**Methods described:**
- **AutoCompressors**: "Recursively generate summary vectors from long documents, using them as soft prompts for subsequent segments"
- **RECOMP**: Two compressor types - extractive (filtering irrelevant sentences) and abstractive (fusing multi-document information)
- **LLMLingua variants**: Token classification framework, treating compression as preserve/discard decisions
- **Gisting**: Converts instructions into "concise key-value attention prefixes"
- **LongNET**: Replaces traditional attention with dilated attention mechanisms

**Key finding:** "Compressed contexts currently underperform uncompressed ones" - identifies this performance gap as a primary research challenge.

---

### 5. Prompt Compression for Large Language Models: A Survey (NAACL 2025 - Selected Oral)

**Resources:**
- GitHub: https://github.com/ZongqianLi/Prompt-Compression-Survey
- arXiv: https://arxiv.org/abs/2410.12388
- HTML: https://arxiv.org/html/2410.12388v2

**Methods covered:**

**Hard Prompt Methods** (retain natural language tokens):
- Filtering: SelectiveContext, LLMLingua, LongLLMLingua, AdaComp
- Paraphrasing: Nano-Capsulator ("summarizes the original prompt into a concise natural language version")

**Soft Prompt Methods** (convert to continuous vectors):
- Decoder-only: CC, GIST, AutoCompressor
- Encoder-decoder: ICAE, 500xCompressor, xRAG, UniICL, COCOM, LLoCO

**Taxonomy dimensions:**
1. Mechanism: "filtering or paraphrasing in hard prompt methods, and attention modification, PEFT, modality integration, or new synthetic language in soft prompt methods"
2. Architecture: Fine-tuning requirements, frozen components, parameter-efficiency
3. Application domains: QA, RAG, in-context learning, agent systems

**Compression ratios achieved:**
- GIST: up to 26x compression
- 500xCompressor: 6x to 480x across various token counts
- ICAE: 4x to 16x compression ratios

**Key gap identified:** "Current prompt compression methods have not been compared to traditional attention optimization methods, such as sliding window attention and sparse attention"

**AutoCompressor details:** Can handle long context prompt compression up to 30,720 tokens. Process is recursive - original prompt divided into sub-prompts, each compressed into small token set passed to next iteration. Training is time-consuming and compressed tokens cannot be used by original untuned LLM.

---

### 6. Characterizing Prompt Compression Methods for Long Context Inference (July 2024)

**Resources:**
- arXiv: https://arxiv.org/abs/2407.08892
- HTML: https://arxiv.org/html/2407.08892v1

**Classification:**
- **Query-aware compression**: Compress contexts differently depending on the question or task
- **Query-agnostic compression**: Do not rely on the question, can be performed offline, exploit redundancy in natural language

---

## Recent Benchmarking Papers

### 7. CLaRa: Continuous Latent Reasoning for Compression-Native RAG (December 2025 - Apple Research)

**Resources:**
- MarkTechPost: https://www.marktechpost.com/2025/12/05/apple-researchers-release-clara-a-continuous-latent-reasoning-framework-for-compression%E2%80%91native-rag-with-16x-128x-semantic-document-compression/
- Medium: https://tasmayshah12.medium.com/clara-apples-new-rag-framework-achieves-16x-128x-compression-while-outperforming-traditional-c4c1ecef9c1e
- Substack: https://smallaimodel.substack.com/p/clara-apples-compression-native-rag

**Authors:** Apple Research and University of Edinburgh

**Benchmarks:** Natural Questions, HotpotQA, MuSiQue, 2WikiMultihopQA

**Approach:**
- Compresses documents into continuous memory tokens
- Performs both retrieval and generation in shared latent space
- Replaces raw documents with small set of continuous memory tokens
- Uses QA-guided and paraphrase-guided semantic compression

**Key comparisons and results:**

| Setting | Method | Compression | Avg F1 |
|---------|--------|-------------|--------|
| Oracle | SCP-Mistral-7B | 4x | 66.76 |
| Oracle | LLMLingua-2 | - | 49.45 (+17.31 gap) |
| Oracle | PISCO | - | 61.41 (+5.35 gap) |
| Oracle | BGE + Full Mistral | 1x | 64.40 (+2.36 gap) |
| Normal | CLaRa-Mistral-7B | 16x | 50.89 F1 / 41.02 EM |
| Normal | DRO-Mistral-7B | 1x | 51.01 F1 / 42.41 EM |

**Key finding:** At 16x compression, CLaRa matches uncompressed DRO-Mistral-7B performance.

---

### 8. ReSP: Retrieve, Summarize, Plan (July 2024)

**Resources:**
- arXiv: https://arxiv.org/abs/2407.13101
- HTML: https://arxiv.org/html/2407.13101

**Focus:** Advancing Multi-hop Question Answering with an Iterative Approach

**Key findings on HotpotQA:**
- Average total word count of retrieved documents: 509.59
- Average word count of evidence provided to generator: 86.61
- **Compression ratio: 5.88x**
- **+4.1 F1 over SOTA** on HotpotQA
- **+4.4 F1 over SOTA** on 2WikiMultihopQA

**Observation:** "ReSP significantly compresses useful information during the process, helping to prevent context overload"

---

### 9. LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios (ACL 2024)

**Resources:**
- ACL Anthology: https://aclanthology.org/2024.acl-long.91/
- arXiv: https://arxiv.org/abs/2310.06839
- HTML: https://arxiv.org/html/2310.06839v2
- LlamaIndex Blog: https://www.llamaindex.ai/blog/longllmlingua-bye-bye-to-middle-loss-and-save-on-your-rag-costs-via-prompt-compression-54b559b9ddf7
- GitHub (Microsoft): https://github.com/microsoft/LLMLingua

**Key features:**
- Longer compression window than LLMLingua
- Applies document reordering and subsequence recovery
- Addresses RAG drawbacks: "Lost in the middle" issue, high costs, context window limitations

**Performance:**
- "Boosts performance by up to 21.4% with around 4x fewer tokens in GPT-3.5-Turbo"
- "Can boost accuracy by as much as 21.4% while only using 1/4 of the tokens"
- "Can save $28 for every 1000 examples in long context situations"

---

## Additional RAG Benchmark Resources

### 10. RAGBench: Explainable Benchmark for Retrieval-Augmented Generation Systems

**Resources:**
- arXiv: https://arxiv.org/abs/2407.11005

**Key features:**
- Examples sourced from industry corpora (user manuals)
- Formalizes TRACe evaluation framework
- Provides explainable and actionable RAG evaluation metrics

---

### 11. Evaluation of Retrieval-Augmented Generation: A Survey

**Resources:**
- arXiv: https://arxiv.org/abs/2405.07437
- HTML: https://arxiv.org/html/2405.07437v2

---

### 12. A Systematic Review of Key RAG Systems: Progress, Gaps, and Future Directions

**Resources:**
- arXiv: https://arxiv.org/abs/2507.18910
- HTML: https://arxiv.org/html/2507.18910v1

**Key observation:** "In 2024 RAG development, the community recognized a need for common tooling and shared tasks"

---

### 13. EfficientRAG: Efficient Retriever for Multi-Hop Question Answering

**Resources:**
- arXiv: https://arxiv.org/abs/2408.04259
- HTML: https://arxiv.org/html/2408.04259v1

**Performance:**
- Achieves highest accuracy on both HotpotQA and 2WikiMQA
- 6-point raise on 2WikiMQA compared to traditional RAG methods
- Iteratively generates new queries without needing LLMs

---

## Comparison: Our Study vs. Related Work

| Aspect | Our Study | Similar Papers |
|--------|-----------|----------------|
| **Methods Compared** | RECOMP, AutoCompressor, CompAct, CRAG, Regular RAG | CompAct paper compares RECOMP, AutoCompressor; xRAG compares 6+ methods |
| **Datasets** | HotpotQA, 2WikiMultihopQA, MuSiQue | Same datasets used by CompAct, ECoRAG, CLaRa |
| **Focus** | Compression efficiency/accuracy trade-off | Similar focus in xRAG, ECoRAG |
| **Metrics** | F1, EM, BLEU, ROUGE, SacreBLEU, BERTScore | Most use F1, EM; fewer use BLEU/ROUGE |
| **Novel Contribution** | Pure benchmarking comparison | Most propose new methods + compare |
| **Compression Methods** | Includes CompAct, RECOMP, AutoCompressor | Typically only 1-2 compression methods |
| **Time Analysis** | F1/Time ratio analysis | Limited in most papers |

---

## Key Differentiators for Our Paper

1. **Pure empirical comparison** - We don't propose a new method; we provide independent evaluation
2. **Multiple compression methods** - We evaluate three compression approaches (CompAct, RECOMP, AutoCompressor) alongside corrective RAG
3. **Time-performance trade-off analysis** - F1/Time ratio provides practical deployment guidance
4. **Comprehensive metrics** - 6 evaluation metrics (F1, EM, BLEU, ROUGE-L, SacreBLEU, BERTScore)
5. **Precision-recall analysis** - Explains WHY compression improves performance

---

## Suggested Positioning Statement for Paper

> "While prior work (CompAct, xRAG, ECoRAG) compares compression methods while proposing new approaches, we provide an independent empirical evaluation that includes three compression methods (CompAct, RECOMP, AutoCompressor) alongside corrective RAG (CRAG). Our study reveals that compression approaches significantly outperform corrective methods for multi-hop reasoning—a finding not established in previous compression-focused comparisons. We additionally provide time-performance trade-off analysis and comprehensive multi-metric evaluation across three multi-hop QA benchmarks."

---

## BibTeX Entries for Key Papers

```bibtex
@inproceedings{fang2024compact,
  title={CompAct: Compressing Retrieved Documents Actively for Question Answering},
  author={Fang, Zhaochen and others},
  booktitle={Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  year={2024}
}

@inproceedings{kim2025ecorag,
  title={ECoRAG: Evidentiality-guided Compression for Long Context RAG},
  author={Kim, Yeonseok and others},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2025},
  year={2025}
}

@inproceedings{cheng2024xrag,
  title={xRAG: Extreme Context Compression for Retrieval-augmented Generation with One Token},
  author={Cheng, Xin and others},
  booktitle={Advances in Neural Information Processing Systems},
  volume={37},
  year={2024}
}

@article{verma2024contextual,
  title={Contextual Compression in Retrieval-Augmented Generation for Large Language Models: A Survey},
  author={Verma, Sourav},
  journal={arXiv preprint arXiv:2409.13385},
  year={2024}
}

@inproceedings{li2025prompt,
  title={Prompt Compression for Large Language Models: A Survey},
  author={Li, Zongqian and others},
  booktitle={Proceedings of the 2025 Conference of the North American Chapter of the Association for Computational Linguistics},
  year={2025}
}

@inproceedings{jiang2024longllmlingua,
  title={LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression},
  author={Jiang, Huiqiang and others},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics},
  year={2024}
}

@article{wu2024resp,
  title={Retrieve, Summarize, Plan: Advancing Multi-hop Question Answering with an Iterative Approach},
  author={Wu, others},
  journal={arXiv preprint arXiv:2407.13101},
  year={2024}
}

@article{clara2025apple,
  title={CLaRa: Continuous Latent Reasoning for Compression-Native RAG},
  author={Apple Research and University of Edinburgh},
  year={2025}
}
```

---

## Summary of Compression Rates Across Methods

| Method | Compression Rate | Source |
|--------|------------------|--------|
| xRAG | 178x | xRAG (NeurIPS 2024) |
| 500xCompressor | 6x-480x | Prompt Compression Survey |
| CompAct | 47x | CompAct (EMNLP 2024) |
| GIST | 26x | xRAG comparison |
| LLMLingua | 20x | xRAG comparison |
| RECOMP | 16.6x | xRAG comparison |
| AutoCompressor | 15x | xRAG comparison |
| CLaRa | 16x-128x | Apple Research |
| ICAE | 4x-16x | Prompt Compression Survey |
| ReSP | 5.88x | ReSP paper |
| LongLLMLingua | 4x | LongLLMLingua paper |

---

*Last Updated: January 2025*
*Compiled for: RAG Methods Comparison IEEE Conference Paper*
