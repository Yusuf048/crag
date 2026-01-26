# II. Related Work

This section surveys the literature on retrieval-augmented generation, multi-hop question answering, and context compression techniques that form the foundation of our comparative study.

## A. Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) has emerged as a paradigm for enhancing large language models (LLMs) with external knowledge [1]. The foundational RAG framework proposed by Lewis et al. [1] combines a pre-trained neural retriever with a sequence-to-sequence generator, demonstrating significant improvements on knowledge-intensive NLP tasks. This approach addresses the fundamental limitation of parametric models: their inability to access up-to-date or domain-specific information beyond their training data.

The standard RAG pipeline follows a retrieve-then-generate pattern [2]: given a query, relevant documents are retrieved from a corpus using dense retrieval, and these documents are concatenated with the query to form the input context for generation. Dense retrieval methods, particularly those using bi-encoder architectures [3], have become the standard for first-stage retrieval due to their efficiency at scale.

Recent work has focused on improving RAG through various enhancements. Gao et al. [4] provide a comprehensive survey categorizing RAG approaches into naive RAG, advanced RAG, and modular RAG architectures. Advanced RAG incorporates pre-retrieval and post-retrieval optimizations, including query rewriting, reranking, and context refinement [5]. The modular approach allows flexible combination of different retrieval and generation strategies.

Hypothetical Document Embeddings (HyDE) [6] represents an innovative zero-shot dense retrieval approach that generates a hypothetical answer document and uses its embedding for similarity search, effectively bridging the semantic gap between queries and documents. While we did not include HyDE in our primary comparison, it represents an orthogonal approach to retrieval enhancement.

## B. Multi-hop Question Answering

Multi-hop question answering (QA) requires reasoning over multiple pieces of evidence to derive an answer [7]. Unlike single-hop QA, where the answer can be directly extracted from a single passage, multi-hop QA demands that systems identify, retrieve, and synthesize information from multiple sources.

HotpotQA [7] introduced the first large-scale dataset explicitly requiring multi-hop reasoning, featuring questions that require combining information from two Wikipedia paragraphs. The dataset includes both distractor and fullwiki settings, with the latter representing a more challenging open-domain scenario. HotpotQA has become a standard benchmark for evaluating multi-hop reasoning capabilities.

2WikiMultihopQA [8] extends this paradigm by providing explicit reasoning paths and evidence information, enabling more fine-grained evaluation of reasoning steps. The dataset includes comparison questions, bridge questions, and compositional questions, each requiring different reasoning patterns. Our experiments reveal that 2WikiMultihopQA poses significantly greater challenges than HotpotQA, with all methods showing substantial performance degradation.

MuSiQue [9] (Multi-hop Questions via Single-hop Question Composition) addresses potential reasoning shortcuts in existing datasets by systematically composing multi-hop questions from single-hop sub-questions. With questions spanning 2-4 hops, MuSiQue provides a more rigorous test of genuine multi-hop reasoning ability. The dataset's construction methodology ensures that models cannot exploit spurious correlations to arrive at correct answers.

Recent benchmarks have continued to push the boundaries of multi-hop QA evaluation. IIRC [10] introduces open-domain questions with explicit unanswerable cases, while domain-specific benchmarks like MEQA [11] focus on event-centric reasoning. These developments underscore the continued research interest in robust multi-hop reasoning.

## C. Corrective and Adaptive RAG

Standard RAG systems suffer from a critical limitation: they blindly incorporate retrieved documents regardless of their relevance or quality [12]. This can introduce noise and potentially misleading information into the generation context.

Corrective RAG (CRAG) [12] addresses this by introducing a document relevance grading mechanism. CRAG employs an evaluator to assess the quality of retrieved documents and triggers corrective actions when documents are deemed irrelevant. These actions include query transformation and web search augmentation, enabling the system to seek alternative information sources when initial retrieval fails. Our experiments, however, reveal that CRAG's corrective mechanisms do not consistently improve performance on multi-hop QA tasks.

Self-RAG [13] takes a different approach by training a single language model that learns to adaptively retrieve passages on-demand and generates special reflection tokens to critique its own outputs. The model learns when retrieval is necessary and evaluates the relevance and support of retrieved passages without requiring additional retrievers or critics at inference time.

Interleaving Retrieval with Chain-of-Thought (IRCoT) [14] represents another adaptive approach, where retrieval and reasoning steps are interleaved rather than performed sequentially. IRCoT uses chain-of-thought prompting to guide retrieval decisions, achieving strong performance on multi-hop benchmarks.

## D. Context Compression Techniques

Context compression has emerged as a promising direction for improving RAG systems [15]. The motivation is twofold: first, reducing the token count decreases computational costs and latency; second, removing irrelevant information can improve answer quality by reducing noise.

RECOMP [15] (Retrieval-Augmented LMs with Compression) proposes both extractive and abstractive compression strategies. The extractive approach uses a dual-encoder model to select the most query-relevant sentences from retrieved documents. The abstractive approach trains a compressor to generate query-focused summaries. RECOMP also introduces selective augmentation, returning empty context when retrieved documents are unhelpful. Our experiments employ the extractive variant, which demonstrates excellent speed-accuracy trade-offs.

AutoCompressors [16] take a different approach by training language models to compress contexts into compact summary vectors. The method segments documents and progressively compresses each segment while maintaining context from previous compressions. This approach is particularly effective for long documents where coherent compression is essential.

CompAct [17] (Compressing Retrieved Documents Actively) employs iterative active compression with early termination. Documents are processed in segments, with each iteration generating query-focused summaries and evaluating whether sufficient information has been captured. This approach achieves efficient compression while preserving query-relevant content.

Related compression techniques include LongLLMLingua [18], which uses perplexity-based importance scoring to identify and remove less informative tokens. PRCA [19] proposes programmable instructions for RAG that include compression as a configurable component.

The success of compression methods in our experiments aligns with findings from attention analysis studies [20], which show that language models often attend disproportionately to a small subset of input tokens. By explicitly selecting this informative subset, compression methods can improve both efficiency and effectiveness.

## E. Evaluation Metrics for Question Answering

Evaluation of question answering systems has traditionally relied on exact match (EM) and F1 scores [7]. The F1 metric, computed as the harmonic mean of token-level precision and recall, has become the standard for QA evaluation. Following the official HotpotQA evaluation script, we use Counter-based token overlap with normalization (lowercasing, article removal, punctuation removal) [7].

Beyond lexical overlap metrics, semantic similarity measures like BERTScore [21] capture meaning preservation even when surface forms differ. N-gram based metrics including BLEU [22] and ROUGE [23] provide additional perspectives on generation quality. SacreBLEU [24] offers standardized BLEU computation for reproducible comparisons.

Recent work has highlighted the importance of multi-faceted evaluation [25], noting that different metrics capture different aspects of answer quality. Our comprehensive evaluation using six metrics provides a holistic view of method performance across lexical accuracy, semantic similarity, and generation quality dimensions.

---

## References for Literature Review

[1] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Proc. NeurIPS*, 2020.

[2] Y. Gao et al., "Retrieval-augmented generation for large language models: A survey," *arXiv preprint arXiv:2312.10997*, 2023.

[3] V. Karpukhin et al., "Dense passage retrieval for open-domain question answering," in *Proc. EMNLP*, 2020.

[4] Y. Gao et al., "Retrieval-augmented generation for AI-generated content: A survey," *arXiv preprint arXiv:2402.19473*, 2024.

[5] J. Ma et al., "Query rewriting in retrieval-augmented large language models," in *Proc. EMNLP*, 2023.

[6] L. Gao et al., "Precise zero-shot dense retrieval without relevance labels," in *Proc. ACL*, 2023.

[7] Z. Yang et al., "HotpotQA: A dataset for diverse, explainable multi-hop question answering," in *Proc. EMNLP*, 2018.

[8] X. Ho et al., "Constructing a multi-hop QA dataset for comprehensive evaluation of reasoning steps," in *Proc. COLING*, 2020.

[9] H. Trivedi et al., "MuSiQue: Multihop questions via single-hop question composition," *Trans. ACL*, vol. 10, pp. 539–554, 2022.

[10] J. Ferguson et al., "IIRC: A dataset of incomplete information reading comprehension questions," in *Proc. EMNLP*, 2020.

[11] W. Chen et al., "MEQA: A benchmark for multi-hop event-centric question answering," in *Proc. NeurIPS*, 2024.

[12] S. Yan et al., "Corrective retrieval augmented generation," *arXiv preprint arXiv:2401.15884*, 2024.

[13] A. Asai et al., "Self-RAG: Learning to retrieve, generate, and critique through self-reflection," in *Proc. ICLR*, 2024.

[14] H. Trivedi et al., "Interleaving retrieval with chain-of-thought reasoning for knowledge-intensive multi-step questions," in *Proc. ACL*, 2023.

[15] F. Xu et al., "RECOMP: Improving retrieval-augmented LMs with compression and selective augmentation," in *Proc. ICLR*, 2024.

[16] A. Chevalier et al., "Adapting language models to compress contexts," in *Proc. EMNLP*, 2023.

[17] Z. Fang et al., "CompAct: Compressing retrieved documents actively for question answering," *arXiv preprint arXiv:2407.09014*, 2024.

[18] H. Jiang et al., "LongLLMLingua: Accelerating and enhancing LLMs in long context scenarios via prompt compression," *arXiv preprint arXiv:2310.06839*, 2023.

[19] Z. Yang et al., "PRCA: Fitting black-box large language models for retrieval question answering via pluggable reward-driven contextual adapter," in *Proc. EMNLP*, 2023.

[20] J. Clark et al., "What do neural network attention patterns reveal about linguistic structure?," in *Proc. ACL*, 2019.

[21] T. Zhang et al., "BERTScore: Evaluating text generation with BERT," in *Proc. ICLR*, 2020.

[22] K. Papineni et al., "BLEU: A method for automatic evaluation of machine translation," in *Proc. ACL*, 2002.

[23] C.-Y. Lin, "ROUGE: A package for automatic evaluation of summaries," in *Text Summarization Branches Out*, 2004.

[24] M. Post, "A call for clarity in reporting BLEU scores," in *Proc. WMT*, 2018.

[25] A. Celikyilmaz et al., "Evaluation of text generation: A survey," *arXiv preprint arXiv:2006.14799*, 2020.

---

## Notes on Literature Organization

The literature review is organized into five subsections that progressively build the context for our study:

1. **RAG foundations** - establishes the basic paradigm
2. **Multi-hop QA** - introduces the specific problem domain and datasets
3. **Corrective/Adaptive RAG** - covers methods that improve upon basic RAG
4. **Compression techniques** - details the key methods in our comparison
5. **Evaluation metrics** - justifies our evaluation methodology

This structure follows a funnel approach: broad context → specific problem → solution approaches → our focus area → evaluation methodology.
