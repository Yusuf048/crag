#!/usr/bin/env python3
"""
RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation

Based on the paper: https://arxiv.org/abs/2310.04408
Authors: Fangyuan Xu, Weijia Shi, Eunsol Choi

This module implements RECOMP for RAG pipelines with two compression strategies:
1. Extractive Compressor: Selects useful sentences from retrieved documents
2. Abstractive Compressor: Generates summaries synthesizing information from multiple documents

Key features:
- Dual-encoder sentence scoring (Contriever-based)
- Selective augmentation (returns empty when docs aren't helpful)
- Configurable compression rate
"""

import os
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

# LangChain imports
from langchain_core.documents import Document as LangchainDoc
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Sentence transformers for extractive compression
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence-transformers not installed. Using fallback embedding method.")


@dataclass
class RECOMPConfig:
    """Configuration for RECOMP compression."""
    # Compressor type: 'extractive', 'abstractive', or 'both'
    compressor_type: str = 'extractive'

    # Extractive compressor settings
    extractive_model: str = 'sentence-transformers/all-MiniLM-L6-v2'  # Fallback if Contriever unavailable
    sentence_top_k: int = 5  # Number of sentences to keep
    min_sentence_score: float = 0.3  # Minimum similarity threshold

    # Abstractive compressor settings
    abstractive_model: str = 'openai/gpt-oss-20b'
    max_summary_tokens: int = 200

    # Selective augmentation
    enable_selective_augmentation: bool = True
    relevance_threshold: float = 0.4  # Below this, return empty

    # General settings
    compression_target_ratio: float = 0.25  # Target 25% of original size


class ExtractiveCompressor:
    """
    Extractive compressor that selects useful sentences from retrieved documents.

    Based on RECOMP paper: Uses dual-encoder architecture (similar to Contriever)
    to score sentences by their relevance to the query.
    """

    def __init__(
        self,
        model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
        api_base: str = "http://127.0.0.1:1234/v1",
        use_local_embeddings: bool = True
    ):
        """
        Initialize extractive compressor.

        Args:
            model_name: Sentence transformer model for encoding
            api_base: API base for local LM Studio embeddings
            use_local_embeddings: Use local embeddings vs sentence-transformers
        """
        self.model_name = model_name
        self.api_base = api_base
        self.use_local_embeddings = use_local_embeddings

        if use_local_embeddings:
            # Use local LM Studio embeddings
            self.embeddings = OpenAIEmbeddings(
                model="text-embedding-nomic-embed-text-v1.5",
                openai_api_base=api_base,
                openai_api_key="lm-studio",
                check_embedding_ctx_length=False
            )
            self.sentence_model = None
            print(f"  [ExtractiveCompressor] Using local embeddings via LM Studio")
        elif SENTENCE_TRANSFORMERS_AVAILABLE:
            # Use sentence-transformers
            self.sentence_model = SentenceTransformer(model_name)
            self.embeddings = None
            print(f"  [ExtractiveCompressor] Using SentenceTransformer: {model_name}")
        else:
            raise RuntimeError(
                "Neither local embeddings nor sentence-transformers available. "
                "Install sentence-transformers or ensure LM Studio is running."
            )

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting using regex
        # Handles common abbreviations and edge cases
        text = text.replace('\n', ' ').strip()

        # Split on sentence-ending punctuation followed by space and capital letter
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)

        # Filter out very short sentences
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        return sentences

    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings for a list of texts."""
        if self.use_local_embeddings and self.embeddings:
            # Use local embeddings
            embeddings = self.embeddings.embed_documents(texts)
            return np.array(embeddings)
        elif self.sentence_model:
            # Use sentence-transformers
            embeddings = self.sentence_model.encode(texts, convert_to_numpy=True)
            return embeddings
        else:
            raise RuntimeError("No embedding method available")

    def compress(
        self,
        query: str,
        documents: List[Dict[str, str]],
        top_k: int = 5,
        min_score: float = 0.3,
        return_scores: bool = False
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Compress documents by selecting top-k most relevant sentences.

        Args:
            query: The user query
            documents: List of documents with 'title' and 'content' keys
            top_k: Number of sentences to keep
            min_score: Minimum similarity score threshold
            return_scores: Whether to return sentence scores

        Returns:
            Tuple of (compressed_text, metadata)
        """
        if not documents:
            return "", {"status": "NO_DOCUMENTS", "sentences_selected": 0}

        # Extract all sentences from documents
        all_sentences = []
        sentence_sources = []

        for doc in documents:
            content = doc.get('content', doc.get('text', ''))
            title = doc.get('title', 'Unknown')
            sentences = self._split_into_sentences(content)

            for sent in sentences:
                all_sentences.append(sent)
                sentence_sources.append(title)

        if not all_sentences:
            return "", {"status": "NO_SENTENCES", "sentences_selected": 0}

        # Get embeddings for query and all sentences
        query_embedding = self._get_embeddings([query])[0]
        sentence_embeddings = self._get_embeddings(all_sentences)

        # Calculate cosine similarity scores
        # Normalize embeddings
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        sentence_norms = sentence_embeddings / (np.linalg.norm(sentence_embeddings, axis=1, keepdims=True) + 1e-8)

        # Compute similarity scores
        scores = np.dot(sentence_norms, query_norm)

        # Get top-k sentences above threshold
        scored_sentences = list(zip(all_sentences, scores, sentence_sources))
        scored_sentences.sort(key=lambda x: x[1], reverse=True)

        # Filter by score and select top-k
        selected = [(s, score, src) for s, score, src in scored_sentences
                    if score >= min_score][:top_k]

        if not selected:
            # If no sentences meet threshold, return top sentence anyway
            if scored_sentences:
                selected = [scored_sentences[0]]
            else:
                return "", {"status": "NO_RELEVANT_SENTENCES", "sentences_selected": 0}

        # Combine selected sentences
        compressed_text = " ".join([s for s, _, _ in selected])

        # Calculate compression metrics
        original_length = sum(len(doc.get('content', '')) for doc in documents)
        compressed_length = len(compressed_text)
        compression_rate = compressed_length / max(original_length, 1)

        metadata = {
            "status": "SUCCESS",
            "sentences_selected": len(selected),
            "total_sentences": len(all_sentences),
            "original_length": original_length,
            "compressed_length": compressed_length,
            "compression_rate": compression_rate,
            "avg_score": np.mean([score for _, score, _ in selected]),
            "min_score": min([score for _, score, _ in selected]),
            "max_score": max([score for _, score, _ in selected])
        }

        if return_scores:
            metadata["sentence_scores"] = [(s, float(score), src) for s, score, src in selected]

        return compressed_text, metadata


class AbstractiveCompressor:
    """
    Abstractive compressor that generates summaries from multiple documents.

    Based on RECOMP paper: Uses an encoder-decoder LM to synthesize
    information from multiple documents into a concise summary.
    """

    def __init__(
        self,
        model_name: str = "openai/gpt-oss-20b",
        api_base: str = "http://127.0.0.1:1234/v1",
        temperature: float = 0.3,
        max_tokens: int = 200
    ):
        """
        Initialize abstractive compressor.

        Args:
            model_name: LLM model name for summarization
            api_base: API endpoint
            temperature: Generation temperature
            max_tokens: Maximum tokens in summary
        """
        self.model_name = model_name
        self.api_base = api_base
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Initialize LLM
        self.llm = ChatOpenAI(
            model=model_name,
            openai_api_base=api_base,
            openai_api_key="lm-studio",
            temperature=temperature,
            max_tokens=max_tokens
        )
        print(f"  [AbstractiveCompressor] Using model: {model_name}")

    def compress(
        self,
        query: str,
        documents: List[Dict[str, str]],
        max_tokens: int = None
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Compress documents by generating an abstractive summary.

        Args:
            query: The user query
            documents: List of documents with 'title' and 'content' keys
            max_tokens: Override max tokens for this call

        Returns:
            Tuple of (summary, metadata)
        """
        if not documents:
            return "", {"status": "NO_DOCUMENTS"}

        # Combine document contents
        doc_texts = []
        for i, doc in enumerate(documents):
            title = doc.get('title', f'Document {i+1}')
            content = doc.get('content', doc.get('text', ''))
            doc_texts.append(f"[{title}]: {content}")

        combined_text = "\n\n".join(doc_texts)
        original_length = len(combined_text)

        # Create summarization prompt
        prompt = f"""You are a compression assistant. Your task is to create a concise summary of the following documents that captures only the information relevant to answering the user's question.

User Question: {query}

Documents:
{combined_text}

Instructions:
1. Focus ONLY on information relevant to the question
2. Be concise and factual
3. If the documents don't contain relevant information, respond with: "NO_RELEVANT_INFO"
4. Do not add any information not present in the documents

Relevant Summary:"""

        try:
            response = self.llm.invoke(prompt)
            summary = response.content.strip()

            # Check for selective augmentation signal
            if "NO_RELEVANT_INFO" in summary.upper():
                return "", {
                    "status": "SELECTIVE_SKIP",
                    "reason": "Documents not relevant to query"
                }

            compressed_length = len(summary)
            compression_rate = compressed_length / max(original_length, 1)

            metadata = {
                "status": "SUCCESS",
                "original_length": original_length,
                "compressed_length": compressed_length,
                "compression_rate": compression_rate,
                "num_documents": len(documents)
            }

            return summary, metadata

        except Exception as e:
            return "", {
                "status": "ERROR",
                "error": str(e)
            }


class RECOMPWorkflow:
    """
    Complete RECOMP workflow for RAG with document compression.

    Implements the full RECOMP pipeline:
    1. Retrieve documents
    2. Compress using extractive or abstractive compressor
    3. Selective augmentation (skip if not helpful)
    4. Generate answer with compressed context
    """

    def __init__(
        self,
        vector_store: Chroma,
        llm_model_name: str = "openai/gpt-oss-20b",
        embed_model_name: str = "text-embedding-nomic-embed-text-v1.5",
        api_base: str = "http://127.0.0.1:1234/v1",
        retriever_top_k: int = 8,
        compressor_type: str = 'extractive',  # 'extractive', 'abstractive', or 'both'
        sentence_top_k: int = 5,
        min_sentence_score: float = 0.3,
        enable_selective_augmentation: bool = True,
        relevance_threshold: float = 0.4,
        temperature: float = 0.3
    ):
        """
        Initialize RECOMP workflow.

        Args:
            vector_store: Chroma vector store with documents
            llm_model_name: LLM for answer generation
            embed_model_name: Embedding model name
            api_base: API endpoint
            retriever_top_k: Number of documents to retrieve
            compressor_type: 'extractive', 'abstractive', or 'both'
            sentence_top_k: For extractive - number of sentences to keep
            min_sentence_score: For extractive - minimum similarity threshold
            enable_selective_augmentation: Whether to skip unhelpful contexts
            relevance_threshold: Threshold for selective augmentation
            temperature: LLM temperature
        """
        print("\n=== Initializing RECOMP Workflow ===")

        self.vector_store = vector_store
        self.api_base = api_base
        self.retriever_top_k = retriever_top_k
        self.compressor_type = compressor_type
        self.sentence_top_k = sentence_top_k
        self.min_sentence_score = min_sentence_score
        self.enable_selective_augmentation = enable_selective_augmentation
        self.relevance_threshold = relevance_threshold

        # Initialize retriever
        self.retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": retriever_top_k}
        )
        print(f"  - Retriever configured with top_k={retriever_top_k}")

        # Initialize embeddings for selective augmentation check
        self.embeddings = OpenAIEmbeddings(
            model=embed_model_name,
            openai_api_base=api_base,
            openai_api_key="lm-studio",
            check_embedding_ctx_length=False
        )

        # Initialize compressors
        if compressor_type in ['extractive', 'both']:
            self.extractive_compressor = ExtractiveCompressor(
                api_base=api_base,
                use_local_embeddings=True
            )
        else:
            self.extractive_compressor = None

        if compressor_type in ['abstractive', 'both']:
            self.abstractive_compressor = AbstractiveCompressor(
                model_name=llm_model_name,
                api_base=api_base,
                temperature=temperature
            )
        else:
            self.abstractive_compressor = None

        print(f"  - Compressor type: {compressor_type}")

        # Initialize LLM for answer generation
        self.llm = ChatOpenAI(
            model=llm_model_name,
            openai_api_base=api_base,
            openai_api_key="lm-studio",
            temperature=temperature
        )
        print(f"  - LLM: {llm_model_name}")
        print("  - RECOMP initialization complete\n")

    def _check_relevance(self, query: str, compressed_text: str) -> float:
        """
        Check if compressed text is relevant to query.
        Used for selective augmentation.

        Returns:
            Relevance score between 0 and 1
        """
        if not compressed_text:
            return 0.0

        # Get embeddings
        query_emb = np.array(self.embeddings.embed_query(query))
        text_emb = np.array(self.embeddings.embed_query(compressed_text))

        # Compute cosine similarity
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
        text_norm = text_emb / (np.linalg.norm(text_emb) + 1e-8)

        similarity = float(np.dot(query_norm, text_norm))
        return similarity

    def _generate_answer(self, query: str, context: str, dataset_name: str = "") -> str:
        """Generate answer using LLM with compressed context."""
        # Use ultra-concise prompt for 2WikiMultihopQA (expects short extractive answers)
        use_concise = dataset_name == "2wikimultihopqa"

        if context:
            if use_concise:
                prompt = f"""Answer the following question using ONLY the context provided.
Give a SHORT, DIRECT answer - just the answer itself with no explanation.
Do not include reasoning, tables, or formatting. Just the answer.

Context: {context}

Question: {query}

Answer (be concise - just the answer, nothing else):"""
            else:
                prompt = f"""Answer the following question based on the provided context. Be concise and accurate.

Context: {context}

Question: {query}

Answer:"""
        else:
            # No relevant context - use LLM's internal knowledge
            if use_concise:
                prompt = f"""Answer the following question.
Give a SHORT, DIRECT answer - just the answer itself with no explanation.
If you don't know, say "I don't know".

Question: {query}

Answer (be concise - just the answer, nothing else):"""
            else:
                prompt = f"""Answer the following question based on your knowledge. Be concise and accurate.

Question: {query}

Answer:"""

        response = self.llm.invoke(prompt)
        return response.content.strip()

    def query(
        self,
        question: str,
        top_k: int = None,
        use_extractive: bool = None,
        use_abstractive: bool = None,
        dataset_name: str = ""  # NEW: for prompt customization
    ) -> Dict[str, Any]:
        """
        Process a question through the RECOMP pipeline.

        Args:
            question: User question
            top_k: Override retrieval top_k
            use_extractive: Override to use extractive compression
            use_abstractive: Override to use abstractive compression
            dataset_name: Dataset name for prompt customization (NEW)

        Returns:
            Dictionary with response and metadata
        """
        print(f"\n[RECOMP] Processing: '{question[:50]}...'")

        # 1. Retrieve documents
        k = top_k if top_k is not None else self.retriever_top_k
        self.retriever.search_kwargs["k"] = k

        retrieved_docs = self.retriever.invoke(question)
        print(f"  [RECOMP] Retrieved {len(retrieved_docs)} documents")

        if not retrieved_docs:
            return {
                "response": self._generate_answer(question, "", dataset_name=dataset_name),
                "metadata": {
                    "status": "NO_DOCUMENTS",
                    "compression_used": None,
                    "documents_retrieved": 0
                }
            }

        # Convert to dict format for compressors
        documents = [
            {"title": doc.metadata.get('title', 'Unknown'), "content": doc.page_content}
            for doc in retrieved_docs
        ]

        # 2. Compress documents
        compressed_text = ""
        compression_metadata = {}

        # Determine compression strategy
        use_ext = use_extractive if use_extractive is not None else (
            self.compressor_type in ['extractive', 'both']
        )
        use_abs = use_abstractive if use_abstractive is not None else (
            self.compressor_type in ['abstractive', 'both']
        )

        if use_ext and self.extractive_compressor:
            print(f"  [RECOMP] Applying extractive compression...")
            compressed_text, compression_metadata = self.extractive_compressor.compress(
                query=question,
                documents=documents,
                top_k=self.sentence_top_k,
                min_score=self.min_sentence_score
            )
            compression_metadata["compression_type"] = "extractive"

            # If using both, pass extractive output to abstractive
            if use_abs and self.abstractive_compressor and compressed_text:
                print(f"  [RECOMP] Applying abstractive compression...")
                compressed_text, abs_metadata = self.abstractive_compressor.compress(
                    query=question,
                    documents=[{"title": "Extracted", "content": compressed_text}]
                )
                compression_metadata.update({
                    "abstractive_metadata": abs_metadata,
                    "compression_type": "both"
                })

        elif use_abs and self.abstractive_compressor:
            print(f"  [RECOMP] Applying abstractive compression...")
            compressed_text, compression_metadata = self.abstractive_compressor.compress(
                query=question,
                documents=documents
            )
            compression_metadata["compression_type"] = "abstractive"

        # 3. Selective augmentation check
        if self.enable_selective_augmentation and compressed_text:
            relevance_score = self._check_relevance(question, compressed_text)
            print(f"  [RECOMP] Relevance score: {relevance_score:.3f}")

            if relevance_score < self.relevance_threshold:
                print(f"  [RECOMP] Below threshold ({self.relevance_threshold}), skipping context")
                compressed_text = ""
                compression_metadata["selective_skip"] = True
                compression_metadata["relevance_score"] = relevance_score
            else:
                compression_metadata["selective_skip"] = False
                compression_metadata["relevance_score"] = relevance_score

        # 4. Generate answer
        print(f"  [RECOMP] Generating answer...")
        answer = self._generate_answer(question, compressed_text, dataset_name=dataset_name)

        # Log compression stats
        if compressed_text:
            print(f"  [RECOMP] Compression rate: {compression_metadata.get('compression_rate', 'N/A'):.2%}")
        else:
            print(f"  [RECOMP] Using LLM knowledge (no relevant context)")

        return {
            "response": answer,
            "metadata": {
                "documents_retrieved": len(retrieved_docs),
                "compression_used": compression_metadata.get("compression_type"),
                "compression_stats": compression_metadata,
                "context_used": bool(compressed_text),
                "compressed_context": compressed_text[:500] if compressed_text else None
            }
        }


# Convenience function for creating RECOMP workflow
def create_recomp_workflow(
    vector_store: Chroma,
    compressor_type: str = 'extractive',
    **kwargs
) -> RECOMPWorkflow:
    """
    Factory function to create RECOMP workflow with sensible defaults.

    Args:
        vector_store: Chroma vector store
        compressor_type: 'extractive', 'abstractive', or 'both'
        **kwargs: Additional arguments for RECOMPWorkflow

    Returns:
        Configured RECOMPWorkflow instance
    """
    return RECOMPWorkflow(
        vector_store=vector_store,
        compressor_type=compressor_type,
        **kwargs
    )


if __name__ == "__main__":
    # Example usage
    print("RECOMP Workflow Module")
    print("=" * 50)
    print("This module implements RECOMP for RAG compression.")
    print()
    print("Usage:")
    print("  from recomp_workflow import RECOMPWorkflow")
    print("  recomp = RECOMPWorkflow(vector_store=my_vectorstore)")
    print("  result = recomp.query('What is machine learning?')")
    print()
    print("Compressor types:")
    print("  - 'extractive': Select relevant sentences (faster)")
    print("  - 'abstractive': Generate summaries (more coherent)")
    print("  - 'both': Extractive then abstractive (best quality)")
