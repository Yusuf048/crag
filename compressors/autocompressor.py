#!/usr/bin/env python3
"""
AutoCompressors: Adapting Language Models to Compress Contexts

Based on the paper: https://arxiv.org/abs/2305.14788
Authors: Alexis Chevalier, Alexander Wettig, Anirudh Ajith, Danqi Chen

This module implements AutoCompressors for RAG pipelines. AutoCompressors use
learned summary vectors (soft prompts) to compress long contexts into compact
representations that can be used by language models.

Key features:
- Segment-based processing of long documents
- Summary vectors as soft prompts
- Pre-trained models available on HuggingFace
- Fallback LLM-based compression when models unavailable

Official implementation: https://github.com/princeton-nlp/AutoCompressors
Pre-trained models: https://huggingface.co/princeton-nlp
"""

import os
import warnings
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np

# LangChain imports
from langchain_core.documents import Document as LangchainDoc
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Try to import transformers for AutoCompressor models
try:
    import torch
    from transformers import AutoTokenizer
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. Using LLM-based compression fallback.")

# Try to import the AutoCompressor model
AUTOCOMPRESSOR_AVAILABLE = False
try:
    # The official AutoCompressor requires custom model loading
    # We'll check if the model can be loaded
    if TORCH_AVAILABLE:
        from transformers import AutoModelForCausalLM
        AUTOCOMPRESSOR_AVAILABLE = True
except ImportError:
    pass


@dataclass
class AutoCompressorConfig:
    """Configuration for AutoCompressor compression."""
    # Model settings
    model_name: str = "princeton-nlp/AutoCompressor-Llama-2-7b-6k"
    tokenizer_name: str = "princeton-nlp/AutoCompressor-Llama-2-7b-6k"

    # Compression settings
    segment_length: int = 2048  # Tokens per segment
    summary_length: int = 50  # Number of summary vectors per segment
    accumulate_summary: bool = True  # Accumulate summaries across segments

    # Fallback LLM settings (when AutoCompressor model not available)
    fallback_llm_model: str = "openai/gpt-oss-20b"
    fallback_api_base: str = "http://127.0.0.1:1234/v1"

    # General settings
    max_input_length: int = 6144  # Max tokens for AutoCompressor-6k model
    target_compression_ratio: float = 0.1  # Target 10% of original


class SegmentCompressor:
    """
    Segment-based compressor that mimics AutoCompressor's approach.

    Processes documents in fixed-size segments and generates compressed
    summaries for each segment, which are then concatenated.
    """

    def __init__(
        self,
        segment_size: int = 512,
        summary_size: int = 50,
        llm_model: str = "openai/gpt-oss-20b",
        api_base: str = "http://127.0.0.1:1234/v1",
        temperature: float = 0.3
    ):
        """
        Initialize segment compressor.

        Args:
            segment_size: Number of words per segment
            summary_size: Target words per segment summary
            llm_model: LLM for compression
            api_base: API endpoint
            temperature: LLM temperature
        """
        self.segment_size = segment_size
        self.summary_size = summary_size
        self.api_base = api_base

        # Initialize LLM for compression
        self.llm = ChatOpenAI(
            model=llm_model,
            openai_api_base=api_base,
            openai_api_key="lm-studio",
            temperature=temperature,
            max_tokens=summary_size * 2  # Allow some buffer
        )
        print(f"  [SegmentCompressor] Using LLM: {llm_model}")
        print(f"  [SegmentCompressor] Segment size: {segment_size} words")
        print(f"  [SegmentCompressor] Summary size: ~{summary_size} words per segment")

    def _split_into_segments(self, text: str) -> List[str]:
        """Split text into fixed-size segments by words."""
        words = text.split()
        segments = []

        for i in range(0, len(words), self.segment_size):
            segment = ' '.join(words[i:i + self.segment_size])
            if segment.strip():
                segments.append(segment)

        return segments

    def _compress_segment(
        self,
        segment: str,
        query: str,
        segment_idx: int,
        previous_summary: str = ""
    ) -> str:
        """
        Compress a single segment.

        AutoCompressors use previous summary vectors as context.
        We simulate this by including previous summary in the prompt.
        """
        context_prompt = ""
        if previous_summary:
            context_prompt = f"\nPrevious context summary:\n{previous_summary}\n"

        prompt = f"""You are a document compression system. Compress the following text segment into a concise summary that captures the key information relevant to the question.

Question for context: {query}
{context_prompt}
Segment {segment_idx + 1}:
{segment}

Instructions:
1. Extract ONLY the most important facts relevant to the question
2. Be extremely concise (target: ~{self.summary_size} words)
3. Maintain factual accuracy
4. Use clear, dense language
5. If the segment has no relevant information, respond with: "NO_RELEVANT_INFO"

Compressed summary:"""

        try:
            response = self.llm.invoke(prompt)
            summary = response.content.strip()

            # Handle no relevant info case
            if "NO_RELEVANT_INFO" in summary.upper():
                return ""

            return summary
        except Exception as e:
            print(f"  [SegmentCompressor] Error compressing segment {segment_idx}: {e}")
            return ""

    def compress(
        self,
        query: str,
        documents: List[Dict[str, str]],
        accumulate: bool = True
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Compress documents using segment-based approach.

        Args:
            query: User query for relevance
            documents: List of documents to compress
            accumulate: Whether to accumulate context across segments

        Returns:
            Tuple of (compressed_text, metadata)
        """
        if not documents:
            return "", {"status": "NO_DOCUMENTS", "segments_processed": 0}

        # Combine all documents
        full_text = "\n\n".join([
            f"[{doc.get('title', 'Document')}]: {doc.get('content', doc.get('text', ''))}"
            for doc in documents
        ])

        original_length = len(full_text)
        original_words = len(full_text.split())

        # Split into segments
        segments = self._split_into_segments(full_text)
        print(f"  [SegmentCompressor] Split into {len(segments)} segments")

        if not segments:
            return "", {"status": "NO_SEGMENTS", "segments_processed": 0}

        # Compress each segment
        summaries = []
        accumulated_summary = ""

        for i, segment in enumerate(segments):
            if accumulate:
                # Use accumulated summary as context (like AutoCompressor's soft prompts)
                summary = self._compress_segment(
                    segment=segment,
                    query=query,
                    segment_idx=i,
                    previous_summary=accumulated_summary
                )
            else:
                summary = self._compress_segment(
                    segment=segment,
                    query=query,
                    segment_idx=i
                )

            if summary:
                summaries.append(summary)
                if accumulate:
                    # Accumulate summaries (limited to prevent context explosion)
                    accumulated_summary = " ".join(summaries[-3:])  # Keep last 3 summaries

        # Combine all summaries
        compressed_text = " ".join(summaries)
        compressed_length = len(compressed_text)
        compressed_words = len(compressed_text.split())

        compression_rate = compressed_length / max(original_length, 1)

        metadata = {
            "status": "SUCCESS" if summaries else "NO_RELEVANT_CONTENT",
            "segments_total": len(segments),
            "segments_with_content": len(summaries),
            "original_length": original_length,
            "original_words": original_words,
            "compressed_length": compressed_length,
            "compressed_words": compressed_words,
            "compression_rate": compression_rate,
            "word_compression_rate": compressed_words / max(original_words, 1),
            "accumulation_used": accumulate
        }

        return compressed_text, metadata


class NativeAutoCompressor:
    """
    Native AutoCompressor using pre-trained models from HuggingFace.

    This class uses the actual AutoCompressor models that generate
    learned summary vectors (soft prompts).

    Note: Requires significant GPU memory for the 7B model.
    """

    def __init__(
        self,
        model_name: str = "princeton-nlp/AutoCompressor-Llama-2-7b-6k",
        device: str = "auto",
        segment_length: int = 2048,
        summary_length: int = 50
    ):
        """
        Initialize native AutoCompressor.

        Args:
            model_name: HuggingFace model name
            device: Device to run on ('auto', 'cuda', 'cpu', 'mps')
            segment_length: Tokens per segment
            summary_length: Summary vectors per segment
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for native AutoCompressor")

        self.model_name = model_name
        self.segment_length = segment_length
        self.summary_length = summary_length

        print(f"  [NativeAutoCompressor] Loading model: {model_name}")
        print(f"  [NativeAutoCompressor] This may take a few minutes...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Determine device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        print(f"  [NativeAutoCompressor] Using device: {self.device}")

        # Load model
        # Note: AutoCompressor models require trust_remote_code=True
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device in ["cuda", "mps"] else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )

            if self.device != "cuda":
                self.model = self.model.to(self.device)

            self.model.eval()
            print(f"  [NativeAutoCompressor] Model loaded successfully")
            self.available = True
        except Exception as e:
            print(f"  [NativeAutoCompressor] Failed to load model: {e}")
            self.available = False

    def get_summary_vectors(
        self,
        text: str,
        max_segments: int = 3
    ) -> Tuple[Optional[Any], Dict[str, Any]]:
        """
        Generate summary vectors for text.

        Args:
            text: Input text to compress
            max_segments: Maximum segments to process

        Returns:
            Tuple of (summary_vectors, metadata)
        """
        if not self.available:
            return None, {"status": "MODEL_NOT_AVAILABLE"}

        try:
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.segment_length * max_segments
            )

            input_ids = inputs.input_ids.to(self.device)
            attention_mask = inputs.attention_mask.to(self.device)

            # Calculate segment lengths
            total_length = input_ids.shape[1]
            num_segments = min(
                (total_length + self.segment_length - 1) // self.segment_length,
                max_segments
            )

            segment_lengths = [self.segment_length] * (num_segments - 1)
            segment_lengths.append(total_length - sum(segment_lengths))

            # Get summary vectors
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    segment_lengths=segment_lengths,
                    output_softprompt=True
                )

            summary_vectors = outputs.softprompt

            metadata = {
                "status": "SUCCESS",
                "input_tokens": total_length,
                "num_segments": num_segments,
                "summary_vector_shape": list(summary_vectors.shape) if summary_vectors is not None else None
            }

            return summary_vectors, metadata

        except Exception as e:
            return None, {"status": "ERROR", "error": str(e)}

    def compress_with_vectors(
        self,
        query: str,
        summary_vectors: Any
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate answer using summary vectors as context.

        Args:
            query: User question
            summary_vectors: Pre-computed summary vectors

        Returns:
            Tuple of (generated_text, metadata)
        """
        if not self.available or summary_vectors is None:
            return "", {"status": "VECTORS_NOT_AVAILABLE"}

        try:
            # Tokenize query
            query_inputs = self.tokenizer(
                f"Question: {query}\nAnswer:",
                return_tensors="pt"
            )

            query_ids = query_inputs.input_ids.to(self.device)

            # Generate with summary vectors as soft prompt
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=query_ids,
                    softprompt=summary_vectors,
                    max_new_tokens=200,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            generated_text = self.tokenizer.decode(
                outputs[0][query_ids.shape[1]:],
                skip_special_tokens=True
            )

            return generated_text, {"status": "SUCCESS"}

        except Exception as e:
            return "", {"status": "ERROR", "error": str(e)}


class AutoCompressorWorkflow:
    """
    Complete AutoCompressor workflow for RAG with document compression.

    Implements the AutoCompressor approach:
    1. Retrieve documents
    2. Segment documents and generate summary vectors
    3. Use summary vectors as soft prompts for answer generation

    Falls back to LLM-based segment compression if native model unavailable.
    """

    def __init__(
        self,
        vector_store: Chroma,
        llm_model_name: str = "openai/gpt-oss-20b",
        embed_model_name: str = "text-embedding-nomic-embed-text-v1.5",
        api_base: str = "http://127.0.0.1:1234/v1",
        retriever_top_k: int = 8,
        use_native_model: bool = False,
        native_model_name: str = "princeton-nlp/AutoCompressor-Llama-2-7b-6k",
        segment_size: int = 512,
        summary_size: int = 50,
        accumulate_context: bool = True,
        temperature: float = 0.3
    ):
        """
        Initialize AutoCompressor workflow.

        Args:
            vector_store: Chroma vector store with documents
            llm_model_name: LLM for answer generation
            embed_model_name: Embedding model name
            api_base: API endpoint
            retriever_top_k: Number of documents to retrieve
            use_native_model: Whether to use native AutoCompressor model
            native_model_name: HuggingFace model name for native model
            segment_size: Words per segment (for fallback compressor)
            summary_size: Target words per segment summary
            accumulate_context: Accumulate summaries across segments
            temperature: LLM temperature
        """
        print("\n=== Initializing AutoCompressor Workflow ===")

        self.vector_store = vector_store
        self.api_base = api_base
        self.retriever_top_k = retriever_top_k
        self.use_native_model = use_native_model
        self.accumulate_context = accumulate_context

        # Initialize retriever
        self.retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": retriever_top_k}
        )
        print(f"  - Retriever configured with top_k={retriever_top_k}")

        # Initialize embeddings for relevance checking
        self.embeddings = OpenAIEmbeddings(
            model=embed_model_name,
            openai_api_base=api_base,
            openai_api_key="lm-studio",
            check_embedding_ctx_length=False
        )

        # Initialize compressor
        self.native_compressor = None
        if use_native_model and TORCH_AVAILABLE:
            try:
                self.native_compressor = NativeAutoCompressor(
                    model_name=native_model_name,
                    segment_length=2048,
                    summary_length=50
                )
                if not self.native_compressor.available:
                    self.native_compressor = None
            except Exception as e:
                print(f"  - Native model failed: {e}")
                self.native_compressor = None

        # Use segment compressor as fallback or primary
        if self.native_compressor is None:
            print("  - Using LLM-based segment compression (fallback mode)")
            self.segment_compressor = SegmentCompressor(
                segment_size=segment_size,
                summary_size=summary_size,
                llm_model=llm_model_name,
                api_base=api_base,
                temperature=temperature
            )
        else:
            self.segment_compressor = None

        # Initialize LLM for answer generation
        self.llm = ChatOpenAI(
            model=llm_model_name,
            openai_api_base=api_base,
            openai_api_key="lm-studio",
            temperature=temperature
        )
        print(f"  - LLM: {llm_model_name}")
        print("  - AutoCompressor initialization complete\n")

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
                prompt = f"""Answer the following question based on the provided compressed context. Be concise and accurate.

Compressed Context: {context}

Question: {query}

Answer:"""
        else:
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
        dataset_name: str = ""  # NEW: for prompt customization
    ) -> Dict[str, Any]:
        """
        Process a question through the AutoCompressor pipeline.

        Args:
            question: User question
            top_k: Override retrieval top_k
            dataset_name: Dataset name for prompt customization (NEW)

        Returns:
            Dictionary with response and metadata
        """
        print(f"\n[AutoCompressor] Processing: '{question[:50]}...'")

        # 1. Retrieve documents
        k = top_k if top_k is not None else self.retriever_top_k
        self.retriever.search_kwargs["k"] = k

        retrieved_docs = self.retriever.invoke(question)
        print(f"  [AutoCompressor] Retrieved {len(retrieved_docs)} documents")

        if not retrieved_docs:
            return {
                "response": self._generate_answer(question, "", dataset_name=dataset_name),
                "metadata": {
                    "status": "NO_DOCUMENTS",
                    "compression_method": None,
                    "documents_retrieved": 0
                }
            }

        # Convert to dict format
        documents = [
            {"title": doc.metadata.get('title', 'Unknown'), "content": doc.page_content}
            for doc in retrieved_docs
        ]

        # 2. Compress documents
        compressed_text = ""
        compression_metadata = {}

        if self.native_compressor is not None:
            # Use native AutoCompressor
            print(f"  [AutoCompressor] Using native model compression...")
            full_text = "\n\n".join([
                f"{doc.get('title', '')}: {doc.get('content', '')}"
                for doc in documents
            ])

            summary_vectors, vec_metadata = self.native_compressor.get_summary_vectors(full_text)

            if summary_vectors is not None:
                answer, gen_metadata = self.native_compressor.compress_with_vectors(
                    question, summary_vectors
                )
                compression_metadata = {
                    "compression_method": "native_autocompressor",
                    **vec_metadata
                }

                return {
                    "response": answer,
                    "metadata": {
                        "documents_retrieved": len(retrieved_docs),
                        **compression_metadata
                    }
                }
            else:
                print(f"  [AutoCompressor] Native compression failed, using fallback...")

        # Use segment compressor (fallback or primary)
        if self.segment_compressor is not None:
            print(f"  [AutoCompressor] Applying segment-based compression...")
            compressed_text, compression_metadata = self.segment_compressor.compress(
                query=question,
                documents=documents,
                accumulate=self.accumulate_context
            )
            compression_metadata["compression_method"] = "segment_llm"

        # Log compression stats
        if compressed_text:
            rate = compression_metadata.get('compression_rate', 0)
            word_rate = compression_metadata.get('word_compression_rate', 0)
            print(f"  [AutoCompressor] Compression: {rate:.2%} chars, {word_rate:.2%} words")
        else:
            print(f"  [AutoCompressor] No relevant content found")

        # 3. Generate answer
        print(f"  [AutoCompressor] Generating answer...")
        answer = self._generate_answer(question, compressed_text, dataset_name=dataset_name)

        return {
            "response": answer,
            "metadata": {
                "documents_retrieved": len(retrieved_docs),
                "compression_stats": compression_metadata,
                "context_used": bool(compressed_text),
                "compressed_context": compressed_text[:500] if compressed_text else None
            }
        }


# Convenience function
def create_autocompressor_workflow(
    vector_store: Chroma,
    use_native: bool = False,
    **kwargs
) -> AutoCompressorWorkflow:
    """
    Factory function to create AutoCompressor workflow.

    Args:
        vector_store: Chroma vector store
        use_native: Whether to try loading native model
        **kwargs: Additional arguments for AutoCompressorWorkflow

    Returns:
        Configured AutoCompressorWorkflow instance
    """
    return AutoCompressorWorkflow(
        vector_store=vector_store,
        use_native_model=use_native,
        **kwargs
    )


if __name__ == "__main__":
    print("AutoCompressor Workflow Module")
    print("=" * 50)
    print("This module implements AutoCompressors for RAG compression.")
    print()
    print("Based on: https://arxiv.org/abs/2305.14788")
    print("Official repo: https://github.com/princeton-nlp/AutoCompressors")
    print()
    print("Usage:")
    print("  from compressors import AutoCompressorWorkflow")
    print("  ac = AutoCompressorWorkflow(vector_store=my_vectorstore)")
    print("  result = ac.query('What is machine learning?')")
    print()
    print("Compression modes:")
    print("  - Segment-based LLM compression (default, no GPU required)")
    print("  - Native AutoCompressor (requires GPU and HuggingFace models)")
