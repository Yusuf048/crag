#!/usr/bin/env python3
"""
Simplified runner script for comparing CompAct and CRAG methods.
This script handles data loading, method initialization, and comparison execution.
"""

import os
import sys
import json
import time
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
import matplotlib.pyplot as plt
import matplotlib
import pickle
from tqdm import tqdm

# Add paths
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cleanCode'))

# Import the comparison framework
from compare_rag_methods import (
    ComprehensiveMetrics,
    WikipediaDataProcessor,
    EvaluationResult,
    RAGMethodComparison
)

# Import RAG methods
from langgraph_crag_module import CRAGWorkflow, RegularRAGWorkflow
from cleanCode.integrated_rear_workflow import IntegratedREARWorkflow
from cleanCode.rear_integration_module_optimized import add_optimized_compact_to_workflow

# ============================================================================
# NEW: Import HyDE workflow and unified dataset loader
# ============================================================================
from hyde_workflow import HyDEWorkflow
from dataset_loaders import DatasetLoader

# ============================================================================
# NEW: Import RECOMP workflow
# ============================================================================
from recomp_workflow import RECOMPWorkflow

# ============================================================================
# NEW: Import AutoCompressor workflow
# ============================================================================
from compressors.autocompressor import AutoCompressorWorkflow

# ============================================================================
# NEW: Import proper QA evaluation metrics (Answer F1, EM as per papers)
# ============================================================================
from evaluation_metrics import QAMetrics, compute_f1, compute_exact_match


class SimplifiedComparison:
    """Simplified comparison runner for CompAct, CRAG, and Regular RAG."""

    def __init__(self,
                 hotpotqa_path: str,
                 wikipedia_path: str = None,
                 max_questions: int = 50,
                 max_articles: int = 0,
                 output_dir: str = "./results",
                 vector_store_dir: str = "./vector_stores",
                 vector_store_name: str = "chroma_comparison",
                 use_existing_vector_store: bool = True,
                 force_recreate_vector_store: bool = False,
                 create_vector_store_only: bool = False,
                 use_compact: bool = False,
                 compact_top_k: int = 5,
                 compact_top_n: int = 3,
                 crag_top_k: int = 8,
                 regular_top_k: int = 8,
                 # NEW: HyDE parameters
                 hyde_top_k: int = 8,
                 # NEW: Method selection flags
                 compact_only: bool = False,
                 crag_only: bool = False,
                 regular_only: bool = False,
                 hyde_only: bool = False,
                 # NEW: RECOMP parameters
                 recomp_only: bool = False,
                 recomp_top_k: int = 8,
                 recomp_compressor: str = 'extractive',  # 'extractive', 'abstractive', or 'both'
                 recomp_sentence_top_k: int = 5,
                 # NEW: AutoCompressor parameters
                 autocompressor_only: bool = False,
                 autocompressor_top_k: int = 8,
                 autocompressor_segment_size: int = 512,
                 autocompressor_summary_size: int = 50,
                 autocompressor_accumulate: bool = True,
                 # NEW: Method exclusion flags
                 exclude_methods: List[str] = None,
                 # NEW: Dataset specification
                 dataset_name: str = None,
                 # NEW: Configurable LLM model
                 llm_model: str = "openai/gpt-oss-20b"):
        """
        Initialize the comparison runner.

        Args:
            hotpotqa_path: Path to dataset file (HotPotQA, MuSiQue, or 2WikiMultihopQA)
            wikipedia_path: Path to Wikipedia dump (optional)
            max_questions: Maximum questions to evaluate
            max_articles: Maximum Wikipedia articles to process
            output_dir: Directory for output
            vector_store_dir: Directory for vector store persistence
            use_existing_vector_store: Whether to use existing vector store if available
            force_recreate_vector_store: Force recreation of vector store even if it exists
            compact_top_k: Default retrieval chunk count for CompAct (modified)
            compact_top_n: Default rerank chunk count for CompAct (modified)
            crag_top_k: Default retrieval chunk count for CRAG (modified)
            regular_top_k: Default retrieval chunk count for Regular RAG (modified)
            hyde_top_k: Default retrieval chunk count for HyDE (NEW)
            compact_only: Run only CompAct method
            crag_only: Run only CRAG method
            regular_only: Run only Regular RAG method
            hyde_only: Run only HyDE method (NEW)
            recomp_only: Run only RECOMP method (NEW)
            recomp_top_k: Default retrieval chunk count for RECOMP (NEW)
            recomp_compressor: RECOMP compressor type - 'extractive', 'abstractive', or 'both' (NEW)
            recomp_sentence_top_k: Number of sentences to keep in extractive compression (NEW)
            autocompressor_only: Run only AutoCompressor method (NEW)
            autocompressor_top_k: Default retrieval chunk count for AutoCompressor (NEW)
            autocompressor_segment_size: Words per segment for compression (NEW)
            autocompressor_summary_size: Target words per segment summary (NEW)
            autocompressor_accumulate: Accumulate context across segments (NEW)
            exclude_methods: List of methods to exclude (e.g., ['HyDE', 'RECOMP']) (NEW)
            dataset_name: Dataset type ('hotpotqa', 'musique', '2wikimultihopqa') (NEW)
                         If None, will auto-detect from filename
            llm_model: LLM model name for LM Studio (NEW)
        """
        self.hotpotqa_path = hotpotqa_path
        self.wikipedia_path = wikipedia_path
        self.max_questions = max_questions
        self.max_articles = max_articles
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir = Path(vector_store_dir)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_name = vector_store_name
        self.use_existing_vector_store = use_existing_vector_store
        self.force_recreate_vector_store = force_recreate_vector_store
        self.create_vector_store_only = create_vector_store_only
        self.use_compact = use_compact
        # NOTE (modified): store CompAct retrieval preferences
        self.compact_top_k = compact_top_k
        self.compact_top_n = compact_top_n
        # NOTE (modified): store other method retrieval preferences
        self.crag_top_k = crag_top_k
        self.regular_top_k = regular_top_k
        # NEW: Store HyDE retrieval preferences
        self.hyde_top_k = hyde_top_k
        # Method selection flags
        self.compact_only = compact_only
        self.crag_only = crag_only
        self.regular_only = regular_only
        # NEW: HyDE method selection
        self.hyde_only = hyde_only
        # NEW: RECOMP parameters
        self.recomp_only = recomp_only
        self.recomp_top_k = recomp_top_k
        self.recomp_compressor = recomp_compressor
        self.recomp_sentence_top_k = recomp_sentence_top_k
        # NEW: AutoCompressor parameters
        self.autocompressor_only = autocompressor_only
        self.autocompressor_top_k = autocompressor_top_k
        self.autocompressor_segment_size = autocompressor_segment_size
        self.autocompressor_summary_size = autocompressor_summary_size
        self.autocompressor_accumulate = autocompressor_accumulate
        # NEW: Method exclusion
        self.exclude_methods = set(m.lower() for m in (exclude_methods or []))
        # NEW: Dataset name and loader
        self.dataset_name = dataset_name
        self.dataset_loader = DatasetLoader()
        # NEW: Configurable LLM model
        self.llm_model = llm_model

        # Initialize metrics calculator
        self.metrics = ComprehensiveMetrics()
        # NEW: Initialize proper QA metrics (Answer F1, EM as per papers)
        self.qa_metrics = QAMetrics(extract_answers=False)  # Set to True to extract answers from verbose responses

        print("=" * 80)
        print("RAG METHODS COMPARISON - CompAct vs CRAG vs Regular RAG vs HyDE")
        print("=" * 80)
        print(f"Output directory: {self.output_dir}")
        print(f"Vector store directory: {self.vector_store_dir}")
        print(f"Max questions: {max_questions}")
        print(f"Max articles: {max_articles}")
        print(f"Use existing vector store: {use_existing_vector_store}")
        print(f"Force recreate: {force_recreate_vector_store}")
        print(f"CompAct retrieval top_k: {self.compact_top_k} | top_n: {self.compact_top_n} (modified)")
        print(f"CRAG retrieval top_k: {self.crag_top_k} (modified)")
        print(f"Regular RAG retrieval top_k: {self.regular_top_k} (modified)")
        # NEW: Show HyDE configuration
        print(f"HyDE retrieval top_k: {self.hyde_top_k} (NEW)")
        # NEW: Show RECOMP configuration
        print(f"RECOMP retrieval top_k: {self.recomp_top_k} (NEW)")
        print(f"RECOMP compressor: {self.recomp_compressor} (NEW)")
        print(f"RECOMP sentence top_k: {self.recomp_sentence_top_k} (NEW)")
        # NEW: Show AutoCompressor configuration
        print(f"AutoCompressor retrieval top_k: {self.autocompressor_top_k} (NEW)")
        print(f"AutoCompressor segment size: {self.autocompressor_segment_size} words (NEW)")
        print(f"AutoCompressor summary size: {self.autocompressor_summary_size} words (NEW)")
        # NEW: Show excluded methods
        if self.exclude_methods:
            print(f"Excluded methods: {', '.join(self.exclude_methods)} (NEW)")
        if self.dataset_name:
            print(f"Dataset type: {self.dataset_name} (NEW)")
        print(f"LLM model: {self.llm_model} (NEW)")

    def load_data(self) -> tuple:
        """
        Load and prepare data for evaluation.

        NEW: Now supports multiple datasets (HotpotQA, MuSiQue, 2WikiMultihopQA)
        via the unified DatasetLoader.
        """
        print("\n1. Loading data...")

        # ========================================================================
        # NEW: Use unified dataset loader
        # ========================================================================
        # Auto-detect dataset type if not specified
        dataset_name = self.dataset_name
        if dataset_name is None:
            try:
                dataset_name = self.dataset_loader.auto_detect_dataset(self.hotpotqa_path)
                print(f"  Auto-detected dataset type: {dataset_name}")
            except ValueError:
                # Fallback to hotpotqa for backward compatibility
                dataset_name = 'hotpotqa'
                print(f"  Using default dataset type: {dataset_name}")

        # Load dataset using unified loader
        questions, documents = self.dataset_loader.load_dataset(
            dataset_name,
            self.hotpotqa_path,
            self.max_questions,
            self.max_articles
        )

        return questions, documents

    def check_existing_vector_store(self) -> bool:
        """Check if a vector store already exists."""
        persist_path = self.vector_store_dir / self.vector_store_name
        metadata_file = persist_path / "chroma.sqlite3"

        if metadata_file.exists():
            # Check if the store has the right configuration
            config_file = self.vector_store_dir / "vector_store_config.json"
            if config_file.exists():
                with open(config_file, 'r') as f:
                    config = json.load(f)
                    print(f"  Found existing vector store:")
                    print(f"    - Created: {config.get('created_at', 'Unknown')}")
                    print(f"    - Documents: {config.get('num_documents', 'Unknown')}")
                    print(f"    - Max articles: {config.get('max_articles', 'Unknown')}")
                    return True
        return False

    def save_vector_store_config(self, num_documents: int):
        """Save vector store configuration for later reference."""
        config_file = self.vector_store_dir / "vector_store_config.json"
        config = {
            'created_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'num_documents': num_documents,
            'max_articles': self.max_articles,
            'hotpotqa_path': str(self.hotpotqa_path),
            'wikipedia_path': str(self.wikipedia_path) if self.wikipedia_path else None
        }
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"  ✓ Saved vector store configuration")

    def setup_vector_store(self, documents: List[Dict] = None) -> Any:
        """Setup vector store with documents or load existing one."""
        print("\n2. Setting up vector store...")

        from langchain_core.documents import Document as LangchainDoc
        from langchain_chroma import Chroma
        from langchain_openai import OpenAIEmbeddings

        # Initialize embeddings
        embeddings = OpenAIEmbeddings(
            model="text-embedding-nomic-embed-text-v1.5",
            openai_api_base="http://127.0.0.1:1234/v1",
            openai_api_key="lm-studio",
            check_embedding_ctx_length=False
        )

        persist_directory = str(self.vector_store_dir / self.vector_store_name)

        # Check for existing vector store
        if self.use_existing_vector_store and not self.force_recreate_vector_store:
            if self.check_existing_vector_store():
                print("  ✓ Loading existing vector store...")
                try:
                    vectorstore = Chroma(
                        collection_name="comparison_collection",
                        embedding_function=embeddings,
                        persist_directory=persist_directory
                    )
                    print(f"  ✓ Vector store loaded successfully")
                    return vectorstore
                except Exception as e:
                    print(f"  ⚠ Failed to load existing vector store: {e}")
                    print("  → Creating new vector store instead...")

        # Create new vector store if needed
        if documents is None:
            print("  ⚠ No documents provided and no existing vector store found")
            return None

        print("  Creating new vector store...")

        # Clear existing vector store if force recreate
        if self.force_recreate_vector_store:
            import shutil
            persist_path = Path(persist_directory)
            if persist_path.exists():
                print("  Removing existing vector store...")
                shutil.rmtree(persist_path)

        # Create Langchain documents
        docs = []
        for doc in documents:
            docs.append(LangchainDoc(
                page_content=doc['content'],
                metadata={'title': doc['title']}
            ))

        # Create vector store
        vectorstore = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            collection_name="comparison_collection",
            persist_directory=persist_directory
        )

        print(f"  ✓ Vector store created with {len(docs)} documents")

        # Save configuration
        self.save_vector_store_config(len(docs))

        return vectorstore

    def initialize_methods(self, vectorstore) -> Dict:
        """
        Initialize all RAG methods.

        NEW: Now includes HyDE initialization
        """
        print("\n3. Initializing RAG methods...")

        methods = {}

        # ========================================================================
        # NEW: Determine which methods to initialize (including HyDE, RECOMP, AutoCompressor)
        # Also respects --exclude flag to exclude specific methods
        # ========================================================================
        # Helper to check if method is excluded
        def is_excluded(method_name: str) -> bool:
            return method_name.lower() in self.exclude_methods

        init_crag = not (self.compact_only or self.regular_only or self.hyde_only or self.recomp_only or self.autocompressor_only) and not is_excluded('crag')
        init_regular = not (self.compact_only or self.crag_only or self.hyde_only or self.recomp_only or self.autocompressor_only) and not is_excluded('regular_rag')
        init_compact = not (self.crag_only or self.regular_only or self.hyde_only or self.recomp_only or self.autocompressor_only) and not is_excluded('compact')
        init_hyde = not (self.compact_only or self.crag_only or self.regular_only or self.recomp_only or self.autocompressor_only) and not is_excluded('hyde')
        init_recomp = not (self.compact_only or self.crag_only or self.regular_only or self.hyde_only or self.autocompressor_only) and not is_excluded('recomp')
        init_autocompressor = not (self.compact_only or self.crag_only or self.regular_only or self.hyde_only or self.recomp_only) and not is_excluded('autocompressor')

        # Initialize CRAG
        if not init_crag:
            reason = "excluded" if is_excluded('crag') else "not selected"
            print(f"  - Skipping CRAG ({reason})")
            methods['CRAG'] = None
        else:
            try:
                methods['CRAG'] = CRAGWorkflow(
                    vector_store=vectorstore,
                    llm_model_name=self.llm_model,  # UPDATED: Changed to user's model
                    embed_model_name="text-embedding-nomic-embed-text-v1.5",
                    api_base="http://127.0.0.1:1234/v1",
                    retriever_top_k=self.crag_top_k
                )
                print("  ✓ CRAG initialized")
            except Exception as e:
                print(f"  ✗ CRAG initialization failed: {e}")
                methods['CRAG'] = None

        # Initialize Regular RAG
        if not init_regular:
            reason = "excluded" if is_excluded('regular_rag') else "not selected"
            print(f"  - Skipping Regular RAG ({reason})")
            methods['Regular_RAG'] = None
        else:
            try:
                methods['Regular_RAG'] = RegularRAGWorkflow(
                    vector_store=vectorstore,
                    llm_model_name=self.llm_model,  # UPDATED: Changed to user's model
                    embed_model_name="text-embedding-nomic-embed-text-v1.5",
                    api_base="http://127.0.0.1:1234/v1",
                    retriever_top_k=self.regular_top_k
                )
                print("  ✓ Regular RAG initialized")
            except Exception as e:
                print(f"  ✗ Regular RAG initialization failed: {e}")
                methods['Regular_RAG'] = None

        # Initialize CompAct (if available)
        if not init_compact:
            reason = "excluded" if is_excluded('compact') else "not selected"
            print(f"  - Skipping CompAct ({reason})")
            methods['CompAct'] = None
        else:
            try:
                methods['CompAct'] = IntegratedREARWorkflow(
                    llm_model_name=self.llm_model,  # UPDATED: Changed to user's model
                    embed_model_name="text-embedding-nomic-embed-text-v1.5",
                    api_base="http://127.0.0.1:1234/v1",
                    use_ollama=False,
                    chroma_persist_dir=str(self.vector_store_dir / self.vector_store_name),
                    collection_name="comparison_collection",
                    skip_chroma_init=True,
                    default_top_k_retrieve=self.compact_top_k,
                    default_top_n_rerank=self.compact_top_n
                )
                if self.use_compact:
                    print("\n🗜️  Adding CompAct compression to workflow...")
                    methods['CompAct'] = add_optimized_compact_to_workflow(
                        methods['CompAct'],
                        verbose=False,
                        use_gguf=False,
                        model_name=self.llm_model
                    )
                print("  ✓ CompAct initialized")
            except Exception as e:
                print(f"  ✗ CompAct initialization failed: {e}")
                print(f"    (CompAct requires LM Studio running with appropriate model)")
                methods['CompAct'] = None

        # ========================================================================
        # NEW: Initialize HyDE
        # ========================================================================
        if not init_hyde:
            reason = "excluded" if is_excluded('hyde') else "not selected"
            print(f"  - Skipping HyDE ({reason})")
            methods['HyDE'] = None
        else:
            try:
                methods['HyDE'] = HyDEWorkflow(
                    vector_store=vectorstore,
                    llm_model_name=self.llm_model,  # UPDATED: Changed to user's model
                    embed_model_name="text-embedding-nomic-embed-text-v1.5",
                    api_base="http://127.0.0.1:1234/v1",
                    retriever_top_k=self.hyde_top_k,
                    temperature=0.3  # FIXED: Lower temperature for focused, short hypothetical docs
                )
                print("  ✓ HyDE initialized")
            except Exception as e:
                print(f"  ✗ HyDE initialization failed: {e}")
                methods['HyDE'] = None

        # ========================================================================
        # NEW: Initialize RECOMP
        # ========================================================================
        if not init_recomp:
            reason = "excluded" if is_excluded('recomp') else "not selected"
            print(f"  - Skipping RECOMP ({reason})")
            methods['RECOMP'] = None
        else:
            try:
                methods['RECOMP'] = RECOMPWorkflow(
                    vector_store=vectorstore,
                    llm_model_name=self.llm_model,
                    embed_model_name="text-embedding-nomic-embed-text-v1.5",
                    api_base="http://127.0.0.1:1234/v1",
                    retriever_top_k=self.recomp_top_k,
                    compressor_type=self.recomp_compressor,
                    sentence_top_k=self.recomp_sentence_top_k,
                    enable_selective_augmentation=True,
                    relevance_threshold=0.4,
                    temperature=0.3
                )
                print(f"  ✓ RECOMP initialized (compressor: {self.recomp_compressor})")
            except Exception as e:
                print(f"  ✗ RECOMP initialization failed: {e}")
                methods['RECOMP'] = None

        # ========================================================================
        # NEW: Initialize AutoCompressor
        # ========================================================================
        if not init_autocompressor:
            reason = "excluded" if is_excluded('autocompressor') else "not selected"
            print(f"  - Skipping AutoCompressor ({reason})")
            methods['AutoCompressor'] = None
        else:
            try:
                methods['AutoCompressor'] = AutoCompressorWorkflow(
                    vector_store=vectorstore,
                    llm_model_name=self.llm_model,
                    embed_model_name="text-embedding-nomic-embed-text-v1.5",
                    api_base="http://127.0.0.1:1234/v1",
                    retriever_top_k=self.autocompressor_top_k,
                    use_native_model=False,  # Use LLM-based compression (no GPU required)
                    segment_size=self.autocompressor_segment_size,
                    summary_size=self.autocompressor_summary_size,
                    accumulate_context=self.autocompressor_accumulate,
                    temperature=0.3
                )
                print(f"  ✓ AutoCompressor initialized (segment: {self.autocompressor_segment_size}, summary: {self.autocompressor_summary_size})")
            except Exception as e:
                print(f"  ✗ AutoCompressor initialization failed: {e}")
                methods['AutoCompressor'] = None

        return methods

    def evaluate_question(self, question_data: Dict, method_name: str,
                         method_instance: Any) -> Dict:
        """Evaluate a single question with a method."""

        question = question_data.get('question', '')
        answer = question_data.get('answer', '')
        qid = question_data.get('_id', str(hash(question)))

        # Get dataset name for prompt customization (NEW)
        dataset_name = getattr(self, 'dataset_name', '') or ''

        # Run the method
        start_time = time.time()
        try:
            # result = method_instance.query(question)
            if method_name == 'CompAct':
                result = method_instance.query(
                    question,
                    top_k_retrieve=self.compact_top_k,  # Modified: override retrieval chunks
                    top_n_rerank=self.compact_top_n,  # Modified: override rerank chunks
                    dataset_name=dataset_name  # NEW: pass dataset for prompt selection
                )
            elif method_name == 'CRAG':
                result = method_instance.query(
                    question,
                    top_k=self.crag_top_k,  # Modified: override CRAG retrieval depth
                    dataset_name=dataset_name  # NEW: pass dataset for prompt selection
                )
            elif method_name == 'Regular_RAG':
                result = method_instance.query(
                    question,
                    top_k=self.regular_top_k,  # Modified: override Regular RAG retrieval depth
                    dataset_name=dataset_name  # NEW: pass dataset for prompt selection
                )
            # NEW: Handle HyDE queries
            elif method_name == 'HyDE':
                result = method_instance.query(
                    question,
                    top_k=self.hyde_top_k,  # NEW: override HyDE retrieval depth
                    dataset_name=dataset_name  # NEW: pass dataset for prompt selection
                )
            # NEW: Handle RECOMP queries
            elif method_name == 'RECOMP':
                result = method_instance.query(
                    question,
                    top_k=self.recomp_top_k,  # NEW: override RECOMP retrieval depth
                    dataset_name=dataset_name  # NEW: pass dataset for prompt selection
                )
            # NEW: Handle AutoCompressor queries
            elif method_name == 'AutoCompressor':
                result = method_instance.query(
                    question,
                    top_k=self.autocompressor_top_k,  # NEW: override AutoCompressor retrieval depth
                    dataset_name=dataset_name  # NEW: pass dataset for prompt selection
                )
            else:
                result = method_instance.query(question, dataset_name=dataset_name)
            predicted = result.get('response', result.get('generation', ''))
        except Exception as e:
            print(f"    Error: {e}")
            predicted = f"Error: {str(e)}"

        total_time = time.time() - start_time

        # ========================================================================
        # NEW: Calculate proper Answer F1, EM, Precision, Recall (as per papers)
        # This uses the standard HotpotQA/MuSiQue evaluation with:
        # - Proper normalization (lowercase, remove articles, remove punctuation)
        # - Counter-based token overlap (not set-based)
        # ========================================================================
        # Get answer aliases if available (MuSiQue provides these)
        answer_aliases = question_data.get('answer_aliases', [])

        # Compute proper QA metrics
        qa_result = self.qa_metrics.evaluate_single(predicted, answer, answer_aliases)
        answer_em = qa_result['exact_match']
        answer_f1 = qa_result['f1']
        answer_precision = qa_result['precision']
        answer_recall = qa_result['recall']

        # Calculate other metrics (ROUGE, BLEU, BERTScore)
        rouge_scores = self.metrics.calculate_rouge(predicted, answer)
        token_metrics = self.metrics.calculate_token_metrics(predicted, answer)

        # Calculate BERTScore (single prediction)
        _, _, bert_f1 = self.metrics.calculate_bert_score([predicted], [answer])
        bert_score = bert_f1[0] if bert_f1 else 0.0

        return {
            'question_id': qid,
            'question': question,
            'ground_truth': answer,
            'predicted': predicted,
            'method': method_name,
            'total_time': total_time,
            # ============================================================
            # NEW: Proper Answer metrics (as per HotpotQA/MuSiQue papers)
            # ============================================================
            'answer_em': answer_em,          # Exact Match (0 or 1)
            'answer_f1': answer_f1,          # Answer F1 (proper Counter-based)
            'answer_precision': answer_precision,
            'answer_recall': answer_recall,
            # ============================================================
            # Other metrics (kept for reference)
            # ============================================================
            'bleu_1': self.metrics.calculate_bleu(predicted, answer, 1),
            'bleu_2': self.metrics.calculate_bleu(predicted, answer, 2),
            'bleu_3': self.metrics.calculate_bleu(predicted, answer, 3),
            'bleu_4': self.metrics.calculate_bleu(predicted, answer, 4),
            'rouge_1_f': rouge_scores['rouge1']['f'],
            'rouge_2_f': rouge_scores['rouge2']['f'],
            'rouge_l_f': rouge_scores['rougeL']['f'],
            'sacrebleu': self.metrics.calculate_sacrebleu(predicted, answer),
            'bert_score': bert_score,
            # OLD token metrics (kept for comparison, but answer_f1 is the proper one)
            'token_precision': token_metrics['precision'],
            'token_recall': token_metrics['recall'],
            'token_f1': token_metrics['f1']
        }

    def run_comparison(self):
        """Run the full comparison."""
        print("\n" + "=" * 80)
        print("STARTING COMPARISON")
        print("=" * 80)

        # Load data
        questions, documents = self.load_data()

        # Setup vector store (might load existing or create new)
        if self.use_existing_vector_store and not self.force_recreate_vector_store:
            # Try to load existing vector store first
            vectorstore = self.setup_vector_store(None)
            if vectorstore is None:
                # No existing store found, create new one
                print("  No existing vector store found, creating new one...")
                vectorstore = self.setup_vector_store(documents)
        else:
            # Create new vector store
            vectorstore = self.setup_vector_store(documents)

        if vectorstore is None:
            print("\n✗ Failed to setup vector store. Exiting.")
            return

        # If only creating vector store, stop here
        if self.create_vector_store_only:
            print("\n" + "=" * 80)
            print("VECTOR STORE CREATION COMPLETE")
            print("=" * 80)
            print(f"✓ Vector store created at: {self.vector_store_dir / self.vector_store_name}")
            print(f"✓ Ready for evaluation runs")
            print("\nTo run evaluations with this vector store, use:")
            print(f"  python run_comparison.py --hotpotqa {self.hotpotqa_path} \\")
            print(f"    --max-questions {self.max_questions} \\")
            print(f"    --vector-store-name {self.vector_store_name} \\")
            print(f"    --compact-only  # or --crag-only or --regular-only")
            return

        # Initialize methods
        methods = self.initialize_methods(vectorstore)

        # Remove None methods
        methods = {k: v for k, v in methods.items() if v is not None}

        if not methods:
            print("\n✗ No methods could be initialized. Exiting.")
            return

        # Run evaluation
        print(f"\n4. Running evaluation on {len(questions)} questions...")
        all_results = []

        for method_name, method_instance in methods.items():
            print(f"\n  Evaluating {method_name}...")

            method_results = []
            for i, q_data in enumerate(tqdm(questions, desc=f"  {method_name}")):
                try:
                    result = self.evaluate_question(q_data, method_name, method_instance)
                    method_results.append(result)
                except Exception as e:
                    print(f"\n    Error on question {i}: {e}")
                    continue

                # Print sample every 10 questions - now shows PROPER Answer F1
                if (i + 1) % 10 == 0:
                    avg_f1 = np.mean([r['answer_f1'] for r in method_results])
                    avg_em = np.mean([r['answer_em'] for r in method_results])
                    print(f"    Progress: {i+1}/{len(questions)}, Answer F1: {avg_f1:.3f}, EM: {avg_em:.3f}")

            all_results.extend(method_results)
            print(f"    Completed {len(method_results)} questions")

        # Save and analyze results
        self.analyze_results(all_results)

    def analyze_results(self, results: List[Dict]):
        """Analyze and save comparison results."""
        print("\n5. Analyzing results...")

        # Convert to DataFrame
        df = pd.DataFrame(results)

        # Save raw results
        df.to_csv(self.output_dir / "raw_results.csv", index=False)
        with open(self.output_dir / "results.pkl", 'wb') as f:
            pickle.dump(results, f)

        # Calculate summary statistics
        # NEW: Include proper Answer F1 and EM metrics first (as per papers)
        summary = df.groupby('method').agg({
            # ============================================================
            # PRIMARY METRICS (as per HotpotQA/MuSiQue papers)
            # ============================================================
            'answer_em': ['mean', 'std'],           # Exact Match
            'answer_f1': ['mean', 'std'],           # Answer F1 (proper)
            'answer_precision': ['mean', 'std'],   # Answer Precision
            'answer_recall': ['mean', 'std'],      # Answer Recall
            # ============================================================
            # SECONDARY METRICS
            # ============================================================
            'bleu_4': ['mean', 'std'],
            'rouge_l_f': ['mean', 'std'],
            'sacrebleu': ['mean', 'std'],
            'bert_score': ['mean', 'std'],
            'token_f1': ['mean', 'std'],           # OLD token F1 (for comparison)
            'total_time': ['mean', 'std', 'sum']
        }).round(4)

        print("\n" + "=" * 80)
        print("COMPARISON RESULTS")
        print("=" * 80)
        print(summary)

        # Save summary
        summary.to_csv(self.output_dir / "summary.csv")

        # Create visualizations
        self.create_visualizations(df)

        # Generate report
        self.generate_report(df, summary)

        print(f"\n✓ Results saved to {self.output_dir}")

    def create_visualizations(self, df: pd.DataFrame):
        """Create comparison visualizations."""
        print("\n6. Creating visualizations...")

        # Setup style
        plt.style.use('seaborn-v0_8-darkgrid')
        matplotlib.rc('font', family='Times New Roman')

        # 1. Performance comparison bar chart
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('RAG Methods Performance Comparison', fontsize=16)

        metrics = [
            ('bleu_4', 'BLEU-4'),
            ('rouge_l_f', 'ROUGE-L F1'),
            ('sacrebleu', 'SacreBLEU'),
            ('bert_score', 'BERTScore F1'),
            ('token_f1', 'Token F1'),
            ('total_time', 'Avg Time (s)')
        ]

        for idx, (metric, title) in enumerate(metrics):
            ax = axes[idx // 3, idx % 3]

            # Calculate means and stds
            means = df.groupby('method')[metric].mean()
            stds = df.groupby('method')[metric].std()

            # Create bar plot
            x = np.arange(len(means))
            ax.bar(x, means.values, yerr=stds.values, capsize=5)
            ax.set_xticks(x)
            ax.set_xticklabels(means.index, rotation=45)
            ax.set_title(title)
            ax.set_ylabel('Score' if metric != 'total_time' else 'Time (s)')

            # Add value labels on bars
            for i, v in enumerate(means.values):
                ax.text(i, v + stds.values[i], f'{v:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(self.output_dir / "performance_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Box plots for score distributions
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Score Distributions by Method', fontsize=16)

        for idx, (metric, title) in enumerate([('bleu_4', 'BLEU-4'),
                                               ('rouge_l_f', 'ROUGE-L F1'),
                                               ('token_f1', 'Token F1')]):
            ax = axes[idx]
            df.boxplot(column=metric, by='method', ax=ax)
            ax.set_title(title)
            ax.set_xlabel('Method')
            ax.set_ylabel('Score')
            plt.sca(ax)
            plt.xticks(rotation=45)

        plt.tight_layout()
        plt.savefig(self.output_dir / "score_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()

        print("  ✓ Visualizations saved")

    def generate_report(self, df: pd.DataFrame, summary: pd.DataFrame):
        """Generate detailed comparison report."""
        print("\n7. Generating report...")

        report_path = self.output_dir / "comparison_report.txt"

        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("RAG METHODS COMPARISON REPORT\n")
            f.write("CompAct vs CRAG vs Regular RAG\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Questions evaluated: {df['question_id'].nunique()}\n")
            f.write(f"Methods compared: {', '.join(df['method'].unique())}\n\n")

            f.write("SUMMARY STATISTICS\n")
            f.write("-" * 40 + "\n")
            f.write(summary.to_string())
            f.write("\n\n")

            # Best performer by metric
            f.write("BEST PERFORMER BY METRIC\n")
            f.write("-" * 40 + "\n")

            for metric in ['bleu_4', 'rouge_l_f', 'sacrebleu', 'bert_score', 'token_f1']:
                best = df.groupby('method')[metric].mean().idxmax()
                score = df.groupby('method')[metric].mean().max()
                f.write(f"{metric}: {best} ({score:.4f})\n")

            # Fastest method
            fastest = df.groupby('method')['total_time'].mean().idxmin()
            time = df.groupby('method')['total_time'].mean().min()
            f.write(f"total_time: {fastest} ({time:.3f}s)\n")

            f.write("\n" + "=" * 80 + "\n")

        print(f"  ✓ Report saved to {report_path}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Compare CompAct, CRAG, and Regular RAG methods'
    )
    parser.add_argument(
        '--hotpotqa',
        type=str,
        required=True,
        help='Path to HotPotQA dataset JSON file'
    )
    parser.add_argument(
        '--wikipedia',
        type=str,
        help='Path to Wikipedia dump (optional)'
    )
    parser.add_argument(
        '--max-questions',
        type=int,
        default=50,
        help='Maximum number of questions to evaluate (default: 50)'
    )
    parser.add_argument(
        '--max-articles',
        type=int,
        default=0,
        help='Maximum number of unique articles/documents to process (default: 0 = unlimited, processes all documents from selected questions)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./comparison_results',
        help='Output directory for results (default: ./comparison_results)'
    )
    parser.add_argument(
        '--vector-store-dir',
        type=str,
        default='./vector_stores',
        help='Directory for vector store persistence (default: ./vector_stores)'
    )
    parser.add_argument(
        '--vector-store-name',
        type=str,
        default='chroma_comparison',
        help='Name of the vector store collection subdirectory (default: chroma_comparison). Use different names to maintain multiple vector stores.'
    )
    parser.add_argument(
        '--no-use-existing',
        action='store_true',
        help='Do not use existing vector store even if available'
    )
    parser.add_argument(
        '--force-recreate',
        action='store_true',
        help='Force recreation of vector store even if it exists'
    )
    parser.add_argument(
        '--create-vector-store-only',
        action='store_true',
        help='Only create/update the vector store, do not run any evaluations. Useful for preparing large datasets.'
    )
    parser.add_argument(
        '--use_compact',
        action='store_true',
        help='Use CompAct compression for workflows that support it'
    )
    parser.add_argument(
        '--compact-top-k',
        type=int,
        default=5,
        help='Number of chunks CompAct should retrieve before reranking (modified)'
    )
    parser.add_argument(
        '--compact-top-n',
        type=int,
        default=3,
        help='Number of chunks CompAct should keep after reranking (modified)'
    )
    parser.add_argument(
        '--crag-top-k',
        type=int,
        default=8,
        help='Number of chunks CRAG should retrieve at query time (modified)'
    )
    parser.add_argument(
        '--regular-top-k',
        type=int,
        default=8,
        help='Number of chunks Regular RAG should retrieve at query time (modified)'
    )
    parser.add_argument(
        '--compact-only',
        action='store_true',
        help='Run only CompAct method'
    )
    parser.add_argument(
        '--crag-only',
        action='store_true',
        help='Run only CRAG method'
    )
    parser.add_argument(
        '--regular-only',
        action='store_true',
        help='Run only Regular RAG method'
    )
    # ============================================================================
    # NEW: HyDE and dataset arguments
    # ============================================================================
    parser.add_argument(
        '--hyde-top-k',
        type=int,
        default=8,
        help='Number of chunks HyDE should retrieve at query time (NEW)'
    )
    parser.add_argument(
        '--hyde-only',
        action='store_true',
        help='Run only HyDE method (NEW)'
    )
    # ============================================================================
    # NEW: RECOMP arguments
    # ============================================================================
    parser.add_argument(
        '--recomp-only',
        action='store_true',
        help='Run only RECOMP method (NEW)'
    )
    parser.add_argument(
        '--recomp-top-k',
        type=int,
        default=8,
        help='Number of documents RECOMP should retrieve at query time (NEW)'
    )
    parser.add_argument(
        '--recomp-compressor',
        type=str,
        default='extractive',
        choices=['extractive', 'abstractive', 'both'],
        help='RECOMP compressor type (NEW). extractive=sentence selection, abstractive=summary generation, both=extractive then abstractive'
    )
    parser.add_argument(
        '--recomp-sentence-top-k',
        type=int,
        default=5,
        help='Number of sentences to keep in extractive compression (NEW)'
    )
    # ============================================================================
    # NEW: AutoCompressor arguments
    # ============================================================================
    parser.add_argument(
        '--autocompressor-only',
        action='store_true',
        help='Run only AutoCompressor method (NEW)'
    )
    parser.add_argument(
        '--autocompressor-top-k',
        type=int,
        default=8,
        help='Number of documents AutoCompressor should retrieve at query time (NEW)'
    )
    parser.add_argument(
        '--autocompressor-segment-size',
        type=int,
        default=512,
        help='Number of words per segment for AutoCompressor compression (NEW)'
    )
    parser.add_argument(
        '--autocompressor-summary-size',
        type=int,
        default=50,
        help='Target words per segment summary for AutoCompressor (NEW)'
    )
    parser.add_argument(
        '--autocompressor-no-accumulate',
        action='store_true',
        help='Disable context accumulation across segments in AutoCompressor (NEW)'
    )
    # ============================================================================
    # NEW: Method exclusion argument
    # ============================================================================
    parser.add_argument(
        '--exclude',
        type=str,
        nargs='+',
        default=[],
        metavar='METHOD',
        help='Exclude specific methods. Valid names: crag, regular_rag, compact, hyde, recomp, autocompressor. Example: --exclude hyde recomp'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        choices=['hotpotqa', 'musique', '2wikimultihopqa', None],
        help='Dataset type (NEW). If not specified, will auto-detect from filename. Choices: hotpotqa, musique, 2wikimultihopqa'
    )
    parser.add_argument(
        '--llm-model',
        type=str,
        default='openai/gpt-oss-20b',
        help='LLM model name for LM Studio (default: openai/gpt-oss-20b). Examples: openai/gpt-oss-20b, gemma-3-12b-it'
    )

    args = parser.parse_args()

    # Run comparison
    comparison = SimplifiedComparison(
        hotpotqa_path=args.hotpotqa,
        wikipedia_path=args.wikipedia,
        max_questions=args.max_questions,
        max_articles=args.max_articles,
        output_dir=args.output_dir,
        vector_store_dir=args.vector_store_dir,
        vector_store_name=args.vector_store_name,
        use_existing_vector_store=not args.no_use_existing,
        force_recreate_vector_store=args.force_recreate,
        create_vector_store_only=args.create_vector_store_only,
        use_compact=args.use_compact,
        compact_top_k=args.compact_top_k,
        compact_top_n=args.compact_top_n,
        crag_top_k=args.crag_top_k,
        regular_top_k=args.regular_top_k,
        # NEW: Add HyDE and dataset parameters
        hyde_top_k=args.hyde_top_k,
        compact_only=args.compact_only,
        crag_only=args.crag_only,
        regular_only=args.regular_only,
        hyde_only=args.hyde_only,  # NEW
        # NEW: Add RECOMP parameters
        recomp_only=args.recomp_only,
        recomp_top_k=args.recomp_top_k,
        recomp_compressor=args.recomp_compressor,
        recomp_sentence_top_k=args.recomp_sentence_top_k,
        # NEW: Add AutoCompressor parameters
        autocompressor_only=args.autocompressor_only,
        autocompressor_top_k=args.autocompressor_top_k,
        autocompressor_segment_size=args.autocompressor_segment_size,
        autocompressor_summary_size=args.autocompressor_summary_size,
        autocompressor_accumulate=not args.autocompressor_no_accumulate,
        # NEW: Method exclusion
        exclude_methods=args.exclude,
        dataset_name=args.dataset,  # NEW
        llm_model=args.llm_model  # NEW: Configurable LLM model
    )

    try:
        comparison.run_comparison()
        print("\n✓ Comparison completed successfully!")
    except KeyboardInterrupt:
        print("\n\n✗ Comparison interrupted by user")
    except Exception as e:
        print(f"\n✗ Comparison failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # If no arguments provided, run with defaults for testing
    if len(sys.argv) == 1:
        print("No arguments provided. Running with test configuration...")
        print("Use --help to see all options\n")

        # Check if HotPotQA file exists
        test_hotpotqa = "./dev_500_recomp.json"
        #test_hotpotqa = "./hotpot_dev_distractor_v1.json"
        if not os.path.exists(test_hotpotqa):
            print(f"✗ HotPotQA file not found: {test_hotpotqa}")
            print("Please provide path using --hotpotqa argument")
            sys.exit(1)

        # comparison = SimplifiedComparison(
        #     hotpotqa_path=test_hotpotqa,
        #     max_questions=10,  # Small test run
        #     max_articles=100,
        #     output_dir="./test_results",
        #     vector_store_dir="./vector_stores",
        #     use_existing_vector_store=True,
        #     force_recreate_vector_store=False,
        #     use_compact=True
        # )
        comparison = SimplifiedComparison(
            hotpotqa_path=test_hotpotqa,
            max_questions=10,  # Small test run
            max_articles=100,
            output_dir="./test_results",
            vector_store_dir="./vector_stores",
            use_existing_vector_store=True,
            force_recreate_vector_store=False,
            use_compact=True,
            compact_top_k=5,
            compact_top_n=3,
            crag_top_k=8,
            regular_top_k=8
        )
        comparison.run_comparison()
    else:
        main()
