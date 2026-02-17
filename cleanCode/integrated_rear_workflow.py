"""
Integrated REAR Workflow with Finetuned Assessor
================================================

This module provides a complete, integrated RAG pipeline that combines:
1. The modular approach from rag_new_workflow.py
2. The finetuned assessor integration
3. ChromaDB vector storage
4. Advanced REAR methodology

Key Features:
- Modular, step-by-step RAG pipeline
- Support for both general LLM and finetuned MLX assessor models
- ChromaDB integration for persistent vector storage
- Complete REAR process: Retrieve → Rerank → Assess → Synthesize
- Async/await support for efficient processing
"""

import asyncio
import json
import os
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import hashlib
import numpy as np

# ChromaDB imports
import chromadb
from chromadb.config import Settings

# MLX imports for finetuned model
from mlx_lm.utils import load
from mlx_lm.generate import generate

# LlamaIndex imports
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.response_synthesizers import CompactAndRefine
from llama_index.core.postprocessor.llm_rerank import LLMRerank
from custom_reranker import create_safe_reranker, ContextAwareReranker
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.node_parser import SentenceSplitter

from llama_index.llms.lmstudio import LMStudio

# Add the Optimized CompAct integration
class OptimizedCompActIntegration:
    """
    Optimized CompAct integration with speed improvements:
    - Parallel chunk group processing
    - Adaptive compression based on relevance
    - Simple caching mechanism
    - Early stopping for high-quality chunks
    """
    
    def __init__(
        self,
        model_path: str = "openai/gpt-oss-20b",  # UPDATED: Default to gpt-oss to save RAM
        use_gguf: bool = False,
        api_base: str = "http://127.0.0.1:1234/v1",
        chunks_per_compression: int = 3,
        min_output_chunks: int = 5,
        max_output_chunks: int = 8,
        high_relevance_threshold: float = 0.85,  # Skip compression for very relevant chunks
        low_relevance_threshold: float = 0.3,    # Aggressive compression for low relevance
        enable_cache: bool = True,
        max_parallel_compressions: int = 3,      # Process 3 groups in parallel
        segment_size: int = 3,
        max_iterations: int = 2,  # Reduced iterations for speed
        verbose: bool = False
    ):
        """
        Initialize optimized CompAct integration.
        
        Speed optimizations:
        - high_relevance_threshold: Skip compression for chunks above this score
        - max_parallel_compressions: Number of parallel compression operations
        - max_iterations: Reduced from 4 to 2 for faster compression
        - enable_cache: Cache compression results
        """
        self.chunks_per_compression = chunks_per_compression
        self.min_output_chunks = min_output_chunks
        self.max_output_chunks = max_output_chunks
        self.high_relevance_threshold = high_relevance_threshold
        self.low_relevance_threshold = low_relevance_threshold
        self.enable_cache = enable_cache
        self.max_parallel = max_parallel_compressions
        self.verbose = verbose
        self.use_gguf = use_gguf
        
        # Simple in-memory cache
        self.compression_cache = {}
        
        if use_gguf:
            from compact_compressor_gguf import CompActCompressorGGUF
            self.compressor = CompActCompressorGGUF(
                api_base=api_base,
                model_name=model_path,  # UPDATED: Use passed model_path parameter
                segment_size=segment_size,
                max_iterations=max_iterations,  # Reduced iterations
                temperature=0.0,
                top_p=1.0
            )
        else:
            from compact_compressor import CompActCompressor
            self.compressor = CompActCompressor(
                model_path=model_path,  # UPDATED: Use passed model_path parameter
                segment_size=segment_size,
                max_iterations=max_iterations,  # Reduced iterations
                temperature=0.0,
                top_p=1.0
            )
        
        if verbose:
            print(f"✓ Optimized CompAct integration initialized")
            print(f"  Speed optimizations enabled:")
            print(f"  - Parallel processing: {max_parallel_compressions} groups")
            print(f"  - High relevance skip: >{high_relevance_threshold}")
            print(f"  - Reduced iterations: {max_iterations}")
            print(f"  - Caching: {enable_cache}")
    
    def _get_cache_key(self, query: str, texts: List[str]) -> str:
        """Generate cache key for compression results"""
        content = query + "".join(texts)
        return hashlib.md5(content.encode()).hexdigest()
    
    async def compress_group_async(
        self,
        query: str,
        group_nodes: List[NodeWithScore],
        group_idx: int
    ) -> Tuple[NodeWithScore, Dict]:
        """Compress a single group asynchronously"""
        
        # Check cache first
        if self.enable_cache:
            cache_key = self._get_cache_key(
                query, 
                [n.get_content() for n in group_nodes]
            )
            if cache_key in self.compression_cache:
                if self.verbose:
                    print(f"  ⚡ Cache hit for group {group_idx}")
                cached_result = self.compression_cache[cache_key]
                return cached_result['node'], cached_result['metrics']
        
        # Convert to documents
        documents = []
        for i, node in enumerate(group_nodes):
            documents.append({
                "title": f"Chunk {i+1}",
                "text": node.get_content()
            })
        
        # Run compression (this is synchronous but we wrap it for async)
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            self.compressor.compress_documents,
            query,
            documents,
            False  # verbose=False
        )
        
        # Create compressed node
        compressed_text = result['final_summary']
        avg_score = np.mean([n.score for n in group_nodes if n.score])
        
        compressed_node = NodeWithScore(
            node=TextNode(
                text=compressed_text,
                metadata={
                    "source": "CompAct_Optimized",
                    "compression_rate": result['compression_rate'],
                    "original_chunks": len(group_nodes),
                    "group_index": group_idx
                }
            ),
            score=avg_score * 0.9
        )
        
        metrics = {
            'compression_rate': result['compression_rate'],
            'tokens_saved': result.get('total_doc_tokens', 0) - result.get('final_summary_tokens', 0)
        }
        
        # Cache the result
        if self.enable_cache:
            self.compression_cache[cache_key] = {
                'node': compressed_node,
                'metrics': metrics
            }
        
        return compressed_node, metrics
    
    async def optimized_compress_nodes(
        self,
        query: str,
        nodes: List[NodeWithScore]
    ) -> Tuple[List[NodeWithScore], Dict]:
        """
        Optimized compression with parallel processing and adaptive strategy.
        
        Key optimizations:
        1. Skip compression for high-relevance chunks
        2. Process compression groups in parallel
        3. Use caching for repeated compressions
        4. Early stopping when enough chunks are collected
        """
        if not nodes:
            return [], {"compression_rate": 0, "status": "NO_NODES"}
        
        # Sort nodes by score
        sorted_nodes = sorted(nodes, key=lambda n: n.score if n.score else 0, reverse=True)
        
        compressed_nodes = []
        skipped_count = 0
        compressed_count = 0
        total_time_saved = 0
        
        # 1. FAST PATH: Keep high-relevance chunks without compression
        high_relevance_nodes = []
        remaining_nodes = []
        
        for node in sorted_nodes:
            if node.score and node.score >= self.high_relevance_threshold:
                # Skip compression for highly relevant chunks
                preserved_node = NodeWithScore(
                    node=TextNode(
                        text=node.get_content(),
                        metadata={
                            **node.node.metadata,
                            "preserved": True,
                            "reason": "high_relevance",
                            "original_score": node.score
                        }
                    ),
                    score=node.score
                )
                high_relevance_nodes.append(preserved_node)
                skipped_count += 1
                
                if self.verbose:
                    print(f"  ⚡ Skipped compression for chunk (score: {node.score:.3f})")
            else:
                remaining_nodes.append(node)
        
        # Add high-relevance nodes first
        compressed_nodes.extend(high_relevance_nodes)
        
        # Early stopping if we have enough chunks
        if len(compressed_nodes) >= self.min_output_chunks:
            if self.verbose:
                print(f"  ✓ Early stopping: {len(compressed_nodes)} high-relevance chunks sufficient")
            
            return compressed_nodes[:self.max_output_chunks], {
                "compression_rate": 1.0,
                "status": "EARLY_STOP",
                "skipped": skipped_count,
                "compressed": 0
            }
        
        # 2. PARALLEL COMPRESSION: Process remaining chunks in groups
        if remaining_nodes:
            # Separate by relevance level
            medium_relevance = [n for n in remaining_nodes 
                               if n.score and n.score >= self.low_relevance_threshold]
            low_relevance = [n for n in remaining_nodes 
                            if not n.score or n.score < self.low_relevance_threshold]
            
            # Compress medium relevance with normal grouping
            compression_tasks = []
            
            if medium_relevance:
                chunks_per_group = max(2, len(medium_relevance) // 3)
                for group_idx in range(0, len(medium_relevance), chunks_per_group):
                    group_end = min(group_idx + chunks_per_group, len(medium_relevance))
                    group_nodes = medium_relevance[group_idx:group_end]
                    
                    task = self.compress_group_async(query, group_nodes, group_idx)
                    compression_tasks.append(task)
            
            # Aggressively compress low relevance chunks
            if low_relevance:
                # Compress all low relevance into 1-2 chunks max
                chunks_per_group = max(5, len(low_relevance) // 2)
                for group_idx in range(0, len(low_relevance), chunks_per_group):
                    group_end = min(group_idx + chunks_per_group, len(low_relevance))
                    group_nodes = low_relevance[group_idx:group_end]
                    
                    task = self.compress_group_async(query, group_nodes, group_idx + 100)
                    compression_tasks.append(task)
            
            # Run compressions in parallel (with limit)
            if compression_tasks:
                if self.verbose:
                    print(f"\n  ⚡ Running {len(compression_tasks)} compressions in parallel...")
                
                # Process in batches to limit parallelism
                for i in range(0, len(compression_tasks), self.max_parallel):
                    batch = compression_tasks[i:i+self.max_parallel]
                    batch_results = await asyncio.gather(*batch)
                    
                    for compressed_node, metrics in batch_results:
                        compressed_nodes.append(compressed_node)
                        compressed_count += 1
                        total_time_saved += metrics.get('tokens_saved', 0)
        
        # Sort final nodes by score
        compressed_nodes = sorted(
            compressed_nodes, 
            key=lambda n: n.score if n.score else 0, 
            reverse=True
        )
        
        # Limit to max chunks
        compressed_nodes = compressed_nodes[:self.max_output_chunks]
        
        # Calculate metrics
        compression_rate = len(nodes) / max(len(compressed_nodes), 1)
        
        metrics = {
            "compression_rate": compression_rate,
            "status": "OPTIMIZED",
            "original_chunks": len(nodes),
            "output_chunks": len(compressed_nodes),
            "skipped_high_relevance": skipped_count,
            "compressed_groups": compressed_count,
            "cache_enabled": self.enable_cache,
            "parallel_processing": True,
            "estimated_tokens_saved": total_time_saved
        }
        
        if self.verbose:
            print(f"\n  ✓ Optimized compression complete:")
            print(f"    Original: {len(nodes)} chunks")
            print(f"    Output: {len(compressed_nodes)} chunks")
            print(f"    Skipped: {skipped_count} high-relevance")
            print(f"    Compressed: {compressed_count} groups")
            print(f"    Rate: {compression_rate:.1f}x")
        
        return compressed_nodes, metrics


class FinetunedAssessor:
    """
    A wrapper for the finetuned MLX model for fast relevance assessment.
    """
    def __init__(self, model_path: str, adapter_path: Optional[str] = None):
        """
        Initialize the finetuned assessor.
        
        Args:
            model_path: Path to the base model
            adapter_path: Optional path to LoRA adapters
        """
        print(f"\nLoading finetuned assessor model from: {model_path}")
        if adapter_path and os.path.exists(adapter_path):
            print(f"  - Using adapters from: {adapter_path}")
            self.model, self.tokenizer = load(model_path, adapter_path=adapter_path)
        else:
            print(f"  - Loading base model without adapters")
            self.model, self.tokenizer = load(model_path)
        print("  - Model loaded successfully")

    def assess(self, query: str, chunk: str) -> str:
        """
        Uses the finetuned model to assess relevance.
        
        Args:
            query: The user's question
            chunk: The text chunk to assess
            
        Returns:
            'RELEVANT' or 'IRRELEVANT'
        """
        prompt = f"""<s>[INST] Assess if the following text chunk is relevant for the user's question. Respond with only 'RELEVANT' or 'IRRELEVANT'.
User Question: "{query}"
Text Chunk: "{chunk}" [/INST]"""
        
        response = generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=10,
            #temp=0.0,
            verbose=False,
        )
        
        result = response.strip().upper()
        # Ensure we return only RELEVANT or IRRELEVANT
        if "RELEVANT" in result and "IRRELEVANT" not in result:
            return "RELEVANT"
        else:
            return "IRRELEVANT"


class IntegratedREARWorkflow:
    """
    A complete, integrated REAR workflow with modular components.
    """
    
    def __init__(
        self,
        llm_model_name: str = "gemma-3-12b-it-dwq",
        #llm_model_name: str = "llama3.2:1b",
        #embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",  # Use HuggingFace model
        embed_model_name: str = "text-embedding-nomic-embed-text-v1.5",  # Use HuggingFace model
        api_base: str = "http://127.0.0.1:1234/v1",
        use_ollama: bool = False,
        chroma_persist_dir: str = "./vector_store",
        collection_name: str = "rear_documents",
        rerank_strategy: str = "context_aware",  # New parameter
        skip_chroma_init: bool = False,  # Skip ChromaDB initialization if vector store will be provided
        default_top_k_retrieve: int = 5,  # Modified: allow configuring retrieval chunk count
        default_top_n_rerank: int = 3  # Modified: allow configuring rerank chunk count
    ):
        """
        Initialize the integrated REAR workflow.
        
        Args:
            llm_model_name: Name of the LLM model
            embed_model_name: Name of the embedding model
            api_base: API endpoint for OpenAI-compatible API
            use_ollama: Whether to use Ollama instead of OpenAI API
            chroma_persist_dir: Directory for ChromaDB persistence
            collection_name: Name of the ChromaDB collection
            rerank_strategy: Reranking strategy ('context_aware', 'simple_score', 'none')
            default_top_k_retrieve: Default number of chunks to fetch during retrieval (modified)
            default_top_n_rerank: Default number of chunks to keep after reranking (modified)
        """
        print("\n=== Initializing Integrated REAR Workflow ===")
        
        # Configure LLM
        if use_ollama:
            from llama_index.llms.ollama import Ollama
            self.llm = Ollama(model=llm_model_name, request_timeout=120.0)
            print(f"  - Using Ollama with model: {llm_model_name}")
        else:
            self.llm = LMStudio(
                #base_url=api_base,
                model_name=llm_model_name,  # Use 'model' instead of 'model_name'
                #model=llm_model_name,
                base_url=api_base,
                request_timeout=120.0
            )
            """ self.llm = OpenAI(
                #base_url=api_base,
                llm_model_name=llm_model_name,  # Use 'model' instead of 'model_name'
                #model=llm_model_name,
                api_base=api_base,
                request_timeout=120.0,
                api_key="dummy"  # Required for local endpoints
            ) """
            print(f"  - Using OpenAI-compatible API with model: {llm_model_name}")
        
        # Configure embedding model
        if use_ollama:
            from llama_index.embeddings.ollama import OllamaEmbedding
            self.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
            print(f"  - Using Ollama embeddings")
        else:
            self.embed_model = OpenAIEmbedding(
                timeout=10,
                #model=embed_model_name,  # Use 'model' instead of 'model_name'
                embed_model_name=embed_model_name,  # Use 'model' instead of 'model_name'
                #base_url=api_base,
                api_base=api_base,
                api_key="dummy"
            )
            print(f"  - Using OpenAI-compatible embeddings: {embed_model_name}")
            # Use HuggingFace embeddings for better compatibility
            """ from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            self.embed_model = HuggingFaceEmbedding(model_name=embed_model_name)
            print(f"  - Using HuggingFace embeddings: {embed_model_name}") """

        # NOTE (modified): store configurable retrieval/rerank defaults
        self.default_top_k_retrieve = default_top_k_retrieve
        self.default_top_n_rerank = default_top_n_rerank
        
        # Initialize components
        # Use custom reranker to handle context length issues
        # self.reranker = create_safe_reranker(
        #     llm=self.llm,
        #     top_n=5,
        #     strategy=rerank_strategy,  # Use the parameter
        #     verbose=True
        # )
        self.reranker = create_safe_reranker(
            llm=self.llm,
            top_n=self.default_top_n_rerank,  # Modified: tie reranker to configurable default
            strategy=rerank_strategy,  # Use the parameter
            verbose=True
        )
        print(f"  - Using reranking strategy: {rerank_strategy}")
        # Alternative: Use original reranker (may cause context issues)
        # self.reranker = LLMRerank(choice_batch_size=5, top_n=3, llm=self.llm)
        
        self.synthesizer = CompactAndRefine(llm=self.llm, streaming=False, verbose=True)
        
        # ChromaDB setup
        self.chroma_persist_dir = chroma_persist_dir
        self.collection_name = collection_name
        self.chroma_client = None
        self.collection = None
        self.skip_chroma_init = skip_chroma_init

        if not skip_chroma_init:
            self._setup_chromadb()
        else:
            print("  - Skipping ChromaDB initialization (will use external collection)")

        # Finetuned assessor (loaded separately)
        self.finetuned_assessor = None

        # Cached index for reuse
        self._cached_index = None

        print("  - Initialization complete\n")
    
    def _setup_chromadb(self):
        """Setup ChromaDB client and collection."""
        print(f"  - Setting up ChromaDB at: {self.chroma_persist_dir}")

        # ChromaDB doesn't allow multiple clients with same path
        # Clear the system cache first to ensure clean state
        try:
            chromadb.api.client.SharedSystemClient.clear_system_cache()
            print(f"    - Cleared ChromaDB system cache")
        except:
            pass

        # Create client with minimal settings to match LangChain
        try:
            self.chroma_client = chromadb.PersistentClient(
                path=self.chroma_persist_dir
            )
            print(f"    - Created ChromaDB client")
        except Exception as e:
            raise Exception(
                f"Cannot create ChromaDB client: {e}. "
                f"Try restarting the script or clearing the vector store."
            )

        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection(self.collection_name)
            print(f"    - Using existing collection: {self.collection_name}")
        except:
            self.collection = self.chroma_client.create_collection(self.collection_name)
            print(f"    - Created new collection: {self.collection_name}")
    
    def load_finetuned_assessor(
        self,
        model_path: str = "mlx-community/TinyLlama-1.1B-Chat-v1.0-4bit",
        adapter_path: Optional[str] = "./adapters"
    ):
        """
        Load the finetuned assessor model.
        
        Args:
            model_path: Path to the base model
            adapter_path: Path to the LoRA adapters
        """
        try:
            self.finetuned_assessor = FinetunedAssessor(model_path, adapter_path)
            print("✓ Finetuned assessor loaded successfully")
            return True
        except Exception as e:
            print(f"✗ Failed to load finetuned assessor: {e}")
            self.finetuned_assessor = None
            return False
    
    def get_index_from_vector_store(self) -> VectorStoreIndex:
        """
        Get index from existing vector store without ingestion.

        Returns:
            VectorStoreIndex object
        """
        print(f"\n--- Loading Index from Vector Store ---")

        # If ChromaDB wasn't initialized, do it now
        if self.collection is None:
            print("  - ChromaDB not initialized, setting up now...")
            self._setup_chromadb()

        # Check if vector store has data
        count = self.collection.count()
        if count == 0:
            raise ValueError(
                f"Vector store collection '{self.collection_name}' is empty. "
                f"Please ensure the vector store is populated before using REAR."
            )

        print(f"  ✓ Found {count} documents in vector store")

        # Create index from existing ChromaDB
        vector_store = ChromaVectorStore(chroma_collection=self.collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context,
            embed_model=self.embed_model
        )
        return index

    async def ingest_documents(
        self,
        dirname: str = "./data",
        chunk_size: int = 1024,
        chunk_overlap: int = 200,
        force_reingest: bool = False
    ) -> VectorStoreIndex:
        """
        Ingest documents into the vector store.

        Args:
            dirname: Directory containing documents
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            force_reingest: Force re-ingestion even if data exists

        Returns:
            VectorStoreIndex object
        """
        print(f"\n--- Document Ingestion ---")
        print(f"  Directory: {dirname}")
        print(f"  Chunk size: {chunk_size}, Overlap: {chunk_overlap}")

        # Check if we need to reingest
        if not force_reingest and self.collection.count() > 0:
            print(f"  ✓ Found {self.collection.count()} existing documents in vector store")
            print(f"    (Skipping ingestion - using existing data)")
            return self.get_index_from_vector_store()
        
        # Load and parse documents
        print(f"  - Loading documents from {dirname}")
        documents = SimpleDirectoryReader(dirname).load_data()
        print(f"  - Loaded {len(documents)} documents")
        
        # Create text splitter
        text_splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # Split documents into nodes
        nodes = []
        for doc in documents:
            text_nodes = text_splitter.get_nodes_from_documents([doc])
            nodes.extend(text_nodes)
        print(f"  - Created {len(nodes)} text chunks")
        
        # Clear existing collection if force_reingest
        if force_reingest and self.collection.count() > 0:
            print(f"  - Clearing existing collection...")
            self.chroma_client.delete_collection(self.collection_name)
            self.collection = self.chroma_client.create_collection(self.collection_name)
        
        # Create vector store and index
        vector_store = ChromaVectorStore(chroma_collection=self.collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        print(f"  - Creating embeddings and storing in ChromaDB...")
        index = VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            embed_model=self.embed_model,
            show_progress=True
        )
        
        print(f"  ✓ Ingestion complete. Stored {len(nodes)} chunks.")
        return index
    
    async def retrieve(
        self,
        query: str,
        index: VectorStoreIndex,
        top_k: int = 55
    ) -> List[NodeWithScore]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query
            index: Vector store index
            top_k: Number of documents to retrieve
            
        Returns:
            List of retrieved nodes with scores
        """
        print(f"\n▶ Step 1: RETRIEVAL")
        print(f"  Query: '{query}'")
        print(f"  Retrieving top {top_k} chunks...")
        
        retriever = index.as_retriever(similarity_top_k=top_k)
        retrieved_nodes = await retriever.aretrieve(query)
        
        print(f"  ✓ Retrieved {len(retrieved_nodes)} chunks")
        for i, node in enumerate(retrieved_nodes[:3]):  # Show first 3
            preview = node.get_content()[:100] + "..." if len(node.get_content()) > 100 else node.get_content()
            print(f"    {i+1}. Score: {node.score:.4f} | Preview: {preview}")
        
        return retrieved_nodes
    
    async def rerank(
        self,
        query: str,
        nodes: List[NodeWithScore],
        top_n: int = 3
    ) -> List[NodeWithScore]:
        """
        Rerank retrieved documents.
        
        Args:
            query: User query
            nodes: Retrieved nodes
            top_n: Number of nodes to keep after reranking
            
        Returns:
            Reranked nodes
        """
        print(f"\n▶ Step 2: RERANKING")
        
        if not nodes:
            print("  ✗ No nodes to rerank")
            return []
        
        print(f"  Reranking {len(nodes)} chunks to top {top_n}...")
        
        # Handle QueryBundle for the reranker
        from llama_index.core.schema import QueryBundle
        query_bundle = QueryBundle(query_str=query)
        
        # Update reranker top_n if needed
        if hasattr(self.reranker, 'top_n'):
            self.reranker.top_n = top_n
        
        # Use the correct method signature for custom reranker
        reranked_nodes = self.reranker.postprocess_nodes(nodes, query_bundle=query_bundle)
        
        print(f"  ✓ Reranked to {len(reranked_nodes)} chunks")
        for i, node in enumerate(reranked_nodes):
            preview = node.get_content()[:100] + "..." if len(node.get_content()) > 100 else node.get_content()
            print(f"    {i+1}. New Score: {node.score:.4f} | Preview: {preview}")
        
        return reranked_nodes
    
    async def assess_relevance(
        self,
        query: str,
        nodes: List[NodeWithScore],
        use_finetuned: bool = True,
        relevance_threshold: float = 0.5
    ) -> List[NodeWithScore]:
        """
        Assess the relevance of each chunk.
        
        Args:
            query: User query
            nodes: Nodes to assess
            use_finetuned: Whether to use finetuned model
            relevance_threshold: Minimum score for relevance (for scoring mode)
            
        Returns:
            List of relevant nodes
        """
        print(f"\n▶ Step 3: RELEVANCE ASSESSMENT")
        
        if not nodes:
            print("  ✗ No nodes to assess")
            return []
        
        # Decide which assessor to use
        use_mlx = use_finetuned and self.finetuned_assessor is not None
        
        if use_mlx:
            print(f"  Using FINETUNED MLX assessor")
        else:
            if use_finetuned and not self.finetuned_assessor:
                print(f"  ⚠ Finetuned model requested but not loaded")
            print(f"  Using general-purpose LLM assessor")
        
        valid_nodes = []
        
        for i, node in enumerate(nodes):
            chunk_text = node.get_content()
            chunk_preview = chunk_text[:80] + "..." if len(chunk_text) > 80 else chunk_text
            
            if use_mlx:
                # Use finetuned model
                assessment = self.finetuned_assessor.assess(query, chunk_text)
                is_relevant = assessment == "RELEVANT"
            else:
                # Use general LLM
                assessor_prompt = f"""You are a relevance assessor. Determine if the following text chunk is relevant for answering the user's question.
Respond with ONLY 'RELEVANT' or 'IRRELEVANT'.

User Question: "{query}"
Text Chunk: "{chunk_text}"
"""
                response = await self.llm.acomplete(assessor_prompt)
                assessment = response.text.strip().upper()
                is_relevant = "RELEVANT" in assessment and "IRRELEVANT" not in assessment
            
            status = "✓ RELEVANT" if is_relevant else "✗ IRRELEVANT"
            print(f"    Chunk {i+1}: {status} | {chunk_preview}")
            
            if is_relevant:
                valid_nodes.append(node)
        
        print(f"  ✓ Assessment complete: {len(valid_nodes)}/{len(nodes)} chunks relevant")
        return valid_nodes
    
    async def synthesize_response(
        self,
        query: str,
        nodes: List[NodeWithScore]
    ) -> Tuple[str, List[NodeWithScore]]:
        """
        Synthesize the final response.
        
        Args:
            query: User query
            nodes: Relevant nodes to use for synthesis
            
        Returns:
            Tuple of (answer, used_nodes)
        """
        print(f"\n▶ Step 4: SYNTHESIS")
        
        if not nodes:
            print("  ⚠ No relevant context found. Using internal knowledge.")
            # Check if we're processing 2WikiMultihopQA (expects concise answers)
            dataset_name = getattr(self, '_current_dataset_name', '')
            if dataset_name == '2wikimultihopqa':
                prompt = f"""Answer the following question.
Give a SHORT, DIRECT answer - just the answer itself with no explanation.
If you don't know, say "I don't know".

Question: {query}

Answer (be concise - just the answer, nothing else):"""
            else:
                prompt = f"Please answer the user's question based on your internal knowledge.\n\nQuestion: {query}"
            response = await self.llm.acomplete(prompt)
            return response.text, []
        
        print(f"  Synthesizing answer from {len(nodes)} relevant chunks...")
        
        # Use the synthesizer PATLIYOR
        response_obj = await self.synthesizer.asynthesize(query, nodes=nodes)
        
        print(f"  ✓ Synthesis complete")
        return response_obj.response, nodes
    
    async def run(
        self,
        query: str,
        index: Optional[VectorStoreIndex] = None,
        use_finetuned_assessor: bool = True,
        top_k_retrieve: int = 5,
        top_n_rerank: int = 3,
        show_context: bool = True,
        assessment_enabled: bool = False,
        compact_integration: bool = False
    ) -> Dict[str, Any]:
        """
        Run the complete REAR workflow.
        
        Args:
            query: User query
            index: Vector store index (will create if None)
            use_finetuned_assessor: Whether to use finetuned assessor
            top_k_retrieve: Number of chunks to retrieve
            top_n_rerank: Number of chunks after reranking
            show_context: Whether to include context in response
            
        Returns:
            Dictionary with answer and metadata
        """
        print("\n" + "="*60)
        print("INTEGRATED REAR WORKFLOW")
        print("="*60)
        
        # Ensure we have an index (use cached if available)
        if index is None:
            if self._cached_index is None:
                print("\n⚠ No index provided. Loading from existing vector store...")
                self._cached_index = self.get_index_from_vector_store()
            else:
                print("\n✓ Using cached index")
            index = self._cached_index
        
        # Run the pipeline
        retrieved_nodes = await self.retrieve(query, index, top_k=top_k_retrieve)
        reranked_nodes = await self.rerank(query, retrieved_nodes, top_n_rerank)
        assessed_nodes = reranked_nodes
        if assessment_enabled:
            assessed_nodes = await self.assess_relevance(
                query, reranked_nodes, use_finetuned=use_finetuned_assessor
            )

        # Initialize optimized CompAct
        # UPDATED: Use gpt-oss instead of compact-7b to save RAM
        compact = OptimizedCompActIntegration(
            model_path="openai/gpt-oss-20b",
            use_gguf=False,
            api_base="http://127.0.0.1:1234/v1",
            chunks_per_compression=3,
            min_output_chunks=5,
            max_output_chunks=8,
            high_relevance_threshold=0.85,
            enable_cache=True,
            max_parallel_compressions=3,
            max_iterations=2,  # Reduced for speed
            verbose=True
        )
        async def synthesize_with_optimized_compression(query, nodes):
            """Modified synthesize_response with optimized compression"""
            
            if nodes and len(nodes) > compact.min_output_chunks:
                print(f"\n▶ Step 2.5: OPTIMIZED COMPACT COMPRESSION")
                print(f"  ⚡ Speed optimizations active")
                
                compressed_nodes, metrics = await compact.optimized_compress_nodes(
                    query, nodes
                )
                
                print(f"  Output: {len(compressed_nodes)} chunks")
                print(f"  Status: {metrics['status']}")
                if metrics.get('skipped_high_relevance', 0) > 0:
                    print(f"  ⚡ Skipped {metrics['skipped_high_relevance']} high-relevance chunks")
                
                return await self.synthesize_response(query, compressed_nodes)
            else:
                return await self.synthesize_response(query, nodes)
        
        print(f"\n--- Final Synthesis --- ", compact_integration)
        if compact_integration:
            final_answer, used_nodes = await synthesize_with_optimized_compression(query, assessed_nodes)
        else:
            final_answer, used_nodes = await self.synthesize_response(query, assessed_nodes)
        
        # Prepare response
        result = {
            "query": query,
            "answer": final_answer,
            "num_retrieved": len(retrieved_nodes),
            "num_reranked": len(reranked_nodes),
            "num_relevant": len(assessed_nodes),
            "num_used": len(used_nodes),
            "used_finetuned": use_finetuned_assessor and self.finetuned_assessor is not None
        }
        
        if show_context and used_nodes:
            result["context_chunks"] = [
                {
                    "content": node.get_content(),
                    "score": node.score
                }
                for node in used_nodes
            ]
        
        # Print summary
        print("\n" + "="*60)
        print("WORKFLOW COMPLETE")
        print("="*60)
        print(f"📊 Pipeline Statistics:")
        print(f"   - Retrieved: {result['num_retrieved']} chunks")
        print(f"   - Reranked: {result['num_reranked']} chunks")
        print(f"   - Relevant: {result['num_relevant']} chunks")
        print(f"   - Used: {result['num_used']} chunks")
        print(f"   - Assessor: {'Finetuned MLX' if result['used_finetuned'] else 'General LLM'}")
        print(f"\n📝 Final Answer:")
        print("-"*60)
        print(final_answer)
        print("-"*60)
        
        return result

    def query(
        self,
        question: str,
        top_k_retrieve: Optional[int] = None,
        top_n_rerank: Optional[int] = None,
        compact_integration: Optional[bool] = None,
        dataset_name: str = ""  # NEW: for prompt customization
    ) -> Dict[str, Any]:
        """
        Synchronous wrapper for run() to match the interface of other RAG methods.

        Args:
            question: User query
            top_k_retrieve: Override for retrieval chunk count (modified)
            top_n_rerank: Override for rerank chunk count (modified)
            compact_integration: Override for CompAct integration toggle
            dataset_name: Dataset name for prompt customization (NEW)

        Returns:
            Dictionary with 'response' key containing the answer
        """
        # Store dataset_name for use in nested functions
        self._current_dataset_name = dataset_name
        import asyncio

        # Run the async method
        # result = asyncio.run(self.run(
        #     query=question,
        #     index=None,
        #     use_finetuned_assessor=True,
        #     top_k_retrieve=5,
        #     top_n_rerank=3,
        #     show_context=False,
        #     assessment_enabled=False,
        #     compact_integration=True
        # ))
        effective_top_k = (
            top_k_retrieve if top_k_retrieve is not None else self.default_top_k_retrieve
        )  # Modified: allow override per query
        effective_top_n = (
            top_n_rerank if top_n_rerank is not None else self.default_top_n_rerank
        )  # Modified: allow override per query
        effective_compact = (
            compact_integration if compact_integration is not None else True
        )  # Modified: keep previous default unless overridden
        result = asyncio.run(self.run(
            query=question,
            index=None,
            use_finetuned_assessor=True,
            top_k_retrieve=effective_top_k,
            top_n_rerank=effective_top_n,
            show_context=False,
            assessment_enabled=False,
            compact_integration=effective_compact
        ))

        # Return in the expected format
        return {
            'response': result.get('answer', ''),
            'metadata': result
        }


async def main():
    """
    Example usage of the integrated REAR workflow.
    """
    print("\n" + "="*70)
    print(" INTEGRATED REAR WORKFLOW WITH FINETUNED ASSESSOR ".center(70))
    print("="*70)
    
    # Initialize the workflow
    workflow = IntegratedREARWorkflow(
        use_ollama=True,  # Set to False to use OpenAI-compatible API
        llm_model_name="llama3.2:1b"
    )
    
    # Try to load finetuned assessor
    print("\n--- Loading Finetuned Assessor ---")
    assessor_loaded = workflow.load_finetuned_assessor(
        model_path="mlx-community/TinyLlama-1.1B-Chat-v1.0-4bit",
        adapter_path="./adapters"
    )
    
    # Ingest documents
    index = await workflow.ingest_documents(
        dirname="./data",
        force_reingest=False  # Set to True to re-ingest
    )
    
    # Test queries
    test_queries = [
        "What is the primary goal of Project Ares?",
        "What are the main components of the ISRU system?",
        "What is the budget for the Mars mission?"
    ]
    
    print("\n" + "="*70)
    print(" RUNNING TEST QUERIES ".center(70))
    print("="*70)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n\n{'='*10} Query {i}/{len(test_queries)} {'='*10}")
        
        result = await workflow.run(
            query=query,
            index=index,
            use_finetuned_assessor=assessor_loaded,
            show_context=False  # Set to True to see context chunks
        )
        
        # Optional: Save results
        output_file = f"claude/query_result_{i}.json"
        with open(output_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n💾 Results saved to: {output_file}")
    
    print("\n" + "="*70)
    print(" ALL QUERIES COMPLETE ".center(70))
    print("="*70)


if __name__ == "__main__":
    asyncio.run(main())
