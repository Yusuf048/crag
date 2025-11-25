"""
Simple integration module to add CompAct compression to existing REAR workflow
This can be imported and used with minimal changes to existing code
Supports both MLX models and GGUF models via LM Studio
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Dict, Tuple
from llama_index.core.schema import NodeWithScore, TextNode


class CompActIntegration:
    """
    Simple integration class for adding CompAct compression to any RAG workflow.
    Can be used as a drop-in module between retrieval/reranking and synthesis.
    Supports both MLX and GGUF models.
    """
    
    def __init__(
        self,
        #model_path: str = "mlx-community/Mistral-7B-Instruct-v0.2-4bit",
        model_path: str = "cwyoon99_-_compact-7b",
        #model_path: str = "/.lmstudio/models/RichardErkhov/cwyoon99_-_CompAct-7b-gguf/CompAct-7b.Q4_K_S.gguf",
        use_gguf: bool = False,
        api_base: str = "http://127.0.0.1:1234/v1",
        segment_size: int = 3,
        max_iterations: int = 4,
        verbose: bool = False
    ):
        """
        Initialize CompAct integration.
        
        Args:
            model_path: Path to compression model (for MLX) or model name (for GGUF)
            use_gguf: Whether to use GGUF model via LM Studio
            api_base: API endpoint for LM Studio (if using GGUF)
            segment_size: Documents per iteration
            max_iterations: Maximum iterations
            verbose: Verbose output
        """
        self.verbose = verbose
        self.use_gguf = use_gguf
        
        if use_gguf:
            # Use GGUF compressor for LM Studio
            from ClaudeCompact.compact_compressor_gguf import CompActCompressorGGUF
            
            self.compressor = CompActCompressorGGUF(
                api_base=api_base,
                model_name=model_path,  # model_path is model name for GGUF
                segment_size=segment_size,
                max_iterations=max_iterations,
                temperature=0.0,
                top_p=1.0
            )
            
            if verbose:
                print(f"✓ CompAct GGUF compressor initialized")
                print(f"  API: {api_base}")
                print(f"  Model: {model_path}")
        else:
            # Use MLX compressor
            from ClaudeCompact.compact_compressor import CompActCompressor
            
            self.compressor = CompActCompressor(
                model_path=model_path,
                segment_size=segment_size,
                max_iterations=max_iterations,
                temperature=0.0,
                top_p=1.0
            )
            
            if verbose:
                print(f"✓ CompAct MLX compressor initialized")
                print(f"  Model: {model_path}")
        
        if verbose:
            print(f"  Segment size: {segment_size}")
            print(f"  Max iterations: {max_iterations}")
    
    def compress_nodes(
        self,
        query: str,
        nodes: List[NodeWithScore]
    ) -> Tuple[List[NodeWithScore], Dict]:
        """
        Compress a list of nodes into a single compressed node.
        
        Args:
            query: User query
            nodes: List of nodes to compress
            
        Returns:
            Tuple of (compressed_nodes, metrics)
        """
        if not nodes:
            return [], {"compression_rate": 0, "status": "NO_NODES"}
        
        # Convert nodes to documents
        documents = []
        for i, node in enumerate(nodes):
            documents.append({
                "title": f"Chunk {i+1}",
                "text": node.get_content()
            })
        
        # Run compression
        result = self.compressor.compress_documents(
            question=query,
            documents=documents,
            verbose=self.verbose
        )
        
        # Create compressed node
        compressed_text = result['final_summary']
        if result.get('final_evaluation'):
            eval_clean = result['final_evaluation'].replace('[COMPLETE]', '').replace('[INCOMPLETE]', '').strip()
            if eval_clean:
                compressed_text += f"\n\n[Assessment: {eval_clean}]"
        
        compressed_node = TextNode(
            text=compressed_text,
            metadata={
                "source": "CompAct_Compressed",
                "compression_rate": result['compression_rate'],
                "original_chunks": len(nodes),
                "model_type": "GGUF" if self.use_gguf else "MLX"
            }
        )
        
        compressed_node_with_score = NodeWithScore(
            node=compressed_node,
            score=1.0
        )
        
        metrics = {
            "compression_rate": result['compression_rate'],
            "iterations": result['num_iterations'],
            "status": result['status'],
            "original_tokens": result['total_doc_tokens'],
            "compressed_tokens": result['final_summary_tokens']
        }
        
        return [compressed_node_with_score], metrics
    
    def compress_text_chunks(
        self,
        query: str,
        text_chunks: List[str]
    ) -> Tuple[str, Dict]:
        """
        Compress a list of text chunks into a single summary.
        
        Args:
            query: User query
            text_chunks: List of text chunks
            
        Returns:
            Tuple of (compressed_text, metrics)
        """
        if not text_chunks:
            return "", {"compression_rate": 0, "status": "NO_CHUNKS"}
        
        # Convert to documents
        documents = [
            {"title": f"Chunk {i+1}", "text": chunk}
            for i, chunk in enumerate(text_chunks)
        ]
        
        # Run compression
        result = self.compressor.compress_documents(
            question=query,
            documents=documents,
            verbose=self.verbose
        )
        
        compressed_text = result['final_summary']
        metrics = {
            "compression_rate": result['compression_rate'],
            "iterations": result['num_iterations'],
            "status": result['status'],
            "original_tokens": result['total_doc_tokens'],
            "compressed_tokens": result['final_summary_tokens']
        }
        
        return compressed_text, metrics


def add_compact_to_workflow(
    workflow_instance, 
    verbose: bool = False,
    use_gguf: bool = False,
    model_name: str = None,
    api_base: str = None
):
    """
    Add CompAct compression to an existing workflow instance.
    
    Args:
        workflow_instance: Instance of IntegratedREARWorkflow or similar
        verbose: Enable verbose output
        use_gguf: Whether to use GGUF model via LM Studio
        model_name: Model name/path to use for compression
        api_base: API endpoint for LM Studio (if using GGUF)
        
    Returns:
        Modified workflow instance with compression capability
    """
    # Initialize CompAct integration with provided parameters
    compact = CompActIntegration(
        model_path=model_name if model_name else ("cwyoon99_-_compact-7b" if use_gguf else "mlx-community/Mistral-7B-Instruct-v0.2-4bit"),
        use_gguf=use_gguf,
        api_base=api_base if api_base else "http://127.0.0.1:1234/v1",
        verbose=verbose
    )
    
    # Store original assess_relevance method
    original_assess = workflow_instance.assess_relevance
    
    # Create wrapper that adds compression
    async def assess_with_compression(query, nodes, use_finetuned=True, relevance_threshold=0.5):
        """Modified assess_relevance that includes compression"""
        
        # First compress the nodes
        if nodes and len(nodes) > 1:  # Only compress if multiple nodes
            print(f"\n▶ Step 2.5: COMPACT COMPRESSION")
            compressed_nodes, metrics = compact.compress_nodes(query, nodes)
            
            if verbose:
                print(f"  ✓ Compression complete:")
                print(f"    - Rate: {metrics['compression_rate']:.1f}x")
                print(f"    - Status: {metrics['status']}")
                print(f"    - Tokens: {metrics['original_tokens']} → {metrics['compressed_tokens']}")
            
            # Use compressed nodes for assessment
            return await original_assess(query, compressed_nodes, use_finetuned, relevance_threshold)
        else:
            # Single node or empty, skip compression
            return await original_assess(query, nodes, use_finetuned, relevance_threshold)
    
    # Replace method
    workflow_instance.assess_relevance = assess_with_compression
    workflow_instance.compact_integration = compact  # Store reference
    
    print("✓ CompAct compression added to workflow")
    return workflow_instance


def add_compact_to_workflow_no_rear(workflow_instance, verbose: bool = False, use_gguf: bool = False, model_name: str = None, api_base: str = None):
    """
    Add CompAct compression to an existing workflow instance.
    
    Args:
        workflow_instance: Instance of IntegratedREARWorkflow or similar
        verbose: Enable verbose output
        
    Returns:
        Modified workflow instance with compression capability
    """
    # Initialize CompAct integration
    #compact = CompActIntegration(verbose=verbose, use_gguf=use_gguf)
    compact = CompActIntegration(
        model_path=model_name if model_name else ("cwyoon99_-_compact-7b" if use_gguf else "mlx-community/Mistral-7B-Instruct-v0.2-4bit"),
        use_gguf=use_gguf,
        api_base=api_base if api_base else "http://127.0.0.1:1234/v1",
        verbose=verbose
    )

    # Store original synthesize_response method
    original_synthesize = workflow_instance.synthesize_response

    # Create wrapper that adds compression
    async def synthesize_with_compression(query, nodes, use_finetuned=True, relevance_threshold=0.5):
        """Modified synthesize_response that includes compression"""

        # First compress the nodes
        if nodes and len(nodes) > 1:  # Only compress if multiple nodes
            print(f"\n▶ Step 2.5: COMPACT COMPRESSION")
            compressed_nodes, metrics = compact.compress_nodes(query, nodes)
            
            if verbose:
                print(f"  ✓ Compression complete:")
                print(f"    - Rate: {metrics['compression_rate']:.1f}x")
                print(f"    - Status: {metrics['status']}")
                print(f"    - Tokens: {metrics['original_tokens']} → {metrics['compressed_tokens']}")
            
            # Use compressed nodes for assessment
            return await original_synthesize(query, compressed_nodes)
        else:
            # Single node or empty, skip compression
            return await original_synthesize(query, nodes)
    
    # Replace method
    workflow_instance.synthesize_response = synthesize_with_compression
    workflow_instance.compact_integration = compact  # Store reference
    
    print("✓ CompAct compression added to workflow")
    return workflow_instance

def create_compressed_context(
    query: str,
    retrieved_chunks: List[Dict],
    model_path: str = "mlx-community/Mistral-7B-Instruct-v0.2-4bit",
    verbose: bool = False
) -> Tuple[str, Dict]:
    """
    Standalone function to compress retrieved chunks.
    
    Args:
        query: User query
        retrieved_chunks: List of retrieved chunks (dicts with 'text' or 'content' key)
        model_path: Compression model path
        verbose: Enable verbose output
        
    Returns:
        Tuple of (compressed_text, metrics)
    """
    compact = CompActIntegration(
        model_path=model_path,
        verbose=verbose
    )
    
    # Extract text from chunks
    text_chunks = []
    for chunk in retrieved_chunks:
        if isinstance(chunk, dict):
            text = chunk.get('text') or chunk.get('content') or str(chunk)
        else:
            text = str(chunk)
        text_chunks.append(text)
    
    return compact.compress_text_chunks(query, text_chunks)


# Example usage functions
def example_modify_existing_workflow():
    """Example of modifying existing workflow"""
    import asyncio
    from claude.integrated_rear_workflow import IntegratedREARWorkflow
    
    async def run_example():
        # Create standard workflow
        workflow = IntegratedREARWorkflow(use_ollama=True)
        
        # Add CompAct compression
        workflow = add_compact_to_workflow(workflow, verbose=True)
        
        # Now run normally - compression happens automatically
        index = await workflow.ingest_documents(dirname="../data")
        result = await workflow.run(
            query="What is Project Ares?",
            index=index
        )
        
        return result
    
    return asyncio.run(run_example())


def example_standalone_compression():
    """Example of standalone compression"""
    
    # Example retrieved chunks
    chunks = [
        {"text": "Project Ares is a Mars exploration program starting in 2028."},
        {"text": "The mission aims to establish permanent human presence on Mars."},
        {"text": "Key technologies include MOXIE for oxygen and ISRU for resources."},
        {"text": "Total budget is $1.2 trillion over 20 years."}
    ]
    
    # Compress chunks
    compressed_text, metrics = create_compressed_context(
        query="What is Project Ares?",
        retrieved_chunks=chunks,
        verbose=True
    )
    
    print(f"\nCompressed text: {compressed_text}")
    print(f"Compression rate: {metrics['compression_rate']:.1f}x")
    
    return compressed_text, metrics


if __name__ == "__main__":
    print("CompAct Integration Module Examples")
    print("="*50)
    
    print("\n1. Standalone Compression Example:")
    example_standalone_compression()
    
    print("\n2. Workflow Integration Example:")
    print("Run: example_modify_existing_workflow()")
    print("(Requires vector store to be populated)")