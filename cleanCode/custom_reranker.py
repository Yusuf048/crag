"""
Custom Reranker with Context Length Management
==============================================

This module provides a custom reranker that handles context length limitations
by implementing chunking strategies and fallback mechanisms.
"""

from typing import List, Optional, Any
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.llms import LLM
from pydantic import Field
import asyncio


class ContextAwareReranker(BaseNodePostprocessor):
    """
    A custom reranker that manages context length limitations.
    """
    
    # Declare Pydantic fields
    llm: LLM = Field(description="The language model to use for reranking")
    top_n: int = Field(default=3, description="Number of top documents to return")
    max_chunk_length: int = Field(default=500, description="Maximum length of each chunk")
    use_simple_prompt: bool = Field(default=False, description="Use simplified prompts")
    verbose: bool = Field(default=True, description="Print detailed progress")
    
    def __init__(
        self,
        llm: LLM,
        top_n: int = 3,
        max_chunk_length: int = 500,
        use_simple_prompt: bool = False,
        verbose: bool = True,
        **kwargs
    ):
        """
        Initialize the context-aware reranker.
        
        Args:
            llm: The language model to use for reranking
            top_n: Number of top documents to return
            max_chunk_length: Maximum length of each chunk to include in prompt
            use_simple_prompt: Use simplified prompts to save tokens
            verbose: Print detailed progress
        """
        super().__init__(
            llm=llm,
            top_n=top_n,
            max_chunk_length=max_chunk_length,
            use_simple_prompt=use_simple_prompt,
            verbose=verbose,
            **kwargs
        )
    
    def _truncate_text(self, text: str, max_length: int) -> str:
        """Truncate text to maximum length while preserving whole words."""
        if len(text) <= max_length:
            return text
        
        truncated = text[:max_length]
        # Try to end at a word boundary
        last_space = truncated.rfind(' ')
        if last_space > max_length * 0.8:  # Only if we're not losing too much
            truncated = truncated[:last_space]
        
        return truncated + "..."
    
    def _create_ranking_prompt(self, query: str, nodes: List[NodeWithScore]) -> str:
        """Create a prompt for ranking that respects context limits."""
        
        if self.use_simple_prompt:
            # Simplified prompt to save tokens
            prompt = f"Query: {query}\n\nRank these texts by relevance (1=most relevant):\n\n"
            
            for i, node in enumerate(nodes):
                content = self._truncate_text(node.get_content(), self.max_chunk_length)
                prompt += f"{i+1}. {content}\n\n"
            
            prompt += "Output only the numbers in order of relevance, separated by commas. Example: 3,1,2"
        else:
            # Standard prompt with more instructions
            prompt = f"""Given the query: "{query}"

Rank the following text passages by relevance to the query.
Consider semantic relevance, information content, and direct answers.

Passages:
"""
            for i, node in enumerate(nodes):
                content = self._truncate_text(node.get_content(), self.max_chunk_length)
                prompt += f"\n[{i+1}] {content}\n"
            
            prompt += "\nProvide ranking as comma-separated numbers (most to least relevant): "
        
        return prompt
    
    def _parse_ranking_response(self, response: str, num_nodes: int) -> List[int]:
        """Parse the ranking response from the LLM."""
        try:
            # Extract numbers from response
            import re
            numbers = re.findall(r'\d+', response)
            
            # Convert to integers and validate
            ranking = []
            seen = set()
            
            for num_str in numbers:
                num = int(num_str)
                if 1 <= num <= num_nodes and num not in seen:
                    ranking.append(num - 1)  # Convert to 0-indexed
                    seen.add(num)
            
            # Fill in any missing indices at the end
            for i in range(num_nodes):
                if i not in seen:
                    ranking.append(i)
            
            return ranking[:num_nodes]
            
        except Exception as e:
            if self.verbose:
                print(f"  ⚠ Error parsing ranking: {e}")
                print(f"  Using original order")
            # Return original order as fallback
            return list(range(num_nodes))
    
    async def _rerank_with_fallback(self, query: str, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """Rerank with fallback strategies for context length issues."""
        
        # Strategy 1: Try with truncated chunks
        try:
            prompt = self._create_ranking_prompt(query, nodes)
            
            if self.verbose:
                prompt_tokens = len(prompt.split())  # Rough estimate
                print(f"  Prompt size: ~{prompt_tokens} tokens")
            
            response = await self.llm.acomplete(prompt)
            ranking = self._parse_ranking_response(response.text, len(nodes))
            
            # Reorder nodes based on ranking
            reranked = [nodes[i] for i in ranking]
            
            # Update scores based on new ranking
            for i, node in enumerate(reranked):
                node.score = 1.0 - (i * 0.1)  # Descending scores
            
            return reranked[:self.top_n]
            
        except Exception as e:
            if "context length" in str(e).lower() or "400" in str(e):
                if self.verbose:
                    print(f"  ⚠ Context length exceeded, using fallback strategy")
                
                # Strategy 2: Rank nodes individually
                return await self._individual_ranking_fallback(query, nodes)
            else:
                raise e
    
    async def _individual_ranking_fallback(self, query: str, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """Fallback strategy: Score each node individually."""
        
        if self.verbose:
            print(f"  Using individual scoring fallback")
        
        scored_nodes = []
        
        for i, node in enumerate(nodes):
            # Create a simple relevance scoring prompt
            content = self._truncate_text(node.get_content(), self.max_chunk_length)
            prompt = f"""Rate the relevance of this text to the query on a scale of 0-10.
Query: "{query}"
Text: "{content}"
Output only a number 0-10:"""
            
            try:
                response = await self.llm.acomplete(prompt)
                # Extract score
                import re
                scores = re.findall(r'\d+', response.text)
                if scores:
                    score = min(int(scores[0]), 10) / 10.0
                else:
                    score = node.score  # Keep original score
                
                node.score = score
                scored_nodes.append(node)
                
                if self.verbose:
                    print(f"    Node {i+1}: Score = {score:.2f}")
                    
            except Exception as e:
                if self.verbose:
                    print(f"    Node {i+1}: Error scoring, keeping original")
                scored_nodes.append(node)
        
        # Sort by score and return top N
        scored_nodes.sort(key=lambda x: x.score, reverse=True)
        return scored_nodes[:self.top_n]
    
    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        """Synchronous wrapper for async reranking."""
        if not nodes:
            return []
        
        query_str = query_bundle.query_str if query_bundle else ""
        
        # Check if an event loop is already running
        try:
            loop = asyncio.get_running_loop()
            # If we're in an async context, create a task
            import concurrent.futures
            import threading
            
            # Run in a separate thread to avoid blocking
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self._run_async_rerank, query_str, nodes)
                return future.result()
        except RuntimeError:
            # No event loop running, create one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(
                    self._rerank_with_fallback(query_str, nodes)
                )
            finally:
                loop.close()
    
    def _run_async_rerank(self, query_str: str, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """Helper to run async rerank in a new event loop."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(
                self._rerank_with_fallback(query_str, nodes)
            )
        finally:
            loop.close()


class SimpleScoreReranker(BaseNodePostprocessor):
    """
    A simple reranker that uses pairwise comparison to avoid context issues.
    """
    
    # Declare Pydantic fields
    llm: LLM = Field(description="The language model to use")
    top_n: int = Field(default=3, description="Number of top documents to return")
    verbose: bool = Field(default=True, description="Print detailed progress")
    
    def __init__(
        self,
        llm: LLM,
        top_n: int = 3,
        verbose: bool = True,
        **kwargs
    ):
        """
        Initialize the simple score reranker.
        
        Args:
            llm: The language model to use
            top_n: Number of top documents to return
            verbose: Print detailed progress
        """
        super().__init__(
            llm=llm,
            top_n=top_n,
            verbose=verbose,
            **kwargs
        )
    
    async def _score_node(self, query: str, node: NodeWithScore) -> float:
        """Score a single node's relevance to the query."""
        # Truncate content to avoid context issues
        content = node.get_content()[:500]
        
        prompt = f"""On a scale of 0-10, how relevant is this text to the query?
Query: "{query}"
Text: "{content}"
Reply with just a number 0-10:"""
        
        try:
            response = await self.llm.acomplete(prompt)
            # Extract number from response
            import re
            numbers = re.findall(r'\d+', response.text)
            if numbers:
                return min(int(numbers[0]), 10) / 10.0
            return 0.5  # Default middle score
        except Exception as e:
            if self.verbose:
                print(f"  Error scoring node: {e}")
            return node.score  # Keep original score
    
    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        """Score and rerank nodes."""
        if not nodes or not query_bundle:
            return nodes[:self.top_n]
        
        query_str = query_bundle.query_str
        
        if self.verbose:
            print(f"  Scoring {len(nodes)} nodes individually...")
        
        # Check if an event loop is already running
        try:
            loop = asyncio.get_running_loop()
            # If we're in an async context, run in a separate thread
            import concurrent.futures
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self._run_scoring, query_str, nodes)
                scores = future.result()
        except RuntimeError:
            # No event loop running, create one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                scores = loop.run_until_complete(
                    asyncio.gather(*[
                        self._score_node(query_str, node) 
                        for node in nodes
                    ])
                )
            finally:
                loop.close()
        
        # Update node scores
        for node, score in zip(nodes, scores):
            node.score = score
        
        # Sort by score and return top N
        nodes.sort(key=lambda x: x.score, reverse=True)
        
        if self.verbose:
            for i, node in enumerate(nodes[:self.top_n]):
                print(f"    Top {i+1}: Score = {node.score:.2f}")
        
        return nodes[:self.top_n]
    
    def _run_scoring(self, query_str: str, nodes: List[NodeWithScore]) -> List[float]:
        """Helper to run async scoring in a new event loop."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(
                asyncio.gather(*[
                    self._score_node(query_str, node) 
                    for node in nodes
                ])
            )
        finally:
            loop.close()


def create_safe_reranker(
    llm: LLM,
    top_n: int = 3,
    strategy: str = "context_aware",
    verbose: bool = True
) -> BaseNodePostprocessor:
    """
    Factory function to create a safe reranker based on strategy.
    
    Args:
        llm: The language model to use
        top_n: Number of top documents to return
        strategy: Reranking strategy ('context_aware', 'simple_score', 'none')
        verbose: Print detailed progress
        
    Returns:
        A reranker instance
    """
    if strategy == "context_aware":
        return ContextAwareReranker(
            llm=llm,
            top_n=top_n,
            max_chunk_length=400,
            use_simple_prompt=True,
            verbose=verbose
        )
    elif strategy == "simple_score":
        return SimpleScoreReranker(
            llm=llm,
            top_n=top_n,
            verbose=verbose
        )
    elif strategy == "none":
        # No reranking, just return top N by original score
        class NoOpReranker(BaseNodePostprocessor):
            top_n: int = Field(default=3, description="Number of top docs to return")
            
            def __init__(self, top_n: int = 3, **kwargs):
                super().__init__(top_n=top_n, **kwargs)
            
            def _postprocess_nodes(self, nodes, query_bundle=None):
                return nodes[:self.top_n]
        return NoOpReranker(top_n=top_n)
    else:
        raise ValueError(f"Unknown reranking strategy: {strategy}")