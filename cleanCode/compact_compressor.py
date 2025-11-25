"""
CompAct-style context compression using MLX for MacOS
Implements active compression with early termination for RAG systems
"""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load, generate
from typing import List, Dict, Tuple, Optional
import json
import re
from dataclasses import dataclass
from enum import Enum
from mlx_lm.sample_utils import make_sampler
from llama_index.llms.lmstudio import LMStudio


class CompletionStatus(Enum):
    INCOMPLETE = "INCOMPLETE"
    COMPLETE = "COMPLETE"


@dataclass
class CompressionIteration:
    """Represents a single iteration of compression"""
    documents: List[str]
    summary: str
    evaluation: str
    status: CompletionStatus
    prompt_tokens: int
    summary_tokens: int


class CompActCompressor:
    """
    Active context compressor using MLX framework
    Implements the CompAct methodology for iterative document compression
    """
    
    def __init__(
        self,
        model_path: str = "mlx-community/Mistral-7B-Instruct-v0.2-4bit",
        max_summary_tokens: int = 200,
        segment_size: int = 5,
        max_iterations: int = 6,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        """
        Initialize the CompAct compressor
        
        Args:
            model_path: Path to MLX model
            max_summary_tokens: Maximum tokens in each summary
            segment_size: Number of documents per segment
            max_iterations: Maximum compression iterations
            temperature: Generation temperature
            top_p: Nucleus sampling parameter
        """
        self.model_path = model_path
        self.max_summary_tokens = max_summary_tokens
        self.segment_size = segment_size
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.top_p = top_p
        
        # Load model and tokenizer
        #self.model, self.tokenizer = load(model_path)
        self.llm = LMStudio(model_name=model_path)
        
    def create_prompt(
        self,
        question: str,
        documents: List[str],
        iteration_idx: int,
        prev_summary: str = "",
        prev_eval: str = ""
    ) -> str:
        """
        Create prompt for compression iteration
        
        Args:
            question: The question to answer
            documents: List of document texts
            iteration_idx: Current iteration index
            prev_summary: Previous iteration's summary
            prev_eval: Previous iteration's evaluation
            
        Returns:
            Formatted prompt string
        """
        document_input = "\n\n".join(documents)
        
        if iteration_idx == 0:
            instruction = (
                "1. Generate a summary of source documents to answer the question. "
                "Ensure the summary is under 200 words and does not include any pronouns. "
                "DO NOT make assumptions or attempt to answer the question; your job is to summarize only.\n\n"
                "2. Evaluate the summary based solely on the information of it, without any additional background context: "
                "if it lacks sufficient details to answer the question, print '[INCOMPLETE]'. "
                "If it provides all necessary details, print '[COMPLETE]'. "
                "You should provide the reason of evaluation."
            )
            
            prompt = f"{instruction}\n\nQuestion: {question}\n\nSource documents:\n{document_input}\n\nSummary:"
        else:
            instruction = (
                "1. Generate a summary of the previous summary and the source documents to answer the question "
                "based on the evaluation of the previous summary. The evaluation indicates the missing information "
                "needed to answer the question. Ensure the summary is under 200 words and does not include any pronouns. "
                "DO NOT make assumptions or attempt to answer the question; your job is to summarize only.\n\n"
                "2. Evaluate the summary based solely on the information of it, without any additional background context: "
                "if it lacks sufficient details to answer the question, print '[INCOMPLETE]'. "
                "If it provides all necessary details, print '[COMPLETE]'. "
                "You should provide the reason of evaluation."
            )
            
            # Clean evaluation for prompt
            prev_eval_clean = prev_eval.replace('[INCOMPLETE]', '').replace('[COMPLETE]', '').strip()
            
            prompt = (
                f"{instruction}\n\n"
                f"Question: {question}\n\n"
                f"Previous summary: {prev_summary}\n\n"
                f"Evaluation of previous summary: {prev_eval_clean}\n\n"
                f"Source documents:\n{document_input}\n\n"
                f"Summary:"
            )
        """ # Apply chat template if using instruction-tuned model                                                                                                               │ │
│ │   131 -          messages = [{"role": "user", "content": prompt}]                                                                                                                     │ │
│ │   132 -                                                                                                                                                                               │ │
│ │   133 -          if hasattr(self.tokenizer, 'apply_chat_template'):                                                                                                                   │ │
│ │   134 -              formatted_prompt = self.tokenizer.apply_chat_template(                                                                                                           │ │
│ │   135 -                  messages,                                                                                                                                                    │ │
│ │   136 -                  tokenize=False,                                                                                                                                              │ │
│ │   137 -                  add_generation_prompt=True                                                                                                                                   │ │
│ │   138 -              )                                                                                                                                                                │ │
│ │   139 -          else:                                                                                                                                                                │ │
│ │   140 -              formatted_prompt = prompt                                                                                                                                        │ │
│ │   141 -                                                                                                                                                                               │ │
│ │   142 -          return formatted_prompt  """
        # Since we're using LMStudio, we don't have tokenizer access
        # Just return the prompt as-is
        return prompt
    
    def parse_output(self, text: str) -> Tuple[str, str, CompletionStatus]:
        """
        Parse model output to extract summary and evaluation
        
        Args:
            text: Generated text from model
            
        Returns:
            Tuple of (summary, evaluation, status)
        """
        # Patterns for parsing
        summary_pattern_with_prefix = r'(Summary:)(.*?)(?=Evaluation:|$)'
        summary_pattern_without_prefix = r'(^.*?)(?=Evaluation:|$)'
        evaluation_pattern = r'(Evaluation:)(.*?)(?=Summary:|$)'
        
        # Extract summary
        summary_match_with_prefix = re.search(summary_pattern_with_prefix, text, re.DOTALL)
        summary_match_without_prefix = re.search(summary_pattern_without_prefix, text, re.DOTALL)
        
        if summary_match_with_prefix:
            summary = summary_match_with_prefix.group(2).strip()
        elif summary_match_without_prefix:
            summary = summary_match_without_prefix.group(1).strip()
        else:
            summary = text.strip()  # Fallback to entire text
        
        # Extract evaluation
        evaluation_match = re.search(evaluation_pattern, text, re.DOTALL)
        if evaluation_match:
            evaluation = evaluation_match.group(2).strip()
        else:
            evaluation = ""
        
        # Clean up
        summary = summary.replace("\n\n", " ").strip()
        evaluation = evaluation.replace("\n\n", " ").strip()
        
        # Determine completion status
        if "[COMPLETE]" in evaluation:
            status = CompletionStatus.COMPLETE
        else:
            status = CompletionStatus.INCOMPLETE
            
        return summary, evaluation, status
    
    def compress_documents(
        self,
        question: str,
        documents: List[Dict[str, str]],
        verbose: bool = False
    ) -> Dict:
        """
        Compress documents using active compression strategy
        
        Args:
            question: Question to answer
            documents: List of document dicts with 'title' and 'text' keys
            verbose: Whether to print progress
            
        Returns:
            Dictionary containing compression results
        """
        iterations = []
        prev_summary = ""
        prev_eval = ""
        
        # Process documents in segments
        for iter_idx in range(min(self.max_iterations, len(documents) // self.segment_size + 1)):
            start_idx = iter_idx * self.segment_size
            end_idx = min(start_idx + self.segment_size, len(documents))
            
            if start_idx >= len(documents):
                break
                
            # Get current segment
            segment = documents[start_idx:end_idx]
            segment_texts = [f"{doc.get('title', '')} {doc.get('text', '')}" for doc in segment]
            
            if verbose:
                print(f"\nIteration {iter_idx + 1}: Processing documents {start_idx+1}-{end_idx}")
            
            # Create prompt
            prompt = self.create_prompt(
                question=question,
                documents=segment_texts,
                iteration_idx=iter_idx,
                prev_summary=prev_summary,
                prev_eval=prev_eval
            )
            
            # Generate compression
            # prompt_tokens = len(self.tokenizer.encode(prompt))  # Original tokenizer version
            prompt_tokens = len(prompt.split()) * 4 // 3  # Approximate token count without tokenizer
            # sampler = make_sampler(temp=self.temperature, top_p=self.top_p)  # Not needed for LMStudio
            
            """ response = generate(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt,
                max_tokens=300,  # Allow room for summary + evaluation
                sampler=sampler,
            ) """

            # response = self.llm.complete(prompt, sampler=sampler)  # Original with sampler
            response = self.llm.complete(prompt)  # LMStudio version without sampler

            # Parse output
            summary, evaluation, status = self.parse_output(response.text)
            # summary_tokens = len(self.tokenizer.encode(summary))  # Original tokenizer version
            # summary_tokens = len(self.llm.encode(summary))  # Attempted LMStudio version
            summary_tokens = len(summary.split()) * 4 // 3  # Approximate token count
            
            # Store iteration results
            iteration_result = CompressionIteration(
                documents=segment_texts,
                summary=summary,
                evaluation=evaluation,
                status=status,
                prompt_tokens=prompt_tokens,
                summary_tokens=summary_tokens
            )
            iterations.append(iteration_result)
            
            if verbose:
                print(f"Status: {status.value}")
                print(f"Summary tokens: {summary_tokens}")
            
            # Update for next iteration
            prev_summary = summary
            prev_eval = evaluation
            
            # Check for early termination
            if status == CompletionStatus.COMPLETE:
                if verbose:
                    print("\nCompression complete - sufficient information captured")
                break
        
        # Calculate compression metrics
        # total_doc_tokens = sum(
        #     len(self.tokenizer.encode(f"{doc.get('title', '')} {doc.get('text', '')}"))
        #     for doc in documents[:end_idx]
        # )  # Original tokenizer version
        total_doc_tokens = sum(
            len(f"{doc.get('title', '')} {doc.get('text', '')}".split()) * 4 // 3
            for doc in documents[:end_idx]
        )  # Approximate token count
        # final_summary_tokens = len(self.tokenizer.encode(prev_summary))  # Original
        final_summary_tokens = len(prev_summary.split()) * 4 // 3  # Approximate
        compression_rate = total_doc_tokens / max(final_summary_tokens, 1)
        
        return {
            "question": question,
            "final_summary": prev_summary,
            "final_evaluation": prev_eval,
            "status": iterations[-1].status.value if iterations else "INCOMPLETE",
            "iterations": [
                {
                    "summary": it.summary,
                    "evaluation": it.evaluation,
                    "status": it.status.value,
                    "prompt_tokens": it.prompt_tokens,
                    "summary_tokens": it.summary_tokens
                }
                for it in iterations
            ],
            "num_iterations": len(iterations),
            "total_documents_processed": end_idx,
            "compression_rate": compression_rate,
            "total_doc_tokens": total_doc_tokens,
            "final_summary_tokens": final_summary_tokens
        }
    
    def batch_compress(
        self,
        questions_documents: List[Tuple[str, List[Dict]]],
        verbose: bool = False
    ) -> List[Dict]:
        """
        Compress multiple question-document pairs
        
        Args:
            questions_documents: List of (question, documents) tuples
            verbose: Whether to print progress
            
        Returns:
            List of compression results
        """
        results = []
        
        for i, (question, documents) in enumerate(questions_documents):
            if verbose:
                print(f"\n{'='*50}")
                print(f"Processing question {i+1}/{len(questions_documents)}")
                print(f"Question: {question[:100]}...")
                
            result = self.compress_documents(question, documents, verbose=verbose)
            results.append(result)
            
        return results
