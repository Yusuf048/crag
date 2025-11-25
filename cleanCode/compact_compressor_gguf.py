"""
CompAct-style context compression for GGUF models via LM Studio
Handles the specific prompt format requirements for CompAct models
"""

import requests
import json
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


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


class CompActCompressorGGUF:
    """
    CompAct compressor for GGUF models via LM Studio API
    Uses direct prompt format without chat templates
    """
    
    def __init__(
        self,
        api_base: str = "http://127.0.0.1:1234/v1",
        model_name: str = "cwyoon99_-_compact-7b",
        max_summary_tokens: int = 200,
        segment_size: int = 5,
        max_iterations: int = 6,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        """
        Initialize the CompAct compressor for GGUF models
        
        Args:
            api_base: LM Studio API endpoint
            model_name: Model name in LM Studio
            max_summary_tokens: Maximum tokens in each summary
            segment_size: Number of documents per segment
            max_iterations: Maximum compression iterations
            temperature: Generation temperature
            top_p: Nucleus sampling parameter
        """
        self.api_base = api_base
        self.model_name = model_name
        self.max_summary_tokens = max_summary_tokens
        self.segment_size = segment_size
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.top_p = top_p
        
        # Test connection
        try:
            response = requests.get(f"{api_base}/models")
            if response.status_code == 200:
                print(f"✓ Connected to LM Studio at {api_base}")
                models = response.json()
                print(f"  Available models: {[m['id'] for m in models['data']]}")
            else:
                print(f"⚠ LM Studio connection test failed: {response.status_code}")
        except Exception as e:
            print(f"⚠ Could not connect to LM Studio: {e}")
    
    def create_prompt(
        self,
        question: str,
        documents: List[str],
        iteration_idx: int,
        prev_summary: str = "",
        prev_eval: str = ""
    ) -> str:
        """
        Create prompt for compression iteration - GGUF format without chat template
        """
        document_input = "\n\n".join(documents)
        
        if iteration_idx == 0:
            # First iteration prompt
            prompt = f"""### Instruction:
1. Generate a summary of source documents to answer the question. Ensure the summary is under 200 words and does not include any pronouns. DO NOT make assumptions or attempt to answer the question; your job is to summarize only.

2. Evaluate the summary based solely on the information of it, without any additional background context: if it lacks sufficient details to answer the question, print '[INCOMPLETE]'. If it provides all necessary details, print '[COMPLETE]'. You should provide the reason of evaluation.

### Input:
Question: {question}

Source documents:
{document_input}

### Response:
Summary:"""
        else:
            # Subsequent iteration prompt
            prev_eval_clean = prev_eval.replace('[INCOMPLETE]', '').replace('[COMPLETE]', '').strip()
            
            prompt = f"""### Instruction:
1. Generate a summary of the previous summary and the source documents to answer the question based on the evaluation of the previous summary. The evaluation indicates the missing information needed to answer the question. Ensure the summary is under 200 words and does not include any pronouns. DO NOT make assumptions or attempt to answer the question; your job is to summarize only.

2. Evaluate the summary based solely on the information of it, without any additional background context: if it lacks sufficient details to answer the question, print '[INCOMPLETE]'. If it provides all necessary details, print '[COMPLETE]'. You should provide the reason of evaluation.

### Input:
Question: {question}

Previous summary: {prev_summary}

Evaluation of previous summary: {prev_eval_clean}

Source documents:
{document_input}

### Response:
Summary:"""
        
        return prompt
    
    def generate_completion(self, prompt: str, max_tokens: int = 300) -> str:
        """
        Generate completion using LM Studio API
        """
        headers = {
            "Content-Type": "application/json"
        }
        
        # Use completions endpoint instead of chat endpoint
        data = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": False
        }
        
        try:
            # Try completions endpoint first (for GGUF models)
            response = requests.post(
                f"{self.api_base}/completions",
                headers=headers,
                json=data
            )
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['text']
            else:
                # Fallback to chat completions with simple format
                print(f"Completions endpoint failed, trying chat endpoint...")
                
                # For chat endpoint, wrap in simple message format
                chat_data = {
                    "messages": [
                        {"role": "system", "content": "You are a document compression assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    "max_tokens": max_tokens,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "stream": False
                }
                
                response = requests.post(
                    f"{self.api_base}/chat/completions",
                    headers=headers,
                    json=chat_data
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result['choices'][0]['message']['content']
                else:
                    print(f"Error: {response.status_code} - {response.text}")
                    return ""
                    
        except Exception as e:
            print(f"Generation error: {e}")
            return ""
    
    def parse_output(self, text: str) -> Tuple[str, str, CompletionStatus]:
        """
        Parse model output to extract summary and evaluation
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
            summary = text.strip()
        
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
            
            # Count prompt tokens (approximate)
            prompt_tokens = len(prompt.split())
            
            # Generate compression
            response = self.generate_completion(prompt, max_tokens=300)
            
            # Parse output
            summary, evaluation, status = self.parse_output(response)
            summary_tokens = len(summary.split())
            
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
        total_doc_tokens = sum(
            len(f"{doc.get('title', '')} {doc.get('text', '')}".split())
            for doc in documents[:end_idx]
        )
        final_summary_tokens = len(prev_summary.split())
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


# Convenience function to use with existing workflow
def create_gguf_compressor(
    api_base: str = "http://localhost:1234/v1",
    model_name: str = "RichardErkhov/cwyoon99_-_CompAct-7b-gguf"
) -> CompActCompressorGGUF:
    """
    Create a GGUF compressor instance for use with existing workflows
    """
    return CompActCompressorGGUF(
        api_base=api_base,
        model_name=model_name
    )


if __name__ == "__main__":
    # Test the GGUF compressor
    print("Testing CompAct GGUF Compressor")
    print("="*50)
    
    compressor = CompActCompressorGGUF()
    
    # Test documents
    documents = [
        {
            "title": "Mars Mission",
            "text": "Project Ares is a comprehensive Mars exploration program starting in 2028."
        },
        {
            "title": "Technology",
            "text": "Key technologies include MOXIE for oxygen production and ISRU for resources."
        },
        {
            "title": "Budget",
            "text": "Total budget is $1.2 trillion over 20 years."
        }
    ]
    
    result = compressor.compress_documents(
        question="What are the key aspects of Project Ares?",
        documents=documents,
        verbose=True
    )
    
    print(f"\nFinal Summary: {result['final_summary']}")
    print(f"Compression Rate: {result['compression_rate']:.1f}x")
    print(f"Status: {result['status']}")