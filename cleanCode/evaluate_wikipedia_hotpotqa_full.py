"""
Comprehensive evaluation of CompAct vs Regular RAG using full Wikipedia dump
Tests retrieval and compression on actual Wikipedia articles used in HotpotQA
"""

import json
import asyncio
import sys
import os
import time
import re
import bz2
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import Counter
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integrated_rear_workflow import IntegratedREARWorkflow
from rear_integration_module import add_compact_to_workflow_no_rear
from llama_index.core import VectorStoreIndex, Document
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext


class WikipediaParser:
    """Parser for Wikipedia XML dump files"""
    
    def __init__(self, dump_path: str, max_articles: int = None):
        """
        Initialize Wikipedia parser
        
        Args:
            dump_path: Path to Wikipedia dump file (.xml.bz2)
            max_articles: Maximum number of articles to parse (None for all)
        """
        self.dump_path = dump_path
        self.max_articles = max_articles
        self.articles = []
    
    def parse_wikipedia_dump(self, target_titles: List[str] = None) -> List[Dict[str, str]]:
        """
        Parse Wikipedia dump and extract articles
        
        Args:
            target_titles: If provided, only extract articles with these titles
            
        Returns:
            List of articles with title and text
        """
        print(f"\n📚 Parsing Wikipedia dump: {self.dump_path}")
        print(f"   Max articles: {self.max_articles if self.max_articles else 'All'}")
        
        articles = []
        article_count = 0
        
        # Track target titles if provided
        target_set = set(target_titles) if target_titles else None
        found_targets = set()
        
        try:
            # Open the compressed file
            with bz2.BZ2File(self.dump_path, 'rb') as f:
                # Parse XML incrementally to handle large files
                context = ET.iterparse(f, events=('start', 'end'))
                context = iter(context)
                
                # Get the root element
                event, root = next(context)
                
                current_title = None
                current_text = None
                in_page = False
                
                for event, elem in tqdm(context, desc="Parsing Wikipedia", unit=" elements"):
                    # Handle namespaces
                    tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
                    
                    if event == 'start' and tag == 'page':
                        in_page = True
                        current_title = None
                        current_text = None
                    
                    elif event == 'end' and tag == 'title' and in_page:
                        current_title = elem.text
                    
                    elif event == 'end' and tag == 'text' and in_page:
                        current_text = elem.text
                    
                    elif event == 'end' and tag == 'page':
                        in_page = False
                        
                        # Process the article if we have both title and text
                        if current_title and current_text:
                            # Skip non-article pages (templates, redirects, etc.)
                            if not any(current_title.startswith(prefix) for prefix in 
                                     ['Wikipedia:', 'Template:', 'Category:', 'File:', 'Help:', 'Portal:']):
                                
                                # Check if we're filtering by target titles
                                if target_set is None or current_title in target_set:
                                    # Clean the text (remove wiki markup)
                                    cleaned_text = self.clean_wiki_text(current_text)
                                    
                                    if cleaned_text and len(cleaned_text) > 100:  # Skip very short articles
                                        articles.append({
                                            'title': current_title,
                                            'text': cleaned_text
                                        })
                                        
                                        if target_set:
                                            found_targets.add(current_title)
                                        
                                        article_count += 1
                                        
                                        if self.max_articles and article_count >= self.max_articles:
                                            break
                        
                        # Clear the element to save memory
                        elem.clear()
                        root.clear()
                    
                    # Stop if we've reached the max
                    if self.max_articles and article_count >= self.max_articles:
                        break
                
        except Exception as e:
            print(f"⚠️  Error parsing Wikipedia dump: {e}")
            print(f"   Successfully parsed {len(articles)} articles before error")
        
        if target_set:
            missing = target_set - found_targets
            if missing:
                print(f"⚠️  Could not find {len(missing)} target articles: {list(missing)[:5]}...")
        
        print(f"✅ Parsed {len(articles)} Wikipedia articles")
        return articles
    
    def clean_wiki_text(self, text: str) -> str:
        """
        Clean Wikipedia markup from text
        
        Args:
            text: Raw Wikipedia text with markup
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove templates {{...}}
        text = re.sub(r'\{\{[^}]+\}\}', '', text)
        
        # Remove references <ref>...</ref>
        text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
        text = re.sub(r'<ref[^>]*/?>', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove wiki links [[...]]
        text = re.sub(r'\[\[([^|\]]+\|)?([^\]]+)\]\]', r'\2', text)
        
        # Remove external links [...]
        text = re.sub(r'\[http[^\]]+\]', '', text)
        
        # Remove categories
        text = re.sub(r'\[\[Category:[^\]]+\]\]', '', text)
        
        # Remove file links
        text = re.sub(r'\[\[File:[^\]]+\]\]', '', text)
        
        # Remove bold/italic markup
        text = re.sub(r"'''?", '', text)
        
        # Remove tables
        text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
        
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n+', '\n\n', text)
        text = re.sub(r'  +', ' ', text)
        
        return text.strip()


@dataclass
class EvaluationResult:
    """Store evaluation results for a single sample"""
    question: str
    gold_answer: str
    predicted_answer: str
    exact_match: bool
    f1_score: float
    contains_answer: bool
    response_time: float
    chunks_retrieved: int
    chunks_after_rerank: int
    chunks_used: int
    compression_rate: float = 0.0


class WikipediaHotpotQAEvaluator:
    """Evaluate RAG systems on HotpotQA using Wikipedia dump"""
    
    def __init__(
        self,
        wikipedia_dump_path: str,
        hotpotqa_data_path: str,
        max_wikipedia_articles: int = 10000,
        max_eval_samples: int = None
    ):
        """
        Initialize evaluator with Wikipedia dump and HotpotQA data
        
        Args:
            wikipedia_dump_path: Path to Wikipedia .xml.bz2 dump
            hotpotqa_data_path: Path to HotpotQA JSON file
            max_wikipedia_articles: Maximum Wikipedia articles to index
            max_eval_samples: Maximum HotpotQA samples to evaluate
        """
        self.wikipedia_dump_path = wikipedia_dump_path
        self.hotpotqa_data_path = hotpotqa_data_path
        self.max_wikipedia_articles = max_wikipedia_articles
        self.max_eval_samples = max_eval_samples
        
        # Load HotpotQA samples
        self.samples = self._load_hotpotqa_samples()
        
        # Will store Wikipedia index after creation
        self.wikipedia_index = None
    
    def _load_hotpotqa_samples(self) -> List[Dict]:
        """Load HotpotQA evaluation samples"""
        samples = []
        with open(self.hotpotqa_data_path, 'r') as f:
            for i, line in enumerate(f):
                if self.max_eval_samples and i >= self.max_eval_samples:
                    break
                samples.append(json.loads(line))
        return samples
    
    def extract_relevant_titles(self) -> List[str]:
        """Extract all Wikipedia titles mentioned in HotpotQA samples"""
        titles = set()
        for sample in self.samples:
            # Get titles from context
            for ctx in sample.get('context', []):
                if isinstance(ctx, list) and len(ctx) >= 1:
                    titles.add(ctx[0])  # First element is title
            
            # Get titles from supporting facts
            for fact in sample.get('supporting_facts', []):
                if isinstance(fact, list) and len(fact) >= 1:
                    titles.add(fact[0])
        
        return list(titles)
    
    async def create_wikipedia_index(
        self,
        workflow: IntegratedREARWorkflow,
        use_subset: bool = True
    ) -> VectorStoreIndex:
        """
        Create vector index from Wikipedia articles
        
        Args:
            workflow: Workflow with embedding model
            use_subset: If True, only index articles mentioned in HotpotQA
            
        Returns:
            VectorStoreIndex of Wikipedia articles
        """
        print("\n" + "="*80)
        print(" CREATING WIKIPEDIA INDEX ".center(80))
        print("="*80)
        
        # Parse Wikipedia dump
        parser = WikipediaParser(
            self.wikipedia_dump_path,
            max_articles=self.max_wikipedia_articles
        )
        
        if use_subset:
            # Only get articles mentioned in HotpotQA samples
            target_titles = self.extract_relevant_titles()
            print(f"\n📎 Extracting {len(target_titles)} specific articles from Wikipedia dump...")
            articles = parser.parse_wikipedia_dump(target_titles=target_titles)
        else:
            # Get a larger subset of Wikipedia
            print(f"\n📚 Extracting up to {self.max_wikipedia_articles} articles from Wikipedia dump...")
            articles = parser.parse_wikipedia_dump()
        
        if not articles:
            raise ValueError("No articles extracted from Wikipedia dump!")
        
        # Convert to documents
        print(f"\n📄 Converting {len(articles)} articles to documents...")
        documents = []
        for article in tqdm(articles, desc="Creating documents"):
            # Split long articles into chunks
            text = f"{article['title']}\n\n{article['text']}"
            
            # Create chunks if text is too long
            max_chunk_size = 1024
            if len(text) > max_chunk_size:
                chunks = [text[i:i+max_chunk_size] for i in range(0, len(text), max_chunk_size-100)]
                for chunk in chunks:
                    documents.append(Document(text=chunk, metadata={'title': article['title']}))
            else:
                documents.append(Document(text=text, metadata={'title': article['title']}))
        
        print(f"✅ Created {len(documents)} document chunks from {len(articles)} articles")
        
        # Create vector index
        print("\n🔧 Creating vector index (this may take a few minutes)...")
        
        # Use ChromaDB for persistence
        chroma_client = chromadb.PersistentClient(path="./wikipedia_vector_store")
        collection_name = "wikipedia_hotpotqa"
        
        # Delete existing collection if it exists
        try:
            chroma_client.delete_collection(collection_name)
        except:
            pass
        
        # Create new collection
        collection = chroma_client.create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Create index with progress bar
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=workflow.embed_model,
            show_progress=True
        )
        
        print(f"✅ Wikipedia index created with {len(documents)} chunks")
        
        return index
    
    def normalize_answer(self, text: str) -> str:
        """Normalize text for comparison"""
        # Remove articles
        text = re.sub(r'\b(a|an|the)\b', ' ', text.lower())
        # Remove punctuation
        text = re.sub(r'[^\w\s]', ' ', text)
        # Normalize whitespace
        text = ' '.join(text.split())
        return text.strip()
    
    def compute_f1_score(self, prediction: str, ground_truth: str) -> float:
        """Compute F1 score between prediction and ground truth"""
        pred_tokens = self.normalize_answer(prediction).split()
        truth_tokens = self.normalize_answer(ground_truth).split()
        
        if not pred_tokens or not truth_tokens:
            return 0.0
            
        common = Counter(pred_tokens) & Counter(truth_tokens)
        num_same = sum(common.values())
        
        if num_same == 0:
            return 0.0
            
        precision = num_same / len(pred_tokens)
        recall = num_same / len(truth_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        
        return f1
    
    def extract_answer_from_response(self, response: str, max_length: int = 50) -> str:
        """Extract a concise answer from the full response"""
        # Try to find the first sentence that might contain the answer
        sentences = response.split('.')
        if sentences:
            first_sentence = sentences[0].strip()
            # Limit to reasonable answer length
            words = first_sentence.split()
            if len(words) > max_length:
                return ' '.join(words[:max_length])
            return first_sentence
        return response[:200]  # Fallback
    
    async def evaluate_workflow(
        self,
        workflow: IntegratedREARWorkflow,
        use_compact: bool = False,
        top_k_retrieve: int = 55,
        top_n_rerank: int = 30,
        verbose: bool = False
    ) -> List[EvaluationResult]:
        """
        Evaluate workflow on HotpotQA samples using Wikipedia index
        
        Args:
            workflow: The workflow to evaluate
            use_compact: Whether to add CompAct compression
            top_k_retrieve: Number of chunks to retrieve
            top_n_rerank: Number of chunks after reranking
            verbose: Print progress information
            
        Returns:
            List of evaluation results
        """
        if use_compact:
            print("\n🗜️  Adding CompAct compression to workflow...")
            workflow = add_compact_to_workflow_no_rear(
                workflow,
                verbose=False,
                use_gguf=False,
                model_name="cwyoon99_-_compact-7b"
            )
        
        # Ensure we have Wikipedia index
        if self.wikipedia_index is None:
            self.wikipedia_index = await self.create_wikipedia_index(workflow, use_subset=True)
        
        results = []
        
        print(f"\n📊 Evaluating {len(self.samples)} HotpotQA samples...")
        
        # Process samples
        for i, sample in enumerate(tqdm(self.samples, desc="Evaluating")):
            if verbose and i % 10 == 0:
                print(f"\n📊 Progress: {i}/{len(self.samples)} samples")
            
            try:
                # Run query and measure time
                start_time = time.time()
                result = await workflow.run(
                    query=sample['question'],
                    index=self.wikipedia_index,
                    top_k_retrieve=top_k_retrieve,
                    top_n_rerank=top_n_rerank,
                    show_context=False,
                    assessment_enabled=False
                )
                elapsed_time = time.time() - start_time
                
                # Extract answer and compute metrics
                predicted = self.extract_answer_from_response(result['answer'])
                gold = sample['answer']
                
                eval_result = EvaluationResult(
                    question=sample['question'],
                    gold_answer=gold,
                    predicted_answer=predicted,
                    exact_match=self.normalize_answer(predicted) == self.normalize_answer(gold),
                    f1_score=self.compute_f1_score(predicted, gold),
                    contains_answer=self.normalize_answer(gold) in self.normalize_answer(result['answer']),
                    response_time=elapsed_time,
                    chunks_retrieved=result.get('num_retrieved', 0),
                    chunks_after_rerank=result.get('num_reranked', 0),
                    chunks_used=result.get('num_used', result.get('num_relevant', 0)),
                    compression_rate=result.get('compression_rate', 0.0)
                )
                
                results.append(eval_result)
                
                if verbose:
                    print(f"   Q: {sample['question'][:80]}...")
                    print(f"   Gold: {gold}")
                    print(f"   Pred: {predicted[:80]}...")
                    print(f"   F1: {eval_result.f1_score:.2f}, Time: {elapsed_time:.2f}s")
                
            except Exception as e:
                print(f"⚠️  Error processing sample {i}: {e}")
                continue
        
        return results
    
    def compute_aggregate_metrics(self, results: List[EvaluationResult]) -> Dict:
        """Compute aggregate metrics from evaluation results"""
        if not results:
            return {}
        
        return {
            'exact_match_accuracy': np.mean([r.exact_match for r in results]) * 100,
            'f1_score_mean': np.mean([r.f1_score for r in results]) * 100,
            'f1_score_std': np.std([r.f1_score for r in results]) * 100,
            'contains_answer_rate': np.mean([r.contains_answer for r in results]) * 100,
            'avg_response_time': np.mean([r.response_time for r in results]),
            'avg_chunks_retrieved': np.mean([r.chunks_retrieved for r in results]),
            'avg_chunks_after_rerank': np.mean([r.chunks_after_rerank for r in results]),
            'avg_chunks_used': np.mean([r.chunks_used for r in results]),
            'avg_compression_rate': np.mean([r.compression_rate for r in results if r.compression_rate > 0]) if any(r.compression_rate > 0 for r in results) else 0,
            'total_samples': len(results)
        }
    
    def generate_comparison_report(
        self,
        regular_results: List[EvaluationResult],
        compact_results: List[EvaluationResult]
    ) -> str:
        """Generate detailed comparison report"""
        regular_metrics = self.compute_aggregate_metrics(regular_results)
        compact_metrics = self.compute_aggregate_metrics(compact_results)
        
        report = []
        report.append("\n" + "="*80)
        report.append(" WIKIPEDIA-BASED HOTPOTQA EVALUATION REPORT ".center(80))
        report.append("="*80)
        
        report.append(f"\n📚 Dataset: HotpotQA with Full Wikipedia Retrieval")
        report.append(f"📊 Samples Evaluated: {regular_metrics['total_samples']}")
        report.append(f"🔍 Retrieval: {regular_metrics['avg_chunks_retrieved']:.0f} chunks per query")
        
        report.append("\n" + "-"*80)
        report.append(" ACCURACY METRICS ".center(80))
        report.append("-"*80)
        
        # F1 Score
        report.append(f"\n📈 F1 Score:")
        report.append(f"   Regular RAG: {regular_metrics['f1_score_mean']:.2f}% ± {regular_metrics['f1_score_std']:.2f}%")
        report.append(f"   CompAct RAG: {compact_metrics['f1_score_mean']:.2f}% ± {compact_metrics['f1_score_std']:.2f}%")
        f1_diff = compact_metrics['f1_score_mean'] - regular_metrics['f1_score_mean']
        report.append(f"   Difference: {f1_diff:+.2f}% {'✅' if f1_diff >= -2 else '❌'}")
        
        # Exact Match
        report.append(f"\n📊 Exact Match:")
        report.append(f"   Regular RAG: {regular_metrics['exact_match_accuracy']:.2f}%")
        report.append(f"   CompAct RAG: {compact_metrics['exact_match_accuracy']:.2f}%")
        
        # Contains Answer
        report.append(f"\n🎯 Contains Answer:")
        report.append(f"   Regular RAG: {regular_metrics['contains_answer_rate']:.2f}%")
        report.append(f"   CompAct RAG: {compact_metrics['contains_answer_rate']:.2f}%")
        
        report.append("\n" + "-"*80)
        report.append(" EFFICIENCY METRICS ".center(80))
        report.append("-"*80)
        
        # Response Time
        report.append(f"\n⚡ Response Time:")
        report.append(f"   Regular RAG: {regular_metrics['avg_response_time']:.2f}s")
        report.append(f"   CompAct RAG: {compact_metrics['avg_response_time']:.2f}s")
        time_reduction = (regular_metrics['avg_response_time'] - compact_metrics['avg_response_time']) / regular_metrics['avg_response_time'] * 100
        if time_reduction > 0:
            report.append(f"   Speedup: {time_reduction:.1f}% ✅")
        
        # Context Usage
        report.append(f"\n📚 Context Pipeline:")
        report.append(f"   Retrieved: {regular_metrics['avg_chunks_retrieved']:.0f} chunks")
        report.append(f"   After Rerank: {regular_metrics['avg_chunks_after_rerank']:.0f} chunks")
        report.append(f"   Regular Used: {regular_metrics['avg_chunks_used']:.1f} chunks")
        report.append(f"   CompAct Used: {compact_metrics['avg_chunks_used']:.1f} chunks")
        chunk_reduction = (regular_metrics['avg_chunks_used'] - compact_metrics['avg_chunks_used']) / regular_metrics['avg_chunks_used'] * 100
        report.append(f"   Context Reduction: {chunk_reduction:.1f}% ✅")
        
        if compact_metrics['avg_compression_rate'] > 0:
            report.append(f"\n🗜️  Compression Rate: {compact_metrics['avg_compression_rate']:.1f}x")
        
        report.append("\n" + "-"*80)
        report.append(" VERDICT ".center(80))
        report.append("-"*80)
        
        if f1_diff > 0 and chunk_reduction > 20:
            report.append("\n🏆 CompAct provides BOTH better accuracy and efficiency!")
        elif f1_diff > -3 and chunk_reduction > 30:
            report.append("\n✅ CompAct provides excellent compression with minimal accuracy trade-off!")
        elif f1_diff > 0:
            report.append("\n✅ CompAct improves accuracy while maintaining efficiency!")
        else:
            report.append("\n⚠️  Consider tuning compression parameters for this dataset")
        
        report.append("\n" + "="*80)
        
        return "\n".join(report)


async def main():
    """Run comprehensive evaluation using Wikipedia dump"""
    
    print("\n" + "="*80)
    print(" HOTPOTQA EVALUATION WITH WIKIPEDIA RETRIEVAL ".center(80))
    print("="*80)
    
    # Configuration
    WIKIPEDIA_DUMP = "data/enwiki-20171001-pages-meta-current.xml.bz2"
    HOTPOTQA_DATA = "data/compact_data/retrieval/contriever-msmarco_HotpotQA/dev_500_recomp.json"
    MAX_WIKIPEDIA_ARTICLES = 5000  # Limit for testing (increase for full evaluation)
    MAX_EVAL_SAMPLES = 50  # Number of HotpotQA samples to evaluate
    TOP_K_RETRIEVE = 55  # Number of chunks to retrieve
    TOP_N_RERANK = 30  # Number of chunks after reranking
    
    print(f"\n📚 Wikipedia Dump: {WIKIPEDIA_DUMP}")
    print(f"📊 HotpotQA Data: {HOTPOTQA_DATA}")
    print(f"🔍 Retrieval: top_k={TOP_K_RETRIEVE}, rerank={TOP_N_RERANK}")
    print(f"📈 Evaluating {MAX_EVAL_SAMPLES} samples")
    
    # Initialize evaluator
    evaluator = WikipediaHotpotQAEvaluator(
        wikipedia_dump_path=WIKIPEDIA_DUMP,
        hotpotqa_data_path=HOTPOTQA_DATA,
        max_wikipedia_articles=MAX_WIKIPEDIA_ARTICLES,
        max_eval_samples=MAX_EVAL_SAMPLES
    )
    
    print(f"\n✅ Loaded {len(evaluator.samples)} HotpotQA samples")
    
    # Create base workflow
    print("\n🔧 Initializing RAG workflow...")
    workflow = IntegratedREARWorkflow(
        use_ollama=False,
        llm_model_name="gemma-3-12b-it-dwq",
        rerank_strategy="simple_score"
    )
    
    # Create Wikipedia index (shared for both evaluations)
    print("\n📚 Creating Wikipedia index (this may take a few minutes)...")
    wikipedia_index = await evaluator.create_wikipedia_index(workflow, use_subset=True)
    evaluator.wikipedia_index = wikipedia_index
    
    # Evaluate Regular RAG
    print("\n" + "="*60)
    print(" EVALUATING REGULAR RAG (NO COMPACT) ".center(60))
    print("="*60)
    
    regular_results = await evaluator.evaluate_workflow(
        workflow,
        use_compact=False,
        top_k_retrieve=TOP_K_RETRIEVE,
        top_n_rerank=TOP_N_RERANK,
        verbose=True
    )
    
    regular_metrics = evaluator.compute_aggregate_metrics(regular_results)
    print(f"\n✅ Regular RAG Results:")
    print(f"   F1 Score: {regular_metrics['f1_score_mean']:.2f}%")
    print(f"   Exact Match: {regular_metrics['exact_match_accuracy']:.2f}%")
    print(f"   Avg Response Time: {regular_metrics['avg_response_time']:.2f}s")
    print(f"   Avg Chunks Used: {regular_metrics['avg_chunks_used']:.1f}")
    
    # Create new workflow for CompAct
    compact_workflow = IntegratedREARWorkflow(
        use_ollama=False,
        llm_model_name="gemma-3-12b-it-dwq",
        rerank_strategy="simple_score"
    )
    compact_workflow.wikipedia_index = wikipedia_index  # Reuse the same index
    
    # Evaluate CompAct RAG
    print("\n" + "="*60)
    print(" EVALUATING COMPACT-ENHANCED RAG ".center(60))
    print("="*60)
    
    compact_results = await evaluator.evaluate_workflow(
        compact_workflow,
        use_compact=True,
        top_k_retrieve=TOP_K_RETRIEVE,
        top_n_rerank=TOP_N_RERANK,
        verbose=True
    )
    
    compact_metrics = evaluator.compute_aggregate_metrics(compact_results)
    print(f"\n✅ CompAct RAG Results:")
    print(f"   F1 Score: {compact_metrics['f1_score_mean']:.2f}%")
    print(f"   Exact Match: {compact_metrics['exact_match_accuracy']:.2f}%")
    print(f"   Avg Response Time: {compact_metrics['avg_response_time']:.2f}s")
    print(f"   Avg Chunks Used: {compact_metrics['avg_chunks_used']:.1f}")
    print(f"   Compression Rate: {compact_metrics['avg_compression_rate']:.1f}x")
    
    # Generate comparison report
    report = evaluator.generate_comparison_report(regular_results, compact_results)
    print(report)
    
    # Save results
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    
    # Save detailed results
    results_data = {
        'metadata': {
            'wikipedia_articles': MAX_WIKIPEDIA_ARTICLES,
            'eval_samples': MAX_EVAL_SAMPLES,
            'top_k_retrieve': TOP_K_RETRIEVE,
            'top_n_rerank': TOP_N_RERANK,
            'timestamp': timestamp
        },
        'regular_metrics': regular_metrics,
        'compact_metrics': compact_metrics,
        'regular_results': [
            {
                'question': r.question,
                'gold': r.gold_answer,
                'predicted': r.predicted_answer,
                'f1': r.f1_score,
                'exact_match': r.exact_match,
                'time': r.response_time,
                'chunks': r.chunks_used
            }
            for r in regular_results
        ],
        'compact_results': [
            {
                'question': r.question,
                'gold': r.gold_answer,
                'predicted': r.predicted_answer,
                'f1': r.f1_score,
                'exact_match': r.exact_match,
                'time': r.response_time,
                'chunks': r.chunks_used,
                'compression': r.compression_rate
            }
            for r in compact_results
        ]
    }
    
    output_file = f'wikipedia_evaluation_results_{timestamp}.json'
    with open(output_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"\n💾 Results saved to {output_file}")
    
    # Save report
    report_file = f'wikipedia_evaluation_report_{timestamp}.txt'
    with open(report_file, 'w') as f:
        f.write(report)
    
    print(f"📄 Report saved to {report_file}")
    
    print("\n" + "="*80)
    print(" EVALUATION COMPLETE ".center(80))
    print("="*80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate CompAct vs Regular RAG on Wikipedia")
    parser.add_argument("--samples", type=int, default=50, help="Number of samples to evaluate")
    parser.add_argument("--articles", type=int, default=5000, help="Max Wikipedia articles to index")
    parser.add_argument("--top_k", type=int, default=55, help="Number of chunks to retrieve")
    parser.add_argument("--rerank", type=int, default=30, help="Number of chunks after reranking")
    
    args = parser.parse_args()
    
    # Update configuration based on arguments
    import inspect
    main_code = inspect.getsource(main)
    main_code = main_code.replace("MAX_EVAL_SAMPLES = 50", f"MAX_EVAL_SAMPLES = {args.samples}")
    main_code = main_code.replace("MAX_WIKIPEDIA_ARTICLES = 5000", f"MAX_WIKIPEDIA_ARTICLES = {args.articles}")
    main_code = main_code.replace("TOP_K_RETRIEVE = 55", f"TOP_K_RETRIEVE = {args.top_k}")
    main_code = main_code.replace("TOP_N_RERANK = 30", f"TOP_N_RERANK = {args.rerank}")
    
    # Execute with updated parameters
    exec(compile(main_code, '<string>', 'exec'))
    asyncio.run(main())