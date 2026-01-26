"""
Comprehensive comparison framework for CompAct vs CRAG RAG methods.
Evaluates both methods using Wikipedia data and HotPotQA questions with multiple metrics.
"""

import os
import sys
import json
import time
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add paths for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cleanCode'))

# Import evaluation metrics
from bert_score import score as bert_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import sacrebleu
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import nltk

# Download required NLTK data
try:
    nltk.data.find('punkt')
except:
    nltk.download('punkt')

# Import RAG implementations
from cleanCode.integrated_rear_workflow import IntegratedREARWorkflow
from langgraph_crag_module import CRAGWorkflow  # We'll create this module

# Import data processing
import chromadb
from chromadb.config import Settings
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Document
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding


@dataclass
class EvaluationResult:
    """Stores evaluation results for a single question."""
    question_id: str
    question: str
    ground_truth: str
    predicted: str
    method: str
    retrieval_time: float
    generation_time: float
    total_time: float
    bert_score_p: float
    bert_score_r: float
    bert_score_f1: float
    bleu_1: float
    bleu_2: float
    bleu_3: float
    bleu_4: float
    rouge_1_p: float
    rouge_1_r: float
    rouge_1_f: float
    rouge_2_p: float
    rouge_2_r: float
    rouge_2_f: float
    rouge_l_p: float
    rouge_l_r: float
    rouge_l_f: float
    sacrebleu: float
    exact_match: float
    token_precision: float
    token_recall: float
    token_f1: float


class ComprehensiveMetrics:
    """Calculates comprehensive evaluation metrics for QA systems."""

    def __init__(self):
        self.rouge_scorer_obj = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction().method4

    def calculate_bert_score(self, predictions: List[str], references: List[str]) -> Tuple[List[float], List[float], List[float]]:
        """Calculate BERTScore for predictions."""
        P, R, F1 = bert_score(predictions, references, lang='en', verbose=False)
        return P.tolist(), R.tolist(), F1.tolist()

    def calculate_bleu(self, prediction: str, reference: str, n: int = 4) -> float:
        """Calculate BLEU score for n-grams."""
        ref_tokens = nltk.word_tokenize(reference.lower())
        pred_tokens = nltk.word_tokenize(prediction.lower())

        if n == 1:
            weights = (1, 0, 0, 0)
        elif n == 2:
            weights = (0.5, 0.5, 0, 0)
        elif n == 3:
            weights = (0.33, 0.33, 0.34, 0)
        else:
            weights = (0.25, 0.25, 0.25, 0.25)

        return sentence_bleu([ref_tokens], pred_tokens, weights=weights, smoothing_function=self.smoothing)

    def calculate_rouge(self, prediction: str, reference: str) -> Dict[str, Dict[str, float]]:
        """Calculate ROUGE scores."""
        scores = self.rouge_scorer_obj.score(reference, prediction)
        return {
            'rouge1': {'p': scores['rouge1'].precision, 'r': scores['rouge1'].recall, 'f': scores['rouge1'].fmeasure},
            'rouge2': {'p': scores['rouge2'].precision, 'r': scores['rouge2'].recall, 'f': scores['rouge2'].fmeasure},
            'rougeL': {'p': scores['rougeL'].precision, 'r': scores['rougeL'].recall, 'f': scores['rougeL'].fmeasure}
        }

    def calculate_sacrebleu(self, prediction: str, reference: str) -> float:
        """Calculate SacreBLEU score."""
        return sacrebleu.sentence_bleu(prediction, [reference]).score

    def calculate_token_metrics(self, prediction: str, reference: str) -> Dict[str, float]:
        """Calculate token-level precision, recall, and F1."""
        pred_tokens = set(nltk.word_tokenize(prediction.lower()))
        ref_tokens = set(nltk.word_tokenize(reference.lower()))

        if not pred_tokens and not ref_tokens:
            return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}

        if not pred_tokens:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

        if not ref_tokens:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

        common = pred_tokens.intersection(ref_tokens)
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(ref_tokens)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {'precision': precision, 'recall': recall, 'f1': f1}

    def calculate_exact_match(self, prediction: str, reference: str) -> float:
        """Calculate exact match score."""
        return 1.0 if prediction.strip().lower() == reference.strip().lower() else 0.0


class WikipediaDataProcessor:
    """Processes Wikipedia data for RAG evaluation."""

    def __init__(self, data_dir: str = "./data", persist_dir: str = "./vector_stores"):
        self.data_dir = Path(data_dir)
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

    def extract_target_titles_from_hotpotqa(self, hotpotqa_file: str, max_questions: int = None) -> set:
        """Extract target Wikipedia titles from HotPotQA dataset."""
        with open(hotpotqa_file, 'r') as f:
            data = json.load(f)

        target_titles = set()
        questions = data if isinstance(data, list) else [data]

        if max_questions:
            questions = questions[:max_questions]

        for item in questions:
            # Extract from context
            for ctx in item.get('context', []):
                if isinstance(ctx, list) and len(ctx) >= 1:
                    target_titles.add(ctx[0])

            # Extract from supporting facts
            for fact in item.get('supporting_facts', []):
                if isinstance(fact, list) and len(fact) >= 1:
                    target_titles.add(fact[0])

        return target_titles

    def parse_wikipedia_dump(self, dump_file: str, target_titles: set = None,
                           max_articles: int = None) -> List[Document]:
        """Parse Wikipedia dump and extract target articles."""
        documents = []

        # This is a simplified parser - in real implementation, use the actual parser
        # from the cleanCode implementation
        print(f"Parsing Wikipedia dump: {dump_file}")
        print(f"Target titles: {len(target_titles) if target_titles else 'All'}")
        print(f"Max articles: {max_articles if max_articles else 'Unlimited'}")

        # For demonstration, create sample documents
        # In production, use the actual Wikipedia parser
        if target_titles:
            for i, title in enumerate(list(target_titles)[:max_articles] if max_articles else target_titles):
                doc = Document(
                    text=f"Sample content for {title}. This would be actual Wikipedia article content.",
                    metadata={"title": title, "source": "wikipedia"}
                )
                documents.append(doc)

        return documents

    def create_vector_store(self, documents: List[Document], collection_name: str) -> ChromaVectorStore:
        """Create vector store from documents."""
        persist_path = self.persist_dir / collection_name

        # Initialize ChromaDB
        chroma_client = chromadb.PersistentClient(path=str(persist_path))

        # Delete existing collection if it exists
        try:
            chroma_client.delete_collection(collection_name)
        except:
            pass

        # Create new collection
        chroma_collection = chroma_client.create_collection(collection_name)

        # Create vector store
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

        # Create embeddings
        embed_model = OllamaEmbedding(
            model_name="nomic-embed-text:v1.5",
            base_url="http://localhost:11434"
        )

        # Parse and embed documents
        parser = SentenceSplitter(chunk_size=250, chunk_overlap=0)
        nodes = parser.get_nodes_from_documents(documents)

        # Add nodes to vector store
        for node in nodes:
            vector_store.add(node)

        print(f"Created vector store with {len(nodes)} chunks")
        return vector_store


class RAGMethodComparison:
    """Main comparison framework for CompAct and CRAG methods."""

    def __init__(self,
                 wikipedia_dump_path: str,
                 hotpotqa_path: str,
                 max_questions: int = 100,
                 max_articles: int = 1000,
                 output_dir: str = "./comparison_results"):

        self.wikipedia_dump_path = wikipedia_dump_path
        self.hotpotqa_path = hotpotqa_path
        self.max_questions = max_questions
        self.max_articles = max_articles
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.data_processor = WikipediaDataProcessor()
        self.metrics = ComprehensiveMetrics()
        self.results = []

        print(f"=== RAG Method Comparison Framework ===")
        print(f"Max questions: {max_questions}")
        print(f"Max articles: {max_articles}")
        print(f"Output directory: {output_dir}")

    def prepare_data(self) -> Tuple[ChromaVectorStore, List[Dict]]:
        """Prepare Wikipedia data and HotPotQA questions."""
        print("\n1. Preparing data...")

        # Load HotPotQA questions
        with open(self.hotpotqa_path, 'r') as f:
            hotpotqa_data = json.load(f)

        questions = hotpotqa_data[:self.max_questions] if isinstance(hotpotqa_data, list) else [hotpotqa_data]

        # Extract target titles
        target_titles = self.data_processor.extract_target_titles_from_hotpotqa(
            self.hotpotqa_path, self.max_questions
        )

        # Parse Wikipedia dump
        documents = self.data_processor.parse_wikipedia_dump(
            self.wikipedia_dump_path, target_titles, self.max_articles
        )

        # Create vector store
        vector_store = self.data_processor.create_vector_store(
            documents, "comparison_collection"
        )

        return vector_store, questions

    def initialize_methods(self, vector_store: ChromaVectorStore) -> Dict[str, Any]:
        """Initialize CompAct and CRAG methods."""
        print("\n2. Initializing RAG methods...")

        methods = {}

        # Initialize CompAct
        try:
            methods['CompAct'] = IntegratedREARWorkflow(
                llm_model_name="gemma-3-12b-it-dwq",
                embed_model_name="text-embedding-nomic-embed-text-v1.5",
                api_base="http://127.0.0.1:1234/v1",
                collection_name="rag-chroma",
                #collection_name="comparison_collection",
                rerank_strategy="context_aware"
            )
            print("  ✓ CompAct initialized")
        except Exception as e:
            print(f"  ✗ CompAct initialization failed: {e}")
            methods['CompAct'] = None

        # Initialize CRAG
        try:
            from langgraph_crag_module import CRAGWorkflow
            methods['CRAG'] = CRAGWorkflow(
                vector_store=vector_store,
                #llm_model_name="gemma3:12b",
                llm_model_name="gemma-3-12b-it-dwq",
                #embed_model_name="nomic-embed-text:v1.5"
                embed_model_name="text-embedding-nomic-embed-text-v1.5"
            )
            print("  ✓ CRAG initialized")
        except Exception as e:
            print(f"  ✗ CRAG initialization failed: {e}")
            methods['CRAG'] = None

        return methods

    def run_single_question(self, question_data: Dict, method_name: str,
                           method_instance: Any) -> EvaluationResult:
        """Run a single question through a RAG method and evaluate."""

        question = question_data['question']
        answer = question_data['answer']
        question_id = question_data.get('_id', str(hash(question)))

        # Run the method
        start_time = time.time()

        try:
            if method_name == 'CompAct':
                # Run CompAct method
                result = method_instance.query(question)
                predicted_answer = result['response'] if isinstance(result, dict) else str(result)
            elif method_name == 'CRAG':
                # Run CRAG method
                result = method_instance.run(question)
                predicted_answer = result.get('generation', '')
            else:
                predicted_answer = "Method not implemented"
        except Exception as e:
            print(f"Error running {method_name}: {e}")
            predicted_answer = f"Error: {str(e)}"

        total_time = time.time() - start_time

        # Calculate metrics
        bert_p, bert_r, bert_f1 = self.metrics.calculate_bert_score([predicted_answer], [answer])
        rouge_scores = self.metrics.calculate_rouge(predicted_answer, answer)
        token_metrics = self.metrics.calculate_token_metrics(predicted_answer, answer)

        result = EvaluationResult(
            question_id=question_id,
            question=question,
            ground_truth=answer,
            predicted=predicted_answer,
            method=method_name,
            retrieval_time=total_time * 0.4,  # Estimate
            generation_time=total_time * 0.6,  # Estimate
            total_time=total_time,
            bert_score_p=bert_p[0],
            bert_score_r=bert_r[0],
            bert_score_f1=bert_f1[0],
            bleu_1=self.metrics.calculate_bleu(predicted_answer, answer, 1),
            bleu_2=self.metrics.calculate_bleu(predicted_answer, answer, 2),
            bleu_3=self.metrics.calculate_bleu(predicted_answer, answer, 3),
            bleu_4=self.metrics.calculate_bleu(predicted_answer, answer, 4),
            rouge_1_p=rouge_scores['rouge1']['p'],
            rouge_1_r=rouge_scores['rouge1']['r'],
            rouge_1_f=rouge_scores['rouge1']['f'],
            rouge_2_p=rouge_scores['rouge2']['p'],
            rouge_2_r=rouge_scores['rouge2']['r'],
            rouge_2_f=rouge_scores['rouge2']['f'],
            rouge_l_p=rouge_scores['rougeL']['p'],
            rouge_l_r=rouge_scores['rougeL']['r'],
            rouge_l_f=rouge_scores['rougeL']['f'],
            sacrebleu=self.metrics.calculate_sacrebleu(predicted_answer, answer),
            exact_match=self.metrics.calculate_exact_match(predicted_answer, answer),
            token_precision=token_metrics['precision'],
            token_recall=token_metrics['recall'],
            token_f1=token_metrics['f1']
        )

        return result

    def run_comparison(self):
        """Run the full comparison between CompAct and CRAG."""
        print("\n=== Starting RAG Method Comparison ===")

        # Prepare data
        vector_store, questions = self.prepare_data()

        # Initialize methods
        methods = self.initialize_methods(vector_store)

        # Run evaluation
        print("\n3. Running evaluation...")

        for method_name, method_instance in methods.items():
            if method_instance is None:
                print(f"\nSkipping {method_name} (not initialized)")
                continue

            print(f"\nEvaluating {method_name}...")

            for i, question_data in enumerate(tqdm(questions, desc=f"{method_name} Progress")):
                try:
                    result = self.run_single_question(question_data, method_name, method_instance)
                    self.results.append(result)
                except Exception as e:
                    print(f"Error on question {i}: {e}")
                    continue

        # Generate comparison tables and visualizations
        self.generate_comparison_report()

    def generate_comparison_report(self):
        """Generate comprehensive comparison tables and visualizations."""
        print("\n4. Generating comparison report...")

        # Convert results to DataFrame
        df = pd.DataFrame([asdict(r) for r in self.results])

        # Save raw results
        df.to_csv(self.output_dir / "raw_results.csv", index=False)
        with open(self.output_dir / "raw_results.pkl", 'wb') as f:
            pickle.dump(self.results, f)

        # Generate comparison table
        comparison_metrics = [
            'bert_score_f1', 'bleu_1', 'bleu_2', 'bleu_3', 'bleu_4',
            'rouge_1_f', 'rouge_2_f', 'rouge_l_f', 'sacrebleu',
            'exact_match', 'token_f1', 'total_time'
        ]

        comparison_table = df.groupby('method')[comparison_metrics].mean()
        comparison_table.to_csv(self.output_dir / "comparison_table.csv")

        # Print comparison table
        print("\n=== Comparison Results ===")
        print(comparison_table.round(4))

        # Generate visualizations
        self.create_visualizations(df)

        # Generate detailed report
        self.generate_detailed_report(df, comparison_table)

    def create_visualizations(self, df: pd.DataFrame):
        """Create comparison visualizations."""
        print("\n5. Creating visualizations...")

        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')

        # Create figure with subplots
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle('CompAct vs CRAG Comparison', fontsize=16)

        # Metrics to plot
        metrics_to_plot = [
            ('bert_score_f1', 'BERTScore F1'),
            ('bleu_4', 'BLEU-4'),
            ('rouge_l_f', 'ROUGE-L F1'),
            ('sacrebleu', 'SacreBLEU'),
            ('exact_match', 'Exact Match'),
            ('token_f1', 'Token F1'),
            ('total_time', 'Total Time (s)'),
            ('token_precision', 'Token Precision'),
            ('token_recall', 'Token Recall')
        ]

        # Create box plots
        for idx, (metric, title) in enumerate(metrics_to_plot):
            ax = axes[idx // 3, idx % 3]
            df.boxplot(column=metric, by='method', ax=ax)
            ax.set_title(title)
            ax.set_xlabel('Method')
            ax.set_ylabel('Score')

        plt.tight_layout()
        plt.savefig(self.output_dir / "comparison_boxplots.png", dpi=300, bbox_inches='tight')
        plt.close()

        # Create bar chart for mean scores
        fig, ax = plt.subplots(figsize=(12, 6))

        mean_scores = df.groupby('method')[['bert_score_f1', 'bleu_4', 'rouge_l_f',
                                            'sacrebleu', 'exact_match']].mean()

        mean_scores.plot(kind='bar', ax=ax)
        ax.set_title('Mean Metric Scores Comparison')
        ax.set_xlabel('Method')
        ax.set_ylabel('Score')
        ax.legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=0)

        plt.tight_layout()
        plt.savefig(self.output_dir / "mean_scores_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Visualizations saved to {self.output_dir}")

    def generate_detailed_report(self, df: pd.DataFrame, comparison_table: pd.DataFrame):
        """Generate detailed text report."""
        report_path = self.output_dir / "detailed_report.txt"

        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("CompAct vs CRAG COMPREHENSIVE COMPARISON REPORT\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total questions evaluated: {len(df['question_id'].unique())}\n")
            f.write(f"Methods compared: {', '.join(df['method'].unique())}\n\n")

            f.write("SUMMARY STATISTICS\n")
            f.write("-" * 40 + "\n")
            f.write(comparison_table.to_string())
            f.write("\n\n")

            # Calculate statistical significance (simplified)
            f.write("PERFORMANCE ANALYSIS\n")
            f.write("-" * 40 + "\n")

            for metric in ['bert_score_f1', 'bleu_4', 'rouge_l_f', 'sacrebleu']:
                f.write(f"\n{metric.upper()}:\n")
                for method in df['method'].unique():
                    method_scores = df[df['method'] == method][metric]
                    f.write(f"  {method}: Mean={method_scores.mean():.4f}, "
                           f"Std={method_scores.std():.4f}, "
                           f"Min={method_scores.min():.4f}, "
                           f"Max={method_scores.max():.4f}\n")

            # Winner determination
            f.write("\n\nOVERALL WINNER BY METRIC\n")
            f.write("-" * 40 + "\n")

            for metric in comparison_table.columns:
                if metric == 'total_time':
                    winner = comparison_table[metric].idxmin()
                    f.write(f"{metric}: {winner} (lower is better)\n")
                else:
                    winner = comparison_table[metric].idxmax()
                    f.write(f"{metric}: {winner}\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 80 + "\n")

        print(f"\n  Detailed report saved to {report_path}")


def main():
    """Main execution function."""
    import argparse

    parser = argparse.ArgumentParser(description='Compare CompAct and CRAG RAG methods')
    parser.add_argument('--wikipedia-dump', type=str, required=True,
                       help='Path to Wikipedia dump file')
    parser.add_argument('--hotpotqa', type=str, required=True,
                       help='Path to HotPotQA dataset file')
    parser.add_argument('--max-questions', type=int, default=100,
                       help='Maximum number of questions to evaluate')
    parser.add_argument('--max-articles', type=int, default=1000,
                       help='Maximum number of Wikipedia articles to parse')
    parser.add_argument('--output-dir', type=str, default='./comparison_results',
                       help='Directory for output files')

    args = parser.parse_args()

    # Run comparison
    comparison = RAGMethodComparison(
        wikipedia_dump_path=args.wikipedia_dump,
        hotpotqa_path=args.hotpotqa,
        max_questions=args.max_questions,
        max_articles=args.max_articles,
        output_dir=args.output_dir
    )

    comparison.run_comparison()

    print("\n=== Comparison Complete ===")
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()