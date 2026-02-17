#!/usr/bin/env python3
"""
Unified Dataset Loader for Multiple Multi-Hop QA Datasets

Supports:
- HotpotQA (your current dataset)
- MuSiQue (Multi-hop questions via single-hop composition)
- 2WikiMultihopQA (Multi-hop with reasoning paths)

All datasets are normalized to a common format for easy comparison.

Usage:
    loader = DatasetLoader()
    questions, documents = loader.load_dataset('hotpotqa', 'path/to/file.json', max_questions=100)
"""

import json
from typing import Dict, List, Tuple, Set
from pathlib import Path
from abc import ABC, abstractmethod


class BaseDatasetLoader(ABC):
    """Abstract base class for dataset loaders."""

    @abstractmethod
    def load(self, file_path: str, max_questions: int) -> Tuple[List[Dict], List[Dict]]:
        """
        Load dataset and return (questions, documents).

        Returns:
            Tuple of (questions, documents) where:
            - questions: List of dicts with 'question', 'answer', '_id', 'context', 'supporting_facts'
            - documents: List of dicts with 'title', 'content'
        """
        pass

    @staticmethod
    def normalize_question(question_data: Dict, dataset_name: str) -> Dict:
        """
        Normalize question to standard format.

        Standard format:
        {
            '_id': str,
            'question': str,
            'answer': str,
            'context': List[List],  # [[title, [paragraphs]], ...]
            'supporting_facts': List[List],  # [[title, sent_id], ...]
            'type': str (optional),
            'dataset': str
        }
        """
        pass


class HotpotQALoader(BaseDatasetLoader):
    """Loader for HotpotQA dataset."""

    def load(self, file_path: str, max_questions: int = 50) -> Tuple[List[Dict], List[Dict]]:
        """
        Load HotpotQA dataset.

        Format: JSON array or JSONL with fields:
        - _id, question, answer, context, supporting_facts, type, level
        """
        questions = []
        with open(file_path, 'r', encoding='utf-8') as f:
            first_char = f.read(1)
            f.seek(0)

            if first_char == '[':
                # Standard JSON array format
                data = json.load(f)
                if isinstance(data, dict):
                    questions = [data]
                else:
                    # max_questions=0 means unlimited
                    questions = data if max_questions == 0 else data[:max_questions]
            else:
                # JSONL format (newline-delimited JSON)
                for i, line in enumerate(f):
                    # max_questions=0 means unlimited
                    if max_questions > 0 and i >= max_questions:
                        break
                    if line.strip():
                        questions.append(json.loads(line))

        # Normalize questions
        for q in questions:
            q['dataset'] = 'hotpotqa'

        # Extract documents
        documents = self._extract_documents(questions)

        print(f"[HotpotQA] Loaded {len(questions)} questions, {len(documents)} unique documents")
        return questions, documents

    def _extract_documents(self, questions: List[Dict]) -> List[Dict]:
        """Extract unique documents from questions."""
        documents = []
        seen_titles = set()

        for item in questions:
            for ctx in item.get('context', []):
                if isinstance(ctx, list) and len(ctx) >= 2:
                    title = ctx[0]
                    if title in seen_titles:
                        continue
                    seen_titles.add(title)

                    # ctx[1] is a list of paragraphs (strings)
                    if isinstance(ctx[1], list):
                        content = ' '.join(ctx[1])
                    else:
                        content = str(ctx[1])

                    if content:
                        documents.append({
                            'title': title,
                            'content': content
                        })

        return documents


class MuSiQueLoader(BaseDatasetLoader):
    """
    Loader for MuSiQue dataset.

    MuSiQue format:
    - id, paragraphs, question, question_decomposition, answer, answerable
    - paragraphs: List of dicts with 'idx', 'title', 'paragraph_text', 'is_supporting'
    """

    def load(self, file_path: str, max_questions: int = 50) -> Tuple[List[Dict], List[Dict]]:
        """Load MuSiQue dataset."""
        # MuSiQue uses JSONL format (one JSON object per line)
        raw_questions = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                # max_questions=0 means unlimited
                if max_questions > 0 and i >= max_questions:
                    break
                raw_questions.append(json.loads(line.strip()))

        # Normalize to HotpotQA format
        questions = []
        for item in raw_questions:
            # Extract context in HotpotQA format
            context = []
            supporting_facts = []

            for para in item.get('paragraphs', []):
                title = para.get('title', '')
                text = para.get('paragraph_text', '')
                is_supporting = para.get('is_supporting', False)

                # Add to context
                context.append([title, [text]])  # Wrap in list for consistency

                # Add to supporting facts if marked
                if is_supporting:
                    supporting_facts.append([title, 0])  # Sentence ID 0 for whole paragraph

            normalized = {
                '_id': item.get('id', ''),
                'question': item.get('question', ''),
                'answer': item.get('answer', ''),
                'context': context,
                'supporting_facts': supporting_facts,
                'answerable': item.get('answerable', True),
                'question_decomposition': item.get('question_decomposition', []),
                'dataset': 'musique'
            }
            questions.append(normalized)

        # Extract documents
        documents = self._extract_documents(questions)

        print(f"[MuSiQue] Loaded {len(questions)} questions, {len(documents)} unique documents")
        return questions, documents

    def _extract_documents(self, questions: List[Dict]) -> List[Dict]:
        """Extract unique documents from questions."""
        documents = []
        seen_titles = set()

        for item in questions:
            for ctx in item.get('context', []):
                if isinstance(ctx, list) and len(ctx) >= 2:
                    title = ctx[0]
                    if title in seen_titles:
                        continue
                    seen_titles.add(title)

                    # ctx[1] is a list of paragraphs
                    if isinstance(ctx[1], list):
                        content = ' '.join(ctx[1])
                    else:
                        content = str(ctx[1])

                    if content:
                        documents.append({
                            'title': title,
                            'content': content
                        })

        return documents


class TwoWikiMultihopQALoader(BaseDatasetLoader):
    """
    Loader for 2WikiMultihopQA dataset.

    Format is very similar to HotpotQA:
    - _id, question, answer, context, supporting_facts, type
    - Also includes: evidences, evidences_id (reasoning paths)
    """

    def load(self, file_path: str, max_questions: int = 50) -> Tuple[List[Dict], List[Dict]]:
        """Load 2WikiMultihopQA dataset."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 2WikiMultihopQA is a JSON array
        # max_questions=0 means unlimited
        questions = data if max_questions == 0 else data[:max_questions]

        # Normalize questions
        for q in questions:
            q['dataset'] = '2wikimultihopqa'
            # Keep the additional fields (evidences, evidences_id) for analysis

        # Extract documents
        documents = self._extract_documents(questions)

        print(f"[2WikiMultihopQA] Loaded {len(questions)} questions, {len(documents)} unique documents")
        return questions, documents

    def _extract_documents(self, questions: List[Dict]) -> List[Dict]:
        """Extract unique documents from questions."""
        documents = []
        seen_titles = set()

        for item in questions:
            for ctx in item.get('context', []):
                if isinstance(ctx, list) and len(ctx) >= 2:
                    title = ctx[0]
                    if title in seen_titles:
                        continue
                    seen_titles.add(title)

                    # ctx[1] is a list of paragraphs
                    if isinstance(ctx[1], list):
                        content = ' '.join(ctx[1])
                    else:
                        content = str(ctx[1])

                    if content:
                        documents.append({
                            'title': title,
                            'content': content
                        })

        return documents


class DatasetLoader:
    """
    Unified dataset loader supporting multiple multi-hop QA datasets.

    Automatically detects and uses the appropriate loader based on dataset name.
    """

    def __init__(self):
        self.loaders = {
            'hotpotqa': HotpotQALoader(),
            'musique': MuSiQueLoader(),
            '2wikimultihopqa': TwoWikiMultihopQALoader(),
        }

    def load_dataset(
        self,
        dataset_name: str,
        file_path: str,
        max_questions: int = 50,
        max_articles: int = 0
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Load a dataset by name.

        Args:
            dataset_name: One of 'hotpotqa', 'musique', '2wikimultihopqa'
            file_path: Path to dataset file
            max_questions: Maximum number of questions to load (0 = unlimited)
            max_articles: Maximum number of articles (0 = unlimited)

        Returns:
            Tuple of (questions, documents)

        Raises:
            ValueError: If dataset_name is not supported
            FileNotFoundError: If file_path doesn't exist
        """
        dataset_name = dataset_name.lower()

        if dataset_name not in self.loaders:
            raise ValueError(
                f"Unsupported dataset: {dataset_name}. "
                f"Supported datasets: {list(self.loaders.keys())}"
            )

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

        print(f"\n{'='*80}")
        print(f"Loading {dataset_name.upper()} dataset")
        print(f"File: {file_path}")
        print(f"Max questions: {max_questions if max_questions > 0 else 'unlimited'}")
        print(f"Max articles: {max_articles if max_articles > 0 else 'unlimited'}")
        print(f"{'='*80}\n")

        # Load using appropriate loader
        loader = self.loaders[dataset_name]
        questions, documents = loader.load(file_path, max_questions)

        # Apply max_articles limit if specified
        if max_articles > 0 and len(documents) > max_articles:
            print(f"Limiting documents to {max_articles} (was {len(documents)})")
            documents = documents[:max_articles]

        return questions, documents

    def get_supported_datasets(self) -> List[str]:
        """Get list of supported dataset names."""
        return list(self.loaders.keys())

    def auto_detect_dataset(self, file_path: str) -> str:
        """
        Auto-detect dataset type from filename.

        Args:
            file_path: Path to dataset file

        Returns:
            Detected dataset name

        Raises:
            ValueError: If dataset type cannot be detected
        """
        file_path_lower = file_path.lower()

        if 'hotpot' in file_path_lower:
            return 'hotpotqa'
        elif 'musique' in file_path_lower:
            return 'musique'
        elif '2wiki' in file_path_lower or 'twowiki' in file_path_lower:
            return '2wikimultihopqa'
        else:
            raise ValueError(
                f"Cannot auto-detect dataset type from filename: {file_path}\n"
                f"Please specify dataset_name explicitly. Supported: {self.get_supported_datasets()}"
            )


# Example usage and testing
if __name__ == "__main__":
    """
    Test the dataset loaders with sample files.
    """
    import sys

    loader = DatasetLoader()

    print(f"Supported datasets: {loader.get_supported_datasets()}")
    print()

    # Test with provided file or default
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        dataset_name = sys.argv[2] if len(sys.argv) > 2 else None

        if dataset_name is None:
            print("Auto-detecting dataset type...")
            try:
                dataset_name = loader.auto_detect_dataset(file_path)
                print(f"Detected: {dataset_name}")
            except ValueError as e:
                print(f"Error: {e}")
                sys.exit(1)

        try:
            questions, documents = loader.load_dataset(
                dataset_name,
                file_path,
                max_questions=5  # Small test
            )

            print(f"\n{'='*80}")
            print(f"SAMPLE QUESTION")
            print(f"{'='*80}")
            if questions:
                q = questions[0]
                print(f"ID: {q['_id']}")
                print(f"Question: {q['question']}")
                print(f"Answer: {q['answer']}")
                print(f"Context entries: {len(q.get('context', []))}")
                print(f"Supporting facts: {len(q.get('supporting_facts', []))}")
                print(f"Dataset: {q['dataset']}")

        except Exception as e:
            print(f"Error loading dataset: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Usage: python dataset_loaders.py <file_path> [dataset_name]")
        print("Example: python dataset_loaders.py hotpotqa_dev.json hotpotqa")
        print("If dataset_name is not provided, it will be auto-detected from filename")
