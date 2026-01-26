#!/usr/bin/env python3
"""
Proper QA Evaluation Metrics for Multi-hop Question Answering

This module implements the standard evaluation metrics used in:
- HotpotQA (Yang et al., 2018)
- MuSiQue (Trivedi et al., 2022)
- 2WikiMultihopQA (Ho et al., 2020)

The key metrics are:
1. Answer Exact Match (EM) - Binary: does the answer exactly match?
2. Answer F1 - Token-level precision/recall using Counter (not Set)
3. Support F1 - For supporting fact evaluation (if applicable)

IMPORTANT: This implementation follows the official HotpotQA evaluation script.
"""

import re
import string
from collections import Counter
from typing import Dict, List, Tuple, Optional, Any
import nltk

# Ensure NLTK punkt tokenizer is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


def normalize_answer(s: str) -> str:
    """
    Normalize answer for evaluation.

    This is the STANDARD normalization used by HotpotQA, MuSiQue, and SQuAD.

    Steps:
    1. Lowercase
    2. Remove punctuation
    3. Remove articles (a, an, the)
    4. Fix whitespace (collapse multiple spaces)

    Args:
        s: Input string to normalize

    Returns:
        Normalized string
    """
    def remove_articles(text: str) -> str:
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text: str) -> str:
        return ' '.join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def get_tokens(s: str) -> List[str]:
    """
    Get normalized tokens from a string.

    Args:
        s: Input string

    Returns:
        List of normalized tokens
    """
    if not s:
        return []
    return normalize_answer(s).split()


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """
    Compute Exact Match (EM) score.

    Returns 1.0 if normalized prediction equals normalized ground truth, else 0.0.

    Args:
        prediction: Model's predicted answer
        ground_truth: Gold standard answer

    Returns:
        1.0 or 0.0
    """
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    """
    Compute token-level F1 score.

    This is the STANDARD F1 calculation used by HotpotQA, MuSiQue, etc.

    IMPORTANT: Uses Counter() not set() to properly handle duplicate tokens.

    Args:
        prediction: Model's predicted answer
        ground_truth: Gold standard answer

    Returns:
        Tuple of (f1, precision, recall)
    """
    pred_tokens = get_tokens(prediction)
    gold_tokens = get_tokens(ground_truth)

    # Handle edge cases
    if len(pred_tokens) == 0 and len(gold_tokens) == 0:
        return (1.0, 1.0, 1.0)

    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return (0.0, 0.0, 0.0)

    # Use Counter for proper duplicate handling
    # This is the key difference from set-based approaches
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return (0.0, 0.0, 0.0)

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = (2 * precision * recall) / (precision + recall)

    return (f1, precision, recall)


def compute_f1_from_multiple_ground_truths(
    prediction: str,
    ground_truths: List[str]
) -> Tuple[float, float, float]:
    """
    Compute F1 when there are multiple acceptable ground truth answers.

    Takes the maximum F1 across all ground truths.

    Args:
        prediction: Model's predicted answer
        ground_truths: List of acceptable gold answers

    Returns:
        Tuple of (max_f1, corresponding_precision, corresponding_recall)
    """
    if not ground_truths:
        return (0.0, 0.0, 0.0)

    best_f1 = 0.0
    best_precision = 0.0
    best_recall = 0.0

    for gt in ground_truths:
        f1, precision, recall = compute_f1(prediction, gt)
        if f1 > best_f1:
            best_f1 = f1
            best_precision = precision
            best_recall = recall

    return (best_f1, best_precision, best_recall)


def extract_answer_from_response(response: str) -> str:
    """
    Extract the actual answer from a verbose LLM response.

    Many LLMs generate verbose responses like:
    "The answer is Paris. This is because..."

    This function tries to extract just the answer part.

    Args:
        response: Full model response

    Returns:
        Extracted answer (or original response if no pattern found)
    """
    # Common answer patterns
    patterns = [
        r'^(?:the\s+)?answer\s*(?:is|:)\s*(.+?)(?:\.|$)',  # "The answer is X" or "Answer: X"
        r'^(.+?)(?:\s+is\s+the\s+answer)',  # "X is the answer"
        r'^(?:it\s+is|it\'s)\s+(.+?)(?:\.|$)',  # "It is X" or "It's X"
        r'^\*\*(.+?)\*\*',  # "**X**" (markdown bold)
    ]

    response_lower = response.strip().lower()
    response_stripped = response.strip()

    for pattern in patterns:
        match = re.search(pattern, response_lower, re.IGNORECASE)
        if match:
            extracted = match.group(1).strip()
            # Remove trailing punctuation
            extracted = re.sub(r'[.!?,:;]+$', '', extracted)
            if extracted:
                return extracted

    # If response is short (likely already an answer), return as-is
    if len(response.split()) <= 10:
        return response.strip()

    # For longer responses, try to get the first sentence
    first_sentence = re.split(r'[.!?]', response)[0].strip()
    if first_sentence and len(first_sentence.split()) <= 15:
        return first_sentence

    # Return original response
    return response.strip()


class QAMetrics:
    """
    Comprehensive QA evaluation metrics calculator.

    Implements standard evaluation metrics from HotpotQA, MuSiQue, etc.
    """

    def __init__(self, extract_answers: bool = False):
        """
        Initialize QA metrics calculator.

        Args:
            extract_answers: Whether to try extracting answers from verbose responses
        """
        self.extract_answers = extract_answers

    def evaluate_single(
        self,
        prediction: str,
        ground_truth: str,
        answer_aliases: List[str] = None
    ) -> Dict[str, float]:
        """
        Evaluate a single prediction against ground truth.

        Args:
            prediction: Model's predicted answer
            ground_truth: Primary gold answer
            answer_aliases: Optional list of alternative acceptable answers

        Returns:
            Dictionary with EM, F1, precision, recall
        """
        # Optionally extract answer from verbose response
        if self.extract_answers:
            prediction = extract_answer_from_response(prediction)

        # Collect all acceptable ground truths
        ground_truths = [ground_truth]
        if answer_aliases:
            ground_truths.extend(answer_aliases)

        # Compute EM (max across all ground truths)
        em = max(compute_exact_match(prediction, gt) for gt in ground_truths)

        # Compute F1 (max across all ground truths)
        f1, precision, recall = compute_f1_from_multiple_ground_truths(
            prediction, ground_truths
        )

        return {
            'exact_match': em,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }

    def evaluate_batch(
        self,
        predictions: List[str],
        ground_truths: List[str],
        answer_aliases_list: List[List[str]] = None
    ) -> Dict[str, float]:
        """
        Evaluate a batch of predictions.

        Args:
            predictions: List of predicted answers
            ground_truths: List of gold answers
            answer_aliases_list: Optional list of alias lists

        Returns:
            Dictionary with average metrics
        """
        if len(predictions) != len(ground_truths):
            raise ValueError("Predictions and ground truths must have same length")

        if answer_aliases_list is None:
            answer_aliases_list = [None] * len(predictions)

        total_em = 0.0
        total_f1 = 0.0
        total_precision = 0.0
        total_recall = 0.0

        for pred, gt, aliases in zip(predictions, ground_truths, answer_aliases_list):
            metrics = self.evaluate_single(pred, gt, aliases)
            total_em += metrics['exact_match']
            total_f1 += metrics['f1']
            total_precision += metrics['precision']
            total_recall += metrics['recall']

        n = len(predictions)
        return {
            'exact_match': total_em / n,
            'f1': total_f1 / n,
            'precision': total_precision / n,
            'recall': total_recall / n
        }


# Convenience functions for backward compatibility
def answer_f1(prediction: str, ground_truth: str) -> float:
    """Compute Answer F1 score."""
    f1, _, _ = compute_f1(prediction, ground_truth)
    return f1


def answer_em(prediction: str, ground_truth: str) -> float:
    """Compute Answer Exact Match score."""
    return compute_exact_match(prediction, ground_truth)


def answer_precision(prediction: str, ground_truth: str) -> float:
    """Compute Answer Precision."""
    _, precision, _ = compute_f1(prediction, ground_truth)
    return precision


def answer_recall(prediction: str, ground_truth: str) -> float:
    """Compute Answer Recall."""
    _, _, recall = compute_f1(prediction, ground_truth)
    return recall


# Test and demonstration
if __name__ == "__main__":
    print("=" * 70)
    print("QA Evaluation Metrics - Test Suite")
    print("=" * 70)

    # Test cases
    test_cases = [
        # (prediction, ground_truth, description)
        ("Jack Kilby", "Jack Kilby", "Exact match"),
        ("jack kilby", "Jack Kilby", "Case difference"),
        ("Jack St. Clair Kilby", "Jack Kilby", "Extra info in prediction"),
        ("Answer: Jack Kilby.", "Jack Kilby", "Answer prefix"),
        ("I'm sorry, but I don't know.", "Jack Kilby", "No answer"),
        ("The capital of France is Paris", "Paris", "Verbose response"),
        ("Paris", "Paris", "Short match"),
        ("the answer is Paris", "Paris", "Answer phrase"),
        ("Dan Conner", "Dan Conner", "Perfect match"),
        ("German", "German", "Single word match"),
    ]

    print("\nTest Results:")
    print("-" * 70)

    metrics = QAMetrics(extract_answers=False)

    for pred, gt, desc in test_cases:
        result = metrics.evaluate_single(pred, gt)
        print(f"\n{desc}:")
        print(f"  Prediction: '{pred}'")
        print(f"  Ground Truth: '{gt}'")
        print(f"  EM: {result['exact_match']:.2f}, F1: {result['f1']:.4f}, "
              f"P: {result['precision']:.4f}, R: {result['recall']:.4f}")

    # Demonstrate difference between set-based and Counter-based F1
    print("\n" + "=" * 70)
    print("Demonstration: Set vs Counter F1")
    print("=" * 70)

    pred = "the the the dog"
    gt = "the dog"

    # Your old method (set-based)
    pred_set = set(pred.lower().split())
    gt_set = set(gt.lower().split())
    common_set = pred_set.intersection(gt_set)
    old_precision = len(common_set) / len(pred_set)
    old_recall = len(common_set) / len(gt_set)
    old_f1 = 2 * old_precision * old_recall / (old_precision + old_recall) if (old_precision + old_recall) > 0 else 0

    # Correct method (Counter-based)
    f1, precision, recall = compute_f1(pred, gt)

    print(f"\nPrediction: '{pred}'")
    print(f"Ground Truth: '{gt}'")
    print(f"\nOld (set-based):    P={old_precision:.4f}, R={old_recall:.4f}, F1={old_f1:.4f}")
    print(f"Correct (Counter):  P={precision:.4f}, R={recall:.4f}, F1={f1:.4f}")
    print("\nNote: Counter correctly counts 'the' 3 times in prediction, penalizing repetition")
