#!/usr/bin/env python3
"""
Compare results from different LLM models.

This script reads results from multiple model evaluation runs and generates
comparison tables in CSV and LaTeX formats.

Usage:
    python compare_models.py \
        --model1-results results/gemma_hotpot_200/raw_results.csv \
        --model1-name "Gemma-3-12b" \
        --model2-results results/gptoss_hotpot_200/raw_results.csv \
        --model2-name "GPT-OSS-20b" \
        --output-dir results/model_comparison
"""

import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from typing import List, Dict, Tuple


def load_results(file_path: str) -> pd.DataFrame:
    """Load results from a CSV file."""
    df = pd.read_csv(file_path)
    # Normalize method names (REAR -> CompAct)
    if 'method' in df.columns:
        df['method'] = df['method'].replace('REAR', 'CompAct')
    return df


def compute_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute summary statistics grouped by method."""
    metrics = ['answer_em', 'answer_f1', 'answer_precision', 'answer_recall',
               'bleu_4', 'rouge_l_f', 'sacrebleu', 'bert_score']

    # Filter to available metrics
    available_metrics = [m for m in metrics if m in df.columns]

    summary = df.groupby('method')[available_metrics].agg(['mean', 'std'])
    return summary


def create_comparison_table(
    results1: pd.DataFrame,
    results2: pd.DataFrame,
    model1_name: str,
    model2_name: str
) -> pd.DataFrame:
    """Create a comparison table between two models."""

    summary1 = compute_summary_stats(results1)
    summary2 = compute_summary_stats(results2)

    # Get common methods
    methods1 = set(results1['method'].unique())
    methods2 = set(results2['method'].unique())
    common_methods = sorted(methods1 & methods2)

    # Key metrics to compare
    key_metrics = ['answer_f1', 'answer_em', 'bleu_4', 'rouge_l_f', 'bert_score']
    available_metrics = [m for m in key_metrics if m in summary1.columns.get_level_values(0)]

    rows = []
    for method in common_methods:
        row = {'Method': method}
        for metric in available_metrics:
            if method in summary1.index and method in summary2.index:
                val1 = summary1.loc[method, (metric, 'mean')]
                val2 = summary2.loc[method, (metric, 'mean')]
                std1 = summary1.loc[method, (metric, 'std')]
                std2 = summary2.loc[method, (metric, 'std')]

                # Calculate improvement
                if val1 > 0:
                    improvement = ((val2 - val1) / val1) * 100
                else:
                    improvement = 0

                row[f'{metric}_{model1_name}'] = f"{val1:.4f}"
                row[f'{metric}_{model2_name}'] = f"{val2:.4f}"
                row[f'{metric}_diff'] = f"{improvement:+.1f}%"
        rows.append(row)

    return pd.DataFrame(rows)


def generate_latex_table(
    comparison_df: pd.DataFrame,
    model1_name: str,
    model2_name: str,
    metric: str = 'answer_f1'
) -> str:
    """Generate a LaTeX table for a specific metric."""

    col1 = f'{metric}_{model1_name}'
    col2 = f'{metric}_{model2_name}'
    col_diff = f'{metric}_diff'

    if col1 not in comparison_df.columns:
        return f"% Metric {metric} not found in results"

    metric_display = {
        'answer_f1': 'Answer F1',
        'answer_em': 'Exact Match',
        'bleu_4': 'BLEU-4',
        'rouge_l_f': 'ROUGE-L',
        'bert_score': 'BERTScore'
    }.get(metric, metric)

    latex = f"""\\begin{{table}}[htbp]
\\centering
\\caption{{{metric_display} Comparison: {model1_name} vs {model2_name}}}
\\label{{tab:model_comparison_{metric}}}
\\begin{{tabular}}{{lccc}}
\\toprule
\\textbf{{Method}} & \\textbf{{{model1_name}}} & \\textbf{{{model2_name}}} & \\textbf{{Change}} \\\\
\\midrule
"""

    for _, row in comparison_df.iterrows():
        method = row['Method']
        val1 = row[col1]
        val2 = row[col2]
        diff = row[col_diff]

        # Bold the better value
        v1_float = float(val1)
        v2_float = float(val2)

        if v2_float > v1_float:
            val2_fmt = f"\\textbf{{{val2}}}"
            val1_fmt = val1
        elif v1_float > v2_float:
            val1_fmt = f"\\textbf{{{val1}}}"
            val2_fmt = val2
        else:
            val1_fmt = val1
            val2_fmt = val2

        latex += f"{method} & {val1_fmt} & {val2_fmt} & {diff} \\\\\n"

    latex += """\\bottomrule
\\end{tabular}
\\end{table}
"""
    return latex


def generate_combined_latex_table(
    comparison_df: pd.DataFrame,
    model1_name: str,
    model2_name: str
) -> str:
    """Generate a combined LaTeX table with all metrics."""

    metrics = ['answer_f1', 'answer_em', 'bleu_4', 'rouge_l_f', 'bert_score']
    metric_names = ['F1', 'EM', 'BLEU-4', 'ROUGE-L', 'BERT']

    # Filter to available metrics
    available = []
    available_names = []
    for m, n in zip(metrics, metric_names):
        if f'{m}_{model1_name}' in comparison_df.columns:
            available.append(m)
            available_names.append(n)

    n_metrics = len(available)
    col_spec = 'l' + 'cc' * n_metrics

    latex = f"""\\begin{{table*}}[htbp]
\\centering
\\caption{{Model Comparison: {model1_name} vs {model2_name}}}
\\label{{tab:model_comparison_all}}
\\begin{{tabular}}{{{col_spec}}}
\\toprule
& """ + " & ".join([f"\\multicolumn{{2}}{{c}}{{\\textbf{{{n}}}}}" for n in available_names]) + """ \\\\
\\cmidrule(lr){2-""" + str(2 + n_metrics * 2 - 1) + """}
\\textbf{Method} & """ + " & ".join([f"{model1_name} & {model2_name}" for _ in available]) + """ \\\\
\\midrule
"""

    for _, row in comparison_df.iterrows():
        method = row['Method']
        values = []
        for metric in available:
            col1 = f'{metric}_{model1_name}'
            col2 = f'{metric}_{model2_name}'
            val1 = row[col1]
            val2 = row[col2]

            v1_float = float(val1)
            v2_float = float(val2)

            # Bold better value
            if v2_float > v1_float:
                values.extend([val1, f"\\textbf{{{val2}}}"])
            elif v1_float > v2_float:
                values.extend([f"\\textbf{{{val1}}}", val2])
            else:
                values.extend([val1, val2])

        latex += f"{method} & " + " & ".join(values) + " \\\\\n"

    latex += """\\bottomrule
\\end{tabular}
\\end{table*}
"""
    return latex


def print_summary(
    results1: pd.DataFrame,
    results2: pd.DataFrame,
    model1_name: str,
    model2_name: str
):
    """Print a summary comparison to console."""

    summary1 = compute_summary_stats(results1)
    summary2 = compute_summary_stats(results2)

    print("\n" + "=" * 80)
    print(f"MODEL COMPARISON: {model1_name} vs {model2_name}")
    print("=" * 80)

    # Get common methods
    methods1 = set(results1['method'].unique())
    methods2 = set(results2['method'].unique())
    common_methods = sorted(methods1 & methods2)

    print(f"\nCommon methods: {', '.join(common_methods)}")
    print(f"Questions in {model1_name}: {len(results1) // len(methods1)}")
    print(f"Questions in {model2_name}: {len(results2) // len(methods2)}")

    print("\n--- Answer F1 Comparison ---")
    print(f"{'Method':<20} {model1_name:<15} {model2_name:<15} {'Change':<10}")
    print("-" * 60)

    for method in common_methods:
        if method in summary1.index and method in summary2.index:
            f1_1 = summary1.loc[method, ('answer_f1', 'mean')] * 100
            f1_2 = summary2.loc[method, ('answer_f1', 'mean')] * 100
            change = f1_2 - f1_1

            change_str = f"{change:+.2f}%" if change != 0 else "0.00%"
            print(f"{method:<20} {f1_1:<15.2f} {f1_2:<15.2f} {change_str:<10}")

    # Overall winner
    print("\n--- Overall Performance ---")
    avg1 = results1.groupby('method')['answer_f1'].mean().mean() * 100
    avg2 = results2.groupby('method')['answer_f1'].mean().mean() * 100

    print(f"Average F1 ({model1_name}): {avg1:.2f}%")
    print(f"Average F1 ({model2_name}): {avg2:.2f}%")

    if avg2 > avg1:
        print(f"\n{model2_name} performs better overall (+{avg2-avg1:.2f}% F1)")
    elif avg1 > avg2:
        print(f"\n{model1_name} performs better overall (+{avg1-avg2:.2f}% F1)")
    else:
        print("\nBoth models perform similarly")


def main():
    parser = argparse.ArgumentParser(description='Compare results from two LLM models')
    parser.add_argument('--model1-results', type=str, required=True,
                        help='Path to Model 1 raw_results.csv')
    parser.add_argument('--model1-name', type=str, required=True,
                        help='Display name for Model 1 (e.g., "Gemma-3-12b")')
    parser.add_argument('--model2-results', type=str, required=True,
                        help='Path to Model 2 raw_results.csv')
    parser.add_argument('--model2-name', type=str, required=True,
                        help='Display name for Model 2 (e.g., "GPT-OSS-20b")')
    parser.add_argument('--output-dir', type=str, default='./model_comparison',
                        help='Output directory for comparison results')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    print(f"Loading {args.model1_name} results from: {args.model1_results}")
    results1 = load_results(args.model1_results)

    print(f"Loading {args.model2_name} results from: {args.model2_results}")
    results2 = load_results(args.model2_results)

    # Print summary to console
    print_summary(results1, results2, args.model1_name, args.model2_name)

    # Create comparison table
    comparison_df = create_comparison_table(
        results1, results2,
        args.model1_name, args.model2_name
    )

    # Save CSV
    csv_path = output_dir / 'model_comparison.csv'
    comparison_df.to_csv(csv_path, index=False)
    print(f"\nSaved comparison CSV: {csv_path}")

    # Generate LaTeX tables
    latex_combined = generate_combined_latex_table(
        comparison_df, args.model1_name, args.model2_name
    )

    latex_path = output_dir / 'model_comparison.tex'
    with open(latex_path, 'w') as f:
        f.write("% Combined comparison table\n")
        f.write(latex_combined)
        f.write("\n\n")

        # Individual metric tables
        for metric in ['answer_f1', 'answer_em', 'bert_score']:
            latex_table = generate_latex_table(
                comparison_df, args.model1_name, args.model2_name, metric
            )
            f.write(f"% {metric} comparison\n")
            f.write(latex_table)
            f.write("\n\n")

    print(f"Saved LaTeX tables: {latex_path}")
    print("\n" + "=" * 80)
    print("Comparison complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
