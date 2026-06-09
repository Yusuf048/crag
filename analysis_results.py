#!/usr/bin/env python3
"""
Comprehensive Analysis of RAG Methods Comparison Results

This script generates publication-quality figures, tables, and statistical
analysis for comparing different RAG methods across multiple datasets.

Datasets: HotpotQA, 2WikiMultihopQA, MuSiQue
Methods: CRAG, CompAct, Regular RAG, RECOMP, AutoCompressor, (HyDE)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality plot style
plt.style.use('seaborn-v0_8-whitegrid')
matplotlib.rc('font', family='Times New Roman')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# Color palette for methods
METHOD_COLORS = {
    'AutoCompressor': '#2ecc71',  # Green
    'CRAG': '#3498db',            # Blue
    'CompAct': '#e74c3c',          # Red
    'RECOMP': '#9b59b6',          # Purple
    'Regular_RAG': '#f39c12',     # Orange
    'HyDE': '#1abc9c'             # Teal
}

# Dataset display names
DATASET_NAMES = {
    'hotpot': 'HotpotQA',
    'wiki': '2WikiMultihopQA',
    'musique': 'MuSiQue'
}

def normalize_method_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize method names - rename REAR to CompAct for consistency."""
    if 'method' in df.columns:
        df['method'] = df['method'].replace('REAR', 'CompAct')
    return df


def load_results(base_path: str) -> dict:
    """Load all result files from the three datasets."""
    results = {}

    # HotpotQA
    hotpot_path = Path(base_path) / "hotpot_allnohyde_200" / "raw_results.csv"
    if hotpot_path.exists():
        results['hotpot'] = normalize_method_names(pd.read_csv(hotpot_path))
        print(f"Loaded HotpotQA: {len(results['hotpot'])} results")

    # 2WikiMultihopQA
    wiki_path = Path(base_path) / "wiki_allno_200" / "raw_results.csv"
    if wiki_path.exists():
        results['wiki'] = normalize_method_names(pd.read_csv(wiki_path))
        print(f"Loaded 2WikiMultihopQA: {len(results['wiki'])} results")

    # MuSiQue
    musique_path = Path(base_path) / "musique_all_200" / "raw_results.csv"
    if musique_path.exists():
        results['musique'] = normalize_method_names(pd.read_csv(musique_path))
        print(f"Loaded MuSiQue: {len(results['musique'])} results")

    return results


def create_summary_table(results: dict, output_dir: Path) -> pd.DataFrame:
    """Create comprehensive summary table across all datasets."""

    metrics = ['answer_em', 'answer_f1', 'answer_precision', 'answer_recall',
               'bleu_4', 'rouge_l_f', 'sacrebleu', 'bert_score']

    all_summaries = []

    for dataset_name, df in results.items():
        summary = df.groupby('method')[metrics].agg(['mean', 'std'])
        summary['dataset'] = dataset_name
        all_summaries.append(summary)

    # Create per-dataset tables
    for dataset_name, df in results.items():
        summary = df.groupby('method')[metrics].mean().round(4)
        summary.to_csv(output_dir / f"table_{dataset_name}_summary.csv")
        print(f"\n=== {DATASET_NAMES.get(dataset_name, dataset_name)} Summary ===")
        print(summary.to_string())

    return all_summaries


def create_main_metrics_table(results: dict, output_dir: Path) -> pd.DataFrame:
    """Create the main comparison table for the paper."""

    # Primary metrics for paper (removed bleu_4, keeping sacrebleu as the standardized version)
    metrics = ['answer_em', 'answer_f1', 'rouge_l_f', 'sacrebleu', 'bert_score']

    # Build combined dataframe
    rows = []
    for dataset_name, df in results.items():
        for method in df['method'].unique():
            method_df = df[df['method'] == method]
            row = {
                'Dataset': DATASET_NAMES.get(dataset_name, dataset_name),
                'Method': method
            }
            for metric in metrics:
                mean_val = method_df[metric].mean()
                std_val = method_df[metric].std()
                row[f'{metric}_mean'] = mean_val
                row[f'{metric}_std'] = std_val
                # Format for paper
                if metric == 'sacrebleu':
                    # SacreBLEU is already 0-100, show as percentage
                    row[metric] = f"{mean_val:.1f}"
                else:
                    # EM, F1, ROUGE-L, BERTScore are 0-1, show as decimals
                    row[metric] = f"{mean_val:.3f}"
            rows.append(row)

    combined_df = pd.DataFrame(rows)
    combined_df.to_csv(output_dir / "table_main_comparison.csv", index=False)

    # Create LaTeX-ready table
    latex_rows = []
    for dataset_name in ['hotpot', 'wiki', 'musique']:
        if dataset_name not in results:
            continue
        dataset_rows = combined_df[combined_df['Dataset'] == DATASET_NAMES.get(dataset_name, dataset_name)]
        for _, row in dataset_rows.iterrows():
            latex_row = f"{row['Dataset']} & {row['Method']} & {row['answer_em']} & {row['answer_f1']} & {row['rouge_l_f']} & {row['sacrebleu']} & {row['bert_score']} \\\\"
            latex_rows.append(latex_row)

    with open(output_dir / "table_main_latex.tex", 'w') as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\caption{Performance comparison across datasets and methods}\n")
        f.write("\\label{tab:main_results}\n")
        f.write("\\begin{tabular}{llccccc}\n")
        f.write("\\toprule\n")
        f.write("Dataset & Method & EM & F1 & ROUGE-L & SacreBLEU (\\%) & BERTScore \\\\\n")
        f.write("\\midrule\n")
        for row in latex_rows:
            f.write(row + "\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    return combined_df


def plot_metrics_comparison_bar(results: dict, output_dir: Path):
    """Create grouped bar charts comparing methods across datasets."""

    metrics_to_plot = [
        ('answer_f1', 'Answer F1 Score', True),
        ('answer_em', 'Exact Match Rate', True),
        ('bleu_4', 'BLEU-4 Score', False),
        ('rouge_l_f', 'ROUGE-L F-Score', False),
        ('sacrebleu', 'SacreBLEU Score', False),
        ('bert_score', 'BERTScore', False)
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (metric, title, is_percentage) in enumerate(metrics_to_plot):
        ax = axes[idx]

        # Prepare data
        plot_data = []
        for dataset_name, df in results.items():
            for method in df['method'].unique():
                if method == 'HyDE' and dataset_name != 'musique':
                    continue  # Skip HyDE for datasets where it wasn't run
                mean_val = df[df['method'] == method][metric].mean()
                if is_percentage:
                    mean_val *= 100
                plot_data.append({
                    'Dataset': DATASET_NAMES.get(dataset_name, dataset_name),
                    'Method': method,
                    'Value': mean_val
                })

        plot_df = pd.DataFrame(plot_data)

        # Create grouped bar chart
        datasets = list(DATASET_NAMES.values())
        methods = [m for m in ['Regular_RAG', 'CRAG', 'CompAct' or 'REAR', 'RECOMP', 'AutoCompressor']
                   if m in plot_df['Method'].values]

        x = np.arange(len(datasets))
        width = 0.15

        for i, method in enumerate(methods):
            method_data = []
            for dataset in datasets:
                val = plot_df[(plot_df['Dataset'] == dataset) & (plot_df['Method'] == method)]['Value']
                method_data.append(val.values[0] if len(val) > 0 else 0)

            offset = (i - len(methods)/2 + 0.5) * width
            bars = ax.bar(x + offset, method_data, width, label=method,
                         color=METHOD_COLORS.get(method, '#95a5a6'))

        ax.set_xlabel('Dataset')
        ax.set_ylabel(f'{title}' + (' (%)' if is_percentage else ''))
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=0)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "fig_metrics_comparison_bar.png")
    plt.savefig(output_dir / "fig_metrics_comparison_bar.pdf")
    plt.close()
    print("Saved: fig_metrics_comparison_bar.png/pdf")


def plot_method_ranking_heatmap(results: dict, output_dir: Path):
    """Create heatmap showing method rankings across datasets and metrics."""

    metrics = ['answer_f1', 'answer_em', 'bleu_4', 'rouge_l_f', 'sacrebleu', 'bert_score']
    metric_names = ['Answer F1', 'Exact Match', 'BLEU-4', 'ROUGE-L', 'SacreBLEU', 'BERTScore']

    # Get common methods (excluding HyDE which isn't in all datasets)
    common_methods = ['Regular_RAG', 'CRAG', 'CompAct' or 'REAR', 'RECOMP', 'AutoCompressor']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, (dataset_name, df) in enumerate(results.items()):
        ax = axes[idx]

        # Create performance matrix
        perf_matrix = np.zeros((len(common_methods), len(metrics)))

        for i, method in enumerate(common_methods):
            if method in df['method'].values:
                for j, metric in enumerate(metrics):
                    perf_matrix[i, j] = df[df['method'] == method][metric].mean()

        # Create heatmap
        sns.heatmap(perf_matrix,
                    annot=True,
                    fmt='.3f',
                    cmap='RdYlGn',
                    xticklabels=metric_names,
                    yticklabels=common_methods,
                    ax=ax,
                    cbar_kws={'shrink': 0.8})

        ax.set_title(f'{DATASET_NAMES.get(dataset_name, dataset_name)}')
        ax.set_xticklabels(metric_names, rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(output_dir / "fig_performance_heatmap.png")
    plt.savefig(output_dir / "fig_performance_heatmap.pdf")
    plt.close()
    print("Saved: fig_performance_heatmap.png/pdf")


def plot_radar_charts(results: dict, output_dir: Path):
    """Create radar charts for method comparison."""

    metrics = ['answer_f1', 'answer_em', 'bleu_4', 'rouge_l_f', 'bert_score']
    metric_labels = ['Answer F1', 'Exact Match', 'BLEU-4', 'ROUGE-L', 'BERTScore']

    common_methods = ['Regular_RAG', 'CRAG', 'CompAct' or 'REAR', 'RECOMP', 'AutoCompressor']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), subplot_kw=dict(projection='polar'))

    for idx, (dataset_name, df) in enumerate(results.items()):
        ax = axes[idx]

        # Number of variables
        num_vars = len(metrics)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]  # Complete the loop

        for method in common_methods:
            if method not in df['method'].values:
                continue

            values = []
            for metric in metrics:
                val = df[df['method'] == method][metric].mean()
                # Normalize to 0-1 range for better visualization
                max_val = df[metric].max()
                values.append(val / max_val if max_val > 0 else 0)
            values += values[:1]  # Complete the loop

            ax.plot(angles, values, 'o-', linewidth=2,
                   label=method, color=METHOD_COLORS.get(method, '#95a5a6'))
            ax.fill(angles, values, alpha=0.1, color=METHOD_COLORS.get(method, '#95a5a6'))

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, size=9)
        ax.set_title(f'{DATASET_NAMES.get(dataset_name, dataset_name)}', pad=20)

    # Add legend to the last subplot
    axes[-1].legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig(output_dir / "fig_radar_comparison.png")
    plt.savefig(output_dir / "fig_radar_comparison.pdf")
    plt.close()
    print("Saved: fig_radar_comparison.png/pdf")


def plot_answer_f1_detailed(results: dict, output_dir: Path):
    """Create detailed Answer F1 comparison with error bars."""

    fig, ax = plt.subplots(figsize=(12, 6))

    common_methods = ['Regular_RAG', 'CRAG', 'CompAct' or 'REAR', 'RECOMP', 'AutoCompressor']
    datasets = list(results.keys())

    x = np.arange(len(datasets))
    width = 0.15

    for i, method in enumerate(common_methods):
        means = []
        stds = []
        for dataset_name in datasets:
            df = results[dataset_name]
            if method in df['method'].values:
                method_df = df[df['method'] == method]
                means.append(method_df['answer_f1'].mean() * 100)  # Convert to percentage
                stds.append(method_df['answer_f1'].std() * 100)
            else:
                means.append(0)
                stds.append(0)

        offset = (i - len(common_methods)/2 + 0.5) * width
        bars = ax.bar(x + offset, means, width,
                     label=method,
                     color=METHOD_COLORS.get(method, '#95a5a6'),
                     yerr=stds,
                     capsize=3,
                     error_kw={'linewidth': 1})

    ax.set_xlabel('Dataset', fontsize=12)
    ax.set_ylabel('Answer F1 Score (%)', fontsize=12)
    ax.set_title('Answer F1 Performance Across Datasets', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_NAMES.get(d, d) for d in datasets])
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, max([results[d].groupby('method')['answer_f1'].mean().max() * 100 for d in datasets]) * 1.3)

    plt.tight_layout()
    plt.savefig(output_dir / "fig_answer_f1_detailed.png")
    plt.savefig(output_dir / "fig_answer_f1_detailed.pdf")
    plt.close()
    print("Saved: fig_answer_f1_detailed.png/pdf")


def plot_precision_recall_tradeoff(results: dict, output_dir: Path):
    """Plot precision vs recall trade-off for each method - one figure per dataset.

    Font sizes are set for publication quality when figures are placed at 0.49\\textwidth
    in an 11pt LaTeX document.
    """

    common_methods = ['Regular_RAG', 'CRAG', 'CompAct', 'RECOMP', 'AutoCompressor']

    # Method display names for cleaner labels
    method_display_names = {
        'Regular_RAG': 'Regular RAG',
        'CRAG': 'CRAG',
        'CompAct': 'CompAct',
        'RECOMP': 'RECOMP',
        'AutoCompressor': 'AutoCompressor'
    }

    for dataset_name, df in results.items():
        # Larger figure for better text scaling in paper
        fig, ax = plt.subplots(figsize=(8, 7))

        # Set font sizes for 11pt paper compatibility (at 0.49\textwidth)
        # Larger sizes to appear readable when scaled to half page width
        TITLE_SIZE = 22
        LABEL_SIZE = 20
        TICK_SIZE = 16
        ANNOTATION_SIZE = 16
        LEGEND_SIZE = 14

        precisions = []
        recalls = []
        methods_plotted = []
        points = []

        # First pass: collect all points
        for method in common_methods:
            if method not in df['method'].values:
                continue

            method_df = df[df['method'] == method]
            precision = method_df['answer_precision'].mean() * 100
            recall = method_df['answer_recall'].mean() * 100

            precisions.append(precision)
            recalls.append(recall)
            methods_plotted.append(method)
            points.append((recall, precision, method))

            ax.scatter(recall, precision,
                      s=300,  # Larger markers
                      color=METHOD_COLORS.get(method, '#95a5a6'),
                      label=method_display_names.get(method, method),
                      edgecolors='black',
                      linewidths=2,
                      zorder=5)

        # Second pass: add labels with collision avoidance
        for i, (recall, precision, method) in enumerate(points):
            # Default offset (to the right)
            offset_x, offset_y = 8, 8
            ha = 'left'  # horizontal alignment

            # Check for nearby points and adjust offset
            for j, (other_recall, other_precision, other_method) in enumerate(points):
                if i == j:
                    continue
                # Check if points are close (within 10% of each axis to account for long labels)
                if abs(recall - other_recall) < 10 and abs(precision - other_precision) < 10:
                    # Use left/right positioning to avoid overlap
                    if recall <= other_recall:
                        offset_x = -8  # Place to the left
                        ha = 'right'
                    else:
                        offset_x = 8  # Place to the right
                        ha = 'left'

            display_name = method_display_names.get(method, method)
            ax.annotate(display_name, (recall, precision),
                       textcoords="offset points",
                       xytext=(offset_x, offset_y),
                       fontsize=ANNOTATION_SIZE,
                       fontweight='medium',
                       ha=ha)

        ax.set_xlabel('Recall (%)', fontsize=LABEL_SIZE, fontweight='medium')
        ax.set_ylabel('Precision (%)', fontsize=LABEL_SIZE, fontweight='medium')
        ax.set_title(f'{DATASET_NAMES.get(dataset_name, dataset_name)}',
                    fontsize=TITLE_SIZE, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
        ax.grid(True, alpha=0.3, linewidth=0.8)

        # Set axis limits
        if precisions and recalls:
            max_val = max(max(precisions), max(recalls))

            # For wiki dataset, use fixed 0-based axes (data points are near 0)
            # For other datasets, use dynamic limits based on data range
            if dataset_name == 'wiki':
                axis_min = 0
                axis_max = max_val * 1.15  # 15% padding above max
            else:
                min_val = min(min(precisions), min(recalls))
                data_range = max_val - min_val
                padding = max(data_range * 0.20, 2.0)
                axis_min = max(0, min_val - padding)
                axis_max = max_val + padding

            ax.set_xlim(axis_min, axis_max)
            ax.set_ylim(axis_min, axis_max)

            # Add diagonal line (P=R) within the visible range
            ax.plot([axis_min, axis_max], [axis_min, axis_max], 'k--',
                   alpha=0.4, linewidth=1.5, label='P=R')

        # Legend with larger font
        ax.legend(loc='best', fontsize=LEGEND_SIZE, framealpha=0.9)

        plt.tight_layout()

        # Create safe filename from dataset name
        safe_name = dataset_name.lower().replace(' ', '_')
        # Higher DPI for publication quality
        plt.savefig(output_dir / f"fig_precision_recall_{safe_name}.png",
                   dpi=300, bbox_inches='tight')
        plt.savefig(output_dir / f"fig_precision_recall_{safe_name}.pdf",
                   bbox_inches='tight')
        plt.close()
        print(f"Saved: fig_precision_recall_{safe_name}.png/pdf")


def plot_time_vs_performance(results: dict, output_dir: Path):
    """Plot time efficiency vs performance trade-off."""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    common_methods = ['Regular_RAG', 'CRAG', 'CompAct' or 'REAR', 'RECOMP', 'AutoCompressor']

    for idx, (dataset_name, df) in enumerate(results.items()):
        ax = axes[idx]

        for method in common_methods:
            if method not in df['method'].values:
                continue

            method_df = df[df['method'] == method]
            f1 = method_df['answer_f1'].mean() * 100
            time_avg = method_df['total_time'].mean()

            ax.scatter(time_avg, f1,
                      s=150,
                      color=METHOD_COLORS.get(method, '#95a5a6'),
                      label=method,
                      edgecolors='black',
                      linewidths=1)

            ax.annotate(method, (time_avg, f1),
                       textcoords="offset points",
                       xytext=(5, 5),
                       fontsize=8)

        ax.set_xlabel('Average Time (seconds)')
        ax.set_ylabel('Answer F1 (%)')
        ax.set_title(f'{DATASET_NAMES.get(dataset_name, dataset_name)}')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "fig_time_performance.png")
    plt.savefig(output_dir / "fig_time_performance.pdf")
    plt.close()
    print("Saved: fig_time_performance.png/pdf")


def plot_boxplots(results: dict, output_dir: Path):
    """Create box plots showing distribution of Answer F1 scores."""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, (dataset_name, df) in enumerate(results.items()):
        ax = axes[idx]

        # Filter to common methods
        common_methods = ['Regular_RAG', 'CRAG', 'CompAct' or 'REAR', 'RECOMP', 'AutoCompressor']
        plot_df = df[df['method'].isin(common_methods)].copy()
        plot_df['answer_f1_pct'] = plot_df['answer_f1'] * 100

        # Create boxplot with custom colors
        bp = ax.boxplot([plot_df[plot_df['method'] == m]['answer_f1_pct'].values
                        for m in common_methods if m in plot_df['method'].values],
                       labels=[m for m in common_methods if m in plot_df['method'].values],
                       patch_artist=True)

        # Color the boxes
        for patch, method in zip(bp['boxes'], [m for m in common_methods if m in plot_df['method'].values]):
            patch.set_facecolor(METHOD_COLORS.get(method, '#95a5a6'))
            patch.set_alpha(0.7)

        ax.set_xlabel('Method')
        ax.set_ylabel('Answer F1 (%)')
        ax.set_title(f'{DATASET_NAMES.get(dataset_name, dataset_name)}')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "fig_f1_boxplots.png")
    plt.savefig(output_dir / "fig_f1_boxplots.pdf")
    plt.close()
    print("Saved: fig_f1_boxplots.png/pdf")


def statistical_analysis(results: dict, output_dir: Path):
    """Perform statistical tests and create analysis report."""

    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("STATISTICAL ANALYSIS REPORT")
    report_lines.append("RAG Methods Comparison Across Multi-hop QA Datasets")
    report_lines.append("=" * 80)
    report_lines.append("")

    common_methods = ['Regular_RAG', 'CRAG', 'CompAct' or 'REAR', 'RECOMP', 'AutoCompressor']

    for dataset_name, df in results.items():
        report_lines.append(f"\n{'='*60}")
        report_lines.append(f"Dataset: {DATASET_NAMES.get(dataset_name, dataset_name)}")
        report_lines.append(f"{'='*60}")
        report_lines.append(f"Total samples: {len(df)}")
        report_lines.append(f"Questions per method: {len(df) // df['method'].nunique()}")

        # Best method for each metric
        report_lines.append("\n--- Best Performing Methods ---")
        metrics = ['answer_f1', 'answer_em', 'bleu_4', 'rouge_l_f', 'sacrebleu', 'bert_score']
        for metric in metrics:
            best_method = df.groupby('method')[metric].mean().idxmax()
            best_value = df.groupby('method')[metric].mean().max()
            report_lines.append(f"  {metric}: {best_method} ({best_value:.4f})")

        # Pairwise t-tests for Answer F1
        report_lines.append("\n--- Pairwise T-Tests (Answer F1) ---")
        available_methods = [m for m in common_methods if m in df['method'].values]

        for i, method1 in enumerate(available_methods):
            for method2 in available_methods[i+1:]:
                f1_1 = df[df['method'] == method1]['answer_f1'].values
                f1_2 = df[df['method'] == method2]['answer_f1'].values

                t_stat, p_value = stats.ttest_ind(f1_1, f1_2)
                significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""

                report_lines.append(f"  {method1} vs {method2}: t={t_stat:.3f}, p={p_value:.4f} {significance}")

        # Effect sizes (Cohen's d)
        report_lines.append("\n--- Effect Sizes (Cohen's d for Answer F1) ---")
        baseline_f1 = df[df['method'] == 'Regular_RAG']['answer_f1'].values
        baseline_mean = baseline_f1.mean()
        baseline_std = baseline_f1.std()

        for method in available_methods:
            if method == 'Regular_RAG':
                continue
            method_f1 = df[df['method'] == method]['answer_f1'].values
            cohens_d = (method_f1.mean() - baseline_mean) / np.sqrt((method_f1.std()**2 + baseline_std**2) / 2)
            effect_size = "large" if abs(cohens_d) > 0.8 else "medium" if abs(cohens_d) > 0.5 else "small"
            report_lines.append(f"  {method} vs Regular_RAG: d={cohens_d:.3f} ({effect_size})")

    # Cross-dataset analysis
    report_lines.append(f"\n{'='*60}")
    report_lines.append("CROSS-DATASET ANALYSIS")
    report_lines.append(f"{'='*60}")

    # Method ranking across datasets
    report_lines.append("\n--- Method Rankings by Answer F1 ---")
    for dataset_name, df in results.items():
        rankings = df.groupby('method')['answer_f1'].mean().sort_values(ascending=False)
        report_lines.append(f"\n{DATASET_NAMES.get(dataset_name, dataset_name)}:")
        for rank, (method, score) in enumerate(rankings.items(), 1):
            report_lines.append(f"  {rank}. {method}: {score*100:.2f}%")

    # Dataset difficulty comparison
    report_lines.append("\n--- Dataset Difficulty (by Average Answer F1) ---")
    for dataset_name, df in results.items():
        avg_f1 = df['answer_f1'].mean() * 100
        report_lines.append(f"  {DATASET_NAMES.get(dataset_name, dataset_name)}: {avg_f1:.2f}%")

    # Save report
    report_text = "\n".join(report_lines)
    with open(output_dir / "statistical_analysis_report.txt", 'w') as f:
        f.write(report_text)

    print(report_text)
    return report_text


def create_combined_figure(results: dict, output_dir: Path):
    """Create a single combined figure suitable for paper."""

    fig = plt.figure(figsize=(16, 12))

    # Grid spec for custom layout
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    common_methods = ['Regular_RAG', 'CRAG', 'CompAct' or 'REAR', 'RECOMP', 'AutoCompressor']
    datasets = list(results.keys())

    # Row 1: Answer F1 bar charts for each dataset
    for idx, (dataset_name, df) in enumerate(results.items()):
        ax = fig.add_subplot(gs[0, idx])

        method_f1 = df.groupby('method')['answer_f1'].mean() * 100
        method_f1 = method_f1.reindex([m for m in common_methods if m in method_f1.index])

        colors = [METHOD_COLORS.get(m, '#95a5a6') for m in method_f1.index]
        bars = ax.bar(range(len(method_f1)), method_f1.values, color=colors)

        ax.set_xticks(range(len(method_f1)))
        ax.set_xticklabels([m.replace('_', '\n') for m in method_f1.index], rotation=0, fontsize=8)
        ax.set_ylabel('Answer F1 (%)')
        ax.set_title(f'{DATASET_NAMES.get(dataset_name, dataset_name)}')
        ax.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar, val in zip(bars, method_f1.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f'{val:.1f}', ha='center', va='bottom', fontsize=8)

    # Row 2: Heatmap of all metrics
    ax_heat = fig.add_subplot(gs[1, :])

    # Build matrix: methods x (dataset_metric combinations)
    metrics = ['answer_f1', 'bleu_4', 'rouge_l_f', 'bert_score']
    metric_labels = ['F1', 'BLEU-4', 'ROUGE-L', 'BERT']

    heat_data = []
    col_labels = []

    for dataset_name in datasets:
        df = results[dataset_name]
        for metric, label in zip(metrics, metric_labels):
            col_labels.append(f"{DATASET_NAMES.get(dataset_name, dataset_name)[:6]}\n{label}")
            col_data = []
            for method in common_methods:
                if method in df['method'].values:
                    val = df[df['method'] == method][metric].mean()
                else:
                    val = 0
                col_data.append(val)
            heat_data.append(col_data)

    heat_matrix = np.array(heat_data).T

    sns.heatmap(heat_matrix,
                annot=True,
                fmt='.3f',
                cmap='RdYlGn',
                xticklabels=col_labels,
                yticklabels=common_methods,
                ax=ax_heat,
                cbar_kws={'shrink': 0.5})
    ax_heat.set_title('Performance Matrix: Methods × (Dataset × Metric)')

    # Row 3: Precision-Recall and Time-Performance scatter
    ax_pr = fig.add_subplot(gs[2, 0:2])
    ax_time = fig.add_subplot(gs[2, 2])

    # Precision-Recall scatter (combined)
    markers = {'hotpot': 'o', 'wiki': 's', 'musique': '^'}

    all_precisions = []
    all_recalls = []

    for dataset_name, df in results.items():
        for method in common_methods:
            if method not in df['method'].values:
                continue
            method_df = df[df['method'] == method]
            precision = method_df['answer_precision'].mean() * 100
            recall = method_df['answer_recall'].mean() * 100

            all_precisions.append(precision)
            all_recalls.append(recall)

            ax_pr.scatter(recall, precision,
                         s=100,
                         color=METHOD_COLORS.get(method, '#95a5a6'),
                         marker=markers[dataset_name],
                         alpha=0.7)

    ax_pr.set_xlabel('Recall (%)')
    ax_pr.set_ylabel('Precision (%)')
    ax_pr.set_title('Precision vs Recall (shape=dataset, color=method)')
    ax_pr.grid(True, alpha=0.3)

    # Set axis limits based on data range (don't start from 0)
    if all_precisions and all_recalls:
        min_val = min(min(all_precisions), min(all_recalls))
        max_val = max(max(all_precisions), max(all_recalls))
        data_range = max_val - min_val
        # Use larger padding (20%) to ensure circles at edges are fully visible
        padding = max(data_range * 0.20, 2.0)
        axis_min = max(0, min_val - padding)
        axis_max = max_val + padding
        ax_pr.set_xlim(axis_min, axis_max)
        ax_pr.set_ylim(axis_min, axis_max)
        # Add diagonal line
        ax_pr.plot([axis_min, axis_max], [axis_min, axis_max], 'k--', alpha=0.3)

    # Add legend
    from matplotlib.lines import Line2D
    method_handles = [Line2D([0], [0], marker='o', color='w',
                            markerfacecolor=METHOD_COLORS.get(m, '#95a5a6'),
                            markersize=8, label=m) for m in common_methods]
    dataset_handles = [Line2D([0], [0], marker=markers[d], color='gray',
                             markersize=8, label=DATASET_NAMES.get(d, d)) for d in datasets]
    ax_pr.legend(handles=method_handles + dataset_handles, loc='lower right', fontsize=7)

    # Time vs Performance (HotpotQA only for clarity)
    df = results['hotpot']
    for method in common_methods:
        if method not in df['method'].values:
            continue
        method_df = df[df['method'] == method]
        f1 = method_df['answer_f1'].mean() * 100
        time_avg = method_df['total_time'].mean()

        ax_time.scatter(time_avg, f1,
                       s=150,
                       color=METHOD_COLORS.get(method, '#95a5a6'),
                       edgecolors='black',
                       linewidths=1)
        ax_time.annotate(method.replace('_', '\n'), (time_avg, f1),
                        textcoords="offset points",
                        xytext=(5, 5),
                        fontsize=7)

    ax_time.set_xlabel('Avg Time (s)')
    ax_time.set_ylabel('Answer F1 (%)')
    ax_time.set_title('Time vs Performance\n(HotpotQA)')
    ax_time.grid(True, alpha=0.3)

    plt.suptitle('RAG Methods Comparison: Multi-hop Question Answering', fontsize=14, y=1.02)
    plt.savefig(output_dir / "fig_combined_paper.png", bbox_inches='tight')
    plt.savefig(output_dir / "fig_combined_paper.pdf", bbox_inches='tight')
    plt.close()
    print("Saved: fig_combined_paper.png/pdf")


def main():
    """Main analysis function."""

    base_path = Path("/Users/yalpdemir/Dev/crag/results/test_new_metrics")
    output_dir = base_path / "analysis_output_noprompt_two"
    output_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("RAG Methods Comprehensive Analysis")
    print("=" * 60)

    # Load results
    results = load_results(base_path)

    if not results:
        print("No results found!")
        return

    print(f"\nLoaded {len(results)} datasets")
    print(f"Output directory: {output_dir}")

    # Create tables
    print("\n--- Creating Tables ---")
    create_summary_table(results, output_dir)
    create_main_metrics_table(results, output_dir)

    # Create figures
    print("\n--- Creating Figures ---")
    plot_metrics_comparison_bar(results, output_dir)
    plot_method_ranking_heatmap(results, output_dir)
    plot_radar_charts(results, output_dir)
    plot_answer_f1_detailed(results, output_dir)
    plot_precision_recall_tradeoff(results, output_dir)
    plot_time_vs_performance(results, output_dir)
    plot_boxplots(results, output_dir)
    create_combined_figure(results, output_dir)

    # Statistical analysis
    print("\n--- Statistical Analysis ---")
    statistical_analysis(results, output_dir)

    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print(f"Output saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
