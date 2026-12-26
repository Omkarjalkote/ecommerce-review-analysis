"""
Evaluation Test Runner for 100-Sample Benchmark.
Executes precision, recall, F1-score evaluation and verifies precision >= 80%.
"""

from __future__ import annotations
import sys
import json
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tagger import ReviewTagger
from src.evaluator import MultiLabelEvaluator


def run_evaluation():
    print("=" * 70)
    print("   RULE-BASED NLP REVIEW TAGGER: 100-SAMPLE BENCHMARK EVALUATION")
    print("=" * 70)

    test_file = PROJECT_ROOT / "data" / "gold_test_100.json"
    if not test_file.exists():
        print(f"Error: Test file not found at {test_file}")
        sys.exit(1)

    print("Initializing ReviewTagger (spaCy PhraseMatcher + Dependency Parser)...")
    tagger = ReviewTagger()
    evaluator = MultiLabelEvaluator(tagger)

    print(f"Running evaluation against {test_file.name}...")
    metrics = evaluator.evaluate_test_set(test_file)

    print("\n" + "-" * 70)
    print("                      GLOBAL EVALUATION METRICS")
    print("-" * 70)
    print(f"Total Test Samples Evaluated: {metrics['total_test_samples']}")
    print(f"Exact Match Ratio (Subset Accuracy): {metrics['exact_match_ratio'] * 100:.2f}%")
    print(f"Micro Precision:  {metrics['micro_precision'] * 100:.2f}%")
    print(f"Micro Recall:     {metrics['micro_recall'] * 100:.2f}%")
    print(f"Micro F1-Score:   {metrics['micro_f1'] * 100:.2f}%")
    print(f"Macro Precision:  {metrics['macro_precision'] * 100:.2f}%")
    print(f"Macro Recall:     {metrics['macro_recall'] * 100:.2f}%")
    print(f"Macro F1-Score:   {metrics['macro_f1'] * 100:.2f}%")
    print("-" * 70)

    target_met = metrics["micro_precision"] >= 0.80
    status_str = "PASSED (>= 80% Target)" if target_met else "FAILED (< 80% Target)"
    print(f"Precision Threshold Target: {status_str}")
    print("-" * 70)

    print("\nPer-Tag Performance Breakdown:")
    header = f"{'Tag Name':<25} | {'Support':<8} | {'Precision':<10} | {'Recall':<8} | {'F1-Score':<8}"
    print(header)
    print("-" * len(header))
    for tag, stats in metrics["per_tag_breakdown"].items():
        if stats["support"] > 0 or stats["TP"] > 0 or stats["FP"] > 0:
            print(f"{tag:<25} | {stats['support']:<8} | {stats['precision']*100:>8.1f}% | {stats['recall']*100:>6.1f}% | {stats['f1_score']*100:>6.1f}%")

    # Save detailed evaluation report
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "evaluation_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nDetailed evaluation results saved to: {report_path}")

    return metrics


if __name__ == "__main__":
    run_evaluation()
