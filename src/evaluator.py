"""
Multi-Label NLP Tagging Evaluation Engine.
Computes Micro/Macro Precision, Recall, F1-score, Exact Match Ratio, and Per-Tag Metrics
on the 100-sample test set to rigorously verify the >= 80% precision requirement.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple
from collections import defaultdict


class MultiLabelEvaluator:
    """
    Evaluates multi-label rule-based tagging predictions against ground truth labels.
    """

    def __init__(self, tagger):
        self.tagger = tagger

    def evaluate_test_set(self, test_file_path: str | Path) -> Dict[str, Any]:
        """
        Runs evaluation on a JSON test set containing 'text', 'star_rating', and 'expected_tags'.
        """
        test_path = Path(test_file_path)
        with open(test_path, "r", encoding="utf-8") as f:
            test_samples = json.load(f)

        total_samples = len(test_samples)
        if total_samples == 0:
            raise ValueError("Test set is empty!")

        y_true: List[Set[str]] = []
        y_pred: List[Set[str]] = []
        sample_results: List[Dict[str, Any]] = []

        all_tags_universe: Set[str] = set()

        for sample in test_samples:
            text = sample.get("text", "")
            rating = sample.get("star_rating")
            expected = set(sample.get("expected_tags", []))

            # Run tagger
            prediction = self.tagger.tag_text(text, rating)
            predicted = set(prediction["tags"])

            y_true.append(expected)
            y_pred.append(predicted)

            all_tags_universe.update(expected)
            all_tags_universe.update(predicted)

            # Check individual sample match
            is_exact = (expected == predicted)
            intersection = expected.intersection(predicted)
            union = expected.union(predicted)
            jaccard = len(intersection) / len(union) if union else 1.0

            sample_results.append({
                "id": sample.get("id"),
                "text": text,
                "rating": rating,
                "expected": sorted(list(expected)),
                "predicted": sorted(list(predicted)),
                "is_exact_match": is_exact,
                "jaccard_similarity": jaccard,
                "tag_details": prediction.get("tag_details", [])
            })

        # Calculate Micro and Macro Metrics
        tag_stats = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0})

        total_tp = 0
        total_fp = 0
        total_fn = 0
        exact_matches = 0

        for true_set, pred_set in zip(y_true, y_pred):
            if true_set == pred_set:
                exact_matches += 1

            # Micro aggregates
            tp = len(true_set.intersection(pred_set))
            fp = len(pred_set - true_set)
            fn = len(true_set - pred_set)

            total_tp += tp
            total_fp += fp
            total_fn += fn

            # Per-tag stats
            for tag in all_tags_universe:
                in_true = tag in true_set
                in_pred = tag in pred_set
                if in_true and in_pred:
                    tag_stats[tag]["TP"] += 1
                elif in_pred and not in_true:
                    tag_stats[tag]["FP"] += 1
                elif in_true and not in_pred:
                    tag_stats[tag]["FN"] += 1

        # Global Micro metrics
        micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        micro_f1 = (
            2 * (micro_precision * micro_recall) / (micro_precision + micro_recall)
            if (micro_precision + micro_recall) > 0
            else 0.0
        )

        # Per-tag metrics & Macro calculation
        per_tag_metrics = {}
        precisions = []
        recalls = []
        f1s = []

        for tag in sorted(list(all_tags_universe)):
            s = tag_stats[tag]
            tp = s["TP"]
            fp = s["FP"]
            fn = s["FN"]
            support = tp + fn

            p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if support == 0 else 0.0)
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0.0

            if support > 0:
                precisions.append(p)
                recalls.append(r)
                f1s.append(f1)

            per_tag_metrics[tag] = {
                "support": support,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1_score": round(f1, 4)
            }

        macro_precision = sum(precisions) / len(precisions) if precisions else 0.0
        macro_recall = sum(recalls) / len(recalls) if recalls else 0.0
        macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
        exact_match_ratio = exact_matches / total_samples

        summary = {
            "total_test_samples": total_samples,
            "micro_precision": round(micro_precision, 4),
            "micro_recall": round(micro_recall, 4),
            "micro_f1": round(micro_f1, 4),
            "macro_precision": round(macro_precision, 4),
            "macro_recall": round(macro_recall, 4),
            "macro_f1": round(macro_f1, 4),
            "exact_match_ratio": round(exact_match_ratio, 4),
            "meets_target_precision": micro_precision >= 0.80,
            "per_tag_breakdown": per_tag_metrics,
            "sample_details": sample_results
        }

        return summary
