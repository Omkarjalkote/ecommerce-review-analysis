"""
End-to-End Execution Script for Regional E-Commerce Review Analysis Pipeline.
Processes 1,000 electronics reviews, tags customer feedback attributes, exports structured CSV/JSON,
and generates publication-ready visualization charts for dashboards.
"""

from __future__ import annotations
import sys
import argparse
from pathlib import Path
from collections import Counter
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tagger import ReviewTagger
from src.visualizer import TagDistributionVisualizer
from config.pipeline_config import TagTaxonomyManager


def derive_sentiment_category(tags: list[str]) -> str:
    """Categorizes overall review sentiment based on assigned tags."""
    if not tags:
        return "Neutral / Untagged"
    
    pos_count = sum(1 for t in tags if "good" in t.lower() or t in ["Fast Delivery", "Value for Money"])
    neg_count = sum(1 for t in tags if any(k in t.lower() for k in ["issue", "late", "bad", "overpriced", "fake", "problem"]))
    
    if pos_count > 0 and neg_count > 0:
        return "Mixed Feedback"
    elif pos_count > 0:
        return "Positive Sentiment"
    elif neg_count > 0:
        return "Negative Sentiment"
    return "Neutral"


def main():
    parser = argparse.ArgumentParser(description="Indian E-Commerce Review Analysis NLP Pipeline")
    parser.add_argument("--input-csv", type=str, default=str(PROJECT_ROOT / "data" / "raw_reviews_1000.csv"),
                        help="Path to input raw reviews CSV")
    parser.add_argument("--output-csv", type=str, default=str(PROJECT_ROOT / "reports" / "tagged_reviews_1000.csv"),
                        help="Path to save tagged reviews CSV")
    parser.add_argument("--output-json", type=str, default=str(PROJECT_ROOT / "reports" / "tagged_reviews_1000.json"),
                        help="Path to save tagged reviews JSON")
    args = parser.parse_args()

    print("=" * 75)
    print("      INDIAN E-COMMERCE REVIEW TAGGING & ANALYSIS NLP PIPELINE")
    print("=" * 75)

    input_path = Path(args.input_csv)
    if not input_path.exists():
        print(f"Error: Input file {input_path} not found. Running dataset generator first...")
        from src.dataset_generator import generate_1000_reviews, generate_gold_test_100
        generate_1000_reviews(input_path)
        generate_gold_test_100(PROJECT_ROOT / "data" / "gold_test_100.json")

    print(f"Loading raw reviews dataset from: {input_path}")
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df):,} customer reviews.")

    # Initialize NLP tagger
    print("\nInitializing Rule-Based & Pattern-Driven spaCy NLP Tagger...")
    taxonomy_mgr = TagTaxonomyManager()
    tagger = ReviewTagger(taxonomy_manager=taxonomy_mgr)

    # Process reviews
    print(f"Tagging {len(df)} reviews across {len(taxonomy_mgr.tags)} feedback categories...")
    cleaned_texts = []
    predicted_tags_list = []
    tag_counts = []
    sentiments = []

    for idx, row in df.iterrows():
        text = str(row.get("review_text", ""))
        rating = row.get("star_rating")
        res = tagger.tag_text(text, rating)

        cleaned_texts.append(res["cleaned_text"])
        predicted_tags_list.append(res["tags"])
        tag_counts.append(len(res["tags"]))
        sentiments.append(derive_sentiment_category(res["tags"]))

    df["cleaned_text"] = cleaned_texts
    df["predicted_tags"] = predicted_tags_list
    df["tag_count"] = tag_counts
    df["sentiment_category"] = sentiments

    # Save outputs
    out_csv = Path(args.output_csv)
    out_json = Path(args.output_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Format tags for CSV
    df_csv_export = df.copy()
    df_csv_export["predicted_tags"] = df_csv_export["predicted_tags"].apply(lambda tags: ";".join(tags))
    df_csv_export.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\n[Saved CSV]: Tagged reviews exported to -> {out_csv}")

    # Format JSON
    df.to_json(out_json, orient="records", indent=2, force_ascii=False)
    print(f"[Saved JSON]: Structured JSON exported to -> {out_json}")

    # Generate visual charts
    print("\nGenerating publication-quality charts using Seaborn and Matplotlib...")
    visualizer = TagDistributionVisualizer(output_dir=PROJECT_ROOT / "reports" / "figures")

    bar_path = visualizer.plot_tag_frequency_bar(df, tag_column="predicted_tags")
    print(f"  - Bar Chart: {bar_path.name}")

    pie_path = visualizer.plot_tag_frequency_pie(df, tag_column="predicted_tags")
    print(f"  - Pie/Donut Chart: {pie_path.name}")

    heatmap_path = visualizer.plot_tag_cooccurrence_heatmap(df, tag_column="predicted_tags")
    print(f"  - Co-occurrence Heatmap: {heatmap_path.name}")

    rating_chart_path = visualizer.plot_rating_vs_tag(df, tag_column="predicted_tags", rating_column="star_rating")
    print(f"  - Rating Analysis Chart: {rating_chart_path.name}")

    # Summary Statistics
    all_assigned_tags = [t for tags in df["predicted_tags"] for t in tags]
    tag_counter = Counter(all_assigned_tags)

    print("\n" + "=" * 75)
    print("                     EXECUTIVE SUMMARY & INSIGHTS")
    print("=" * 75)
    print(f"Total Reviews Analyzed:      {len(df):,}")
    print(f"Total Tag Annotations Made:  {len(all_assigned_tags):,}")
    print(f"Average Tags Per Review:     {len(all_assigned_tags) / len(df):.2f}")
    print(f"Reviews with >= 1 Tag:       {(df['tag_count'] > 0).sum():,} ({(df['tag_count'] > 0).mean() * 100:.1f}%)")
    print("-" * 75)

    print("\nTop 5 Customer Pain Points (Negative Issues):")
    neg_tags = [
        (t, cnt) for t, cnt in tag_counter.most_common()
        if any(neg in t.lower() for neg in ["issue", "late", "bad", "overpriced", "fake", "problem"])
    ][:5]
    for rank, (tag, cnt) in enumerate(neg_tags, start=1):
        pct = (cnt / len(df)) * 100
        print(f"  {rank}. {tag:<25} : {cnt:>4} reviews ({pct:.1f}%)")

    print("\nTop 5 Product & Service Strengths (Positive Drivers):")
    pos_tags = [
        (t, cnt) for t, cnt in tag_counter.most_common()
        if not any(neg in t.lower() for neg in ["issue", "late", "bad", "overpriced", "fake", "problem"])
    ][:5]
    for rank, (tag, cnt) in enumerate(pos_tags, start=1):
        pct = (cnt / len(df)) * 100
        print(f"  {rank}. {tag:<25} : {cnt:>4} reviews ({pct:.1f}%)")

    print("\nSentiment Distribution:")
    for sent, count in df["sentiment_category"].value_counts().items():
        print(f"  - {sent:<20} : {count:>4} ({count / len(df) * 100:.1f}%)")
    print("=" * 75)
    print("Pipeline execution completed successfully!\n")


if __name__ == "__main__":
    main()
