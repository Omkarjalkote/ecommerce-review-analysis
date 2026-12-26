"""
Interactive CLI Demo & Customization Showcase for E-Commerce Review Tagging.
Allows testing custom input reviews, demonstrating negation resolution, and dynamically adding tags.
"""

from __future__ import annotations
import sys
import json
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tagger import ReviewTagger
from config.pipeline_config import TagTaxonomyManager


def demonstrate_negation_handling(tagger: ReviewTagger):
    print("\n" + "=" * 70)
    print("        DEMONSTRATION: INTELLIGENT NEGATION HANDLING")
    print("=" * 70)

    test_pairs = [
        ("Good Battery Life vs Negated", "Battery is very good, lasts whole day.", "The battery is not good at all, drains in 2 hours."),
        ("Fast Delivery vs Negated", "Super fast delivery, reached in 1 day.", "Delivery was not fast, took 12 days to arrive."),
        ("Suppressed Issue vs Real Issue", "Delivery boy was late, delayed shipment.", "The delivery was not delayed, arrived right on schedule."),
        ("Packaging Issue vs Negated", "Broken seal and damaged box received.", "Packaging was not damaged, intact seal and clean box."),
        ("Audio Quality vs Negated", "Crystal clear audio with deep punchy bass.", "Sound is not clear, crackling audio with low volume.")
    ]

    for title, pos_review, neg_review in test_pairs:
        print(f"\n--- {title} ---")
        res_a = tagger.tag_text(pos_review)
        res_b = tagger.tag_text(neg_review)
        print(f"Review A: \"{pos_review}\"")
        print(f"  -> Predicted Tags: {res_a['tags']}")
        print(f"Review B: \"{neg_review}\"")
        print(f"  -> Predicted Tags: {res_b['tags']}")
        print(f"  -> Negation Details: {json.dumps(res_b['tag_details'], indent=4)}")


def demonstrate_taxonomy_customization(tagger: ReviewTagger):
    print("\n" + "=" * 70)
    print("     DEMONSTRATION: DYNAMIC TAG DICTIONARY CUSTOMIZATION")
    print("=" * 70)

    mgr = tagger.taxonomy_mgr
    new_tag = "Display Issue"

    print(f"1. Checking if '{new_tag}' exists in active taxonomy: {new_tag in mgr.tags}")

    print(f"2. Adding custom tag '{new_tag}' with phrases and regex patterns...")
    mgr.add_tag(
        tag_name=new_tag,
        category="Display & Screen",
        polarity="negative",
        phrases=[
            "screen flickering", "display problem", "dead pixels",
            "yellow tint screen", "green line on screen", "touch not responsive"
        ],
        regex_patterns=[
            r"\b(screen|display)\s*(flicker(s|ing)?|issu(e|es)|problem(s)?|damage(d)?)\b",
            r"\b(green\s*line\s*on\s*(screen|display))\b"
        ],
        negation_action="suppress"
    )

    tagger.reload_taxonomy()
    print(f"3. Taxonomy reloaded! '{new_tag}' is now active.")

    sample_review = "After 3 days of usage, I saw a green line on screen and screen flickering issue."
    res = tagger.tag_text(sample_review)
    print(f"\nTesting newly added tag on sample review:")
    print(f"Review: \"{sample_review}\"")
    print(f"Predicted Tags: {res['tags']}")
    print(f"Tag Details: {res['tag_details']}")


if __name__ == "__main__":
    tagger = ReviewTagger()
    demonstrate_negation_handling(tagger)
    demonstrate_taxonomy_customization(tagger)
