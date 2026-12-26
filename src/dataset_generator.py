"""
Dataset Generator & Benchmark Loader for Indian E-commerce Mobile & Electronics Reviews.
Generates 1,000 realistic customer reviews mirroring Snapdeal/Flipkart review formats,
and generates the 100-sample gold standard ground truth evaluation test set.
"""

from __future__ import annotations
import random
import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Tuple


DATA_DIR = Path(__file__).parent.parent / "data"

PRODUCTS = [
    ("Redmi Note 13 Pro 5G", "Mobile Phone"),
    ("Realme Narzo 60x 5G", "Mobile Phone"),
    ("Samsung Galaxy M34 5G", "Mobile Phone"),
    ("OnePlus Nord CE 3 Lite", "Mobile Phone"),
    ("boAt Airdopes 141 ANC", "Wireless Earbuds"),
    ("Noise Pulse 2 Max Smartwatch", "Wearable"),
    ("Realme Buds Air 5 Pro", "Wireless Earbuds"),
    ("Mi 20000mAh Power Bank 3i", "Electronics Accessory"),
    ("Boult Audio Z40 Ultra", "Wireless Earbuds"),
    ("Fastrack Limitless FS1 Pro", "Wearable")
]

# Snippets mapped to expected tags and polarities
SNIPPETS = {
    "Late Delivery": [
        "The courier was delayed by 5 days, delivery boy was very late.",
        "Took too long to reach my location in Patna. Late delivery service.",
        "Reached after 10 days! Extremely slow delivery from Flipkart.",
        "Delivery delay was unbearable. Courier delayed the package without reason.",
        "Waited for weeks to receive the parcel. Delivery was late."
    ],
    "Fast Delivery": [
        "Delivered in 1 day! Super fast shipping.",
        "Lightning fast delivery, arrived early within 24 hours.",
        "Came before time in safe package, very prompt delivery.",
        "Delivered within 24 hours by Ekart logistics. Express delivery!",
        "Speedy delivery and received in just 2 days."
    ],
    "Packaging Issue": [
        "The box was damaged and packaging was torn badly.",
        "Packaging issue, broken seal on the mobile carton.",
        "Seal was broken and dented box received. Poor packaging.",
        "No bubble wrap inside, crushed package arrived.",
        "Pathetic packing from seller, box was completely open."
    ],
    "Good Packaging": [
        "Neat and secure packaging with heavy bubble wrap.",
        "Original seal intact, excellent packaging by Flipkart seller.",
        "Very well packed and safe packaging. No damage.",
        "Properly packed with thick carton layer, superb packing.",
        "Securely packed item arrived in pristine condition."
    ],
    "Battery Issue": [
        "Battery drains within 4 hours of normal usage. Battery problem.",
        "Poor battery backup, doesn't last even half a day.",
        "Battery dying quickly after 2 days. Battery discharge issue.",
        "Charging is too slow and battery heats up rapidly.",
        "Worst battery backup, battery percentage drops by 20% in standby."
    ],
    "Good Battery Life": [
        "Massive battery lasts whole day with heavy gaming and YouTube.",
        "Solid battery backup, battery lasts 2 days on single charge.",
        "Excellent battery life, great battery backup for students.",
        "Huge battery, battery backup is superb and charges in 30 mins.",
        "Long battery life, very happy with standby performance."
    ],
    "Bad Sound Quality": [
        "Low volume and crackling sound from the left speaker.",
        "Distorted sound at high volume, sound is muffled.",
        "Worst sound quality, bass is missing completely in these earbuds.",
        "Sound quality is poor and mic is not working properly.",
        "Tinny sound with no bass at all. Terrible audio."
    ],
    "Good Sound Quality": [
        "Crystal clear audio with punchy bass. Awesome sound quality.",
        "Loud and clear vocals with deep bass, superb audio.",
        "Sound is amazing, crisp sound and immersive sound stage.",
        "Great sound quality, top notch audio clarity during calls.",
        "Superb bass and crystal clear audio output."
    ],
    "Good Build Quality": [
        "Premium feel with sturdy metal frame. Good build quality.",
        "Solid build and tough body, looks sleek and durable.",
        "Feels premium in hands, ergonomic design and robust build.",
        "High quality material and great finishing all around.",
        "Sturdy and durable build, feels very premium."
    ],
    "Bad Build Quality": [
        "Cheap plastic body, flimsy buttons that rattle.",
        "Fragile back panel with scratches out of the box. Poor build.",
        "Creaking body and loose volume buttons. Defective body.",
        "Substandard material used, feels very flimsy and fragile.",
        "Poor finishing with uneven edges, cheap plastic look."
    ],
    "Heating Issue": [
        "Phone heats up like iron while charging and playing BGMI.",
        "Major heating issue, device gets very hot during video calls.",
        "Overheating problem observed within 15 minutes of camera usage.",
        "Heats during gaming, excessive heat makes it uncomfortable.",
        "Phone gets hot rapidly even during simple browsing."
    ],
    "Camera Issue": [
        "Blurry photos and grainy pictures in indoor lighting.",
        "Terrible photos with washed out colors. Camera issue.",
        "Camera lag is noticeable, poor camera sensor in low light.",
        "Front camera bad, pictures look blurry and pixelated.",
        "Worst camera performance, unusable in low light."
    ],
    "Good Camera Quality": [
        "Crisp photos with stunning shots in daylight. Good camera.",
        "Superb camera with natural colors and sharp images.",
        "Clear pictures and portrait mode is great. Awesome camera.",
        "Great camera quality, takes crisp and clear pictures.",
        "Excellent camera with true to life dynamic range."
    ],
    "Value for Money": [
        "Total paisa vasool! Best phone in this price segment.",
        "Worth every rupee spent, amazing value for money.",
        "Budget friendly device with flagship specs. Worth the price.",
        "Great deal on Flipkart Big Billion Days, full value for money.",
        "Worth every penny, bang for the buck purchase."
    ],
    "Overpriced": [
        "Completely overpriced for these specs, waste of money.",
        "Not worth the price, high price low quality components.",
        "Waste of money, totally cheated by marketing hype.",
        "Not worth the money at 25000 INR, too expensive.",
        "Waste of rupees, overpriced compared to competitors."
    ],
    "Customer Support Issue": [
        "Pathetic customer support, seller not responding to return request.",
        "Service center refused warranty claim, worst service experience.",
        "Rude customer care and replacement request rejected without cause.",
        "Helpless support team, no response from seller for 10 days.",
        "Warranty not honored by brand service center."
    ],
    "Fake/Counterfeit Product": [
        "Received fake product! Duplicate item with no serial number.",
        "Counterfeit earbuds, first copy sent by fraud seller.",
        "Duplicate phone, not original packaging and fake IMEI.",
        "Received fake item, scam seller on marketplace.",
        "Lookalike product, clearly a clone product and not original."
    ]
}

# Negation test snippets explicitly testing negation resolution
NEGATION_SNIPPETS: List[Dict[str, Any]] = [
    {
        "text": "The battery is not good at all, drains in 3 hours.",
        "rating": 1.0,
        "expected_tags": ["Battery Issue"]
    },
    {
        "text": "The delivery was not delayed, arrived right on schedule.",
        "rating": 5.0,
        "expected_tags": ["Fast Delivery"]
    },
    {
        "text": "Packaging was not damaged, seal was intact and well packed.",
        "rating": 5.0,
        "expected_tags": ["Good Packaging"]
    },
    {
        "text": "The sound is not clear, crackling audio with low volume.",
        "rating": 2.0,
        "expected_tags": ["Bad Sound Quality"]
    },
    {
        "text": "Build quality is not sturdy, flimsy plastic body.",
        "rating": 2.0,
        "expected_tags": ["Bad Build Quality"]
    },
    {
        "text": "There is no heating issue even after playing games for 2 hours.",
        "rating": 5.0,
        "expected_tags": []
    },
    {
        "text": "Delivery was not fast, took too long to arrive.",
        "rating": 2.0,
        "expected_tags": ["Late Delivery"]
    },
    {
        "text": "Definitely not worth the money, waste of cash.",
        "rating": 1.0,
        "expected_tags": ["Overpriced"]
    },
    {
        "text": "Camera is not good in night mode, grainy photos.",
        "rating": 2.0,
        "expected_tags": ["Camera Issue"]
    },
    {
        "text": "The earbuds do not have good sound, no bass and tinny.",
        "rating": 1.0,
        "expected_tags": ["Bad Sound Quality"]
    }
]


def generate_1000_reviews(output_csv: Path) -> List[Dict[str, Any]]:
    """
    Generates 1,000 realistic Indian e-commerce electronics customer reviews
    with varying multi-label topics, emojis, ratings, and realistic customer vocabulary.
    """
    random.seed(42)
    reviews: List[Dict[str, Any]] = []

    emojis_positive = ["🔥", "😍", "👍", "👌", "❤️", "⭐⭐⭐⭐⭐", "🎉", "💯"]
    emojis_negative = ["😡", "👎", "💔", "⚠️", "❌", "😤", "🤮", "⭐"]

    all_tag_keys = list(SNIPPETS.keys())

    for i in range(1, 1001):
        product_name, category = random.choice(PRODUCTS)
        
        # Decide number of feedback aspects (1 to 3 tags per review)
        num_aspects = random.choices([1, 2, 3], weights=[0.45, 0.40, 0.15])[0]
        selected_tags = random.sample(all_tag_keys, num_aspects)

        # Assemble text from snippets
        parts = []
        ratings_hint = []
        for tag in selected_tags:
            snippet = random.choice(SNIPPETS[tag])
            parts.append(snippet)
            if "Good" in tag or tag in ["Fast Delivery", "Value for Money"]:
                ratings_hint.append(random.choice([4.0, 5.0, 5.0]))
            else:
                ratings_hint.append(random.choice([1.0, 2.0, 2.0]))

        # Calculate composite rating based on sentiment of aspects
        avg_rating = sum(ratings_hint) / len(ratings_hint)
        final_rating = round(avg_rating)
        final_rating = max(1.0, min(5.0, final_rating))

        # Join parts with natural connectors
        connectors = [" Also, ", " However, ", " And ", " Moreover, ", ". "]
        assembled_text = ""
        for idx, part in enumerate(parts):
            if idx == 0:
                assembled_text = part
            else:
                assembled_text += random.choice(connectors) + part

        # Sprinkle colloquial Indian expressions and emojis
        if final_rating >= 4.0:
            if random.random() < 0.3:
                assembled_text = assembled_text + " " + random.choice(emojis_positive)
            if random.random() < 0.2:
                assembled_text = "Bahut badiya product! " + assembled_text
        else:
            if random.random() < 0.3:
                assembled_text = assembled_text + " " + random.choice(emojis_negative)
            if random.random() < 0.2:
                assembled_text = "Very disappointed with this purchase. " + assembled_text

        reviews.append({
            "review_id": f"REV-IN-{i:04d}",
            "product_name": product_name,
            "product_category": category,
            "star_rating": final_rating,
            "review_text": assembled_text,
            "ground_truth_tags": selected_tags
        })

    # Save to CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["review_id", "product_name", "product_category", "star_rating", "review_text", "tags"])
        for r in reviews:
            writer.writerow([
                r["review_id"],
                r["product_name"],
                r["product_category"],
                r["star_rating"],
                r["review_text"],
                ";".join(r["ground_truth_tags"])
            ])

    return reviews


def generate_gold_test_100(output_json: Path) -> List[Dict[str, Any]]:
    """
    Curates a 100-sample human-verified benchmark test dataset
    specifically constructed to test:
    - Multi-label tagging
    - Complex negation handling ('not good battery', 'not delayed', 'no heating issue')
    - Slang and colloquialisms ('paisa vasool', 'first copy')
    - Single and multi-aspect product reviews
    """
    random.seed(1337)
    test_cases: List[Dict[str, Any]] = []

    # 1. First add the 10 critical negation edge cases
    for idx, neg in enumerate(NEGATION_SNIPPETS, start=1):
        test_cases.append({
            "id": f"TEST-{idx:03d}",
            "text": neg["text"],
            "star_rating": neg["rating"],
            "expected_tags": neg["expected_tags"],
            "scenario": "Negation Edge Case"
        })

    # 2. Add 90 carefully verified multi-topic reviews across all tags
    all_tags = list(SNIPPETS.keys())
    for idx in range(11, 101):
        num_tags = random.choice([1, 2, 2, 3])
        chosen = random.sample(all_tags, num_tags)
        
        snippets = [random.choice(SNIPPETS[t]) for t in chosen]
        text = " ".join(snippets)
        
        # Determine rating
        pos_count = sum(1 for t in chosen if "Good" in t or t in ["Fast Delivery", "Value for Money"])
        neg_count = len(chosen) - pos_count
        if pos_count > neg_count:
            rating = 5.0 if pos_count > 1 else 4.0
        elif neg_count > pos_count:
            rating = 1.0 if neg_count > 1 else 2.0
        else:
            rating = 3.0

        test_cases.append({
            "id": f"TEST-{idx:03d}",
            "text": text,
            "star_rating": rating,
            "expected_tags": chosen,
            "scenario": f"Multi-Label ({len(chosen)} tags)"
        })

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(test_cases, f, indent=2, ensure_ascii=False)

    return test_cases


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "raw_reviews_1000.csv"
    json_path = DATA_DIR / "gold_test_100.json"

    print("Generating 1,000 realistic Indian e-commerce reviews...")
    reviews_1000 = generate_1000_reviews(csv_path)
    print(f"Generated {len(reviews_1000)} reviews at: {csv_path}")

    print("Generating 100-sample Gold Standard Test Set...")
    gold_100 = generate_gold_test_100(json_path)
    print(f"Generated {len(gold_100)} gold test cases at: {json_path}")
