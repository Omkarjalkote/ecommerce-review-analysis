"""
Data Visualizer for E-commerce Review Tagging Distribution.
Generates publication-quality charts using Seaborn and Matplotlib:
- Horizontal Bar Chart of Tag Frequencies
- Donut/Pie Chart of Feedback Categories & Top Tags
- Tag Co-occurrence Correlation Heatmap
- Star Rating vs Tag Distribution
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Set styling
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10


class TagDistributionVisualizer:
    """
    Renders and exports visual charts summarizing review tagging outcomes.
    """

    def __init__(self, output_dir: Optional[str | Path] = None):
        self.output_dir = Path(output_dir) if output_dir else Path(__file__).parent.parent / "reports" / "figures"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_tag_frequency_bar(
        self,
        df: pd.DataFrame,
        tag_column: str = "predicted_tags",
        filename: str = "tag_frequency_bar.png"
    ) -> Path:
        """
        Creates a sorted horizontal bar chart showing frequency of each feedback tag.
        """
        all_tags = []
        for tags in df[tag_column]:
            if isinstance(tags, list):
                all_tags.extend(tags)
            elif isinstance(tags, str) and tags.strip():
                all_tags.extend([t.strip() for t in tags.split(";") if t.strip()])

        counts = Counter(all_tags)
        tag_df = pd.DataFrame(counts.items(), columns=["Tag", "Frequency"]).sort_values(
            by="Frequency", ascending=True
        )

        plt.figure(figsize=(10, 7), dpi=300)
        colors = [
            "#e74c3c" if any(neg in tag.lower() for neg in ["issue", "late", "bad", "overpriced", "fake", "problem"])
            else "#2ecc71" for tag in tag_df["Tag"]
        ]

        bars = plt.barh(tag_df["Tag"], tag_df["Frequency"], color=colors, edgecolor="black", alpha=0.85)

        for bar in bars:
            w = bar.get_width()
            plt.text(w + 3, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", ha="left", fontsize=9, fontweight="bold")

        plt.title("Distribution of Customer Feedback Tags (1,000 Electronics Reviews)", fontsize=13, fontweight="bold", pad=15)
        plt.xlabel("Review Count / Frequency", fontsize=11, fontweight="bold")
        plt.ylabel("Feedback Tag", fontsize=11, fontweight="bold")
        plt.xlim(0, max(tag_df["Frequency"]) * 1.15)
        plt.tight_layout()

        out_path = self.output_dir / filename
        plt.savefig(out_path, dpi=300)
        plt.close()
        return out_path

    def plot_tag_frequency_pie(
        self,
        df: pd.DataFrame,
        tag_column: str = "predicted_tags",
        top_n: int = 8,
        filename: str = "tag_frequency_pie.png"
    ) -> Path:
        """
        Creates a clean donut/pie chart of the top N feedback tags with percentages.
        """
        all_tags = []
        for tags in df[tag_column]:
            if isinstance(tags, list):
                all_tags.extend(tags)
            elif isinstance(tags, str) and tags.strip():
                all_tags.extend([t.strip() for t in tags.split(";") if t.strip()])

        counts = Counter(all_tags)
        most_common = counts.most_common(top_n)
        other_count = sum(cnt for tag, cnt in counts.items() if tag not in dict(most_common))

        labels = [tag for tag, cnt in most_common]
        values = [cnt for tag, cnt in most_common]
        if other_count > 0:
            labels.append("Other Tags")
            values.append(other_count)

        palette = sns.color_palette("Set2", len(labels))

        plt.figure(figsize=(9, 7), dpi=300)
        wedges, texts, autotexts = plt.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=140,
            colors=palette,
            pctdistance=0.8,
            wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2)
        )

        for at in autotexts:
            at.set_fontsize(9)
            at.set_fontweight("bold")

        plt.title("Proportion of Top Feedback Categories & Attributes", fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()

        out_path = self.output_dir / filename
        plt.savefig(out_path, dpi=300)
        plt.close()
        return out_path

    def plot_tag_cooccurrence_heatmap(
        self,
        df: pd.DataFrame,
        tag_column: str = "predicted_tags",
        top_n: int = 10,
        filename: str = "tag_cooccurrence_heatmap.png"
    ) -> Path:
        """
        Generates a co-occurrence correlation matrix heatmap showing tags appearing together.
        """
        # Collect top N tags
        all_tags = []
        for tags in df[tag_column]:
            if isinstance(tags, list):
                all_tags.extend(tags)
            elif isinstance(tags, str) and tags.strip():
                all_tags.extend([t.strip() for t in tags.split(";") if t.strip()])

        counts = Counter(all_tags)
        top_tags = [t for t, _ in counts.most_common(top_n)]

        matrix = pd.DataFrame(0, index=top_tags, columns=top_tags)

        for tags in df[tag_column]:
            tag_list = tags if isinstance(tags, list) else [t.strip() for t in str(tags).split(";") if t.strip()]
            for t1 in tag_list:
                if t1 in top_tags:
                    for t2 in tag_list:
                        if t2 in top_tags:
                            matrix.loc[t1, t2] += 1

        plt.figure(figsize=(10, 8), dpi=300)
        sns.heatmap(matrix, annot=True, fmt="d", cmap="YlGnBu", cbar=True, square=True, linewidths=0.5)
        plt.title(f"Co-occurrence Heatmap of Top {top_n} Feedback Tags", fontsize=13, fontweight="bold", pad=15)
        plt.xticks(rotation=45, ha="right", fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        plt.tight_layout()

        out_path = self.output_dir / filename
        plt.savefig(out_path, dpi=300)
        plt.close()
        return out_path

    def plot_rating_vs_tag(
        self,
        df: pd.DataFrame,
        tag_column: str = "predicted_tags",
        rating_column: str = "star_rating",
        filename: str = "rating_vs_tag_analysis.png"
    ) -> Path:
        """
        Analyzes the average customer star rating associated with each feedback tag.
        """
        rows = []
        for _, row in df.iterrows():
            tags = row[tag_column]
            tag_list = tags if isinstance(tags, list) else [t.strip() for t in str(tags).split(";") if t.strip()]
            rating = float(row[rating_column])
            for t in tag_list:
                rows.append({"Tag": t, "Rating": rating})

        tag_ratings = pd.DataFrame(rows)
        if tag_ratings.empty:
            return self.output_dir / filename

        avg_df = tag_ratings.groupby("Tag")["Rating"].mean().reset_index().sort_values(by="Rating", ascending=True)

        plt.figure(figsize=(10, 7), dpi=300)
        colors = ["#e74c3c" if r < 3.0 else ("#f39c12" if r < 4.0 else "#27ae60") for r in avg_df["Rating"]]

        bars = plt.barh(avg_df["Tag"], avg_df["Rating"], color=colors, edgecolor="black", alpha=0.85)
        for bar in bars:
            w = bar.get_width()
            plt.text(w + 0.05, bar.get_y() + bar.get_height() / 2, f"{w:.2f}★", va="center", ha="left", fontsize=9, fontweight="bold")

        plt.axvline(3.0, color="gray", linestyle="--", alpha=0.7)
        plt.title("Average Customer Star Rating by Feedback Tag", fontsize=13, fontweight="bold", pad=15)
        plt.xlabel("Mean Star Rating (1.0 to 5.0)", fontsize=11, fontweight="bold")
        plt.ylabel("Feedback Tag", fontsize=11, fontweight="bold")
        plt.xlim(0, 5.5)
        plt.tight_layout()

        out_path = self.output_dir / filename
        plt.savefig(out_path, dpi=300)
        plt.close()
        return out_path
