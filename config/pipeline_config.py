"""
Pipeline Configuration and Dynamic Tag Dictionary Manager.
Allows programmatic and file-based customization of tags, keywords, patterns, and negation policies.
"""

from __future__ import annotations
import json
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional

DEFAULT_TAXONOMY_PATH = Path(__file__).parent / "tags_taxonomy.json"


class TagTaxonomyManager:
    """
    Manages loading, validating, customizing, and exporting the tag taxonomy.
    Supports dynamic runtime additions/modifications and CSV/JSON interchange.
    """

    def __init__(self, config_path: Optional[str | Path] = None):
        self.config_path = Path(config_path) if config_path else DEFAULT_TAXONOMY_PATH
        self.metadata: Dict[str, Any] = {}
        self.tags: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self, path: Optional[str | Path] = None) -> None:
        """Loads taxonomy from JSON file."""
        target_path = Path(path) if path else self.config_path
        if not target_path.exists():
            raise FileNotFoundError(f"Taxonomy configuration file not found at: {target_path}")

        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.metadata = data.get("taxonomy_metadata", {})
        self.tags = data.get("tags", {})

    def save(self, path: Optional[str | Path] = None) -> None:
        """Saves current taxonomy to JSON file."""
        target_path = Path(path) if path else self.config_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "taxonomy_metadata": self.metadata,
            "tags": self.tags
        }
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def add_tag(
        self,
        tag_name: str,
        category: str,
        polarity: str = "neutral",
        phrases: Optional[List[str]] = None,
        regex_patterns: Optional[List[str]] = None,
        opposite_tag: Optional[str] = None,
        negation_action: str = "suppress"
    ) -> None:
        """Dynamically add or update a feedback tag in the dictionary."""
        self.tags[tag_name] = {
            "category": category,
            "polarity": polarity.lower(),
            "opposite_tag": opposite_tag,
            "negation_action": negation_action.lower(),
            "phrases": [p.strip().lower() for p in (phrases or []) if p.strip()],
            "regex_patterns": regex_patterns or []
        }

    def add_phrases_to_tag(self, tag_name: str, phrases: List[str]) -> bool:
        """Add new keywords/phrases to an existing tag."""
        if tag_name not in self.tags:
            return False
        existing = set(self.tags[tag_name]["phrases"])
        for p in phrases:
            cleaned = p.strip().lower()
            if cleaned and cleaned not in existing:
                self.tags[tag_name]["phrases"].append(cleaned)
                existing.add(cleaned)
        return True

    def remove_tag(self, tag_name: str) -> bool:
        """Remove a tag from the active taxonomy."""
        if tag_name in self.tags:
            del self.tags[tag_name]
            return True
        return False

    def list_tags(self) -> List[str]:
        """Returns list of active tag names."""
        return list(self.tags.keys())

    def export_to_csv(self, csv_path: str | Path) -> None:
        """Exports taxonomy mappings to CSV for spreadsheet editing."""
        csv_file = Path(csv_path)
        csv_file.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Tag", "Category", "Polarity", "Opposite_Tag", "Negation_Action", "Phrases", "Regex_Patterns"])
            for tag, details in self.tags.items():
                writer.writerow([
                    tag,
                    details.get("category", ""),
                    details.get("polarity", ""),
                    details.get("opposite_tag", ""),
                    details.get("negation_action", ""),
                    " | ".join(details.get("phrases", [])),
                    " | ".join(details.get("regex_patterns", []))
                ])

    def import_from_csv(self, csv_path: str | Path, overwrite: bool = False) -> None:
        """Imports tags from CSV file."""
        csv_file = Path(csv_path)
        if not csv_file.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_file}")

        if overwrite:
            self.tags.clear()

        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tag = row["Tag"].strip()
                if not tag:
                    continue
                phrases = [p.strip().lower() for p in row.get("Phrases", "").split("|") if p.strip()]
                regex_patterns = [r.strip() for r in row.get("Regex_Patterns", "").split("|") if r.strip()]
                self.tags[tag] = {
                    "category": row.get("Category", "General").strip(),
                    "polarity": row.get("Polarity", "neutral").strip().lower(),
                    "opposite_tag": row.get("Opposite_Tag", "").strip() or None,
                    "negation_action": row.get("Negation_Action", "suppress").strip().lower(),
                    "phrases": phrases,
                    "regex_patterns": regex_patterns
                }
