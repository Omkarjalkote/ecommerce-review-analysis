"""
Text Preprocessor for Indian E-commerce Product Reviews.
Performs emoji removal, regex cleaning, contraction expansion, lowercase conversion,
and normalization while preserving clausal structure and negation particles for NLP dependency matching.
"""

from __future__ import annotations
import re
import unicodedata
from typing import Tuple, Optional, List, Dict, Any


CONTRACTIONS: Dict[str, str] = {
    "doesn't": "does not",
    "doesnt": "does not",
    "don't": "do not",
    "dont": "do not",
    "didn't": "did not",
    "didnt": "did not",
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "wasn't": "was not",
    "wasnt": "was not",
    "weren't": "were not",
    "werent": "were not",
    "haven't": "have not",
    "havent": "have not",
    "hasn't": "has not",
    "hasnt": "has not",
    "hadn't": "had not",
    "hadnt": "had not",
    "couldn't": "could not",
    "couldnt": "could not",
    "shouldn't": "should not",
    "shouldnt": "should not",
    "wouldn't": "would not",
    "wouldnt": "would not"
}

# Regex to strip emojis and miscellaneous pictorial symbols
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # Emoticons
    "\U0001F300-\U0001F5FF"  # Misc Symbols and Pictographs
    "\U0001F680-\U0001F6FF"  # Transport and Map
    "\U0001F1E0-\U0001F1FF"  # Flags
    "\U00002702-\U000027B0"  # Dingbats
    "\U000024C2-\U0001F251"  # Enclosed Characters
    "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
    "\U0001FA00-\U0001FA6F"  # Chess Symbols
    "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
    "\U00002600-\U000026FF"  # Misc symbols
    "]+",
    flags=re.UNICODE
)

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
SPECIAL_SYMBOLS_PATTERN = re.compile(r"[^\w\s\.,!?;:\-'\"]")


class ReviewPreprocessor:
    """
    Preprocessor designed specifically for Indian e-commerce electronics customer reviews.
    Cleans unstructured slang, emojis, HTML, and noisy characters while preserving negation cues.
    """

    def __init__(self, expand_contractions: bool = True, lower: bool = True):
        self.expand_contractions = expand_contractions
        self.lower = lower

    def remove_emojis(self, text: str) -> str:
        """Strips emoji characters and unicode pictographs."""
        return EMOJI_PATTERN.sub(" ", text)

    def remove_html_and_urls(self, text: str) -> str:
        """Removes HTML markup and hyperlinks."""
        text = HTML_TAG_PATTERN.sub(" ", text)
        return URL_PATTERN.sub(" ", text)

    def expand_english_contractions(self, text: str) -> str:
        """Expands common English contractions to standardize negation ('doesn't' -> 'does not')."""
        words = text.split()
        expanded_words = []
        for word in words:
            cleaned_word = word.strip().lower()
            if cleaned_word in CONTRACTIONS:
                expanded_words.append(CONTRACTIONS[cleaned_word])
            else:
                expanded_words.append(word)
        return " ".join(expanded_words)

    def clean_symbols(self, text: str, keep_punctuation_for_parsing: bool = True) -> str:
        """
        Removes noisy special symbols while optionally preserving grammatical
        punctuation necessary for sentence segmentation and dependency parsing.
        """
        if keep_punctuation_for_parsing:
            text = SPECIAL_SYMBOLS_PATTERN.sub(" ", text)
        else:
            text = re.sub(r"[^\w\s]", " ", text)
        return text

    def normalize_whitespace(self, text: str) -> str:
        """Collapses duplicate spaces and trims whitespace."""
        return re.sub(r"\s+", " ", text).strip()

    def preprocess_text(self, text: str, keep_punctuation_for_parsing: bool = True) -> str:
        """
        Executes end-to-end cleaning pipeline on review text.
        """
        if not text or not isinstance(text, str):
            return ""

        # Normalize unicode
        text = unicodedata.normalize("NFKD", text)

        # Remove HTML and URLs
        text = self.remove_html_and_urls(text)

        # Remove emojis
        text = self.remove_emojis(text)

        # Expand contractions before lowercasing or symbol stripping
        if self.expand_contractions:
            text = self.expand_english_contractions(text)

        # Clean special symbols
        text = self.clean_symbols(text, keep_punctuation_for_parsing=keep_punctuation_for_parsing)

        # Lowercase
        if self.lower:
            text = text.lower()

        # Normalize whitespace
        text = self.normalize_whitespace(text)

        return text

    def process_review_record(
        self,
        raw_text: str,
        star_rating: Optional[float | int | str] = None
    ) -> Tuple[str, float]:
        """
        Processes a raw review record, returning the cleaned text and validated numeric star rating.
        """
        cleaned_text = self.preprocess_text(raw_text, keep_punctuation_for_parsing=True)

        # Validate numeric rating
        numeric_rating = 0.0
        if star_rating is not None:
            try:
                numeric_rating = float(star_rating)
                numeric_rating = max(1.0, min(5.0, numeric_rating))
            except (ValueError, TypeError):
                numeric_rating = 0.0

        return cleaned_text, numeric_rating
