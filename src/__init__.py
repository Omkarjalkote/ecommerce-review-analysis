"""
NLP Review Tagging Pipeline Package.
"""
from src.preprocessor import ReviewPreprocessor
from src.tagger import ReviewTagger

__all__ = ["ReviewPreprocessor", "ReviewTagger"]
