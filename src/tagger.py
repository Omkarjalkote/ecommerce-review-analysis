"""
Rule-Based and Pattern-Driven NLP Review Tagger.
Combines spaCy tokenization, PhraseMatcher, dependency parsing, and regex pattern matching
with intelligent negation handling (dependency tree inspection and clausal window analysis).
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple, Optional
import spacy
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc, Span, Token

from config.pipeline_config import TagTaxonomyManager
from src.preprocessor import ReviewPreprocessor


NEGATION_PARTICLES: Set[str] = {
    "not", "n't", "no", "never", "neither", "nor", "hardly",
    "scarcely", "barely", "without", "lack", "lacks", "lacking", "zero", "cannot", "cant"
}

CLAUSE_BOUNDARIES: Set[str] = {
    ",", ";", ".", "!", "?", "but", "however", "although", "though", "yet", "still", "except"
}


class ReviewTagger:
    """
    Production-grade rule-based multi-label NLP tagger for Indian e-commerce reviews.
    Identifies feedback tags like 'Late Delivery', 'Battery Issue', 'Good Packaging', etc.
    Properly resolves negations ('not good battery' -> 'Battery Issue', 'not delayed' -> suppressed).
    """

    def __init__(
        self,
        taxonomy_manager: Optional[TagTaxonomyManager] = None,
        spacy_model: str = "en_core_web_sm"
    ):
        self.taxonomy_mgr = taxonomy_manager or TagTaxonomyManager()
        self.preprocessor = ReviewPreprocessor(expand_contractions=True, lower=True)
        
        # Load spaCy NLP pipeline
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            # Fallback if model not found
            self.nlp = spacy.blank("en")
            if "parser" not in self.nlp.pipe_names:
                self.nlp.add_pipe("sentencizer")

        self.phrase_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.compiled_regex: Dict[str, List[re.Pattern]] = {}
        
        # Build index
        self._build_matchers()

    def _build_matchers(self) -> None:
        """Compiles phrase patterns and regex rules from taxonomy configuration."""
        # Reset PhraseMatcher
        self.phrase_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.compiled_regex.clear()

        for tag_name, details in self.taxonomy_mgr.tags.items():
            # 1. spaCy PhraseMatcher patterns
            phrases = details.get("phrases", [])
            if phrases:
                patterns = [self.nlp.make_doc(text) for text in phrases if text.strip()]
                if patterns:
                    self.phrase_matcher.add(tag_name, patterns)

            # 2. Regex patterns
            regex_list = details.get("regex_patterns", [])
            compiled = []
            for pat in regex_list:
                try:
                    compiled.append(re.compile(pat, flags=re.IGNORECASE))
                except re.error:
                    pass
            if compiled:
                self.compiled_regex[tag_name] = compiled

    def reload_taxonomy(self) -> None:
        """Re-initializes matchers after modifying taxonomy."""
        self._build_matchers()

    def check_negation_in_context(self, doc: Doc, span_start: int, span_end: int) -> Tuple[bool, str]:
        """
        Detects if a matched token span is syntactically or contextually negated by external modifiers.
        Combines spaCy dependency parsing with clausal window heuristics.
        Does not falsely negate phrases that inherently contain negative words ('not original', 'not worth').
        Returns: (is_negated, evidence_particle)
        """
        span_tokens = [doc[i] for i in range(span_start, span_end)]

        # 1. Dependency Tree Check (syntactic negation: dep_ == 'neg')
        for token in span_tokens:
            # Check direct children of span tokens that lie OUTSIDE the span
            for child in token.children:
                if child.i < span_start or child.i >= span_end:
                    if child.dep_ == "neg" or child.lower_ in NEGATION_PARTICLES:
                        return True, child.text

            # Check head token (e.g., 'battery is [not] good' -> head 'is' has child 'not')
            head = token.head
            if head.i < span_start or head.i >= span_end:
                # Ensure no punctuation or clause boundary sits between head and the span token
                start_i, end_i = min(head.i, token.i), max(head.i, token.i)
                has_boundary_between = any(
                    doc[k].pos_ == "PUNCT" or doc[k].text in CLAUSE_BOUNDARIES
                    for k in range(start_i + 1, end_i)
                )
                if not has_boundary_between:
                    for head_child in head.children:
                        if head_child.i < span_start or head_child.i >= span_end:
                            if head_child.dep_ == "neg" or head_child.lower_ in NEGATION_PARTICLES:
                                if head_child.i <= span_end:
                                    return True, head_child.text

        # 2. Clausal Window Check: Look backwards before span_start within the same sentence
        # Up to 4 tokens before span_start, stopping at punctuation or contrastive conjunctions
        sent = doc[span_start].sent
        sent_start = sent.start
        lookback_limit = max(sent_start, span_start - 4)

        for i in range(span_start - 1, lookback_limit - 1, -1):
            tok = doc[i]
            # Stop if crossing clause boundaries ('but', ';', '.', etc.)
            if tok.text in CLAUSE_BOUNDARIES:
                break
            if tok.lower_ in NEGATION_PARTICLES:
                return True, tok.text

        return False, ""

    def tag_text(
        self,
        text: str,
        star_rating: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Executes rule-based and pattern-driven multi-label tagging on input review.
        Returns cleaned text, list of predicted tags, evidence details, and sentiment.
        """
        cleaned_text, rating = self.preprocessor.process_review_record(text, star_rating)
        if not cleaned_text:
            return {
                "raw_text": text,
                "cleaned_text": "",
                "star_rating": rating,
                "tags": [],
                "tag_details": []
            }

        doc = self.nlp(cleaned_text)

        raw_matches: List[Dict[str, Any]] = []

        # 1. Match via spaCy PhraseMatcher
        phrase_matches = self.phrase_matcher(doc)
        for match_id, start, end in phrase_matches:
            tag_name = self.nlp.vocab.strings[match_id]
            matched_span = doc[start:end]
            is_neg, neg_cue = self.check_negation_in_context(doc, start, end)
            raw_matches.append({
                "tag": tag_name,
                "start_char": matched_span.start_char,
                "end_char": matched_span.end_char,
                "start_token": start,
                "end_token": end,
                "matched_text": matched_span.text,
                "matcher_type": "spacy_phrase",
                "is_negated": is_neg,
                "negation_cue": neg_cue
            })

        # 2. Match via Regex Patterns (for morphological variations and flexible spaces)
        for tag_name, regex_patterns in self.compiled_regex.items():
            for regex in regex_patterns:
                for match in regex.finditer(cleaned_text):
                    m_start, m_end = match.span()
                    # Find token span
                    span = doc.char_span(m_start, m_end, alignment_mode="expand")
                    if span:
                        is_neg, neg_cue = self.check_negation_in_context(doc, span.start, span.end)
                        raw_matches.append({
                            "tag": tag_name,
                            "start_char": m_start,
                            "end_char": m_end,
                            "start_token": span.start,
                            "end_token": span.end,
                            "matched_text": match.group(),
                            "matcher_type": "regex_pattern",
                            "is_negated": is_neg,
                            "negation_cue": neg_cue
                        })

        # 3. Negation Policy Resolution and Tag Assignment
        final_tags: Set[str] = set()
        tag_details: List[Dict[str, Any]] = []

        for m in raw_matches:
            base_tag = m["tag"]
            tag_meta = self.taxonomy_mgr.tags.get(base_tag, {})
            is_neg = m["is_negated"]
            neg_action = tag_meta.get("negation_action", "suppress")
            opposite_tag = tag_meta.get("opposite_tag")

            if not is_neg:
                # Direct match confirmed
                final_tags.add(base_tag)
                tag_details.append({
                    "tag": base_tag,
                    "matched_text": m["matched_text"],
                    "is_negated": False,
                    "negation_cue": None,
                    "resolution": "direct_match",
                    "matcher": m["matcher_type"]
                })
            else:
                # Negation detected! Apply policy
                if neg_action == "invert" and opposite_tag:
                    # Invert: e.g., 'not good battery' -> 'Battery Issue'
                    final_tags.add(opposite_tag)
                    tag_details.append({
                        "tag": opposite_tag,
                        "matched_text": m["matched_text"],
                        "is_negated": True,
                        "negation_cue": m["negation_cue"],
                        "resolution": f"inverted_from_{base_tag}",
                        "matcher": m["matcher_type"]
                    })
                elif neg_action == "suppress":
                    # Suppress: e.g., 'not delayed' -> suppresses 'Late Delivery'
                    tag_details.append({
                        "tag": base_tag,
                        "matched_text": m["matched_text"],
                        "is_negated": True,
                        "negation_cue": m["negation_cue"],
                        "resolution": "suppressed_due_to_negation",
                        "matcher": m["matcher_type"]
                    })

        # Remove duplicate tag details and prioritize resolved tags
        active_tags_list = sorted(list(final_tags))

        return {
            "raw_text": text,
            "cleaned_text": cleaned_text,
            "star_rating": rating,
            "tags": active_tags_list,
            "tag_count": len(active_tags_list),
            "tag_details": tag_details
        }

    def tag_batch(
        self,
        reviews: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Processes a batch of review records containing 'review_text' and optional 'star_rating'.
        """
        results = []
        for r in reviews:
            text = r.get("review_text") or r.get("raw_text", "")
            rating = r.get("star_rating")
            res = self.tag_text(text, rating)
            
            # Merge with original identifiers
            item = dict(r)
            item.update({
                "cleaned_text": res["cleaned_text"],
                "predicted_tags": res["tags"],
                "tag_count": res["tag_count"],
                "tag_details": res["tag_details"]
            })
            results.append(item)
        return results
