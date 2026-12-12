import json
import re
from pathlib import Path
from typing import Dict, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "i", "my", "me", "you", "your", "do", "does",
    "can", "how", "what", "when", "where", "why", "with", "this", "that",
}


NLTK_RESOURCES = (
    (("tokenizers/punkt",), "punkt"),
    (("tokenizers/punkt_tab",), "punkt_tab"),
    (("corpora/stopwords",), "stopwords"),
    (("corpora/wordnet", "corpora/wordnet.zip"), "wordnet"),
    (("corpora/omw-1.4", "corpora/omw-1.4.zip"), "omw-1.4"),
)


def _resource_exists(paths: tuple[str, ...]) -> bool:
    for resource_path in paths:
        try:
            nltk.data.find(resource_path)
            return True
        except LookupError:
            continue
    return False


def ensure_nltk_resources() -> None:
    for resource_paths, pkg in NLTK_RESOURCES:
        if not _resource_exists(resource_paths):
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass


class FAQChatbot:
    def __init__(self, faq_path: Path):
        ensure_nltk_resources()
        with open(faq_path, "r", encoding="utf-8") as f:
            self.faqs: List[Dict] = json.load(f)

        if not isinstance(self.faqs, list) or not self.faqs:
            raise ValueError(f"FAQ dataset at {faq_path} must be a non-empty JSON list.")

        try:
            self.stop_words = set(stopwords.words("english"))
        except (LookupError, OSError):
            self.stop_words = DEFAULT_STOPWORDS

        try:
            self.lemmatizer = WordNetLemmatizer()
            self.lemmatizer.lemmatize("test")
        except (LookupError, OSError):
            self.lemmatizer = None

        self.corpus = [
            self.preprocess(f"{item['question']} {item.get('keywords', '')}")
            for item in self.faqs
        ]
        self.vectorizer = TfidfVectorizer()
        self.faq_matrix = self.vectorizer.fit_transform(self.corpus)

    def preprocess(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        try:
            tokens = word_tokenize(text)
        except LookupError:
            tokens = text.split()

        cleaned = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 1:
                if self.lemmatizer is not None:
                    token = self.lemmatizer.lemmatize(token)
                cleaned.append(token)
        return " ".join(cleaned)

    def get_response(self, user_query: str, threshold: float = 0.18) -> Dict:
        processed = self.preprocess(user_query)
        if not processed.strip():
            return {
                "matched": False,
                "answer": "Please enter a clearer question so I can find the best FAQ match.",
                "matched_question": None,
                "confidence": 0.0,
                "suggestions": [f["question"] for f in self.faqs[:3]],
            }

        query_vec = self.vectorizer.transform([processed])
        similarities = cosine_similarity(query_vec, self.faq_matrix).flatten()
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])

        top_indices = similarities.argsort()[::-1][:3]
        suggestions = [self.faqs[i]["question"] for i in top_indices]

        if best_score < threshold:
            return {
                "matched": False,
                "answer": "I could not find an exact match for that. Did you mean one of these questions?",
                "matched_question": None,
                "confidence": round(best_score, 3),
                "suggestions": suggestions,
            }

        best_faq = self.faqs[best_idx]
        other_suggestions = [self.faqs[i]["question"] for i in top_indices if i != best_idx][:2]
        return {
            "matched": True,
            "answer": best_faq["answer"],
            "matched_question": best_faq["question"],
            "category": best_faq.get("category", "General"),
            "confidence": round(best_score, 3),
            "suggestions": other_suggestions,
        }
