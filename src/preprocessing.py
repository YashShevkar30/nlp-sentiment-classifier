"""NLP text preprocessing pipeline."""
import re
import numpy as np
from typing import Optional

class TextPreprocessor:
    STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
                  "have", "has", "had", "do", "does", "did", "will", "would", "could",
                  "should", "may", "might", "shall", "can", "to", "of", "in", "for",
                  "on", "with", "at", "by", "from", "it", "this", "that", "as", "but",
                  "or", "and", "not", "no", "so", "if", "its", "i", "my", "me", "we"}

    def __init__(self, remove_stopwords=True, min_length=2):
        self.remove_stopwords = remove_stopwords
        self.min_length = min_length

    def clean(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        tokens = text.split()
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.STOP_WORDS]
        tokens = [t for t in tokens if len(t) >= self.min_length]
        return " ".join(tokens)

    def batch_clean(self, texts: list[str]) -> list[str]:
        return [self.clean(t) for t in texts]

    def get_vocab_stats(self, texts: list[str]) -> dict:
        all_tokens = " ".join(texts).split()
        unique = set(all_tokens)
        return {"total_tokens": len(all_tokens), "vocab_size": len(unique),
                "avg_length": round(np.mean([len(t.split()) for t in texts]), 1)}
