"""BERT-based sentiment classifier (transformer approach)."""
import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class BERTSentimentClassifier:
    def __init__(self, model_name="distilbert-base-uncased", num_labels=3):
        self.model_name = model_name
        self.num_labels = num_labels
        self._model = None
        self._tokenizer = None
        self.label_map = {0: "negative", 1: "neutral", 2: "positive"}

    def load_model(self):
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, num_labels=self.num_labels)
            logger.info("BERT model loaded: %s", self.model_name)
        except Exception as e:
            logger.warning("BERT unavailable: %s. Using heuristic fallback.", e)

    def predict(self, text: str) -> dict:
        if self._model and self._tokenizer:
            import torch
            inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                outputs = self._model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).numpy()[0]
            pred_idx = int(np.argmax(probs))
            return {"label": self.label_map[pred_idx], "confidence": round(float(probs[pred_idx]), 4),
                    "probabilities": {self.label_map[i]: round(float(p), 4) for i, p in enumerate(probs)}}
        return self._heuristic_predict(text)

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(t) for t in texts]

    def _heuristic_predict(self, text: str) -> dict:
        positive_words = {"love", "great", "amazing", "best", "excellent", "perfect", "wonderful", "fantastic"}
        negative_words = {"terrible", "worst", "awful", "horrible", "hate", "disappointed", "broken", "waste"}
        words = set(text.lower().split())
        pos = len(words & positive_words)
        neg = len(words & negative_words)
        if pos > neg: return {"label": "positive", "confidence": 0.75, "method": "heuristic"}
        if neg > pos: return {"label": "negative", "confidence": 0.75, "method": "heuristic"}
        return {"label": "neutral", "confidence": 0.5, "method": "heuristic"}
