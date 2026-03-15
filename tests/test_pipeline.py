import pytest
from src.preprocessing import TextPreprocessor
from src.data.generator import generate_reviews
from src.models.bert_classifier import BERTSentimentClassifier

def test_preprocessing():
    p = TextPreprocessor()
    result = p.clean("I LOVE this product!!! Best ever. http://link.com")
    assert "http" not in result
    assert result == result.lower()

def test_data_generation():
    df = generate_reviews(100)
    assert len(df) == 100
    assert set(df.sentiment) == {"positive", "negative", "neutral"}

def test_heuristic_classifier():
    clf = BERTSentimentClassifier()
    result = clf.predict("This product is amazing and wonderful!")
    assert result["label"] == "positive"
    result = clf.predict("Terrible product, worst ever, hate it")
    assert result["label"] == "negative"

def test_batch_prediction():
    clf = BERTSentimentClassifier()
    results = clf.predict_batch(["Great product", "Awful experience"])
    assert len(results) == 2
