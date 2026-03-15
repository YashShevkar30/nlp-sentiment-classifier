"""TF-IDF + traditional ML baseline models."""
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.pipeline import Pipeline

class TFIDFClassifier:
    MODELS = {
        "logistic_regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
        "linear_svc": LinearSVC(max_iter=2000, random_state=42),
    }

    def __init__(self, model_name="logistic_regression", max_features=10000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range,
                                          sublinear_tf=True, min_df=2)
        self.model = self.MODELS.get(model_name, self.MODELS["logistic_regression"])
        self.pipeline = Pipeline([("tfidf", self.vectorizer), ("clf", self.model)])
        self.model_name = model_name

    def train(self, texts, labels):
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts):
        return self.pipeline.predict(texts)

    def evaluate(self, texts, labels):
        preds = self.predict(texts)
        return {
            "accuracy": round(accuracy_score(labels, preds), 4),
            "f1_macro": round(f1_score(labels, preds, average="macro"), 4),
            "f1_weighted": round(f1_score(labels, preds, average="weighted"), 4),
            "report": classification_report(labels, preds, output_dict=True),
        }

    def cross_validate(self, texts, labels, cv=5):
        cv_strat = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        scores = cross_val_score(self.pipeline, texts, labels, cv=cv_strat, scoring="f1_macro")
        return {"mean_f1": round(float(scores.mean()), 4), "std_f1": round(float(scores.std()), 4)}

    def save(self, path="models/tfidf_model.pkl"):
        joblib.dump(self.pipeline, path)

    def load(self, path="models/tfidf_model.pkl"):
        self.pipeline = joblib.load(path)
