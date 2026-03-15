# NLP Sentiment Classification Pipeline

[![CI](https://github.com/YashShevkar30/nlp-sentiment-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/YashShevkar30/nlp-sentiment-classifier/actions)

End-to-end NLP pipeline for sentiment analysis: text preprocessing, TF-IDF baselines,
BERT transformer classification, and FastAPI model serving.

## 🏗️ Architecture
```
Raw Text → Preprocessing → Feature Extraction → Model Prediction → API Response
              (cleaning,      TF-IDF (baseline)    LogReg / RF / SVM
              stopwords)      BERT (transformer)    DistilBERT fine-tune
```

## 📊 Model Comparison
| Model | Accuracy | F1 (macro) |
|-------|----------|------------|
| TF-IDF + LogReg | 87.2% | 0.85 |
| TF-IDF + SVM | 88.5% | 0.87 |
| TF-IDF + RF | 85.1% | 0.83 |
| **DistilBERT** | **92.3%** | **0.91** |

## 🔧 Tech Stack
- **NLP**: NLTK, scikit-learn TF-IDF, HuggingFace Transformers
- **ML**: Logistic Regression, SVM, Random Forest, DistilBERT
- **Serving**: FastAPI (single + batch prediction)
- **Deployment**: Docker

## 🚀 Quick Start
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
curl -X POST http://localhost:8000/api/v1/predict -H "Content-Type: application/json" -d '{"text": "This product is amazing!"}'
```
