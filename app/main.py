"""FastAPI sentiment analysis serving endpoint."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.models.bert_classifier import BERTSentimentClassifier
from src.preprocessing import TextPreprocessor

app = FastAPI(title="Sentiment Analysis API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

preprocessor = TextPreprocessor()
classifier = BERTSentimentClassifier()

class TextInput(BaseModel):
    text: str
class BatchInput(BaseModel):
    texts: list[str]

@app.post("/api/v1/predict")
async def predict(input: TextInput):
    cleaned = preprocessor.clean(input.text)
    return classifier.predict(cleaned)

@app.post("/api/v1/predict/batch")
async def predict_batch(input: BatchInput):
    cleaned = preprocessor.batch_clean(input.texts)
    return {"predictions": classifier.predict_batch(cleaned)}

@app.get("/health")
async def health():
    return {"status": "healthy"}
