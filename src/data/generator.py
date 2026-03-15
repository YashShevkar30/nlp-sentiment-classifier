"""Generate synthetic product review data for sentiment analysis."""
import pandas as pd
import numpy as np
import random

POSITIVE_TEMPLATES = [
    "Absolutely love this {product}! {reason}. Would buy again.",
    "Great {product}, {reason}. Highly recommended!",
    "Best {product} I have ever purchased. {reason}.",
    "This {product} exceeded my expectations. {reason}. 5 stars!",
    "Amazing quality {product}. {reason}. Very satisfied.",
]
NEGATIVE_TEMPLATES = [
    "Terrible {product}. {reason}. Would not recommend.",
    "Very disappointed with this {product}. {reason}.",
    "Worst {product} ever. {reason}. Returning it immediately.",
    "Do not buy this {product}. {reason}. Complete waste of money.",
    "Awful experience with this {product}. {reason}. 1 star.",
]
NEUTRAL_TEMPLATES = [
    "The {product} is okay. {reason}. Nothing special.",
    "Average {product}. {reason}. Could be better.",
    "Decent {product} for the price. {reason}.",
]
PRODUCTS = ["laptop", "phone", "headphones", "tablet", "camera", "speaker", "charger"]
POS_REASONS = ["works perfectly", "amazing battery life", "fast delivery", "great value", "sleek design"]
NEG_REASONS = ["broke after a week", "terrible quality", "does not work", "arrived damaged", "overpriced"]
NEU_REASONS = ["does the job", "nothing impressive", "average build", "expected more"]

def generate_reviews(n=5000, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    records = []
    for _ in range(n):
        sentiment = np.random.choice(["positive", "negative", "neutral"], p=[0.45, 0.35, 0.2])
        product = random.choice(PRODUCTS)
        if sentiment == "positive":
            text = random.choice(POSITIVE_TEMPLATES).format(product=product, reason=random.choice(POS_REASONS))
        elif sentiment == "negative":
            text = random.choice(NEGATIVE_TEMPLATES).format(product=product, reason=random.choice(NEG_REASONS))
        else:
            text = random.choice(NEUTRAL_TEMPLATES).format(product=product, reason=random.choice(NEU_REASONS))
        records.append({"text": text, "sentiment": sentiment, "product": product,
                        "rating": {"positive": random.randint(4,5), "negative": random.randint(1,2), "neutral": 3}[sentiment]})
    return pd.DataFrame(records)

if __name__ == "__main__":
    df = generate_reviews()
    print(f"Generated {len(df)} reviews")
    print(df.sentiment.value_counts())
