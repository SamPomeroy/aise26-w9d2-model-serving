"""
Quick script to train and save a baseline model
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
import joblib

# Generate some dummy data
X, y = make_classification(n_samples=1000, n_features=2, n_informative=2, 
                           n_redundant=0, random_state=42)

# Train simple model
model = LogisticRegression(random_state=42)
model.fit(X, y)

# Save it
joblib.dump(model, 'models/baseline.joblib')
print("Model trained and saved to models/baseline.joblib")
print(f"Model score: {model.score(X, y):.4f}")
