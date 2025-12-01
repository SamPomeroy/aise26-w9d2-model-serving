"""
FastAPI Model Serving Application
Endpoints: /health, /predict, /metrics
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
import time

# Load model at startup
try:
    model = joblib.load('models/baseline.joblib')
    MODEL_VERSION = "v1.0"
except Exception as e:
    print(f"Warning: Could not load model: {e}")
    model = None
    MODEL_VERSION = "v1.0-no-model"

# Initialize FastAPI app
app = FastAPI(title="Model Serving API", version="1.0.0")

# Prometheus metrics
request_counter = Counter(
    'prediction_requests_total', 
    'Total number of prediction requests'
)
prediction_latency = Histogram(
    'prediction_latency_seconds',
    'Latency of prediction requests in seconds'
)

# Request/Response schemas
class PredictionInput(BaseModel):
    x1: float
    x2: float

class PredictionOutput(BaseModel):
    score: float
    model_version: str

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOutput)
async def predict(input_data: PredictionInput):
    """
    Make a prediction based on input features
    
    Input: {"x1": 1.5, "x2": 2.3}
    Output: {"score": 0.85, "model_version": "v1.0"}
    """
    # Increment request counter
    request_counter.inc()
    
    # Time the prediction
    start_time = time.time()
    
    try:
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        # Prepare features for prediction
        features = np.array([[input_data.x1, input_data.x2]])
        
        # Get prediction probability for positive class
        score = float(model.predict_proba(features)[0][1])
        
        # Record latency
        latency = time.time() - start_time
        prediction_latency.observe(latency)
        
        return PredictionOutput(
            score=score,
            model_version=MODEL_VERSION
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
