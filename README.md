# W9D2: Model Serving API

FastAPI application for serving ML predictions via REST API and batch inference.

## Setup Instructions

### Local Installation
```bash
# Install dependencies
pip install -r requirements.txt --break-system-packages

# Train and save the model
python train_model.py

# Run the FastAPI server
uvicorn app.main:app --reload
```

Server will be available at `http://localhost:8000`

## API Usage Examples

### Health Check
```bash
curl http://localhost:8000/health
```

**Response:**
```json
{"status": "ok"}
```

### Make Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"x1": 1.5, "x2": 2.3}'
```

**Response:**
```json
{
  "score": 0.8523,
  "model_version": "v1.0"
}
```

### Get Metrics
```bash
curl http://localhost:8000/metrics
```

**Response:** Prometheus-formatted metrics including:
- `prediction_requests_total` - Total prediction requests
- `prediction_latency_seconds` - Prediction latency histogram

## Batch Inference Usage

Process a CSV file with predictions:
```bash
python batch_infer.py data/input.csv data/predictions.csv
```

**Input Format** (`input.csv`):
```csv
x1,x2
1.5,2.3
-0.5,1.2
```

**Output Format** (`predictions.csv`):
```csv
x1,x2,prediction,prediction_score
1.5,2.3,1,0.8523
-0.5,1.2,0,0.2341
```

## Docker Instructions

### Build Image
```bash
docker build -t model-server:v1 .
```

### Run Container
```bash
docker run -p 8000:8000 model-server:v1
```

### Test Containerized App
```bash
# Health check
curl http://localhost:8000/health

# Prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"x1": 1.0, "x2": 2.0}'

# Metrics
curl http://localhost:8000/metrics
```

## Project Structure
```
w9d2-model-serving/
├── app/
│   ├── __init__.py
│   └── main.py          # FastAPI application
├── data/
│   ├── input.csv        # Sample input data
│   └── predictions.csv  # Batch inference output
├── models/
│   └── baseline.joblib  # Trained model
├── screenshots/
│   └── metrics.png      # /metrics endpoint screenshot
├── batch_infer.py       # Batch inference script
├── train_model.py       # Model training script
├── requirements.txt
├── Dockerfile
└── README.md
```

## Development

- Python: 3.11+
- Framework: FastAPI
- Model: Scikit-learn LogisticRegression
- Monitoring: Prometheus metrics

## Author

Sam Pomeroy - AISE W9D2 Assignment
