"""
Batch Inference Script
Processes CSV files and adds predictions

Usage: python batch_infer.py data/input.csv data/predictions.csv
"""
import sys
import pandas as pd
import joblib
import time
import numpy as np

def batch_infer(input_path: str, output_path: str):
    """
    Load CSV, make predictions, save results
    """
    start_time = time.time()
    
    print(f"Loading model from models/baseline.joblib...")
    try:
        model = joblib.load('models/baseline.joblib')
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    print(f"Reading input from {input_path}...")
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        print(f"Error reading input CSV: {e}")
        sys.exit(1)
    
    print(f"Processing {len(df)} rows...")
    
    # Extract features (assuming columns x1, x2)
    try:
        X = df[['x1', 'x2']].values
    except KeyError as e:
        print(f"Error: Input CSV must have columns 'x1' and 'x2'. Found: {df.columns.tolist()}")
        sys.exit(1)
    
    # Make predictions
    predictions = model.predict(X)
    prediction_probs = model.predict_proba(X)[:, 1]  # probability of class 1
    
    # Add predictions to dataframe
    df['prediction'] = predictions
    df['prediction_score'] = prediction_probs
    
    # Save results
    print(f"Writing predictions to {output_path}...")
    df.to_csv(output_path, index=False)
    
    # Print statistics
    elapsed_time = time.time() - start_time
    print("\n" + "="*50)
    print("BATCH INFERENCE COMPLETE")
    print("="*50)
    print(f"Rows processed: {len(df)}")
    print(f"Time taken: {elapsed_time:.2f} seconds")
    print(f"Throughput: {len(df)/elapsed_time:.2f} rows/second")
    print(f"Output saved to: {output_path}")
    print(f"Positive predictions: {predictions.sum()} ({predictions.sum()/len(df)*100:.1f}%)")
    print("="*50)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python batch_infer.py <input.csv> <output.csv>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    batch_infer(input_file, output_file)
