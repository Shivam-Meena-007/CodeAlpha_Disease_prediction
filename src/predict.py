import argparse
import joblib
import pandas as pd
import numpy as np

def predict_from_csv(model_path, scaler_path, input_csv):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    df = pd.read_csv(input_csv)
    X = df.values
    Xs = scaler.transform(X)
    preds = model.predict(Xs)
    probs = None
    try:
        probs = model.predict_proba(Xs)[:,1]
    except Exception:
        pass
    out = df.copy()
    out['pred'] = preds
    if probs is not None:
        out['prob'] = probs
    return out

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to model joblib')
    parser.add_argument('--scaler', required=True, help='Path to scaler joblib')
    parser.add_argument('--input', required=True, help='Input CSV with same feature columns')
    args = parser.parse_args()
    res = predict_from_csv(args.model, args.scaler, args.input)
    print(res.head())
