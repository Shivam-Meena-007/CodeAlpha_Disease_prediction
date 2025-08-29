import os
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from src.data_prep import load_csv, split_xy
from src.models import get_models, save_model

def train_dataset(csv_path, target_col='target', out_dir='saved_models', test_size=0.2):
    os.makedirs(out_dir, exist_ok=True)
    df = load_csv(csv_path)
    X_train, X_test, y_train, y_test = split_xy(df, target_col=target_col, test_size=test_size)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = get_models()
    metrics = {}
    for name, model in models.items():
        print(f"Training {name} ...")
        try:
            model.fit(X_train_s, y_train)
        except Exception as e:
            print(f"Failed to train {name}: {e}")
            continue
        preds = model.predict(X_test_s)
        probs = None
        try:
            probs = model.predict_proba(X_test_s)[:,1]
        except Exception:
            pass
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        roc = roc_auc_score(y_test, probs) if probs is not None else None

        metrics[name] = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'roc_auc': roc}
        print(f"{name} -> acc: {acc:.4f}, prec: {prec:.4f}, recall: {rec:.4f}, f1: {f1:.4f}, roc_auc: {roc}")

        # save model + scaler
        base = os.path.splitext(os.path.basename(csv_path))[0]
        model_path = os.path.join(out_dir, f"{base}_{name}.joblib")
        sc_path = os.path.join(out_dir, f"{base}_scaler.joblib")
        save_model(model, model_path)
        save_model(scaler, sc_path)
    return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='CSV dataset path')
    parser.add_argument('--target', default='target', help='Target column name')
    parser.add_argument('--out', default='saved_models', help='Output directory for saved models')
    args = parser.parse_args()
    train_dataset(args.csv, target_col=args.target, out_dir=args.out)
