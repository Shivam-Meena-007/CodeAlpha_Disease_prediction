# Disease Prediction from Medical Data

This project trains classification models (Logistic Regression, SVM, Random Forest, XGBoost if available)
on structured medical datasets (Heart disease, Diabetes, Breast Cancer).

## Included
- `data/` contains sample CSVs generated for demonstration:
  - `breast_cancer_sample.csv` (from sklearn)
  - `diabetes_sample.csv` (synthetic)
  - `heart_disease_sample.csv` (synthetic)
- `src/` contains scripts:
  - `data_prep.py` - load & split CSVs
  - `models.py` - model definitions and save/load helpers
  - `train.py` - training pipeline (saves model and scaler)
  - `predict.py` - make predictions from a CSV of features
  - `evaluate.py` - simple evaluation helpers
  - `utils.py` - small utilities
- `saved_models/` - where trained models will be saved

## Quick start
```bash
pip install -r requirements.txt
# Train on breast cancer sample
python src/train.py --csv data/breast_cancer_sample.csv --target target --out saved_models
# Predict: prepare a CSV with same features (no target column), then:
python src/predict.py --model saved_models/breast_cancer_sample_logistic_regression.joblib \
                     --scaler saved_models/breast_cancer_sample_scaler.joblib \
                     --input data/breast_cancer_sample.csv
```

## Notes
- The `diabetes_sample.csv` and `heart_disease_sample.csv` are synthetic for demo purposes.
- For real projects, replace with UCI / hospital datasets and perform feature engineering, missing-value handling, and careful model validation (cross-validation, stratified splits).
