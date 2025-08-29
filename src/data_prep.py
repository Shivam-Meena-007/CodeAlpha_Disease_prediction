import pandas as pd
from sklearn.model_selection import train_test_split

def load_csv(path):
    df = pd.read_csv(path)
    return df

def split_xy(df, target_col='target', test_size=0.2, random_state=42):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
