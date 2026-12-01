"""Treina e avalia o modelo Random Forest do SmartFactory AI 4.0."""
from pathlib import Path
import joblib
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

FEATURES = [
    "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
]
TARGET = "Machine failure"
MODEL_FILE = Path("modelo_random_forest.joblib")

def train_and_save():
    ds = fetch_ucirepo(id=601)
    X = ds.data.features[FEATURES].copy()
    y = ds.data.targets[TARGET].astype(int).copy()
    for col in FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    valid = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[valid], y.loc[valid]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1,
        class_weight="balanced_subsample"
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
    }
    joblib.dump({"model": model, "features": FEATURES, "metrics": metrics}, MODEL_FILE)
    return model, metrics

if __name__ == "__main__":
    _, m = train_and_save()
    print({k: v for k, v in m.items() if k != "confusion_matrix"})
    print("Matriz de confusão:", m["confusion_matrix"])
