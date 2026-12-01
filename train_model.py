"""Treina e avalia o modelo Random Forest do SmartFactory AI 4.0."""
from pathlib import Path
import re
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


def _normalise(name):
    """Normaliza nomes para tolerar diferenças de espaços e capitalização."""
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def _resolve_columns(frame, wanted):
    """Retorna os nomes reais das colunas correspondentes aos nomes esperados."""
    lookup = {_normalise(col): col for col in frame.columns}
    missing = [name for name in wanted if _normalise(name) not in lookup]
    if missing:
        raise ValueError(
            "O conjunto AI4I foi carregado, mas não contém as colunas esperadas. "
            f"Esperadas: {wanted}. Encontradas: {list(frame.columns)}"
        )
    return [lookup[_normalise(name)] for name in wanted]


def train_and_save():
    ds = fetch_ucirepo(id=601)

    # Usa a tabela original completa: em algumas respostas da API da UCI,
    # a separação automática entre features/targets pode vir inconsistente.
    frame = ds.data.original.copy() if ds.data.original is not None else None
    if frame is None or frame.empty:
        features = ds.data.features
        targets = ds.data.targets
        if features is None or targets is None:
            raise ValueError("A UCI não retornou a tabela original nem as tabelas separadas.")
        frame = pd.concat([features, targets], axis=1)

    feature_cols = _resolve_columns(frame, FEATURES)
    target_col = _resolve_columns(frame, [TARGET])[0]

    X = frame[feature_cols].copy()
    y = pd.to_numeric(frame[target_col], errors="coerce")

    # Padroniza os nomes para manter a compatibilidade com a interface.
    X.columns = FEATURES
    for col in FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    valid = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)

    if X.empty or y.nunique() < 2:
        raise ValueError("Os dados válidos não contêm classes suficientes para treinar o modelo.")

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
    _, metrics = train_and_save()
    print({key: value for key, value in metrics.items() if key != "confusion_matrix"})
    print("Matriz de confusão:", metrics["confusion_matrix"])
