from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.preprocesado import (
    RANDOM_STATE,
    cargar_datos,
    construir_preprocesador,
    dividir_datos,
    limpiar,
)


def construir_modelo():
    """Pipeline baseline: preprocesador + regresión logística sin ajustes de desbalance."""
    return Pipeline([
        ("preprocesador", construir_preprocesador()),
        ("modelo", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def calcular_metricas(y_real, y_pred, y_proba):
    """Recall, precisión y F1 de la clase 1 (con la clase predicha) y ROC-AUC (con la probabilidad)."""
    return {
        "recall": recall_score(y_real, y_pred),
        "precision": precision_score(y_real, y_pred, zero_division=0),
        "f1": f1_score(y_real, y_pred),
        "roc_auc": roc_auc_score(y_real, y_proba),
    }


if __name__ == "__main__":
    df = limpiar(cargar_datos())
    X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos(df)

    modelo = construir_modelo()
    # el preprocesador se ajusta aquí, solo con train
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_val)  # clase 0/1 con umbral 0,5
    y_proba = modelo.predict_proba(X_val)[:, 1]  # probabilidad de ictus

    metricas = calcular_metricas(y_val, y_pred, y_proba)
    print("Baseline (regresión logística) en val:")
    for nombre, valor in metricas.items():
        print(f"  {nombre}: {valor:.3f}")
    detectados = ((y_pred == 1) & (y_val.to_numpy() == 1)).sum()
    print(f"  ictus detectados: {detectados} de {(y_val == 1).sum()}")

