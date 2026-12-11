"""Registra en MLflow los experimentos (se ejecuta con: python -m src.experimentos)."""
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluacion import calcular_metricas, elegir_umbral
from src.preprocesado import (RAIZ, cargar_datos, construir_preprocesador,
                              dividir_datos, limpiar)

EXPERIMENTO = "prueba"


def registrar(nombre, modelo, params, datos, ajustar_umbral=True):
    """Entrena con train, mide con validación y lo guarda en MLflow."""
    X_train, X_val, y_train, y_val = datos

    modelo.fit(X_train, y_train)
    p_val = modelo.predict_proba(X_val)[:, 1]
    umbral = elegir_umbral(y_val, p_val) if ajustar_umbral else 0.5
    metricas = calcular_metricas(y_val, p_val, umbral)

    with mlflow.start_run(run_name=nombre):
        mlflow.log_params({**params, "umbral": umbral})
        mlflow.log_metrics(metricas)
    print(nombre, "| umbral:", umbral, "| recall:", round(metricas["recall"], 3))


if __name__ == "__main__":
    mlflow.set_tracking_uri(f"sqlite:///{RAIZ / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENTO)

    X_train, X_val, _, y_train, y_val, _ = dividir_datos(limpiar(cargar_datos()))
    datos = (X_train, X_val, y_train, y_val)  # sin test

    modelo = Pipeline([
        ("preprocesador", construir_preprocesador()),
        ("modelo", LogisticRegression(max_iter=1000)),
    ])
    registrar("Referencia", modelo, {"estrategia": "ninguna"}, datos, ajustar_umbral=False)