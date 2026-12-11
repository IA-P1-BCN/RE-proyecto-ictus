"""Registra en MLflow los experimentos (se ejecuta con: python -m src.experimentos)."""
import tempfile
from pathlib import Path

import joblib
import mlflow
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.evaluacion import calcular_metricas, elegir_umbral
from src.preprocesado import (RAIZ, RANDOM_STATE, cargar_datos,
                              construir_preprocesador, dividir_datos, limpiar)

EXPERIMENTO = "ictus"


def crear_modelo(smote=False, **opciones):
    """Pipeline: preprocesador + (SMOTE) + regresión logística con las opciones dadas."""
    pasos = [("preprocesador", construir_preprocesador())]
    if smote:
        pasos.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    pasos.append(("modelo", LogisticRegression(max_iter=1000, **opciones)))
    return Pipeline(pasos)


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
         # paquete: preprocesado + modelo (joblib) y configuración (json)
        mlflow.log_dict({"umbral": umbral, **params}, "config.json")
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "modelo.joblib"
            joblib.dump(modelo, ruta)
            mlflow.log_artifact(ruta)
    print(nombre, "| umbral:", umbral, "| recall:", round(metricas["recall"], 3))


if __name__ == "__main__":
    mlflow.set_tracking_uri(f"sqlite:///{RAIZ / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENTO)

    X_train, X_val, _, y_train, y_val, _ = dividir_datos(limpiar(cargar_datos()))
    datos = (X_train, X_val, y_train, y_val)  # sin test

    registrar("1 Referencia", crear_modelo(),
              {"estrategia": "ninguna", "C": 1.0}, datos, ajustar_umbral=False)
    registrar("2 Solo umbral", crear_modelo(),
              {"estrategia": "umbral", "C": 1.0}, datos)
    registrar("3 class_weight", crear_modelo(class_weight="balanced"),
              {"estrategia": "class_weight + umbral", "C": 1.0}, datos)
    registrar("4 SMOTE", crear_modelo(smote=True),
              {"estrategia": "SMOTE + umbral", "C": 1.0}, datos)
    registrar("5 class_weight + L2 fuerte", crear_modelo(class_weight="balanced", C=0.01),
              {"estrategia": "class_weight + umbral", "C": 0.01}, datos)
