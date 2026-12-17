"""Registra en MLflow los experimentos (se ejecuta con: python -m src.experimentos)."""
import tempfile
from pathlib import Path

import joblib
import mlflow
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from tensorflow import keras

from src.evaluacion import calcular_metricas, elegir_umbral
from src.preprocesado import (RAIZ, RANDOM_STATE, cargar_datos,
                              construir_preprocesador, dividir_datos, limpiar,
                              preparar_X)
from src.train_keras import (DROPOUT, EPOCAS_MAX, PACIENCIA, TAMANO_LOTE,
                             construir_red, pesos_de_clase)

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


def registrar_keras(nombre, datos):
    """Entrena la red de la #6 y la guarda en MLflow con las mismas métricas."""
    X_train, X_val, y_train, y_val = datos
    keras.utils.set_random_seed(RANDOM_STATE)

    preprocesador = construir_preprocesador().fit(X_train)
    X_train_red = preparar_X(X_train, preprocesador)
    X_val_red = preparar_X(X_val, preprocesador)

    pesos = pesos_de_clase(y_train.to_numpy())
    red = construir_red(X_train_red.shape[1])
    red.fit(
        X_train_red, y_train.to_numpy(),
        validation_data=(X_val_red, y_val.to_numpy(), y_val.map(pesos).to_numpy()),
        epochs=EPOCAS_MAX, batch_size=TAMANO_LOTE, class_weight=pesos, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PACIENCIA, restore_best_weights=True)],
    )
    p_val = red.predict(X_val_red, verbose=0).ravel()
    umbral = elegir_umbral(y_val, p_val)
    metricas = calcular_metricas(y_val, p_val, umbral)
    params = {"estrategia": "class_weight + umbral", "dropout": DROPOUT}

    with mlflow.start_run(run_name=nombre):
        mlflow.log_params({**params, "umbral": umbral})
        mlflow.log_metrics(metricas)
        mlflow.log_dict({"umbral": umbral, **params}, "config.json")
        with tempfile.TemporaryDirectory() as carpeta:
            joblib.dump(preprocesador, Path(carpeta) / "preprocesador.joblib")
            red.save(Path(carpeta) / "red.keras")
            mlflow.log_artifacts(carpeta)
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
    registrar_keras("6 Red Keras", datos)
