"""Ajuste de hiperparámetros de la regresión logística con Optuna (#15).

Busca C y el tipo de regularización con validación cruzada sobre train + val.
El test NO se usa. Cada prueba queda registrada en MLflow.

Ejecutar desde la raíz del repo: python -m src.ajustar_hiperparametros
"""
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score)
from sklearn.pipeline import Pipeline

from src.preprocesado import (RAIZ, RANDOM_STATE, cargar_datos,
                              construir_preprocesador, dividir_datos, limpiar)

# Experimento aparte: src/exportar_modelo.py solo lee el experimento "ictus"
EXPERIMENTO = "ictus_ajuste"
RUTA_RESULTADOS = RAIZ / "reportes" / "ajuste_hiperparametros.csv"
N_PRUEBAS = 50

# Regla fijada ANTES de ver los resultados: solo cambiamos de modelo si el AUC
# mejora al menos esto. Es más o menos lo que varía el AUC entre particiones (#16).
MEJORA_MINIMA = 0.01

ACTUAL = {"C": 1.0, "regularizacion": "l2"}  # el modelo elegido en la #10

# Particiones para buscar y, aparte, otras distintas para confirmar el resultado
CV_BUSQUEDA = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
CV_CONFIRMACION = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=100)


def crear_modelo(C, regularizacion):
    """Pipeline preprocesador + regresión logística con los hiperparámetros dados."""
    if regularizacion == "l1":  # L1 puede dejar coeficientes a cero; lbfgs no la admite
        opciones = {"l1_ratio": 1.0, "solver": "liblinear", "random_state": RANDOM_STATE}
    else:
        opciones = {"l1_ratio": 0.0, "solver": "lbfgs"}
    return Pipeline([
        ("preprocesador", construir_preprocesador()),
        ("modelo", LogisticRegression(C=C, class_weight="balanced", max_iter=1000, **opciones)),
    ])


def auc_por_particion(params, X, y, cv):
    """AUC en cada partición. El Pipeline entero se ajusta dentro: sin fuga."""
    return cross_val_score(crear_modelo(**params), X, y, cv=cv, scoring="roc_auc",
                           error_score="raise")


def crear_objetivo(X, y):
    """Función que Optuna maximiza: el AUC medio de la validación cruzada."""
    def objetivo(prueba):
        params = {
            "C": prueba.suggest_float("C", 1e-3, 100, log=True),
            "regularizacion": prueba.suggest_categorical("regularizacion", ["l1", "l2"]),
        }
        aucs = auc_por_particion(params, X, y, CV_BUSQUEDA)
        prueba.set_user_attr("auc_std", float(aucs.std()))

        with mlflow.start_run(run_name=f"prueba {prueba.number}"):
            mlflow.log_params(params)
            mlflow.log_metrics({"auc_cv": aucs.mean(), "auc_cv_std": aucs.std()})
        return aucs.mean()
    return objetivo


if __name__ == "__main__":
    mlflow.set_tracking_uri(f"sqlite:///{RAIZ / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENTO)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X_train, X_val, _, y_train, y_val, _ = dividir_datos(limpiar(cargar_datos()))
    X = pd.concat([X_train, X_val])
    y = pd.concat([y_train, y_val])

    # 1. Búsqueda. La primera prueba es el modelo actual, para tener la referencia
    estudio = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    estudio.enqueue_trial(ACTUAL)
    estudio.optimize(crear_objetivo(X, y), n_trials=N_PRUEBAS)

    pruebas = pd.DataFrame([
        {"prueba": p.number, **p.params, "auc_cv": p.value, "auc_cv_std": p.user_attrs["auc_std"]}
        for p in estudio.trials
    ]).sort_values("auc_cv", ascending=False)
    print(f"Mejores pruebas de {N_PRUEBAS}:")
    print(pruebas.head(5).round(4).to_string(index=False))
    print(f"\nModelo actual en la búsqueda: {estudio.trials[0].value:.4f}")
    print(f"AUC de todas las pruebas: de {pruebas['auc_cv'].min():.4f} a {pruebas['auc_cv'].max():.4f}")

    # 2. Confirmación con otros 10 repartos (50 particiones): el mejor de 50 intentos
    # sale algo favorecido en las particiones de la búsqueda. Son los mismos
    # pacientes repartidos de otra forma, así que no sustituye al test
    auc_actual = auc_por_particion(ACTUAL, X, y, CV_CONFIRMACION)
    auc_mejor = auc_por_particion(estudio.best_params, X, y, CV_CONFIRMACION)
    mejora = float(np.mean(auc_mejor - auc_actual))
    print(f"\nConfirmación en {len(auc_actual)} particiones distintas:")
    print(f"  actual   {ACTUAL}: {auc_actual.mean():.4f} ± {auc_actual.std():.4f}")
    print(f"  ajustado {estudio.best_params}: {auc_mejor.mean():.4f} ± {auc_mejor.std():.4f}")
    print(f"  mejora media: {mejora:+.4f} (mínimo para cambiar: {MEJORA_MINIMA})")
    print("  Decisión:", "cambiar al ajustado" if mejora >= MEJORA_MINIMA else "mantener el actual")

    with mlflow.start_run(run_name="confirmacion"):
        mlflow.log_params(estudio.best_params)
        mlflow.log_metrics({"auc_actual": auc_actual.mean(), "auc_ajustado": auc_mejor.mean(),
                            "mejora": mejora})

    pruebas.round(5).to_csv(RUTA_RESULTADOS, index=False)
    print(f"\nGuardado: {RUTA_RESULTADOS.relative_to(RAIZ)}")
