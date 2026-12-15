"""Validación cruzada estratificada de los modelos de sklearn (#16).

Mide cuánto varían las métricas según qué pacientes caigan en cada partición,
para saber si una diferencia de 1 ictus entre modelos es real o es ruido.

Ejecutar desde la raíz del repo: python -m src.validacion_cruzada
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluacion import calcular_metricas
from src.preprocesado import (RAIZ, RANDOM_STATE, cargar_datos,
                              construir_preprocesador, dividir_datos, limpiar)

N_PARTICIONES = 5
N_SEMILLAS = 10  # repeticiones de la CV para ver cuánto depende el AUC del split
RUTA_RESULTADOS = RAIZ / "reportes" / "validacion_cruzada.csv"

# Mismos modelos que en MLflow (src/experimentos.py), cada uno con el umbral
# que ya eligió en validación. El umbral se deja FIJO: medimos el modelo tal
# como lo usaríamos, sin volver a ajustarlo en cada partición.
MODELOS = {
    "Baseline (umbral 0,5)": (dict(), 0.50),
    "class_weight (elegido)": (dict(class_weight="balanced"), 0.68),
    "class_weight + L2 fuerte": (dict(class_weight="balanced", C=0.01), 0.62),
}


def crear_modelo(**opciones):
    """Pipeline preprocesador + regresión logística: se ajusta entero en cada partición."""
    return Pipeline([
        ("preprocesador", construir_preprocesador()),
        ("modelo", LogisticRegression(max_iter=1000, **opciones)),
    ])


def validar(modelo, umbral, X, y, semilla=RANDOM_STATE):
    """Entrena y evalúa el modelo en cada partición. Devuelve una fila por partición."""
    particiones = StratifiedKFold(n_splits=N_PARTICIONES, shuffle=True,
                                  random_state=semilla)
    filas = []
    for i, (idx_entreno, idx_eval) in enumerate(particiones.split(X, y), start=1):
        # clone(): un modelo nuevo sin entrenar en cada partición. El preprocesador
        # aprende la mediana y el one-hot solo con la parte de entreno: sin fuga.
        m = clone(modelo).fit(X.iloc[idx_entreno], y.iloc[idx_entreno])

        y_eval = y.iloc[idx_eval]
        probabilidades = m.predict_proba(X.iloc[idx_eval])[:, 1]
        avisos = probabilidades >= umbral

        filas.append({
            "particion": i,
            **calcular_metricas(y_eval, probabilidades, umbral),
            "ictus_detectados": int((avisos & (y_eval == 1)).sum()),
            "ictus_total": int(y_eval.sum()),
            "falsas_alarmas": int((avisos & (y_eval == 0)).sum()),
            "avisos": int(avisos.sum()),
            "probabilidades": probabilidades,  # para comparar modelos con los mismos avisos
            "y_eval": y_eval.to_numpy(),
        })
    return filas


def detectados_con_n_avisos(probabilidades, y_eval, n):
    """Ictus detectados si avisamos solo a los n pacientes con más puntuación."""
    mas_altos = np.argsort(-probabilidades)[:n]
    return int(y_eval[mas_altos].sum())


if __name__ == "__main__":
    # Solo train + val. El test NO entra: se mira una sola vez en la #12.
    X_train, X_val, _, y_train, y_val, _ = dividir_datos(limpiar(cargar_datos()))
    X = pd.concat([X_train, X_val])
    y = pd.concat([y_train, y_val])
    print(f"Train + val: {len(X)} pacientes, {y.sum()} ictus, {N_PARTICIONES} particiones\n")

    resultados = pd.DataFrame([
        {"modelo": nombre, "umbral": umbral, **fila}
        for nombre, (opciones, umbral) in MODELOS.items()
        for fila in validar(crear_modelo(**opciones), umbral, X, y)
    ])

    # Resumen: media ± desviación de cada métrica entre particiones
    resumen = resultados.groupby("modelo", sort=False)[
        ["recall", "precision", "auc_roc", "ictus_detectados", "falsas_alarmas"]
    ].agg(["mean", "std"]).round(3)
    print(resumen.to_string(), "\n")

    # Comparación por pares: en cada partición, ¿cuántos ictus más detecta el L2?
    # Es la pregunta del empate: si la diferencia cambia de signo, es ruido.
    por_particion = resultados.pivot(index="particion", columns="modelo",
                                     values="ictus_detectados")
    diferencia = (por_particion["class_weight + L2 fuerte"]
                  - por_particion["class_weight (elegido)"])
    print("Ictus detectados por partición:")
    print(por_particion.assign(**{"L2 - elegido": diferencia}).to_string(), "\n")

    recall_elegido = resultados.loc[resultados["modelo"] == "class_weight (elegido)", "recall"]
    print(f"Recall del elegido: {recall_elegido.mean():.3f} ± {recall_elegido.std():.3f} "
          f"(de {recall_elegido.min():.3f} a {recall_elegido.max():.3f})")
    print(f"Diferencia L2 - elegido: media {diferencia.mean():+.1f} ictus, "
          f"de {diferencia.min():+d} a {diferencia.max():+d}\n")

    # El L2 tiene un umbral más bajo (0,62 frente a 0,68) y avisa a más pacientes.
    # ¿Detecta más porque es mejor modelo o solo porque avisa más? Para saberlo,
    # damos al elegido el mismo número de avisos que el L2 en cada partición.
    elegido = resultados[resultados["modelo"] == "class_weight (elegido)"].set_index("particion")
    l2 = resultados[resultados["modelo"] == "class_weight + L2 fuerte"].set_index("particion")
    igualados = pd.DataFrame({
        "avisos": l2["avisos"],
        "L2": l2["ictus_detectados"],
        "elegido con los mismos avisos": [
            detectados_con_n_avisos(e.probabilidades, e.y_eval, n)
            for e, n in zip(elegido.itertuples(), l2["avisos"])
        ],
    })
    igualados["L2 - elegido"] = igualados["L2"] - igualados["elegido con los mismos avisos"]
    print("Con el mismo número de avisos:")
    print(igualados.to_string())
    print(f"Diferencia media: {igualados['L2 - elegido'].mean():+.1f} ictus")

    # ¿Fue suerte el AUC de 0,904 en val? Repetimos la CV del elegido con otras
    # semillas: cada una reparte a los pacientes de forma distinta.
    opciones, umbral = MODELOS["class_weight (elegido)"]
    aucs = np.array([
        fila["auc_roc"]
        for semilla in range(N_SEMILLAS)
        for fila in validar(crear_modelo(**opciones), umbral, X, y, semilla)
    ])
    print(f"\nAUC del elegido con {N_SEMILLAS} semillas ({len(aucs)} particiones): "
          f"{aucs.mean():.3f} ± {aucs.std():.3f} (de {aucs.min():.3f} a {aucs.max():.3f}), "
          f"{(aucs >= 0.90).mean():.0%} llega a 0,90")

    RUTA_RESULTADOS.parent.mkdir(exist_ok=True)
    resultados.drop(columns=["probabilidades", "y_eval"]).round(4).to_csv(
        RUTA_RESULTADOS, index=False)
    print(f"\nGuardado: {RUTA_RESULTADOS.relative_to(RAIZ)}")
