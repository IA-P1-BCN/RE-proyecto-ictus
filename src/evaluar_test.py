"""Informe final en test (#12): se ejecuta UNA SOLA VEZ.

El modelo y el umbral ya están fijados (modelos/). Aquí solo medimos:
- métricas en train, val y test, y el gap train-test
- la comparación con lo que esperábamos por la validación cruzada (#16)
- la matriz de confusión en test
- las variables que más pesan en el modelo

Después de ver estos resultados NO se cambia ni el modelo ni el umbral.

Ejecutar desde la raíz del repo: python -m src.evaluar_test
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")  # guarda la figura en archivo sin abrir ventanas

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.evaluacion import calcular_metricas
from src.preprocesado import RAIZ, cargar_datos, dividir_datos, limpiar

RUTA_MODELO = RAIZ / "modelos" / "modelo.joblib"
RUTA_CONFIG = RAIZ / "modelos" / "config.json"
RUTA_CV = RAIZ / "reportes" / "validacion_cruzada.csv"
MODELO_CV = "class_weight (elegido)"  # nombre del modelo elegido en el CSV de la #16

RUTA_METRICAS = RAIZ / "reportes" / "resultados_test.csv"
RUTA_MATRIZ = RAIZ / "reportes" / "matriz_confusion_test.png"
RUTA_COEFICIENTES = RAIZ / "reportes" / "coeficientes.csv"

METRICAS = ["recall", "precision", "f1", "auc_roc"]
LIMITE_GAP = 0.05  # según la issue: si el gap supera 5 puntos, hay que explicarlo


def medir(modelo, umbral, X, y):
    """Métricas de siempre + conteos, para que se entiendan en número de pacientes."""
    probabilidades = modelo.predict_proba(X)[:, 1]
    avisos = probabilidades >= umbral
    return {
        **calcular_metricas(y, probabilidades, umbral),
        "ictus_detectados": int((avisos & (y == 1)).sum()),
        "ictus_total": int(y.sum()),
        "falsas_alarmas": int((avisos & (y == 0)).sum()),
        "pacientes": len(y),
    }


def esperado_por_cv():
    """Media de la validación cruzada del modelo elegido (#16): lo que esperábamos en test."""
    cv = pd.read_csv(RUTA_CV)
    cv = cv[cv["modelo"] == MODELO_CV]
    return cv[METRICAS].mean().to_dict()


def guardar_matriz(y_test, probabilidades, umbral):
    """Matriz de confusión en test, con los nombres en español."""
    matriz = confusion_matrix(y_test, probabilidades >= umbral)
    pantalla = ConfusionMatrixDisplay(matriz, display_labels=["Sin ictus", "Ictus"])
    pantalla.plot(cmap="Blues", values_format="d")
    plt.title(f"Matriz de confusión en test (umbral {umbral})")
    plt.xlabel("Predicción del modelo")
    plt.ylabel("Realidad")
    plt.tight_layout()
    plt.savefig(RUTA_MATRIZ, dpi=120)
    plt.close()
    return matriz


def coeficientes(modelo):
    """Coeficientes de la regresión logística, de mayor a menor peso (en valor absoluto).

    Las numéricas están escaladas, así que su coeficiente es el efecto de subir
    una desviación típica. Las categóricas comparan cada categoría con las demás.
    """
    nombres = modelo.named_steps["preprocesador"].get_feature_names_out()
    valores = modelo.named_steps["modelo"].coef_[0]
    tabla = pd.DataFrame({"variable": nombres, "coeficiente": valores})
    tabla["peso"] = tabla["coeficiente"].abs()
    return tabla.sort_values("peso", ascending=False).drop(columns="peso")


if __name__ == "__main__":
    # 1. Los mismos datos y el mismo split que en todo el proyecto (semilla 42)
    df = limpiar(cargar_datos())
    X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos(df)

    # 2. El modelo y el umbral ya elegidos: aquí no se entrena nada
    modelo = joblib.load(RUTA_MODELO)
    umbral = json.loads(RUTA_CONFIG.read_text())["umbral"]

    # 3. Métricas en los tres conjuntos + lo esperado por la validación cruzada
    resultados = pd.DataFrame({
        "train": medir(modelo, umbral, X_train, y_train),
        "val": medir(modelo, umbral, X_val, y_val),
        "test": medir(modelo, umbral, X_test, y_test),
    }).T
    cv = esperado_por_cv()
    resultados.loc["cv (esperado)", METRICAS] = [cv[m] for m in METRICAS]
    resultados.to_csv(RUTA_METRICAS, index_label="conjunto")

    print(f"Umbral: {umbral}\n")
    print(resultados.round(3).to_string())

    # 4. Gaps: train-test (lo que pide la issue) y CV-test (lo que esperábamos)
    print("\nGaps (en puntos):")
    for m in METRICAS:
        gap_train = resultados.loc["train", m] - resultados.loc["test", m]
        gap_cv = resultados.loc["cv (esperado)", m] - resultados.loc["test", m]
        aviso = "  <- más de 5 puntos: explicar en el README" if abs(gap_train) > LIMITE_GAP else ""
        print(f"  {m:10s} train-test {gap_train * 100:+6.1f} | cv-test {gap_cv * 100:+6.1f}{aviso}")

    # 5. Matriz de confusión en test
    probabilidades_test = modelo.predict_proba(X_test)[:, 1]
    (vn, fp), (fn, vp) = guardar_matriz(y_test, probabilidades_test, umbral)
    print(f"\nMatriz de confusión en test: {vp} ictus detectados, {fn} no detectados, "
          f"{fp} falsas alarmas, {vn} sanos bien clasificados")

    # 6. Variables que más pesan
    tabla = coeficientes(modelo)
    tabla.to_csv(RUTA_COEFICIENTES, index=False)
    print("\nVariables que más pesan (top 10):")
    print(tabla.head(10).round(3).to_string(index=False))

    print(f"\nGuardado en {RUTA_METRICAS.name}, {RUTA_MATRIZ.name} y {RUTA_COEFICIENTES.name}")
