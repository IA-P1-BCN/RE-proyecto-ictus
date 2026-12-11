from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluacion import calcular_metricas
from src.preprocesado import (
    RANDOM_STATE,
    cargar_datos,
    construir_preprocesador,
    dividir_datos,
    limpiar,
)

UMBRAL = 0.5  # umbral por defecto: el baseline no lo ajusta (eso es la #10)


def construir_modelo():
    """Pipeline baseline: preprocesador + regresión logística sin ajustes de desbalance."""
    return Pipeline([
        ("preprocesador", construir_preprocesador()),
        ("modelo", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


if __name__ == "__main__":
    df = limpiar(cargar_datos())
    X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos(df)

    modelo = construir_modelo()
    # el preprocesador se ajusta aquí, solo con train
    modelo.fit(X_train, y_train)

    y_proba = modelo.predict_proba(X_val)[:, 1]  # probabilidad de ictus

    metricas = calcular_metricas(y_val, y_proba, UMBRAL)
    print(f"Baseline (regresión logística) en val, umbral {UMBRAL}:")
    for nombre, valor in metricas.items():
        print(f"  {nombre}: {valor:.3f}")
    detectados = ((y_proba >= UMBRAL) & (y_val.to_numpy() == 1)).sum()
    print(f"  ictus detectados: {detectados} de {(y_val == 1).sum()}")
