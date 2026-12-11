"""Red densa en Keras con Dropout, EarlyStopping y curvas de pérdida (#6).

Ejecutar desde la raíz del repo: python -m src.train_keras
"""
import matplotlib

matplotlib.use("Agg")  # guarda la figura en archivo sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from src.evaluacion import calcular_metricas, elegir_umbral
from src.preprocesado import (
    RAIZ,
    RANDOM_STATE,
    cargar_datos,
    construir_preprocesador,
    dividir_datos,
    limpiar,
    preparar_X,
)

RUTA_CURVAS = RAIZ / "reportes" / "curvas_perdida_keras.png"

EPOCAS_MAX = 200
TAMANO_LOTE = 64
PACIENCIA = 15
DROPOUT = 0.3


def construir_red(n_entradas):
    """Red densa: 2 capas ocultas con Dropout y salida sigmoide (probabilidad de ictus)."""
    red = keras.Sequential([
        keras.Input(shape=(n_entradas,)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(DROPOUT),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dropout(DROPOUT),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    red.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return red


def pesos_de_clase(y):
    """class_weight='balanced' (decisión de la #7): cada ictus pesa ~10 veces más."""
    clases = np.unique(y)
    pesos = compute_class_weight(class_weight="balanced", classes=clases, y=y)
    return dict(zip(clases.tolist(), pesos.tolist()))


def guardar_curvas(historia, ruta=RUTA_CURVAS):
    """Guarda la pérdida de train y de val por época, marcando la mejor época."""
    perdida = historia.history["loss"]
    perdida_val = historia.history["val_loss"]
    epocas = range(1, len(perdida) + 1)  # las épocas se cuentan desde 1
    mejor = int(np.argmin(perdida_val)) + 1

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epocas, perdida, label="train")
    ax.plot(epocas, perdida_val, label="val")
    ax.axvline(mejor, color="grey", linestyle="--", label=f"mejor época ({mejor})")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida (binary cross-entropy)")
    ax.set_title("Curvas de pérdida de la red")
    ax.legend()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    keras.utils.set_random_seed(RANDOM_STATE)  # resultados repetibles

    # 1. Datos: los mismos de siempre (mismo split que el baseline)
    df = limpiar(cargar_datos())
    X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos(df)

    # 2. Preprocesador: fit solo con train, y transformar train y val
    preprocesador = construir_preprocesador().fit(X_train)
    X_train_red = preparar_X(X_train, preprocesador)
    X_val_red = preparar_X(X_val, preprocesador)

    # 3. Red
    red = construir_red(X_train_red.shape[1])
    parada = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PACIENCIA, restore_best_weights=True
    )

    # 4. Entrenamiento
    # Los mismos pesos en train y en val: si no, val_loss se calcula sin pesos,
    # las dos curvas no son comparables y EarlyStopping decide con otra pérdida.
    pesos = pesos_de_clase(y_train.to_numpy())
    pesos_val = y_val.map(pesos).to_numpy()
    historia = red.fit(
        X_train_red, y_train.to_numpy(),
        validation_data=(X_val_red, y_val.to_numpy(), pesos_val),
        epochs=EPOCAS_MAX,
        batch_size=TAMANO_LOTE,
        class_weight=pesos,
        callbacks=[parada],
        verbose=0,
    )
    guardar_curvas(historia)

    # 5. Métricas en val, con las mismas funciones que el baseline
    y_proba = red.predict(X_val_red, verbose=0).ravel()
    umbral = elegir_umbral(y_val, y_proba)

    print(f"Épocas entrenadas: {len(historia.history['loss'])} (mejor: {np.argmin(historia.history['val_loss']) + 1})")
    for nombre_umbral, u in [("0,5", 0.5), (f"elegido {umbral}", umbral)]:
        metricas = calcular_metricas(y_val, y_proba, u)
        print(f"Red Keras en val, umbral {nombre_umbral}:")
        for nombre, valor in metricas.items():
            print(f"  {nombre}: {valor:.3f}")
    print(f"Curvas guardadas en {RUTA_CURVAS.relative_to(RAIZ)}")
