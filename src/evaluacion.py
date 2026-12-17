import numpy as np
from sklearn.metrics import (f1_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score)


def calcular_metricas(y_real, probabilidades, umbral=0.5):
    """Devuelve siempre las mismas métricas para comparar modelos."""
    predicciones = (np.asarray(probabilidades) >= umbral).astype(int)
    return {
        "recall": recall_score(y_real, predicciones, zero_division=0),
        "precision": precision_score(y_real, predicciones, zero_division=0),
        "f1": f1_score(y_real, predicciones, zero_division=0),
        "auc_roc": roc_auc_score(y_real, probabilidades),
    }


def elegir_umbral(y_val, probabilidades, beta=2):
    """Elige con validación el umbral con mejor F-beta (beta=2 prioriza el recall)."""
    probabilidades = np.asarray(probabilidades)
    umbrales = np.round(np.arange(0.01, 1.00, 0.01), 2)
    puntuaciones = [
        fbeta_score(y_val, (probabilidades >= u).astype(int), beta=beta, zero_division=0)
        for u in umbrales
    ]
    return float(umbrales[np.argmax(puntuaciones)])
