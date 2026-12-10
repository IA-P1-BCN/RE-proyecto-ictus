import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def calcular_metricas(y_real, probabilidades, umbral=0.5):
    """Devuelve siempre las mismas métricas para comparar modelos."""
    predicciones = (np.asarray(probabilidades) >= umbral).astype(int)
    return {
        "recall": recall_score(y_real, predicciones, zero_division=0),
        "precision": precision_score(y_real, predicciones, zero_division=0),
        "f1": f1_score(y_real, predicciones, zero_division=0),
        "auc_roc": roc_auc_score(y_real, probabilidades),
    }