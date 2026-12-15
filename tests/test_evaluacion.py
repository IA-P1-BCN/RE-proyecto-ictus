"""Tests de src/evaluacion.py: métricas y elección del umbral."""
import pytest

from src.evaluacion import calcular_metricas, elegir_umbral

# Ejemplo pequeño que se puede comprobar a mano:
# 2 pacientes sin ictus (0) y 2 con ictus (1); el modelo da más puntuación a los ictus
Y_REAL = [0, 0, 1, 1]
PROBABILIDADES = [0.1, 0.4, 0.6, 0.9]


# ---------- calcular_metricas ----------

def test_devuelve_siempre_las_mismas_metricas():
    # Todos los experimentos de MLflow se comparan con estas cuatro
    metricas = calcular_metricas(Y_REAL, PROBABILIDADES)
    assert set(metricas) == {"recall", "precision", "f1", "auc_roc"}


def test_modelo_perfecto():
    # Con umbral 0,5 avisa justo a los dos ictus y a nadie más
    metricas = calcular_metricas(Y_REAL, PROBABILIDADES, umbral=0.5)
    assert metricas["recall"] == 1
    assert metricas["precision"] == 1
    assert metricas["f1"] == 1
    assert metricas["auc_roc"] == 1


def test_el_umbral_cambia_las_predicciones():
    # Con umbral 0,95 no avisa a nadie: no detecta ningún ictus
    metricas = calcular_metricas(Y_REAL, PROBABILIDADES, umbral=0.95)
    assert metricas["recall"] == 0
    assert metricas["precision"] == 0  # zero_division=0: no da error


def test_auc_no_depende_del_umbral():
    # El AUC mira cómo ordena el modelo a los pacientes, no dónde cortamos
    auc_05 = calcular_metricas(Y_REAL, PROBABILIDADES, umbral=0.5)["auc_roc"]
    auc_095 = calcular_metricas(Y_REAL, PROBABILIDADES, umbral=0.95)["auc_roc"]
    assert auc_05 == auc_095


def test_puntuacion_igual_al_umbral_cuenta_como_aviso():
    # Usamos >= (como la API): un paciente justo en el umbral recibe aviso
    metricas = calcular_metricas([0, 1], [0.2, 0.68], umbral=0.68)
    assert metricas["recall"] == 1


# ---------- elegir_umbral ----------

def test_umbral_elegido_separa_bien():
    # Cualquier umbral entre 0,4 y 0,6 detecta los dos ictus sin falsas alarmas
    umbral = elegir_umbral(Y_REAL, PROBABILIDADES)
    assert 0.4 < umbral <= 0.6
    assert calcular_metricas(Y_REAL, PROBABILIDADES, umbral)["recall"] == 1


def test_umbral_dentro_del_rango():
    umbral = elegir_umbral([0, 1, 0, 1, 0], [0.2, 0.3, 0.5, 0.8, 0.1])
    assert 0.01 <= umbral <= 0.99


def test_f2_prefiere_un_umbral_mas_bajo_que_f05():
    # beta=2 da más peso al recall: elige un umbral más bajo (avisa a más pacientes)
    # que beta=0.5, que da más peso a la precisión
    y_real = [0, 0, 0, 1, 1]
    probabilidades = [0.1, 0.5, 0.7, 0.6, 0.9]
    umbral_f2 = elegir_umbral(y_real, probabilidades, beta=2)
    umbral_f05 = elegir_umbral(y_real, probabilidades, beta=0.5)
    assert umbral_f2 < umbral_f05
    assert calcular_metricas(y_real, probabilidades, umbral_f2)["recall"] == 1
