"""Tests de api/app.py con el modelo real de modelos/ (sí está en Git)."""
import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.app as api_app
from src.preprocesado import RAIZ

UMBRAL = json.loads((RAIZ / "modelos" / "config.json").read_text())["umbral"]


@pytest.fixture
def cliente():
    # Con "with" se ejecuta el lifespan: carga el modelo como al arrancar uvicorn
    with TestClient(api_app.app) as c:
        yield c


# ---------- /health ----------

def test_health(cliente):
    respuesta = cliente.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"status": "ok", "modelo_cargado": True, "umbral": UMBRAL}


# ---------- /predict con datos válidos ----------

def test_predict_paciente_de_riesgo(cliente, paciente):
    respuesta = cliente.post("/predict", json=paciente)
    assert respuesta.status_code == 200

    datos = respuesta.json()
    assert set(datos) == {"puntuacion", "umbral", "riesgo", "mensaje"}
    assert 0 <= datos["puntuacion"] <= 1
    assert datos["umbral"] == UMBRAL
    assert datos["riesgo"] is True
    assert datos["mensaje"].startswith("Riesgo elevado")


def test_predict_paciente_sin_riesgo(cliente, paciente):
    nino = paciente | {"age": 8, "heart_disease": 0, "ever_married": "No",
                       "work_type": "children", "avg_glucose_level": 90.0,
                       "bmi": 18.0, "smoking_status": "never smoked"}
    datos = cliente.post("/predict", json=nino).json()
    assert datos["riesgo"] is False
    assert datos["puntuacion"] < UMBRAL


def test_riesgo_coincide_con_umbral(cliente, paciente):
    # riesgo se decide con el umbral de config.json, no con 0,5
    for edad in (30, 50, 70, 85):
        datos = cliente.post("/predict", json=paciente | {"age": edad}).json()
        assert datos["riesgo"] == (datos["puntuacion"] >= UMBRAL)


def test_api_igual_que_el_modelo(cliente, paciente):
    # La API no transforma dos veces: da lo mismo que el Pipeline directamente
    modelo = joblib.load(RAIZ / "modelos" / "modelo.joblib")
    esperado = modelo.predict_proba(pd.DataFrame([paciente]))[0, 1]
    datos = cliente.post("/predict", json=paciente).json()
    assert datos["puntuacion"] == pytest.approx(esperado, abs=1e-4)


def test_bmi_vacio_se_acepta(cliente, paciente):
    con_bmi = cliente.post("/predict", json=paciente).json()
    sin_bmi = cliente.post("/predict", json=paciente | {"bmi": None})
    assert sin_bmi.status_code == 200
    # Lo que avisamos en el README: sin bmi la puntuación sube
    assert sin_bmi.json()["puntuacion"] > con_bmi["puntuacion"]


def test_bmi_ausente_se_acepta(cliente, paciente):
    sin_campo = {k: v for k, v in paciente.items() if k != "bmi"}
    assert cliente.post("/predict", json=sin_campo).status_code == 200


def test_gender_other_se_acepta(cliente, paciente):
    assert cliente.post("/predict", json=paciente | {"gender": "Other"}).status_code == 200


# ---------- /predict con datos inválidos: 422 ----------

@pytest.mark.parametrize("campo, valor", [
    ("gender", "X"),
    ("age", -1),
    ("age", 150),
    ("hypertension", 2),
    ("avg_glucose_level", 0),
    ("bmi", -5),
    ("smoking_status", "a veces"),
    ("work_type", "private"),  # distingue mayúsculas, como en el CSV
])
def test_valor_invalido_da_422(cliente, paciente, campo, valor):
    respuesta = cliente.post("/predict", json=paciente | {campo: valor})
    assert respuesta.status_code == 422


def test_campo_obligatorio_que_falta_da_422(cliente, paciente):
    sin_edad = {k: v for k, v in paciente.items() if k != "age"}
    assert cliente.post("/predict", json=sin_edad).status_code == 422


# ---------- Sin modelo: 503 ----------

def test_sin_modelo_da_503(monkeypatch, tmp_path, paciente):
    # Simula que modelos/ está vacía: la API arranca, pero no puede predecir
    monkeypatch.setattr(api_app, "RUTA_MODELO", tmp_path / "modelo.joblib")
    monkeypatch.setattr(api_app, "RUTA_CONFIG", tmp_path / "config.json")
    with TestClient(api_app.app) as c:
        assert c.get("/health").json()["modelo_cargado"] is False
        assert c.post("/predict", json=paciente).status_code == 503
