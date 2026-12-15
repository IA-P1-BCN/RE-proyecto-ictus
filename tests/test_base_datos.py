"""Tests de api/base_datos.py: cada predicción queda guardada."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

import api.app as api_app


@pytest.fixture
def cliente():
    with TestClient(api_app.app) as c:
        yield c


def leer_filas(url):
    with create_engine(url).connect() as conexion:
        return conexion.execute(text("SELECT * FROM predicciones ORDER BY id")).mappings().all()


def test_guarda_entrada_y_prediccion(cliente, paciente, base_datos_temporal):
    respuesta = cliente.post("/predict", json=paciente).json()

    filas = leer_filas(base_datos_temporal)
    assert len(filas) == 1
    fila = filas[0]
    assert {campo: fila[campo] for campo in paciente} == paciente
    assert fila["puntuacion"] == respuesta["puntuacion"]
    assert fila["umbral"] == respuesta["umbral"]
    assert bool(fila["riesgo"]) is respuesta["riesgo"]
    assert fila["fecha"] is not None


def test_guarda_bmi_vacio_como_nulo(cliente, paciente, base_datos_temporal):
    cliente.post("/predict", json=paciente | {"bmi": None})
    assert leer_filas(base_datos_temporal)[0]["bmi"] is None


def test_no_guarda_peticiones_invalidas(cliente, paciente, base_datos_temporal):
    cliente.post("/predict", json=paciente | {"age": 150})
    assert leer_filas(base_datos_temporal) == []


def test_conserva_los_datos_al_reiniciar(paciente, base_datos_temporal):
    for _ in range(2):  # cada "with" arranca y para la API
        with TestClient(api_app.app) as c:
            c.post("/predict", json=paciente)
    assert len(leer_filas(base_datos_temporal)) == 2


def test_si_la_base_no_arranca_la_api_predice(monkeypatch, tmp_path, paciente):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'no_existe' / 'test.db'}")
    with TestClient(api_app.app) as c:
        assert c.post("/predict", json=paciente).status_code == 200


def test_si_falla_al_guardar_la_api_predice(cliente, paciente, base_datos_temporal):
    with create_engine(base_datos_temporal).begin() as conexion:
        conexion.execute(text("DROP TABLE predicciones"))
    assert cliente.post("/predict", json=paciente).status_code == 200
