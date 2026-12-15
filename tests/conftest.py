"""Datos compartidos por los tests (pytest carga este archivo solo)."""
import numpy as np
import pandas as pd
import pytest

# Todos los valores posibles de cada categórica, como en el CSV original
VALORES = {
    "gender": ["Male", "Female"],
    "ever_married": ["Yes", "No"],
    "work_type": ["children", "Govt_job", "Never_worked", "Private", "Self-employed"],
    "Residence_type": ["Rural", "Urban"],
    "smoking_status": ["formerly smoked", "never smoked", "smokes", "Unknown"],
}


@pytest.fixture(autouse=True)
def base_datos_temporal(monkeypatch, tmp_path):
    """Cada test usa su propia base vacía: nunca escribe en predicciones.db."""
    url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    return url


@pytest.fixture
def df_sintetico():
    """200 pacientes inventados con las mismas columnas que el CSV.

    No depende del CSV real (que no está en Git). Tiene un 10 % de ictus,
    algunos bmi vacíos y todas las categorías, para que el one-hot salga completo.
    """
    n = 200
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "id": np.arange(1000, 1000 + n),
        "age": rng.uniform(1, 90, n).round(1),
        "hypertension": rng.integers(0, 2, n),
        "heart_disease": rng.integers(0, 2, n),
        "avg_glucose_level": rng.uniform(55, 270, n).round(2),
        "bmi": rng.uniform(15, 45, n).round(1),
        "stroke": [1 if i % 10 == 0 else 0 for i in range(n)],
    })
    for columna, valores in VALORES.items():
        df[columna] = [valores[i % len(valores)] for i in range(n)]
    df.loc[::15, "bmi"] = np.nan  # algunos nulos, como en el dataset real
    return df


@pytest.fixture
def paciente():
    """Paciente válido para la API (el mismo ejemplo que en /docs y el README)."""
    return {
        "gender": "Male", "age": 67, "hypertension": 0, "heart_disease": 1,
        "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
        "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked",
    }
