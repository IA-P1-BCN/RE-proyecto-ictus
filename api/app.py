"""API de cribado de riesgo de ictus (#11).

Ejecutar desde la raíz del repo:
    uvicorn api.app:app --reload

Carga una sola vez, al arrancar, el paquete del modelo (#9) de MODEL_DIR:
- modelo.joblib: Pipeline completo (preprocesador + modelo).
- config.json: umbral de decisión elegido con validación (#10).

Cada predicción se guarda en una base de datos (api/base_datos.py, #19).
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.base_datos import conectar, guardar
from src.preprocesado import RAIZ, limpiar

load_dotenv()  # lee .env si existe (MODEL_DIR, DATABASE_URL)

MODEL_DIR = Path(os.getenv("MODEL_DIR", RAIZ / "modelos"))
if not MODEL_DIR.is_absolute():
    MODEL_DIR = RAIZ / MODEL_DIR  # rutas relativas, siempre desde la raíz del repo

RUTA_MODELO = MODEL_DIR / "modelo.joblib"
RUTA_CONFIG = MODEL_DIR / "config.json"

estado = {}  # modelo y umbral cargados al arrancar


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el modelo y el umbral una vez al arrancar, no en cada petición."""
    if RUTA_MODELO.exists() and RUTA_CONFIG.exists():
        estado["modelo"] = joblib.load(RUTA_MODELO)
        estado["umbral"] = float(json.loads(RUTA_CONFIG.read_text())["umbral"])
    estado["base_datos"] = conectar()
    yield
    if estado["base_datos"] is not None:
        estado["base_datos"].dispose()
    estado.clear()


app = FastAPI(
    title="Cribado de riesgo de ictus",
    description="Ejercicio académico. No es una herramienta médica. "
                "Las peticiones se guardan: no introduzcas datos de personas reales.",
    lifespan=lifespan,
)


class Paciente(BaseModel):
    """Datos de un paciente, con los mismos nombres y valores que el CSV original."""

    gender: Literal["Male", "Female", "Other"]
    age: float = Field(ge=0, le=120)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["children", "Govt_job", "Never_worked", "Private", "Self-employed"]
    Residence_type: Literal["Rural", "Urban"]
    avg_glucose_level: float = Field(gt=0)
    bmi: float | None = Field(default=None, gt=0, description="Opcional: si falta, se imputa")
    smoking_status: Literal["formerly smoked", "never smoked", "smokes", "Unknown"]

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "gender": "Male", "age": 67, "hypertension": 0, "heart_disease": 1,
                "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
                "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked",
            }]
        }
    }


class Prediccion(BaseModel):
    # No es una probabilidad real de ictus: con class_weight="balanced" el modelo
    # entrena como si hubiera tantos ictus como no-ictus, y los valores salen inflados.
    # Solo sirve para comparar con el umbral (y ordenar pacientes por prioridad).
    puntuacion: float = Field(description="Puntuación de riesgo entre 0 y 1. No es un porcentaje de riesgo real.")
    umbral: float
    riesgo: bool
    mensaje: str


@app.get("/health")
def health():
    """Comprueba que la API funciona y si el modelo está cargado."""
    return {
        "status": "ok",
        "modelo_cargado": "modelo" in estado,
        "umbral": estado.get("umbral"),
    }


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente):
    """Puntuación de riesgo y decisión con el umbral de config.json (no con 0,5)."""
    if "modelo" not in estado:
        raise HTTPException(status_code=503, detail=f"Modelo no cargado: falta {RUTA_MODELO.name} o {RUTA_CONFIG.name} en {MODEL_DIR}")

    df = limpiar(pd.DataFrame([paciente.model_dump()]))
    puntuacion = float(estado["modelo"].predict_proba(df)[0, 1])
    umbral = estado["umbral"]
    riesgo = puntuacion >= umbral
    mensaje = (
        "Riesgo elevado: se recomienda revisión médica."
        if riesgo else
        "Sin riesgo elevado según el modelo."
    )
    prediccion = Prediccion(puntuacion=round(puntuacion, 4), umbral=umbral, riesgo=riesgo, mensaje=mensaje)
    guardar(estado["base_datos"], paciente.model_dump(), prediccion.model_dump(exclude={"mensaje"}))
    return prediccion
