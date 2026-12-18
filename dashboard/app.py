"""Interfaz de cribado de riesgo de ictus.

Streamlit solo pinta el formulario y el resultado: la predicción la hace la API
(api/app.py), que carga el modelo, aplica el umbral y guarda cada petición.

Ejecutar desde la raíz del repo, con la API ya arrancada:
    uvicorn api.app:app --reload
    streamlit run dashboard/app.py

Para usar la API de Render en vez de la local:
    API_URL=https://ictus-api.onrender.com streamlit run dashboard/app.py
"""
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # lee API_URL de .env si existe
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

# Render (plan gratuito) tarda hasta un minuto en despertar la API
TIMEOUT = 90

# Etiqueta en español -> valor que espera la API (los del CSV original)
GENERO = {"Mujer": "Female", "Hombre": "Male", "Otro": "Other"}
SI_NO = {"No": 0, "Sí": 1}
CASADO = {"No": "No", "Sí": "Yes"}
TRABAJO = {
    "Empresa privada": "Private",
    "Autónomo/a": "Self-employed",
    "Sector público": "Govt_job",
    "Menor (niño/a)": "children",
    "Nunca ha trabajado": "Never_worked",
}
RESIDENCIA = {"Urbana": "Urban", "Rural": "Rural"}
TABACO = {
    "Nunca ha fumado": "never smoked",
    "Exfumador/a": "formerly smoked",
    "Fuma": "smokes",
    "Desconocido": "Unknown",
}

st.set_page_config(page_title="Cribado de riesgo de ictus", page_icon="🩺")
st.title("Cribado de riesgo de ictus")
st.warning(
    "Ejercicio académico, no es una herramienta médica. "
    "Las peticiones se guardan: no introduzcas datos de personas reales."
)

with st.form("paciente"):
    col1, col2 = st.columns(2)
    with col1:
        genero = st.selectbox("Género", list(GENERO))
        edad = st.number_input("Edad", min_value=0.0, max_value=120.0, value=50.0, step=1.0)
        hipertension = st.radio("Hipertensión", list(SI_NO), horizontal=True)
        cardiopatia = st.radio("Enfermedad cardíaca", list(SI_NO), horizontal=True)
        casado = st.radio("Ha estado casado/a alguna vez", list(CASADO), horizontal=True)
    with col2:
        trabajo = st.selectbox("Tipo de trabajo", list(TRABAJO))
        residencia = st.radio("Zona de residencia", list(RESIDENCIA), horizontal=True)
        glucosa = st.number_input("Glucosa media (mg/dL)", min_value=1.0, value=100.0, step=1.0)
        imc_desconocido = st.checkbox("No se conoce el IMC (el modelo lo imputa)")
        imc = st.number_input("IMC", min_value=1.0, value=25.0, step=0.1)
        tabaco = st.selectbox("Tabaco", list(TABACO))

    enviar = st.form_submit_button("Calcular riesgo", type="primary")

if enviar:
    paciente = {
        "gender": GENERO[genero],
        "age": edad,
        "hypertension": SI_NO[hipertension],
        "heart_disease": SI_NO[cardiopatia],
        "ever_married": CASADO[casado],
        "work_type": TRABAJO[trabajo],
        "Residence_type": RESIDENCIA[residencia],
        "avg_glucose_level": glucosa,
        "bmi": None if imc_desconocido else imc,
        "smoking_status": TABACO[tabaco],
    }

    try:
        with st.spinner("Consultando el modelo..."):
            respuesta = requests.post(f"{API_URL}/predict", json=paciente, timeout=TIMEOUT)
    except requests.exceptions.ConnectionError:
        st.error(f"No se puede conectar con la API en {API_URL}. ¿Está arrancada?")
        st.stop()
    except requests.exceptions.Timeout:
        st.error("La API no ha respondido a tiempo. Si es la de Render, vuelve a intentarlo en un momento.")
        st.stop()

    if respuesta.status_code != 200:
        # 422: datos no válidos; 503: modelo no cargado. La API explica el motivo en "detail".
        st.error(f"Error {respuesta.status_code} de la API: {respuesta.json().get('detail')}")
        st.stop()

    resultado = respuesta.json()
    if resultado["riesgo"]:
        st.error(resultado["mensaje"])
    else:
        st.success(resultado["mensaje"])

    # La puntuación no es un % de riesgo real (class_weight="balanced" la infla):
    # solo tiene sentido comparada con el umbral.
    col1, col2 = st.columns(2)
    col1.metric("Puntuación del modelo", f"{resultado['puntuacion']:.2f}")
    col2.metric("Umbral de decisión", f"{resultado['umbral']:.2f}")
    st.caption(
        "La puntuación no es una probabilidad de sufrir un ictus. "
        "Solo indica si el paciente queda por encima o por debajo del umbral "
        "que elegimos con validación para priorizar no dejar casos sin detectar."
    )

st.caption(f"API: {API_URL}")
