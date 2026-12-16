"""Guarda cada petición a /predict y su resultado en una base de datos (#19).

Por defecto usa SQLite (predicciones.db, en la raíz del repo). Se puede cambiar
con la variable de entorno DATABASE_URL.
"""
import logging
import os
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from src.preprocesado import RAIZ

logger = logging.getLogger("uvicorn.error")  # sale en la consola de uvicorn

URL_POR_DEFECTO = f"sqlite:///{RAIZ / 'predicciones.db'}"


class Base(DeclarativeBase):
    pass


class Registro(Base):
    """Cada fila es una petición a /predict: datos del paciente + predicción."""

    __tablename__ = "predicciones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    fecha: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Entrada, con los mismos nombres que en la API y el CSV
    gender: Mapped[str] = mapped_column(String(20))
    age: Mapped[float] = mapped_column(Float)
    hypertension: Mapped[int] = mapped_column(Integer)
    heart_disease: Mapped[int] = mapped_column(Integer)
    ever_married: Mapped[str] = mapped_column(String(20))
    work_type: Mapped[str] = mapped_column(String(20))
    Residence_type: Mapped[str] = mapped_column(String(20))
    avg_glucose_level: Mapped[float] = mapped_column(Float)
    bmi: Mapped[float | None] = mapped_column(Float)  # puede faltar, como en la API
    smoking_status: Mapped[str] = mapped_column(String(20))

    # Salida. El umbral también: si cambia el modelo, sabremos con cuál se decidió
    puntuacion: Mapped[float] = mapped_column(Float)
    umbral: Mapped[float] = mapped_column(Float)
    riesgo: Mapped[bool] = mapped_column(Boolean)


def conectar():
    """Crea la conexión y la tabla si no existe. Devuelve None si la base falla."""
    try:
        motor = create_engine(os.getenv("DATABASE_URL") or URL_POR_DEFECTO)
        Base.metadata.create_all(motor)
        return motor
    except (SQLAlchemyError, ImportError) as error:
        logger.error("Sin base de datos, no se guardarán predicciones: %s", type(error).__name__)
        return None


def guardar(motor, entrada, prediccion):
    """Guarda una fila. Si falla, lo avisa en la consola pero no lanza error:
    el usuario tiene que recibir su predicción igualmente."""
    if motor is None:
        return
    try:
        with Session(motor) as sesion:
            sesion.add(Registro(**entrada, **prediccion))
            sesion.commit()
    except SQLAlchemyError as error:
        # Solo el tipo de error: el mensaje completo incluiría los datos del paciente
        logger.error("No se ha podido guardar la predicción: %s", type(error).__name__)
