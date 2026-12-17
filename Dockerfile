# Imagen de la API de predicción de ictus
FROM python:3.12-slim

WORKDIR /app

# Primero las dependencias: Docker guarda esta capa y no reinstala si solo cambia el código
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Solo lo que usa la API: el código, limpiar() de src y el modelo elegido
COPY src/ src/
COPY api/ api/
COPY modelos/ modelos/

# La API no se ejecuta como root: si alguien la ataca, tendrá menos permisos.
# El usuario necesita escribir en /app para crear predicciones.db
RUN useradd --uid 1000 --no-create-home api && chown api /app
USER api

EXPOSE 8000

# 0.0.0.0 para que se pueda acceder desde fuera del contenedor
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
