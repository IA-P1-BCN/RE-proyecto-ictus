# RE-proyecto-ictus: predicción de ictus

Clasificador que avisa de qué pacientes tienen un riesgo elevado de ictus a partir de datos clínicos básicos (edad, hipertensión, glucosa, IMC...), servido con una API en FastAPI. Proyecto del bootcamp de IA de Factoría F5.

**Tablero del proyecto (Kanban):** [Kanban riesgo de ictus](https://github.com/orgs/IA-P1-BCN/projects/81), con las issues por hitos y su estado.

**API en línea:** <https://ictus-api.onrender.com/docs> (desplegada en Render con el plan gratuito: si lleva un rato sin uso, la primera petición tarda 30-60 segundos en despertarla).

## Objetivo

Plantear el modelo como un **cribado**: es preferible revisar a algún paciente de más que dejar pasar un ictus. Por eso la métrica principal es el **recall** de la clase con ictus, que es solo un 4,9 % de los pacientes.

El flujo completo:

1. **Datos y EDA** (`notebooks/01_eda.ipynb`): target, nulos y variables más relacionadas.
2. **Preprocesado** (`src/preprocesado.py`): split estratificado 70/15/15 y un `ColumnTransformer` que se ajusta solo con train.
3. **Modelos**: regresión logística (`src/train.py`), estrategias de desbalance (`notebooks/02_desbalance.ipynb`) y red densa en Keras (`src/train_keras.py`).
4. **Experimentos** en MLflow (`src/experimentos.py`) y elección del modelo y del umbral con una regla fija (ver [Cómo elegimos el modelo y el umbral](#cómo-elegimos-el-modelo-y-el-umbral)).
5. **API** (`api/app.py`): recibe los datos de un paciente y devuelve si hay riesgo.

**Resultado:** regresión logística con `class_weight="balanced"` y umbral 0,68. En validación detecta **30 de los 37 ictus** (recall 0,81), con 99 falsas alarmas entre 730 pacientes sin ictus. El rendimiento en test se mide una sola vez al final (#12).

## Estructura del repo

```text
RE-proyecto-ictus/
├── api/
│   ├── app.py               # API FastAPI: /health y /predict
│   └── base_datos.py        # guarda cada predicción (SQLAlchemy)
├── data/                    # el CSV va aquí (no se sube a Git)
├── modelos/
│   ├── modelo.joblib        # Pipeline elegido (preprocesador + modelo)
│   └── config.json          # umbral del modelo elegido
├── notebooks/
│   ├── 01_eda.ipynb         # análisis exploratorio
│   └── 02_desbalance.ipynb  # estrategias contra el desbalance
├── reportes/
│   └── curvas_perdida_keras.png
├── src/
│   ├── preprocesado.py      # carga, limpieza, split y ColumnTransformer
│   ├── evaluacion.py        # métricas y elección del umbral (F2)
│   ├── train.py             # baseline: regresión logística
│   ├── train_keras.py       # red densa con EarlyStopping y Dropout
│   ├── experimentos.py      # registra los experimentos en MLflow
│   └── exportar_modelo.py   # copia el modelo elegido a modelos/
├── tests/
│   ├── conftest.py          # datos sintéticos compartidos (no necesitan el CSV)
│   ├── test_evaluacion.py   # métricas y elección del umbral (F2)
│   ├── test_preprocesado.py # split, fuga de datos y ColumnTransformer
│   ├── test_api.py          # /health, /predict y errores 422 y 503
│   └── test_base_datos.py   # guardado de las predicciones
├── .dockerignore            # lo que no entra en la imagen de Docker
├── .env.example
├── Dockerfile               # imagen de la API
├── pytest.ini               # configuración de los tests
├── requirements-api.txt     # dependencias mínimas de la API (para Docker)
└── requirements.txt
```

## Instalación

Probado con Python 3.12.

```bash
git clone https://github.com/IA-P1-BCN/RE-proyecto-ictus.git
cd RE-proyecto-ictus
python3 -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Después:

1. Descarga el CSV de [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) y guárdalo como `data/healthcare-dataset-stroke-data.csv`. Solo hace falta para entrenar: la API funciona sin él.
2. (Opcional) Copia `.env.example` a `.env` si quieres cargar el modelo desde otra carpeta (`MODEL_DIR`).

`scikit-learn` e `imbalanced-learn` llevan la versión fijada: el modelo guardado en `modelos/modelo.joblib` solo se puede cargar con las mismas versiones con las que se entrenó.

## Uso

Todos los scripts se ejecutan **desde la raíz del repo** con `python -m`, para que encuentren el paquete `src`:

| Comando | Qué hace |
|---|---|
| `python -m src.preprocesado` | Comprueba la carga y el split (filas y % de ictus en cada parte) |
| `python -m src.train` | Entrena el baseline y muestra sus métricas en validación |
| `python -m src.train_keras` | Entrena la red y guarda sus curvas de pérdida en `reportes/` |
| `python -m src.experimentos` | Registra los 6 experimentos en MLflow (`mlflow.db`) |
| `python -m src.exportar_modelo` | Copia el modelo elegido y su umbral de MLflow a `modelos/` |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | Abre MLflow en <http://127.0.0.1:5000> para comparar los experimentos |
| `pytest` | Ejecuta los tests de `tests/` (preprocesado, evaluación y API). No necesitan el CSV: el único test con datos reales se salta si falta |

El modelo elegido ya está en `modelos/`, así que para usar la API **no hace falta reentrenar**.

## API

Para probarla sin instalar nada, está desplegada en Render: <https://ictus-api.onrender.com/docs>. En local:

```bash
uvicorn api.app:app --reload
```

La documentación interactiva queda en <http://127.0.0.1:8000/docs>: desde ahí se puede probar `/predict` con un ejemplo ya relleno.

| Endpoint | Qué devuelve |
|---|---|
| `GET /health` | Si la API está en marcha, si el modelo se ha cargado y el umbral que usa |
| `POST /predict` | La puntuación de riesgo de un paciente y si supera el umbral |

Ejemplo de petición:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender": "Male", "age": 67, "hypertension": 0, "heart_disease": 1,
       "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
       "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked"}'
```

Respuesta:

```json
{
  "puntuacion": 0.7948,
  "umbral": 0.68,
  "riesgo": true,
  "mensaje": "Riesgo elevado: se recomienda revisión médica."
}
```

Cómo funciona por dentro:

- Al arrancar, carga una sola vez `modelos/modelo.joblib` (preprocesador y modelo en un mismo Pipeline) y el umbral de `modelos/config.json`.
- Para cada paciente calcula `predict_proba()` y lo compara con el umbral: `riesgo` es `true` si la puntuación es mayor o igual que 0,68. No usa `predict()`, que cortaría en 0,5.
- Los campos se validan con Pydantic: un valor fuera de la lista (p. ej. `"gender": "X"`) o un campo que falta devuelve un error **422**. Si no encuentra el modelo, devuelve **503**.

A tener en cuenta:

- **`puntuacion` no es un porcentaje de riesgo real.** El modelo se entrenó con `class_weight="balanced"`, que da más peso a los ictus y sube todas las puntuaciones. Sirve para ordenar pacientes y compararla con el umbral, no para decir «este paciente tiene un 79 % de probabilidad».
- **Conviene rellenar siempre el `bmi`.** Es opcional, pero si falta, la puntuación sube mucho: en el ejemplo pasa de 0,79 a 0,94. En el dataset, los pacientes sin `bmi` tienen un 19,9 % de ictus frente al 4,3 % del resto, y el modelo ha aprendido que «no tener `bmi`» es una señal de riesgo. No puede distinguir un dato que falta en el historial de un campo que alguien olvidó rellenar.
- `gender` acepta `"Other"` aunque el modelo no lo vio al entrenar (solo había 1 paciente). El `OneHotEncoder(handle_unknown="ignore")` lo trata como ni `Male` ni `Female`.

### Predicciones guardadas

Cada petición válida a `/predict` se guarda en una base de datos: fecha (UTC), datos del paciente, puntuación, umbral y riesgo. Por defecto es un archivo SQLite, `predicciones.db`, que se crea solo en la raíz del repo y no se sube a Git. Para ver las últimas:

```bash
sqlite3 -header -column predicciones.db "SELECT id, fecha, age, bmi, puntuacion, riesgo FROM predicciones ORDER BY id DESC LIMIT 5"
```

- **No introduzcas datos de personas reales**, y menos en la API pública: se guardan, y son datos de salud.
- Si la base de datos falla, la API responde igualmente: avisa en la consola y esa predicción no se guarda.
- Se puede usar otra base de datos con la variable `DATABASE_URL` (ver `.env.example`).
- En Docker, el archivo está dentro del contenedor y se pierde al borrarlo. En el plan gratuito de Render también se pierde cada vez que el servicio se reinicia o se duerme.

### Con Docker

También se puede arrancar la API sin instalar Python ni las dependencias, solo con [Docker](https://www.docker.com/):

```bash
docker build -t ictus-api .
docker run -p 8000:8000 ictus-api
```

La API queda en <http://127.0.0.1:8000/docs>, igual que en local, y da las mismas puntuaciones.

La imagen solo lleva lo que usa la API (`src/`, `api/` y `modelos/`) y las dependencias de `requirements-api.txt`, sin TensorFlow ni MLflow: ocupa unos 155 MB comprimida. Incluye `imbalanced-learn` aunque el modelo elegido no use SMOTE, porque todos los modelos se guardaron dentro de un Pipeline de imblearn y sin él no se puede cargar `modelo.joblib`.

## Datos

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (Kaggle). 5110 pacientes, 12 columnas. El CSV no se sube a Git: descárgalo y guárdalo en `data/healthcare-dataset-stroke-data.csv`.

| Columna | Tipo | Descripción | Notas |
|---|---|---|---|
| `id` | int | Identificador único del paciente | No se usa para el modelo |
| `gender` | cat | Sexo: Male, Female, Other | `Other`: solo 1 fila |
| `age` | float | Edad del paciente | Hay bebés con edades decimales (p. ej. 0,08) |
| `hypertension` | int | 1 = tiene hipertensión, 0 = no | |
| `heart_disease` | int | 1 = tiene una enfermedad cardíaca, 0 = no | |
| `ever_married` | cat | ¿Se ha casado alguna vez? Yes / No | |
| `work_type` | cat | Tipo de trabajo: children, Govt_job, Never_worked, Private, Self-employed | |
| `Residence_type` | cat | Zona de residencia: Rural / Urban | |
| `avg_glucose_level` | float | Nivel medio de glucosa en sangre | |
| `bmi` | float | Índice de masa corporal | 201 nulos (≈ 4 %) |
| `smoking_status` | cat | formerly smoked, never smoked, smokes, Unknown | `Unknown`: 1544 filas (≈ 30 %), es un nulo oculto |
| `stroke` | int | **Target**: 1 = ha tenido un ictus, 0 = no | Solo un 4,9 % de positivos |

**Aviso:** el dataset indica si el paciente *ha tenido* un ictus, no lo que le pasó después. Es un ejercicio de clasificación, no una predicción de riesgo futuro validada.

## Comparación de modelos

Todos los modelos usan los mismos datos de validación (767 pacientes, 37 ictus) y las mismas métricas. Los experimentos están registrados en MLflow (`src/experimentos.py`).

| Modelo | Umbral | Recall | Ictus detectados | Precisión | Falsas alarmas | F1 | AUC-ROC |
|---|---|---|---|---|---|---|---|
| Baseline: regresión logística (LR) | 0,50 | 0,00 | 0/37 | 0,00 | 1 | 0,00 | 0,902 |
| LR + umbral | 0,09 | 0,81 | 30/37 | 0,22 | 105 | 0,35 | 0,902 |
| **LR + `class_weight` + umbral** (elegido) | 0,68 | **0,81** | **30/37** | **0,23** | **99** | **0,36** | **0,904** |
| LR + SMOTE + umbral | 0,71 | 0,76 | 28/37 | 0,24 | 90 | 0,36 | 0,901 |
| LR + `class_weight` + L2 fuerte + umbral | 0,62 | 0,84 | 31/37 | 0,22 | 107 | 0,35 | 0,900 |
| Red Keras + `class_weight` + umbral | 0,66 | 0,78 | 29/37 | 0,20 | 117 | 0,32 | 0,888 |

**Conclusión: la red de Keras no mejora a la regresión logística.** Detecta un ictus menos (diferencia no significativa), da 18 falsas alarmas más y es más difícil de interpretar. Es razonable: hay pocos datos y solo 175 ictus en train. Lo que más ayudó fue **ajustar el umbral**: de 0 a 30 ictus detectados.

El criterio para elegir el modelo está en [Cómo elegimos el modelo y el umbral](#cómo-elegimos-el-modelo-y-el-umbral).

## Cómo elegimos el modelo y el umbral

### Qué priorizamos

El modelo se plantea como un **cribado**: avisa de qué pacientes conviene revisar. Los dos errores posibles no cuestan lo mismo:

- **Falso negativo** (un ictus que no detectamos): el paciente no recibe la revisión que necesita. Es el error grave.
- **Falso positivo** (una falsa alarma): supone una revisión de más. Es un coste asumible.

Por eso la métrica principal es el **recall de la clase 1** (de los pacientes con ictus, cuántos detectamos), sin que la precisión se hunda. La accuracy no sirve: con un 4,9 % de positivos, un modelo que diga siempre «no» acierta el 95 %.

### Regla del umbral

Un modelo da una probabilidad de ictus, y el umbral decide a partir de qué probabilidad avisamos. El umbral por defecto (0,5) no sirve con este desbalance: la regresión logística sin ajustes no detecta **ninguno** de los 37 ictus de validación con 0,5, aunque ordena bien a los pacientes (AUC 0,90).

**Regla:** para cada modelo, elegimos el umbral que **maximiza la F2 en validación**, probando de 0,01 a 0,99 en pasos de 0,01 (`elegir_umbral` en `src/evaluacion.py`).

- La F2 combina recall y precisión, pero da **más peso al recall** que la F1. Encaja con un cribado: preferimos alguna falsa alarma más a un ictus sin detectar.
- No fijamos el umbral «a mano» para llegar a un recall concreto: la F2 evita bajar el umbral hasta avisar a casi todos, porque entonces la precisión se hunde y la F2 también baja.
- El umbral depende del modelo: cada modelo tiene el suyo y **se vuelve a elegir si el modelo se reentrena**.
- La API no usará `predict()` (que corta en 0,5): usará `predict_proba()` y comparará con el umbral guardado en `config.json` (#9, #11).

### Regla de elección del modelo

Comparamos los modelos en **validación**, con las mismas métricas (`calcular_metricas` en `src/evaluacion.py`), en este orden:

1. **Recall con su propio umbral F2.** Es lo que más nos importa. Gana el modelo que detecte **más de 1 ictus de diferencia**: con 37 ictus en validación, cada paciente mueve el recall ≈ 2,7 puntos, así que una diferencia de 1 ictus (menos de ~3 puntos) **no es significativa** y cuenta como empate.
2. **Si hay empate en recall, desempatan, por este orden:**
   - el **AUC-ROC** (si el modelo ordena bien a los pacientes, sin depender del umbral);
   - las **falsas alarmas** con su umbral (menos es mejor);
   - la **sencillez**: a igualdad, el modelo más sencillo e interpretable.

### Resultado

Los números de todos los modelos están en [Comparación de modelos](#comparación-de-modelos).

**Elegimos la regresión logística con `class_weight="balanced"`.** En recall hay **empate**: la red detecta solo 1 ictus menos, una diferencia que no es significativa. Desempata el AUC, que es mejor en la regresión logística (0,904 frente a 0,888). Además da 18 falsas alarmas menos y es más sencilla: sus coeficientes se pueden interpretar.

El rival más cercano es el modelo con L2 fuerte: detecta 31 ictus, solo uno más, así que también es un **empate** en recall. Gana el elegido por AUC (0,904 frente a 0,900, muy ajustado) y, sobre todo, por dar 8 falsas alarmas menos (99 frente a 107), que es el siguiente criterio de la regla.

Con el umbral del modelo elegido (0,68), de los 37 ictus de validación detecta 30 y se le escapan 7. A cambio, da 99 falsas alarmas entre 730 pacientes sin ictus: de cada 10 avisos, unos 2 son ictus reales.

### Limitaciones

- **El umbral se elige y se mide en validación**, que además sirve para comparar modelos (y en la red, para el EarlyStopping). Las métricas de validación son algo optimistas.
- **El rendimiento real se mide una sola vez en test** (#12), con el modelo y el umbral ya fijados. No se cambia nada después de mirar el test.
- **El modelo no es causal:** variables como `ever_married` o `work_type` están ligadas a la edad (ver el EDA). Un coeficiente alto no significa que esa variable cause el ictus.

Detalle de las estrategias de desbalance en `notebooks/02_desbalance.ipynb` (#7) y de la red en `src/train_keras.py` (#6).

## Equipo

- Rita Pereira ([arita-pereira](https://github.com/arita-pereira))
- Esra ([esrakesken](https://github.com/esrakesken))
