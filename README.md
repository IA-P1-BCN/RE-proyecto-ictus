# RE-proyecto-ictus: predicción de ictus

Clasificador que avisa de qué pacientes tienen un riesgo elevado de ictus a partir de datos clínicos básicos (edad, hipertensión, glucosa, IMC...), servido con una API en FastAPI. Proyecto del bootcamp de IA de Factoría F5.

**Tablero del proyecto (Kanban):** [Kanban riesgo de ictus](https://github.com/orgs/IA-P1-BCN/projects/81), con las issues por hitos y su estado.

**API en línea:** <https://ictus-api.onrender.com/docs> (desplegada en Render con el plan gratuito: si lleva un rato sin uso, la primera petición tarda 30-60 segundos en despertarla).

**Interfaz en línea:** <https://re-proyecto-ictus.streamlit.app/> (formulario en Streamlit Community Cloud que llama a la API de Render; también se duerme si no se usa).

**Presentación:** [docs/presentacion.pdf](docs/presentacion.pdf) (16 diapositivas: problema, datos, modelos, elección, validación cruzada, test, API y limitaciones).

## Objetivo

Plantear el modelo como un **cribado**: es preferible revisar a algún paciente de más que dejar pasar un ictus. Por eso la métrica principal es el **recall** de la clase con ictus, que es solo un 4,9 % de los pacientes.

El flujo completo:

1. **Datos y EDA** (`notebooks/01_eda.ipynb`): target, nulos y variables más relacionadas.
2. **Preprocesado** (`src/preprocesado.py`): split estratificado 70/15/15 y un `ColumnTransformer` que se ajusta solo con train.
3. **Modelos**: regresión logística (`src/train.py`), estrategias de desbalance (`notebooks/02_desbalance.ipynb`) y red densa en Keras (`src/train_keras.py`).
4. **Experimentos** en MLflow (`src/experimentos.py`) y elección del modelo y del umbral con una regla fija (ver [Cómo elegimos el modelo y el umbral](#cómo-elegimos-el-modelo-y-el-umbral)).
5. **API** (`api/app.py`): recibe los datos de un paciente y devuelve si hay riesgo.
6. **Interfaz** (`dashboard/app.py`): formulario en Streamlit que llama a la API (ver [Interfaz](#interfaz)).

**Resultado:** regresión logística con `class_weight="balanced"` y umbral 0,68. En validación detecta **30 de los 37 ictus** (recall 0,81), con 99 falsas alarmas entre 730 pacientes sin ictus. Ese split de validación salió algo fácil: en [validación cruzada](#validación-cruzada) el recall medio es 0,63 y el AUC 0,85. **En test** (medido una sola vez) detecta **26 de los 37 ictus** (recall 0,70) con 95 falsas alarmas y AUC 0,835, dentro de lo que anticipaba la validación cruzada. Ver [Resultados en test](#resultados-en-test).

## Estructura del repo

```text
RE-proyecto-ictus/
├── api/
│   ├── app.py               # API FastAPI: /health y /predict
│   └── base_datos.py        # guarda cada predicción (SQLAlchemy)
├── dashboard/
│   ├── app.py               # interfaz en Streamlit que llama a la API
│   └── requirements.txt     # dependencias mínimas de la interfaz (Streamlit Cloud)
├── data/                    # el CSV va aquí (no se sube a Git)
├── docs/
│   └── presentacion.pdf     # presentación del proyecto (#14)
├── modelos/
│   ├── modelo.joblib        # Pipeline elegido (preprocesador + modelo)
│   └── config.json          # umbral del modelo elegido
├── notebooks/
│   ├── 01_eda.ipynb         # análisis exploratorio
│   └── 02_desbalance.ipynb  # estrategias contra el desbalance
├── reportes/
│   ├── ajuste_hiperparametros.csv # resultado de cada prueba de Optuna (#15)
│   ├── curvas_perdida_keras.png
│   ├── validacion_cruzada.csv # métricas por partición (#16)
│   ├── resultados_test.csv  # métricas en train, val, test y CV (#12)
│   ├── matriz_confusion_test.png
│   └── coeficientes.csv     # peso de cada variable en el modelo elegido
├── src/
│   ├── preprocesado.py      # carga, limpieza, split y ColumnTransformer
│   ├── evaluacion.py        # métricas y elección del umbral (F2)
│   ├── train.py             # baseline: regresión logística
│   ├── train_keras.py       # red densa con EarlyStopping y Dropout
│   ├── experimentos.py      # registra los experimentos en MLflow
│   ├── exportar_modelo.py   # copia el modelo elegido a modelos/
│   ├── validacion_cruzada.py # validación cruzada de los modelos de sklearn
│   ├── ajustar_hiperparametros.py # ajuste de C y la regularización con Optuna
│   └── evaluar_test.py      # informe final en test (se ejecuta una sola vez)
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
| `python -m src.validacion_cruzada` | Validación cruzada de los modelos de sklearn; guarda los resultados en `reportes/` |
| `python -m src.ajustar_hiperparametros` | Ajusta la regresión logística con Optuna; guarda las pruebas en `reportes/` y en MLflow |
| `python -m src.evaluar_test` | Informe final en test: métricas, gap, matriz de confusión y coeficientes en `reportes/`. **Ya se ejecutó una vez**: no sirve para elegir nada |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | Abre MLflow en <http://127.0.0.1:5000> para comparar los experimentos |
| `pytest` | Ejecuta los tests de `tests/` (preprocesado, evaluación, API y base de datos). No necesitan el CSV: el único test con datos reales se salta si falta |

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

## Interfaz

Un formulario en Streamlit para probar el modelo sin escribir JSON: se rellenan los datos del paciente y muestra si hay riesgo, la puntuación y el umbral.

La API y la interfaz son dos servicios separados: la API está en Render y la interfaz en Streamlit Community Cloud, que solo le envía los datos. Desplegar la interfaz no requiere tocar Render.

Para probarla sin instalar nada, está desplegada en Streamlit Community Cloud: <https://re-proyecto-ictus.streamlit.app/>. Usa la API de Render, configurada con `API_URL` en los *Secrets* de la app, e instala solo `dashboard/requirements.txt` (Streamlit busca primero el archivo de dependencias en la carpeta de la app), no el de la raíz con TensorFlow y MLflow.

En local necesita la API en marcha, así que se arranca en dos terminales desde la raíz del repo:

```bash
uvicorn api.app:app --reload        # terminal 1: la API
streamlit run dashboard/app.py      # terminal 2: la interfaz
```

La interfaz se abre en <http://localhost:8501>. Para usar la API de Render en lugar de la local, sin arrancar nada más:

```bash
API_URL=https://ictus-api.onrender.com streamlit run dashboard/app.py
```

`API_URL` también se puede poner en `.env` (ver `.env.example`). Si la API de Render estaba dormida, la primera consulta tarda hasta un minuto.

Cómo funciona por dentro:

- **Streamlit no carga el modelo**: solo pinta el formulario y envía los datos a `POST /predict`. La API sigue siendo la única que valida los datos, aplica el umbral y guarda la predicción, así que la interfaz y la API siempre dan el mismo resultado.
- El formulario muestra las opciones en español y las traduce a los valores del CSV original que espera la API (`"Autónomo/a"` → `"Self-employed"`).
- Solo envía la petición al pulsar **Calcular riesgo**, no con cada cambio en un campo: cada envío es una fila nueva en la base de datos.
- Si la API no responde o devuelve un error (422, 503), lo muestra en pantalla con el motivo.

A tener en cuenta:

- Muestra la puntuación al lado del umbral, **no como porcentaje**, por el mismo motivo que en la API: no es una probabilidad real de ictus.
- La casilla «No se conoce el IMC» envía `bmi` vacío. Úsala solo si de verdad falta el dato: como se explica en [API](#api), la puntuación sube mucho sin él.
- Las consultas se guardan igual que las de la API: **no introduzcas datos de personas reales**.
- No está en la imagen de Docker, que solo lleva la API. Para una demo basta con apuntar `API_URL` a la API de Render o a la del contenedor.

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
| Baseline: regresión logística (LR) | 0,50 | 0,00 | 0/37 | 0,00 | 3 | 0,00 | 0,902 |
| LR + umbral | 0,09 | 0,81 | 30/37 | 0,22 | 105 | 0,35 | 0,902 |
| **LR + `class_weight` + umbral** (elegido) | 0,68 | **0,81** | **30/37** | **0,23** | **99** | **0,36** | **0,904** |
| LR + SMOTE + umbral | 0,71 | 0,76 | 28/37 | 0,24 | 90 | 0,36 | 0,901 |
| LR + `class_weight` + L2 fuerte + umbral | 0,62 | 0,84 | 31/37 | 0,22 | 107 | 0,35 | 0,900 |
| Red Keras + `class_weight` + umbral | 0,66 | 0,78 | 29/37 | 0,20 | 117 | 0,32 | 0,888 |

**Conclusión: la red de Keras no mejora a la regresión logística** (detalle en [Red densa en Keras](#red-densa-en-keras)). Detecta un ictus menos (diferencia no significativa), da 18 falsas alarmas más y es más difícil de interpretar. Es razonable: hay pocos datos y solo 175 ictus en train. Lo que más ayudó fue **ajustar el umbral**: de 0 a 30 ictus detectados.

El criterio para elegir el modelo está en [Cómo elegimos el modelo y el umbral](#cómo-elegimos-el-modelo-y-el-umbral).

## Red densa en Keras

La red (`src/train_keras.py`, #6) usa el mismo split y el mismo preprocesado que la regresión logística.

**Arquitectura:** 21 entradas, dos capas ocultas (32 y 16 neuronas, ReLU) y una salida sigmoide. Es pequeña a propósito: con solo 175 ictus en train, una red más grande los memorizaría con facilidad.

### Cómo controlamos el sobreajuste

- **Dropout 0,3** después de cada capa oculta: en cada paso del entrenamiento apaga al azar el 30 % de las neuronas, para que la red no dependa de unas pocas.
- **EarlyStopping** sobre la pérdida de validación, con paciencia 15: si pasan 15 épocas sin mejorar, para y recupera los pesos de la mejor época.
- **`class_weight="balanced"`** para el desbalance. Aplicamos los mismos pesos en validación: sin ellos, las dos curvas no serían comparables.

![Curvas de pérdida de la red en train y validación](reportes/curvas_perdida_keras.png)

**Cómo se leen las curvas:**

- La pérdida de validación baja rápido al principio y casi se estanca a partir de la época 20. El mínimo está en la **época 48**.
- Después empieza a subir un poco mientras la de train sigue bajando: es el inicio del sobreajuste. El EarlyStopping para en la **época 63** y se queda con los pesos de la 48.
- La pérdida de train queda por encima de la de validación casi todo el tiempo. Es normal con Dropout, que solo actúa al entrenar, y además nuestro split de validación salió fácil (ver [Validación cruzada](#validación-cruzada)).

**Límite:** no ajustamos los hiperparámetros de la red (capas, neuronas, Dropout o tasa de aprendizaje). La búsqueda con Optuna se hizo solo con la regresión logística, el modelo elegido. Por eso la conclusión es que **esta** red no mejora a la regresión logística, no que ninguna red pueda hacerlo.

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
- La API no usa `predict()` (que corta en 0,5): usa `predict_proba()` y compara con el umbral guardado en `config.json` (#9, #11).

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

- **El umbral se elige y se mide en validación**, que además sirve para comparar modelos (y en la red, para el EarlyStopping). Las métricas de validación son optimistas: en [validación cruzada](#validación-cruzada) el recall baja de 0,81 a 0,63 y el AUC de 0,904 a 0,85.
- **El rendimiento real se mide una sola vez en test** (#12), con el modelo y el umbral ya fijados. No se cambia nada después de mirar el test. Ver [Resultados en test](#resultados-en-test).
- **El modelo no es causal:** variables como `ever_married` o `work_type` están ligadas a la edad (ver el EDA). Un coeficiente alto no significa que esa variable cause el ictus.

Detalle de las estrategias de desbalance en `notebooks/02_desbalance.ipynb` (#7) y de la red en `src/train_keras.py` (#6).

## Validación cruzada

Con solo 37 ictus en validación, un único split puede salir «fácil» o «difícil» por azar. Para medir cuánto varían las métricas, repetimos la evaluación con **validación cruzada estratificada** (`src/validacion_cruzada.py`, #16):

- **Datos:** train + val juntos (4342 pacientes, 212 ictus). **El test no entra.**
- **5 particiones** con `StratifiedKFold`: cada una tiene unos 42 ictus, un tamaño parecido al de val.
- En cada partición se entrena un **Pipeline nuevo** (preprocesador + modelo) solo con el resto de datos, así que la mediana y el one-hot no ven la partición que se evalúa.
- Cada modelo usa **el umbral que ya eligió en validación**, sin reajustarlo: medimos el modelo tal como se usaría.
- Solo modelos de sklearn: la red ya quedó descartada por la regla, y no entra en un Pipeline.

| Modelo (media ± desviación en 5 particiones) | Umbral | Recall | Ictus detectados (de ~42) | Falsas alarmas | AUC-ROC |
|---|---|---|---|---|---|
| Baseline | 0,50 | 0,02 ± 0,02 | 1,0 | 2 | 0,851 ± 0,011 |
| **`class_weight` (elegido)** | 0,68 | **0,63 ± 0,08** | 26,8 ± 3,3 | 124 ± 7 | **0,849 ± 0,012** |
| `class_weight` + L2 fuerte | 0,62 | 0,68 ± 0,08 | 29,0 ± 3,2 | 136 ± 8 | 0,852 ± 0,007 |

Resultados por partición en `reportes/validacion_cruzada.csv`.

### Qué aprendemos

**1. Las métricas de validación eran optimistas.** En val, el modelo elegido tenía AUC 0,904 y recall 0,81; en validación cruzada, **AUC 0,85 y recall 0,63** (entre 0,55 y 0,71 según la partición). No es un error ni una fuga: con el split original sale 0,904. Repitiendo la validación cruzada con 10 semillas (50 particiones), el AUC típico es 0,85 y solo un 2 % de las particiones llega a 0,90. Nuestro split de validación salió fácil por azar. **En test (#12) cabe esperar algo parecido a la validación cruzada**, no a la validación. **Así fue:** el AUC en test es 0,835 (ver [Resultados en test](#resultados-en-test)).

**2. La diferencia de 1 ictus sí es ruido.** El recall del elegido varía ±8 puntos entre particiones (unos 3 ictus). Confirma la regla de la [elección del modelo](#regla-de-elección-del-modelo): diferencias de 1 ictus no son significativas.

**3. El L2 detecta más porque avisa a más pacientes, no porque sea mejor modelo.** Con su umbral detecta 2,2 ictus más por partición, pero también da 12 falsas alarmas más (su umbral es más bajo). Si al modelo elegido le damos **el mismo número de avisos** que al L2, la diferencia baja a **1 ictus de media** (0, +1, +1, 0 y +3), y el AUC es prácticamente igual (0,849 frente a 0,852). Los dos modelos ordenan a los pacientes casi igual: la diferencia está en **dónde se pone el umbral**, es decir, en cuántas falsas alarmas aceptamos a cambio de detectar más ictus.

**¿Y nuestra regla?** Aplicada al pie de la letra a estas cifras, ganaría el L2, porque la diferencia es de más de 1 ictus. Pero la regla compara cada modelo con su propio umbral, y aquí la ventaja viene sobre todo de que el L2 avisa a más pacientes. Con el mismo número de avisos, la diferencia es de 1 ictus de media, que cuenta como empate, y el AUC es casi igual. Por eso mantenemos el modelo elegido.

## Ajuste de hiperparámetros

Con Optuna buscamos si otra configuración de la regresión logística mejora el modelo elegido (`src/ajustar_hiperparametros.py`, #15):

- **Qué se ajusta:** `C`, la fuerza de la regularización (de 0,001 a 100), y el tipo (L1 o L2), en 50 pruebas.
- **Cómo se mide:** AUC medio en validación cruzada de 5 particiones sobre train + val. **El test no entra.** Usamos el AUC porque no depende del umbral.
- **Regla fijada antes de buscar:** solo cambiamos de modelo si el AUC mejora **0,01 o más**, que es más o menos lo que varía entre particiones.
- **Confirmación:** el mejor de 50 intentos siempre sale algo favorecido, así que lo comparamos con el modelo actual en otros 10 repartos (50 particiones) de los mismos pacientes.

| Modelo | C | Regularización | AUC-ROC (50 particiones) |
|---|---|---|---|
| **Actual** | 1,0 | L2 | 0,850 ± 0,019 |
| Mejor de Optuna | 0,019 | L2 | 0,852 ± 0,020 |

**Mantenemos el modelo actual:** la mejora es de solo 0,002. En las 50 pruebas, el AUC va de 0,835 a 0,852, así que estos hiperparámetros influyen poco. Para mejorar de verdad harían falta más datos u otras variables. Todas las pruebas están en `reportes/ajuste_hiperparametros.csv`.

## Resultados en test

El test (767 pacientes, 37 ictus) se apartó al principio y se usó **una sola vez**, con el modelo y el umbral (0,68) ya fijados (`src/evaluar_test.py`, #12). Después de verlo no se ha cambiado nada.

| Conjunto | Recall | Precisión | F1 | AUC-ROC | Ictus detectados | Falsas alarmas |
|---|---|---|---|---|---|---|
| Train | 0,64 | 0,17 | 0,27 | 0,851 | 112 de 175 | 537 de 3400 |
| Val | 0,81 | 0,23 | 0,36 | 0,904 | 30 de 37 | 99 de 730 |
| **Test** | **0,70** | **0,21** | **0,33** | **0,835** | **26 de 37** | **95 de 730** |
| Validación cruzada (esperado) | 0,63 ± 0,08 | 0,18 | 0,28 | 0,85 ± 0,01 | — | — |

Detalle en `reportes/resultados_test.csv`.

### Matriz de confusión en test

![Matriz de confusión en test](reportes/matriz_confusion_test.png)

De 37 ictus, el modelo **detecta 26 y no detecta 11**. De 730 pacientes sin ictus, da **95 falsas alarmas**: más o menos 1 de cada 5 avisos es un ictus real. Para un cribado es un intercambio aceptable (ver [Qué priorizamos](#qué-priorizamos)): un aviso lleva a una revisión médica, un ictus no detectado no.

### Gap train-test

| Métrica | Train − test | Validación cruzada − test |
|---|---|---|
| Recall | −6,3 puntos | −7,1 puntos |
| Precisión | −4,2 puntos | −3,7 puntos |
| F1 | −5,7 puntos | −5,2 puntos |
| AUC-ROC | +1,6 puntos | +1,5 puntos |

- **No hay sobreajuste.** En AUC, que no depende del umbral, el gap es de solo 1,6 puntos. En recall y F1 supera los 5 puntos, pero **al revés**: el test sale *mejor* que el train. Un modelo que memoriza haría lo contrario.
- **Es ruido por los pocos positivos.** Con 37 ictus, cada ictus son 2,7 puntos de recall: 26 detectados en lugar de los ~23 esperados ya explica la diferencia. El recall de test (0,70) queda dentro del rango de la validación cruzada (0,55–0,71).
- **La validación cruzada acertó.** Esperábamos un AUC de 0,85 y no el 0,904 de validación; el test da 0,835. La cifra realista para este modelo es la de la validación cruzada y el test, no la de validación.

### Variables que más pesan

Coeficientes de la regresión logística (`reportes/coeficientes.csv`). Las numéricas y el indicador de `bmi` desconocido pasan por el `StandardScaler`: su coeficiente es el efecto de subir una desviación típica. Las binarias (`hypertension`, `heart_disease`) y las categóricas no se escalan, así que **los coeficientes no se pueden comparar directamente entre los dos grupos**.

| Variable | Coeficiente | Lectura |
|---|---|---|
| `age` | +1,72 | La más importante con diferencia: el riesgo sube con la edad |
| `work_type = children` | +0,78 | No significa que ser niño aumente el riesgo: el modelo ya tiene en cuenta la edad y este coeficiente corrige su efecto en los más jóvenes |
| `hypertension` | +0,54 | Factor de riesgo conocido |
| `work_type = Never_worked` | −0,33 | Solo 14 pacientes en train: coeficiente poco fiable |
| `work_type = Self-employed` | −0,32 | Se lee junto con la edad: no significa que trabajar por cuenta propia proteja |
| `bmi` desconocido | +0,29 (escalado) | Sin escala equivale a **+1,48**, casi el triple que `hypertension`: si falta el BMI, la puntuación sube mucho (en el paciente de ejemplo de la API, de 0,79 a 0,94). Es un rastro de cómo se recogieron los datos, no un hallazgo médico |
| `smoking_status = never smoked` | −0,27 | Coherente con el tabaco como factor de riesgo |
| `smoking_status = smokes` | +0,26 | Coherente con el tabaco como factor de riesgo |
| `heart_disease` | +0,21 | Factor de riesgo conocido |

Como ya dijimos en las [limitaciones](#limitaciones), **el modelo no es causal**: los coeficientes indican qué variables usa para ordenar a los pacientes, no qué causa el ictus.

## Equipo

- Rita Pereira ([arita-pereira](https://github.com/arita-pereira))
- Esra Kesken ([esrakesken](https://github.com/esrakesken))
