# RE-proyecto-ictus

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
