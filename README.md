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
