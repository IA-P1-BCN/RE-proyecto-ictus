from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Carpeta raíz del repo, calculada desde la ubicación de este archivo
RAIZ = Path(__file__).resolve().parent.parent
RUTA_CSV = RAIZ / "data" / "healthcare-dataset-stroke-data.csv"

TARGET = "stroke"
RANDOM_STATE = 42
PCT_TEST = 0.15
PCT_VAL = 0.15

NUMERICAS = ["age", "avg_glucose_level", "bmi"]
CATEGORICAS = ["gender", "ever_married", "work_type",
               "Residence_type", "smoking_status"]
BINARIAS = ["hypertension", "heart_disease"]


def cargar_datos(ruta=RUTA_CSV):
    """Carga el CSV crudo y quita las filas con gender == 'Other'."""
    df = pd.read_csv(ruta)
    df = df[df["gender"] != "Other"]
    df = df.reset_index(drop=True)
    return df


def dividir_datos(df):
    """Separa X e y y hace un split estratificado train/val/test (70/15/15)."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]

    # Primer corte: el test se aparta y no se toca hasta el final
    X_resto, X_test, y_resto, y_test = train_test_split(
        X, y, test_size=PCT_TEST, stratify=y, random_state=RANDOM_STATE
    )

    # Segundo corte: el resto se parte en train y val
    X_train, X_val, y_train, y_val = train_test_split(
        X_resto, y_resto, test_size=PCT_VAL / (1 - PCT_TEST),
        stratify=y_resto, random_state=RANDOM_STATE
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def limpiar(df):
    """Limpieza sin estado: quita id (si viene). Sirve igual para entrenar y para la API."""
    return df.drop(columns="id", errors="ignore")


def construir_preprocesador():
    """ColumnTransformer sin entrenar: imputar+escalar, one-hot y passthrough."""
    numericas = Pipeline([
        ("imputar", SimpleImputer(strategy="median", add_indicator=True)),
        ("escalar", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numericas, NUMERICAS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ("bin", "passthrough", BINARIAS),
    ])


def preparar_X(df, preprocesador):
    """DataFrame crudo -> X listo para el modelo. El preprocesador debe venir ya ajustado."""
    return preprocesador.transform(limpiar(df))


if __name__ == "__main__":
    df = limpiar(cargar_datos())  # ahora pasa por limpiar() antes de dividir_datos()
    print(df.shape)
    print(df["gender"].value_counts())

    X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos(df)
    for nombre, y_parte in [("train", y_train), ("val", y_val), ("test", y_test)]:
        print(f"{nombre}: {len(y_parte)} filas, {y_parte.mean():.3%} ictus")

    preprocesador = construir_preprocesador()
    X_train_prep = preprocesador.fit_transform(X_train)  # fit solo en train
    X_val_prep = preparar_X(X_val, preprocesador)  # val solo transform
    print(X_train_prep.shape, X_val_prep.shape)
    print(preprocesador.get_feature_names_out())
