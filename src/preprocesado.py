from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Carpeta raíz del repo, calculada desde la ubicación de este archivo
RAIZ = Path(__file__).resolve().parent.parent
RUTA_CSV = RAIZ / "data" / "healthcare-dataset-stroke-data.csv"

TARGET = "stroke"
RANDOM_STATE = 42
PCT_TEST = 0.15
PCT_VAL = 0.15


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


if __name__ == "__main__":
    df = cargar_datos()
    print(df.shape)
    print(df["gender"].value_counts())

    X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos(df)
    for nombre, y_parte in [("train", y_train), ("val", y_val), ("test", y_test)]:
        print(f"{nombre}: {len(y_parte)} filas, {y_parte.mean():.3%} ictus")
