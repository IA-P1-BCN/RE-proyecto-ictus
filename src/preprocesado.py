from pathlib import Path

import pandas as pd

# Carpeta raíz del repo, calculada desde la ubicación de este archivo
RAIZ = Path(__file__).resolve().parent.parent
RUTA_CSV = RAIZ / "data" / "healthcare-dataset-stroke-data.csv"


def cargar_datos(ruta=RUTA_CSV):
    """Carga el CSV crudo y quita las filas con gender == 'Other'."""
    df = pd.read_csv(ruta)
    df = df[df["gender"] != "Other"]
    df = df.reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = cargar_datos()
    print(df.shape)
    print(df["gender"].value_counts())
