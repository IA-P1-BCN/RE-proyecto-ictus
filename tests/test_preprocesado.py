"""Tests de src/preprocesado.py: carga, limpieza, split y ColumnTransformer."""
import numpy as np
import pytest

from src.preprocesado import (RUTA_CSV, TARGET, cargar_datos,
                              construir_preprocesador, dividir_datos, limpiar,
                              preparar_X)


# ---------- cargar_datos y limpiar ----------

def test_cargar_datos_quita_other_y_reinicia_indice(df_sintetico, tmp_path):
    df_sintetico.loc[5, "gender"] = "Other"
    ruta = tmp_path / "datos.csv"
    df_sintetico.to_csv(ruta, index=False)

    df = cargar_datos(ruta)

    assert "Other" not in df["gender"].values
    assert len(df) == len(df_sintetico) - 1
    assert list(df.index) == list(range(len(df)))  # índice 0..n-1, sin huecos


def test_limpiar_quita_id(df_sintetico):
    df = limpiar(df_sintetico)
    assert "id" not in df.columns
    assert "id" in df_sintetico.columns  # no modifica el original


def test_limpiar_sin_id_no_falla(df_sintetico):
    # En la API el paciente llega sin id
    sin_id = df_sintetico.drop(columns="id")
    assert list(limpiar(sin_id).columns) == list(sin_id.columns)


# ---------- dividir_datos ----------

@pytest.fixture
def partes(df_sintetico):
    return dividir_datos(limpiar(df_sintetico))


def test_split_70_15_15(partes, df_sintetico):
    X_train, X_val, X_test, *_ = partes
    n = len(df_sintetico)
    assert len(X_train) + len(X_val) + len(X_test) == n
    assert len(X_train) == pytest.approx(0.70 * n, abs=2)
    assert len(X_val) == pytest.approx(0.15 * n, abs=2)
    assert len(X_test) == pytest.approx(0.15 * n, abs=2)


def test_split_sin_pacientes_repetidos(partes):
    X_train, X_val, X_test, *_ = partes
    # Un paciente en dos partes sería fuga de datos
    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)


def test_split_estratificado(partes):
    *_, y_train, y_val, y_test = partes
    # Las tres partes mantienen el 10 % de ictus del total
    for y in (y_train, y_val, y_test):
        assert y.mean() == pytest.approx(0.10, abs=0.02)


def test_target_fuera_de_X(partes):
    X_train, X_val, X_test, *_ = partes
    for X in (X_train, X_val, X_test):
        assert TARGET not in X.columns


def test_split_reproducible(df_sintetico):
    # random_state fijo: dos ejecuciones dan exactamente el mismo split
    primero = dividir_datos(limpiar(df_sintetico))[0]
    segundo = dividir_datos(limpiar(df_sintetico))[0]
    assert list(primero.index) == list(segundo.index)


# ---------- ColumnTransformer ----------

@pytest.fixture
def preprocesador_ajustado(partes):
    X_train = partes[0]
    return construir_preprocesador().fit(X_train)


def test_preprocesador_21_columnas_sin_nulos(preprocesador_ajustado, partes):
    X_val = partes[1]
    X = preparar_X(X_val, preprocesador_ajustado)
    # 3 numéricas + indicador de bmi nulo + 15 del one-hot + 2 binarias
    assert X.shape == (len(X_val), 21)
    assert not np.isnan(X).any()
    assert "num__missingindicator_bmi" in preprocesador_ajustado.get_feature_names_out()


def test_mediana_aprendida_solo_de_train(preprocesador_ajustado, partes):
    X_train = partes[0]
    imputador = preprocesador_ajustado.named_transformers_["num"]["imputar"]
    # Si fuese otra mediana (p. ej. de todo el dataset), habría fuga del val/test
    assert imputador.statistics_ == pytest.approx(X_train[["age", "avg_glucose_level", "bmi"]].median().values)


def test_categoria_nueva_no_rompe(preprocesador_ajustado, partes):
    # gender "Other" no se ve al entrenar; la API lo acepta igualmente
    X_val = partes[1].copy()
    X_val["gender"] = "Other"
    X = preparar_X(X_val, preprocesador_ajustado)

    columnas = list(preprocesador_ajustado.get_feature_names_out())
    genero = [columnas.index("cat__gender_Female"), columnas.index("cat__gender_Male")]
    assert (X[:, genero] == 0).all()  # ni Male ni Female


def test_preparar_X_acepta_id(preprocesador_ajustado, partes, df_sintetico):
    # Con id (como en el CSV) da lo mismo que sin id: limpiar() lo quita
    X_val = partes[1]
    con_id = X_val.assign(id=df_sintetico.loc[X_val.index, "id"])
    assert np.array_equal(preparar_X(con_id, preprocesador_ajustado),
                          preparar_X(X_val, preprocesador_ajustado))


# ---------- Con el CSV real (se salta si no está descargado) ----------

@pytest.mark.skipif(not RUTA_CSV.exists(), reason="Falta el CSV en data/ (no está en Git)")
def test_datos_reales():
    df = limpiar(cargar_datos())
    assert df.shape == (5109, 11)

    X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos(df)
    assert (len(X_train), len(X_val), len(X_test)) == (3575, 767, 767)
    assert y_val.sum() == 37  # los 37 ictus de validación que citamos en el README
