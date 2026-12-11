"""Copia a modelos/ el modelo elegido (se ejecuta con: python -m src.exportar_modelo)."""
import mlflow

from src.experimentos import EXPERIMENTO
from src.preprocesado import RAIZ

ELEGIDO = "3 class_weight"  # según la regla del README (#10)

if __name__ == "__main__":
    mlflow.set_tracking_uri(f"sqlite:///{RAIZ / 'mlflow.db'}")

    # el run más reciente con ese nombre
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENTO],
        filter_string=f"attributes.run_name = '{ELEGIDO}'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit("No hay experimentos. Ejecuta antes: python -m src.experimentos")
    run_id = runs.loc[0, "run_id"]

    for archivo in ["modelo.joblib", "config.json"]:
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=archivo, dst_path=str(RAIZ / "modelos"))
        print("Copiado: modelos/" + archivo)
