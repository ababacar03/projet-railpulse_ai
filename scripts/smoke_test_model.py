"""Fail the deployment if the generated artefacts cannot serve a real prediction."""
import json
import math
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from apps.prediction.ml_utils import MODEL_DIR, predict_delay


def main():
    required = ("model.pkl", "features.pkl", "threshold.pkl", "calibrator.pkl",
                "reference_values.json", "comparative_results.json", "correlation_matrix.csv")
    missing = [name for name in required if not (MODEL_DIR / name).is_file()]
    if missing:
        raise RuntimeError(f"Artefacts absents : {', '.join(missing)}")
    with (MODEL_DIR / "comparative_results.json").open(encoding="utf-8") as handle:
        evaluation = json.load(handle)
    if not evaluation.get("best_classifier") or not evaluation.get("classification_results"):
        raise RuntimeError("Résultats de comparaison incomplets.")
    result = predict_delay({
        "axe": "Bordeaux-Toulouse", "month": 1, "year": 2027, "quarter": 1,
        "lag_1": 0.89, "rolling_mean_3": 0.88, "nb_trains": 105,
    })
    score = result["probability"]
    if result["prediction"] not in (0, 1) or score is None or not math.isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError(f"Résultat de prédiction invalide : {score}")
    print(f"Test de prédiction réussi : modèle={evaluation['best_classifier']}, score={score:.4f}")


if __name__ == "__main__":
    main()
