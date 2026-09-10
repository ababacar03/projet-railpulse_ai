import csv
import json
import logging
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import render
from django.utils import timezone

from .forms import (
    BatchPredictionUploadForm,
    PredictionForm,
    PredictionHistoryFilterForm,
)
from .ml_utils import predict_delay
from .models import PredictionRecord


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = BASE_DIR / "ml_models"

# Noms simples recommandés dans le CSV.
SIMPLE_CSV_COLUMNS = [
    "ligne",
    "mois",
    "annee",
    "regularite_mois_precedent",
    "moyenne_regularite_3_mois",
]

# Plusieurs noms sont acceptés pour rendre l'import plus souple.
CSV_COLUMN_ALIASES = {
    "axe": ["axe", "ligne", "trajet", "route"],
    "month": ["month", "mois"],
    "year": ["year", "annee", "année"],
    "quarter": ["quarter", "trimestre"],
    "lag_1": [
        "lag_1",
        "regularite_mois_precedent",
        "régularité_mois_précédent",
        "taux_mois_precedent",
    ],
    "rolling_mean_3": [
        "rolling_mean_3",
        "moyenne_regularite_3_mois",
        "moyenne_3_mois",
        "regularite_moyenne_3_mois",
    ],
    "nb_trains": ["nb_trains", "nombre_trains", "trains"],
    "nb_trains_en_retard": [
        "nb_trains_en_retard",
        "nombre_trains_en_retard",
    ],
}

FEATURE_LABELS = {
    "axe": "Ligne ferroviaire",
    "month": "Mois de circulation",
    "year": "Année",
    "quarter": "Période de l'année",
    "month_sin": "Saisonnalité du mois",
    "month_cos": "Saisonnalité du mois",
    "lag_1": "Régularité du mois précédent",
    "lag_2": "Régularité des mois précédents",
    "lag_3": "Historique récent de régularité",
    "rolling_mean_3": "Régularité moyenne récente",
    "rolling_std_3": "Variation récente de la régularité",
    "rolling_mean_6": "Tendance sur plusieurs mois",
    "trend_3": "Évolution récente",
    "nb_trains": "Nombre de trains",
    "nb_trains_lag_1": "Volume de trains récent",
    "nb_trains_rolling_mean_3": "Volume moyen de trains",
}


def _normalise_column_name(value):
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def _find_column(df, logical_name):
    normalised = {_normalise_column_name(column): column for column in df.columns}
    for alias in CSV_COLUMN_ALIASES[logical_name]:
        key = _normalise_column_name(alias)
        if key in normalised:
            return normalised[key]
    return None


def _read_csv_flexible(uploaded_file):
    """Essaie les séparateurs usuels et accepte les fichiers Excel français."""
    uploaded_file.seek(0)
    try:
        return pd.read_csv(uploaded_file, sep=None, engine="python")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, sep=None, engine="python", encoding="latin-1")


def _required_value(row, source_column, display_name, row_number):
    if source_column is None:
        raise ValueError(f"La colonne « {display_name} » est absente.")
    value = row.get(source_column)
    if pd.isna(value) or str(value).strip() == "":
        raise ValueError(
            f"Valeur manquante pour « {display_name} » à la ligne {row_number}."
        )
    return value


def _normalise_rate(value, display_name, row_number):
    try:
        value = float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        raise ValueError(
            f"« {display_name} » doit être un nombre à la ligne {row_number}."
        )

    if value > 1:
        value = value / 100

    if not 0 <= value <= 1:
        raise ValueError(
            f"« {display_name} » doit être compris entre 0 et 100 "
            f"à la ligne {row_number}."
        )
    return value


def _build_cleaned_data_from_row(row, row_number, columns):
    month = int(_required_value(row, columns["month"], "mois", row_number))
    year = int(_required_value(row, columns["year"], "année", row_number))

    if not 1 <= month <= 12:
        raise ValueError(f"Le mois doit être compris entre 1 et 12 à la ligne {row_number}.")

    axe = str(_required_value(row, columns["axe"], "ligne", row_number)).strip()
    lag_1 = _normalise_rate(
        _required_value(
            row,
            columns["lag_1"],
            "régularité du mois précédent",
            row_number,
        ),
        "régularité du mois précédent",
        row_number,
    )
    rolling_mean_3 = _normalise_rate(
        _required_value(
            row,
            columns["rolling_mean_3"],
            "moyenne des 3 derniers mois",
            row_number,
        ),
        "moyenne des 3 derniers mois",
        row_number,
    )

    nb_trains = None
    if columns["nb_trains"] is not None:
        value = row.get(columns["nb_trains"])
        if not pd.isna(value) and str(value).strip() != "":
            nb_trains = float(str(value).replace(",", "."))
            if nb_trains < 0:
                raise ValueError(
                    f"Le nombre de trains ne peut pas être négatif à la ligne {row_number}."
                )

    return {
        "axe": axe,
        "month": month,
        "year": year,
        "quarter": ((month - 1) // 3) + 1,
        "lag_1": lag_1,
        "rolling_mean_3": rolling_mean_3,
        "nb_trains": nb_trains,
    }


def _optional_float(value):
    if value is None or pd.isna(value) or value == "":
        return None
    return float(value)


def _save_prediction_record(cleaned_data, result, row=None, delayed_column=None):
    delayed_value = None
    if row is not None and delayed_column is not None:
        delayed_value = _optional_float(row.get(delayed_column))

    PredictionRecord.objects.create(
        axe=cleaned_data["axe"],
        month=cleaned_data["month"],
        year=cleaned_data["year"],
        quarter=cleaned_data["quarter"],
        lag_1=cleaned_data["lag_1"],
        rolling_mean_3=cleaned_data["rolling_mean_3"],
        nb_trains=cleaned_data.get("nb_trains"),
        nb_trains_en_retard=delayed_value,
        prediction=result["prediction"],
        probability=result["probability"],
    )


def _friendly_result(result):
    probability = result.get("probability")
    risk_percent = round(probability * 100) if probability is not None else None

    if result["prediction"] == 1:
        title = "Risque de retard élevé"
        summary = (
            "Les informations saisies indiquent un risque important de retard. "
            "Une surveillance renforcée ou une action préventive est recommandée."
        )
        recommendation = (
            "Vérifiez les conditions d'exploitation de la ligne et prévoyez "
            "une marge supplémentaire dans l'organisation."
        )
    else:
        title = "Risque de retard faible"
        summary = (
            "Les informations saisies indiquent que le train a de bonnes chances "
            "de circuler sans retard important."
        )
        recommendation = (
            "Aucune action urgente n'est nécessaire, mais le suivi habituel "
            "des conditions de circulation reste conseillé."
        )

    friendly_factors = []
    for item in result.get("local_explanations", [])[:4]:
        contribution = float(item.get("contribution", 0))
        if abs(contribution) < 0.005:
            continue

        friendly_factors.append({
            "label": FEATURE_LABELS.get(item.get("feature"), "Contexte de circulation"),
            "direction": "augmente" if contribution > 0 else "réduit",
            "impact": "fort" if abs(contribution) >= 0.10 else "modéré",
        })

    result.update({
        "risk_percent": risk_percent,
        "friendly_title": title,
        "friendly_summary": summary,
        "recommendation": recommendation,
        "friendly_factors": friendly_factors,
    })
    return result


def prediction_home(request):
    manual_result = None
    batch_result = None

    manual_form = PredictionForm(prefix="manual")
    batch_form = BatchPredictionUploadForm(prefix="batch")

    if request.method == "POST":
        action = request.POST.get("action")

        if action == "manual_predict":
            manual_form = PredictionForm(request.POST, prefix="manual")

            if manual_form.is_valid():
                try:
                    manual_result = _friendly_result(
                        predict_delay(manual_form.cleaned_data)
                    )
                    _save_prediction_record(manual_form.cleaned_data, manual_result)
                    messages.success(request, "La prévision a été réalisée avec succès.")
                except Exception:
                    logger.exception("Erreur lors de la prédiction manuelle")
                    messages.error(
                        request,
                        "La prévision n'a pas pu être réalisée. "
                        "Vérifiez les informations puis réessayez.",
                    )

        elif action == "batch_predict":
            batch_form = BatchPredictionUploadForm(
                request.POST,
                request.FILES,
                prefix="batch",
            )

            if batch_form.is_valid():
                try:
                    uploaded_file = batch_form.cleaned_data["dataset_file"]
                    df = _read_csv_flexible(uploaded_file)

                    if df.empty:
                        raise ValueError("Le fichier CSV ne contient aucune ligne.")

                    columns = {
                        name: _find_column(df, name)
                        for name in CSV_COLUMN_ALIASES
                    }

                    missing = [
                        label
                        for key, label in [
                            ("axe", "ligne"),
                            ("month", "mois"),
                            ("year", "année"),
                            ("lag_1", "régularité du mois précédent"),
                            ("rolling_mean_3", "moyenne de régularité sur 3 mois"),
                        ]
                        if columns[key] is None
                    ]
                    if missing:
                        raise ValueError(
                            "Le fichier ne contient pas les colonnes suivantes : "
                            + ", ".join(missing)
                            + ". Téléchargez le modèle CSV proposé."
                        )

                    output_rows = []
                    high_risk_count = 0
                    low_risk_count = 0

                    for index, row in df.iterrows():
                        row_number = index + 2
                        cleaned_data = _build_cleaned_data_from_row(
                            row,
                            row_number,
                            columns,
                        )
                        result = _friendly_result(predict_delay(cleaned_data))

                        _save_prediction_record(
                            cleaned_data,
                            result,
                            row=row,
                            delayed_column=columns["nb_trains_en_retard"],
                        )

                        if result["prediction"] == 1:
                            high_risk_count += 1
                        else:
                            low_risk_count += 1

                        output_rows.append({
                            "ligne": cleaned_data["axe"],
                            "mois": cleaned_data["month"],
                            "annee": cleaned_data["year"],
                            "niveau_de_risque": (
                                "Élevé" if result["prediction"] == 1 else "Faible"
                            ),
                            "probabilite_de_retard": (
                                f'{result["risk_percent"]}%'
                                if result["risk_percent"] is not None
                                else ""
                            ),
                            "conseil": result["recommendation"],
                        })

                    output_df = pd.DataFrame(output_rows)

                    predictions_dir = Path(settings.MEDIA_ROOT) / "predictions"
                    predictions_dir.mkdir(parents=True, exist_ok=True)

                    timestamp = timezone.now().strftime("%Y%m%d_%H%M%S")
                    output_filename = f"resultats_predictions_{timestamp}.csv"
                    output_path = predictions_dir / output_filename
                    output_df.to_csv(output_path, index=False, encoding="utf-8-sig")

                    preview_df = output_df.head(20).copy()
                    batch_result = {
                        "total_rows": len(output_df),
                        "high_risk_count": high_risk_count,
                        "low_risk_count": low_risk_count,
                        "preview_columns": preview_df.columns.tolist(),
                        "preview_rows": preview_df.to_dict(orient="records"),
                        "download_url": (
                            f"{settings.MEDIA_URL}predictions/{output_filename}"
                        ),
                    }

                    messages.success(
                        request,
                        f"{len(output_df)} ligne(s) ont été analysées avec succès.",
                    )
                except ValueError as exc:
                    messages.error(request, str(exc))
                except Exception:
                    logger.exception("Erreur lors de la prédiction par fichier CSV")
                    messages.error(
                        request,
                        "Le fichier n'a pas pu être analysé. "
                        "Vérifiez son format puis réessayez.",
                    )

    context = {
        "page_title": "Prédiction",
        "manual_form": manual_form,
        "batch_form": batch_form,
        "manual_result": manual_result,
        "batch_result": batch_result,
        "simple_csv_columns": SIMPLE_CSV_COLUMNS,
        "sample_csv_url": f"{settings.STATIC_URL}examples/modele_predictions_simple.csv",
    }
    return render(request, "prediction/predict_form.html", context)


def prediction_history(request):
    predictions = PredictionRecord.objects.all()
    filter_form = PredictionHistoryFilterForm(request.GET or None)

    if filter_form.is_valid():
        axe = filter_form.cleaned_data.get('axe')
        prediction_value = filter_form.cleaned_data.get('prediction')

        if axe:
            predictions = predictions.filter(axe__icontains=axe)

        if prediction_value != '':
            predictions = predictions.filter(prediction=int(prediction_value))

    context = {
        'page_title': 'Historique des prédictions',
        'predictions': predictions,
        'filter_form': filter_form,
    }
    return render(request, 'prediction/prediction_history.html', context)


def export_prediction_history_csv(request):
    predictions = PredictionRecord.objects.all()

    axe = request.GET.get('axe', '').strip()
    prediction_value = request.GET.get('prediction', '').strip()

    if axe:
        predictions = predictions.filter(axe__icontains=axe)

    if prediction_value != '':
        predictions = predictions.filter(prediction=int(prediction_value))

    response = HttpResponse(content_type='text/csv; charset=utf-8')
    response['Content-Disposition'] = 'attachment; filename="prediction_history.csv"'

    writer = csv.writer(response)
    writer.writerow([
        'created_at',
        'axe',
        'month',
        'year',
        'quarter',
        'lag_1',
        'rolling_mean_3',
        'nb_trains',
        'nb_trains_en_retard',
        'prediction',
        'probability',
    ])

    for item in predictions:
        writer.writerow([
            item.created_at.strftime('%Y-%m-%d %H:%M:%S'),
            item.axe,
            item.month,
            item.year,
            item.quarter,
            item.lag_1,
            item.rolling_mean_3,
            item.nb_trains,
            item.nb_trains_en_retard,
            item.prediction,
            item.probability,
        ])

    return response


def model_evaluation(request):
    comparative_results_path = MODEL_DIR / "comparative_results.json"
    correlation_matrix_path = MODEL_DIR / "correlation_matrix.csv"

    evaluation_data = None
    error_message = None
    correlation_headers = []
    correlation_rows = []

    try:
        if not comparative_results_path.exists():
            raise FileNotFoundError(
                "Le fichier comparative_results.json est introuvable. Lance d'abord : python scripts/train_comparative_models.py"
            )

        with open(comparative_results_path, "r", encoding="utf-8") as f:
            evaluation_data = json.load(f)

        if correlation_matrix_path.exists():
            corr_df = pd.read_csv(correlation_matrix_path, index_col=0)

            correlation_headers = corr_df.columns.tolist()
            for row_label, row_values in corr_df.iterrows():
                correlation_rows.append({
                    'row_label': row_label,
                    'values': [round(float(v), 3) for v in row_values.tolist()]
                })

    except Exception as e:
        error_message = str(e)

    context = {
        'page_title': 'Évaluation du modèle',
        'evaluation_data': evaluation_data,
        'error_message': error_message,
        'correlation_headers': correlation_headers,
        'correlation_rows': correlation_rows,
    }
    return render(request, 'prediction/model_evaluation.html', context)


def model_about(request):
    metrics_path = MODEL_DIR / "comparative_results.json"

    evaluation_data = None
    error_message = None

    try:
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                evaluation_data = json.load(f)
    except Exception as e:
        error_message = str(e)

    context = {
        'page_title': 'À propos du modèle',
        'evaluation_data': evaluation_data,
        'error_message': error_message,
    }
    return render(request, 'prediction/model_about.html', context)