import json
import math
from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = BASE_DIR / "ml_models"


def load_model():
    model_path = MODEL_DIR / "model.pkl"
    features_path = MODEL_DIR / "features.pkl"
    threshold_path = MODEL_DIR / "threshold.pkl"
    calibrator_path = MODEL_DIR / "calibrator.pkl"
    reference_values_path = MODEL_DIR / "reference_values.json"

    if not model_path.exists():
        raise FileNotFoundError("Le fichier model.pkl est introuvable dans ml_models/.")

    if not features_path.exists():
        raise FileNotFoundError("Le fichier features.pkl est introuvable dans ml_models/.")

    model = joblib.load(model_path)
    features = joblib.load(features_path)

    threshold = 0.5
    if threshold_path.exists():
        threshold = joblib.load(threshold_path)

    calibrator_bundle = {'type': 'none', 'object': None}
    if calibrator_path.exists():
        calibrator_bundle = joblib.load(calibrator_path)

    reference_values = {}
    if reference_values_path.exists():
        with open(reference_values_path, "r", encoding="utf-8") as f:
            reference_values = json.load(f)

    return model, features, threshold, calibrator_bundle, reference_values


def apply_calibrator(proba, calibrator_bundle):
    calibrator_type = calibrator_bundle.get('type', 'none')
    calibrator_object = calibrator_bundle.get('object')

    if calibrator_type == 'sigmoid' and calibrator_object is not None:
        return float(calibrator_object.predict_proba([[proba]])[0][1])

    if calibrator_type == 'isotonic' and calibrator_object is not None:
        return float(calibrator_object.predict([proba])[0])

    return float(proba)


def build_prediction_dataframe(cleaned_data, feature_names):
    row = {}

    month_value = cleaned_data.get('month')

    derived_values = {}
    if month_value:
        derived_values['month_sin'] = math.sin(2 * math.pi * month_value / 12)
        derived_values['month_cos'] = math.cos(2 * math.pi * month_value / 12)

    lag_1 = cleaned_data.get('lag_1', 0)
    lag_2 = cleaned_data.get('lag_2', lag_1)
    lag_3 = cleaned_data.get('lag_3', lag_2)
    rolling_mean_3 = cleaned_data.get('rolling_mean_3', lag_1)
    rolling_std_3 = abs(lag_1 - rolling_mean_3)
    rolling_mean_6 = rolling_mean_3
    trend_3 = rolling_mean_3 - lag_1
    nb_trains = cleaned_data.get('nb_trains', 0)

    derived_values.update({
        'lag_2': lag_2,
        'lag_3': lag_3,
        'rolling_std_3': rolling_std_3,
        'rolling_mean_6': rolling_mean_6,
        'trend_3': trend_3,
        'nb_trains_lag_1': nb_trains,
        'nb_trains_rolling_mean_3': nb_trains,
    })

    for feature in feature_names:
        if feature in derived_values:
            value = derived_values[feature]
        else:
            value = cleaned_data.get(feature)

        if feature == 'axe':
            if value is None or value == "":
                value = "Inconnu"
        else:
            if value is None or value == "":
                value = 0

        row[feature] = value

    return pd.DataFrame([row])


def compute_local_explanations(model, calibrator_bundle, input_df, feature_names, reference_values):
    baseline_raw_proba = float(model.predict_proba(input_df)[0][1])
    baseline_calibrated_proba = apply_calibrator(baseline_raw_proba, calibrator_bundle)

    explanations = []

    for feature in feature_names:
        modified_df = input_df.copy()

        if feature in reference_values:
            reference_value = reference_values[feature]
        else:
            reference_value = "Inconnu" if feature == 'axe' else 0

        # Reference means may be fractional even when the input is an integer.
        # Explicitly permit that precision (pandas 3 rejects implicit upcasting).
        if feature != 'axe':
            modified_df[feature] = modified_df[feature].astype(float)
            reference_value = float(reference_value)

        modified_df.at[0, feature] = reference_value

        modified_raw_proba = float(model.predict_proba(modified_df)[0][1])
        modified_calibrated_proba = apply_calibrator(modified_raw_proba, calibrator_bundle)

        contribution = baseline_calibrated_proba - modified_calibrated_proba

        explanations.append({
            'feature': feature,
            'current_value': input_df.at[0, feature],
            'reference_value': reference_value,
            'contribution': float(contribution),
        })

    explanations = sorted(
        explanations,
        key=lambda x: abs(x['contribution']),
        reverse=True
    )

    return explanations[:6]


def predict_delay(cleaned_data):
    model, features, threshold, calibrator_bundle, reference_values = load_model()
    input_df = build_prediction_dataframe(cleaned_data, features)

    raw_probability = None
    calibrated_probability = None

    if hasattr(model, "predict_proba"):
        raw_probability = float(model.predict_proba(input_df)[0][1])
        calibrated_probability = apply_calibrator(raw_probability, calibrator_bundle)
        prediction = int(calibrated_probability >= threshold)
    else:
        prediction = int(model.predict(input_df)[0])

    local_explanations = compute_local_explanations(
        model=model,
        calibrator_bundle=calibrator_bundle,
        input_df=input_df,
        feature_names=features,
        reference_values=reference_values,
    )

    return {
        'prediction': int(prediction),
        'probability': calibrated_probability,
        'raw_probability': raw_probability,
        'threshold_used': threshold,
        'calibration_method': calibrator_bundle.get('type', 'none'),
        'features_used': features,
        'local_explanations': local_explanations,
        'input_df': input_df
    }