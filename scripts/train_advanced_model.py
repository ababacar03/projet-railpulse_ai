import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "media" / "processed"
MODEL_PATH = BASE_DIR / "ml_models"

MODEL_PATH.mkdir(parents=True, exist_ok=True)


def load_latest_dataset():
    files = list(DATA_PATH.glob("*.csv"))

    if not files:
        raise FileNotFoundError("Aucun dataset prétraité trouvé dans media/processed/.")

    latest_file = max(files, key=os.path.getctime)
    print(f"Dataset utilisé : {latest_file.name}")

    return pd.read_csv(latest_file), latest_file.name


def build_feature_lists(df):
    candidate_features = [
        'axe',
        'month',
        'year',
        'quarter',
        'month_sin',
        'month_cos',
        'lag_1',
        'lag_2',
        'lag_3',
        'rolling_mean_3',
        'rolling_std_3',
        'rolling_mean_6',
        'trend_3',
        'nb_trains',
        'nb_trains_lag_1',
        'nb_trains_rolling_mean_3',
    ]

    features = [col for col in candidate_features if col in df.columns]
    categorical_features = [col for col in features if col == 'axe']
    numeric_features = [col for col in features if col != 'axe']

    return features, categorical_features, numeric_features


def build_preprocessor(categorical_features, numeric_features):
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    return ColumnTransformer(
        transformers=[
            ('cat', categorical_transformer, categorical_features),
            ('num', numeric_transformer, numeric_features),
        ]
    )


def time_based_split(df, features, target):
    df = df.sort_values('date').reset_index(drop=True)

    n = len(df)
    if n < 24:
        train_end = max(int(n * 0.6), 8)
        valid_end = max(int(n * 0.8), train_end + 4)
    else:
        train_end = int(n * 0.7)
        valid_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    valid_df = df.iloc[train_end:valid_end]
    test_df = df.iloc[valid_end:]

    if len(valid_df) == 0 or len(test_df) == 0:
        raise ValueError("Split temporel impossible : dataset trop petit.")

    X_train = train_df[features].copy()
    y_train = train_df[target].copy()

    X_valid = valid_df[features].copy()
    y_valid = valid_df[target].copy()

    X_test = test_df[features].copy()
    y_test = test_df[target].copy()

    return X_train, X_valid, X_test, y_train, y_valid, y_test


def fit_sigmoid_calibrator(valid_proba, y_valid):
    if len(np.unique(y_valid)) < 2:
        return None

    calibrator = LogisticRegression(random_state=42)
    calibrator.fit(valid_proba.reshape(-1, 1), y_valid)
    return calibrator


def apply_sigmoid_calibrator(calibrator, proba):
    return calibrator.predict_proba(proba.reshape(-1, 1))[:, 1]


def fit_isotonic_calibrator(valid_proba, y_valid):
    if len(np.unique(y_valid)) < 2:
        return None

    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(valid_proba, y_valid)
    return calibrator


def apply_isotonic_calibrator(calibrator, proba):
    return calibrator.predict(proba)


def find_best_threshold(y_true, y_proba):
    best_threshold = 0.5
    best_f1 = -1

    for threshold in np.arange(0.30, 0.71, 0.02):
        y_pred = (y_proba >= threshold).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(round(threshold, 2))

    return best_threshold, float(best_f1)


def compute_calibration_metrics(y_true, y_proba):
    clipped = np.clip(y_proba, 1e-6, 1 - 1e-6)

    metrics = {
        'brier_score': float(brier_score_loss(y_true, clipped)),
        'log_loss': float(log_loss(y_true, clipped)),
    }

    try:
        frac_pos, mean_pred = calibration_curve(y_true, clipped, n_bins=5, strategy='uniform')
        metrics['calibration_curve'] = {
            'mean_predicted_value': [float(x) for x in mean_pred.tolist()],
            'fraction_of_positives': [float(x) for x in frac_pos.tolist()],
        }
    except Exception:
        metrics['calibration_curve'] = {
            'mean_predicted_value': [],
            'fraction_of_positives': [],
        }

    return metrics


def evaluate_probabilities(y_valid, y_test, valid_proba, test_proba, calibration_method):
    best_threshold, valid_f1 = find_best_threshold(y_valid, valid_proba)
    test_pred = (test_proba >= best_threshold).astype(int)

    base_metrics = {
        'accuracy': float(accuracy_score(y_test, test_pred)),
        'precision': float(precision_score(y_test, test_pred, zero_division=0)),
        'recall': float(recall_score(y_test, test_pred, zero_division=0)),
        'f1': float(f1_score(y_test, test_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, test_proba)) if len(set(y_test)) > 1 else None,
        'confusion_matrix': confusion_matrix(y_test, test_pred).tolist(),
        'classification_report': classification_report(y_test, test_pred, zero_division=0),
        'best_threshold': best_threshold,
        'validation_f1_at_best_threshold': float(valid_f1),
        'calibration_method': calibration_method,
    }

    base_metrics.update(compute_calibration_metrics(y_test, test_proba))
    return base_metrics


def get_reference_values(df, features):
    reference_values = {}

    for feature in features:
        if feature not in df.columns:
            continue

        if feature == 'axe':
            mode_values = df[feature].mode(dropna=True)
            reference_values[feature] = str(mode_values.iloc[0]) if not mode_values.empty else "Inconnu"
        else:
            reference_values[feature] = float(df[feature].median())

    return reference_values


def get_permutation_feature_importance(pipeline, X_test, y_test, features):
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring='f1'
    )

    importance_rows = []
    for idx, feature in enumerate(features):
        importance_rows.append({
            'feature': feature,
            'importance_mean': float(result.importances_mean[idx]),
            'importance_std': float(result.importances_std[idx]),
        })

    importance_rows = sorted(
        importance_rows,
        key=lambda x: x['importance_mean'],
        reverse=True
    )
    return importance_rows


def train_advanced_model():
    df, filename = load_latest_dataset()

    if 'delay_flag' not in df.columns:
        raise ValueError("La colonne cible 'delay_flag' est introuvable.")

    if 'date' not in df.columns:
        raise ValueError("La colonne 'date' est nécessaire pour le split temporel.")

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date']).copy()

    features, categorical_features, numeric_features = build_feature_lists(df)

    if not features:
        raise ValueError("Aucune feature exploitable trouvée.")

    X_train, X_valid, X_test, y_train, y_valid, y_test = time_based_split(
        df, features, 'delay_flag'
    )

    print("\nFeatures retenues :", features)
    print("\nTaille train :", len(X_train))
    print("Taille validation :", len(X_valid))
    print("Taille test :", len(X_test))

    preprocessor = build_preprocessor(categorical_features, numeric_features)

    candidate_models = {
        'logistic_regression': LogisticRegression(
            max_iter=3000,
            class_weight='balanced',
            random_state=42
        ),
        'random_forest': RandomForestClassifier(
            n_estimators=300,
            class_weight='balanced',
            random_state=42
        ),
        'extra_trees': ExtraTreesClassifier(
            n_estimators=300,
            class_weight='balanced',
            random_state=42
        ),
    }

    all_results = []
    best_pipeline = None
    best_metrics = None
    best_model_name = None
    best_calibrator_bundle = None

    for model_name, estimator in candidate_models.items():
        print(f"\n===== Entraînement : {model_name} =====")

        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', estimator)
        ])

        pipeline.fit(X_train, y_train)

        raw_valid_proba = pipeline.predict_proba(X_valid)[:, 1]
        raw_test_proba = pipeline.predict_proba(X_test)[:, 1]

        candidates = []

        # raw
        raw_metrics = evaluate_probabilities(
            y_valid=y_valid,
            y_test=y_test,
            valid_proba=raw_valid_proba,
            test_proba=raw_test_proba,
            calibration_method='none'
        )
        candidates.append((
            {'type': 'none', 'object': None},
            raw_metrics
        ))

        # sigmoid calibration
        sigmoid_calibrator = fit_sigmoid_calibrator(raw_valid_proba, y_valid)
        if sigmoid_calibrator is not None:
            sigmoid_valid_proba = apply_sigmoid_calibrator(sigmoid_calibrator, raw_valid_proba)
            sigmoid_test_proba = apply_sigmoid_calibrator(sigmoid_calibrator, raw_test_proba)

            sigmoid_metrics = evaluate_probabilities(
                y_valid=y_valid,
                y_test=y_test,
                valid_proba=sigmoid_valid_proba,
                test_proba=sigmoid_test_proba,
                calibration_method='sigmoid'
            )
            candidates.append((
                {'type': 'sigmoid', 'object': sigmoid_calibrator},
                sigmoid_metrics
            ))

        # isotonic calibration
        isotonic_calibrator = fit_isotonic_calibrator(raw_valid_proba, y_valid)
        if isotonic_calibrator is not None:
            isotonic_valid_proba = apply_isotonic_calibrator(isotonic_calibrator, raw_valid_proba)
            isotonic_test_proba = apply_isotonic_calibrator(isotonic_calibrator, raw_test_proba)

            isotonic_metrics = evaluate_probabilities(
                y_valid=y_valid,
                y_test=y_test,
                valid_proba=isotonic_valid_proba,
                test_proba=isotonic_test_proba,
                calibration_method='isotonic'
            )
            candidates.append((
                {'type': 'isotonic', 'object': isotonic_calibrator},
                isotonic_metrics
            ))

        best_candidate_calibrator, best_candidate_metrics = max(
            candidates,
            key=lambda item: item[1]['f1']
        )

        print(best_candidate_metrics['classification_report'])
        print("Accuracy :", round(best_candidate_metrics['accuracy'], 4))
        print("Precision :", round(best_candidate_metrics['precision'], 4))
        print("Recall :", round(best_candidate_metrics['recall'], 4))
        print("F1 :", round(best_candidate_metrics['f1'], 4))
        print("ROC AUC :", round(best_candidate_metrics['roc_auc'], 4) if best_candidate_metrics['roc_auc'] is not None else "non calculé")
        print("Best threshold :", best_candidate_metrics['best_threshold'])
        print("Calibration :", best_candidate_metrics['calibration_method'])
        print("Brier score :", round(best_candidate_metrics['brier_score'], 4))
        print("Log loss :", round(best_candidate_metrics['log_loss'], 4))

        result = {
            'model_name': model_name,
            **best_candidate_metrics
        }
        all_results.append(result)

        if best_metrics is None or best_candidate_metrics['f1'] > best_metrics['f1']:
            best_metrics = best_candidate_metrics
            best_pipeline = pipeline
            best_model_name = model_name
            best_calibrator_bundle = best_candidate_calibrator

    # Réentraînement final sur train + validation
    df_sorted = df.sort_values('date').reset_index(drop=True)
    final_train_size = len(X_train) + len(X_valid)

    final_train_df = df_sorted.iloc[:final_train_size].copy()
    X_final_train = final_train_df[features].copy()
    y_final_train = final_train_df['delay_flag'].copy()

    best_pipeline.fit(X_final_train, y_final_train)

    # Refit calibrator on validation set with final pipeline
    X_valid_final = df_sorted.iloc[len(X_train):final_train_size][features].copy()
    y_valid_final = df_sorted.iloc[len(X_train):final_train_size]['delay_flag'].copy()

    raw_valid_final = best_pipeline.predict_proba(X_valid_final)[:, 1]

    if best_calibrator_bundle['type'] == 'sigmoid':
        final_calibrator_object = fit_sigmoid_calibrator(raw_valid_final, y_valid_final)
    elif best_calibrator_bundle['type'] == 'isotonic':
        final_calibrator_object = fit_isotonic_calibrator(raw_valid_final, y_valid_final)
    else:
        final_calibrator_object = None

    final_calibrator_bundle = {
        'type': best_calibrator_bundle['type'],
        'object': final_calibrator_object
    }

    reference_values = get_reference_values(final_train_df, features)
    feature_importances = get_permutation_feature_importance(best_pipeline, X_test, y_test, features)

    joblib.dump(best_pipeline, MODEL_PATH / "model.pkl")
    joblib.dump(features, MODEL_PATH / "features.pkl")
    joblib.dump(best_metrics['best_threshold'], MODEL_PATH / "threshold.pkl")
    joblib.dump(final_calibrator_bundle, MODEL_PATH / "calibrator.pkl")

    with open(MODEL_PATH / "reference_values.json", "w", encoding="utf-8") as f:
        json.dump(reference_values, f, ensure_ascii=False, indent=4)

    with open(MODEL_PATH / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(feature_importances, f, ensure_ascii=False, indent=4)

    with open(MODEL_PATH / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            'dataset_used': filename,
            'selected_model': best_model_name,
            'selected_metrics': {
                'model_name': best_model_name,
                **best_metrics
            },
            'all_results': all_results,
            'features': features,
            'categorical_features': categorical_features,
            'numeric_features': numeric_features,
            'split_strategy': 'time_based_split',
            'feature_importances': feature_importances,
        }, f, ensure_ascii=False, indent=4)

    print("\n✅ Meilleur modèle sélectionné :", best_model_name)
    print("✅ Modèle sauvegardé dans ml_models/model.pkl")
    print("✅ Features sauvegardées dans ml_models/features.pkl")
    print("✅ Seuil sauvegardé dans ml_models/threshold.pkl")
    print("✅ Calibrateur sauvegardé dans ml_models/calibrator.pkl")
    print("✅ Valeurs de référence sauvegardées dans ml_models/reference_values.json")
    print("✅ Feature importances sauvegardées dans ml_models/feature_importance.json")
    print("✅ Métriques sauvegardées dans ml_models/metrics.json")


if __name__ == "__main__":
    train_advanced_model()