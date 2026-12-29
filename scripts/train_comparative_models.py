import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from xgboost import XGBClassifier, XGBRegressor


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "media" / "processed"
MODEL_PATH = BASE_DIR / "ml_models"

MODEL_PATH.mkdir(parents=True, exist_ok=True)
TRAIN_JOBS = max(1, int(os.environ.get('RAILPULSE_TRAIN_JOBS', '1')))


def load_latest_dataset(dataset_path=None):
    # Render uses an explicit, versioned dataset instead of a locally uploaded file.
    if dataset_path is not None:
        path = Path(dataset_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Dataset introuvable : {path}")
        print(f"Dataset utilisé : {path.name}")
        return pd.read_csv(path), path.name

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


def time_based_split(df, features, classification_target, regression_target):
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
    X_valid = valid_df[features].copy()
    X_test = test_df[features].copy()

    y_train_cls = train_df[classification_target].copy()
    y_valid_cls = valid_df[classification_target].copy()
    y_test_cls = test_df[classification_target].copy()

    y_train_reg = train_df[regression_target].copy()
    y_valid_reg = valid_df[regression_target].copy()
    y_test_reg = test_df[regression_target].copy()

    return (
        X_train, X_valid, X_test,
        y_train_cls, y_valid_cls, y_test_cls,
        y_train_reg, y_valid_reg, y_test_reg
    )


def optimize_classification_threshold(y_valid, y_proba):
    best_threshold = 0.5
    best_f1 = -1

    for threshold in np.arange(0.30, 0.71, 0.02):
        y_pred = (y_proba >= threshold).astype(int)
        score = f1_score(y_valid, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(round(threshold, 2))

    return best_threshold, float(best_f1)


def evaluate_classifier(name, pipeline, X_train, y_train, X_valid, y_valid, X_test, y_test):
    pipeline.fit(X_train, y_train)

    if hasattr(pipeline, "predict_proba"):
        valid_proba = pipeline.predict_proba(X_valid)[:, 1]
        threshold, valid_f1 = optimize_classification_threshold(y_valid, valid_proba)

        test_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (test_proba >= threshold).astype(int)
        roc_auc = float(roc_auc_score(y_test, test_proba)) if len(set(y_test)) > 1 else None
    else:
        threshold = None
        valid_f1 = None
        y_pred = pipeline.predict(X_test)
        test_proba = None
        roc_auc = None

    results = {
        "model_name": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "best_threshold": threshold,
        "validation_f1_at_best_threshold": valid_f1,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }
    return pipeline, results


def evaluate_regressor(name, pipeline, X_train, y_train, X_test, y_test):
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    results = {
        "model_name": name,
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_test, y_pred)),
    }
    return pipeline, results


def tune_random_forest_classifier(preprocessor, X_train, y_train):
    pipeline = Pipeline(steps=[
        ('preprocessor', clone(preprocessor)),
        ('model', RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=TRAIN_JOBS))
    ])

    param_grid = {
        'model__n_estimators': [100, 200],
        'model__max_depth': [None, 5, 10],
        'model__min_samples_split': [2, 5],
    }

    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring='f1',
        cv=3,
        n_jobs=TRAIN_JOBS
    )
    grid.fit(X_train, y_train)

    return grid.best_estimator_, {
        "best_params": grid.best_params_,
        "best_cv_score": float(grid.best_score_)
    }


def build_correlation_matrix(df):
    numeric_df = df.select_dtypes(include=['number']).copy()
    if numeric_df.empty:
        return pd.DataFrame()
    return numeric_df.corr()


def main(dataset_path=None):
    df, filename = load_latest_dataset(dataset_path)

    if 'date' not in df.columns:
        raise ValueError("La colonne 'date' est nécessaire.")
    if 'delay_flag' not in df.columns:
        raise ValueError("La colonne 'delay_flag' est nécessaire.")
    if 'taux_regularite' not in df.columns:
        raise ValueError("La colonne 'taux_regularite' est nécessaire.")

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date']).copy()

    features, categorical_features, numeric_features = build_feature_lists(df)
    preprocessor = build_preprocessor(categorical_features, numeric_features)

    (
        X_train, X_valid, X_test,
        y_train_cls, y_valid_cls, y_test_cls,
        y_train_reg, y_valid_reg, y_test_reg
    ) = time_based_split(
        df=df,
        features=features,
        classification_target='delay_flag',
        regression_target='taux_regularite'
    )

    print("\nFeatures retenues :", features)
    print("Train :", len(X_train), "Validation :", len(X_valid), "Test :", len(X_test))

    # -------------------------
    # CLASSIFICATION
    # -------------------------
    classification_models = {
        "logistic_regression": LogisticRegression(
            max_iter=3000,
            class_weight='balanced',
            random_state=42
        ),
        "decision_tree_classifier": DecisionTreeClassifier(
            max_depth=5,
            class_weight='balanced',
            random_state=42
        ),
        "random_forest_classifier": RandomForestClassifier(
            n_estimators=300,
            class_weight='balanced',
            random_state=42,
            n_jobs=TRAIN_JOBS
        ),
        "xgboost_classifier": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric='logloss',
            random_state=42,
            n_jobs=TRAIN_JOBS
        ),
    }

    classification_results = []
    best_cls_pipeline = None
    best_cls_metrics = None
    best_cls_name = None

    for model_name, estimator in classification_models.items():
        print(f"\n===== Classification : {model_name} =====")

        pipeline = Pipeline(steps=[
            ('preprocessor', clone(preprocessor)),
            ('model', estimator)
        ])

        trained_pipeline, results = evaluate_classifier(
            model_name, pipeline,
            X_train, y_train_cls,
            X_valid, y_valid_cls,
            X_test, y_test_cls
        )

        print(results["classification_report"])
        print("F1 :", round(results["f1"], 4))
        print("Accuracy :", round(results["accuracy"], 4))

        classification_results.append(results)

        if best_cls_metrics is None or results["f1"] > best_cls_metrics["f1"]:
            best_cls_metrics = results
            best_cls_pipeline = trained_pipeline
            best_cls_name = model_name

    tuned_rf_pipeline, tuned_rf_info = tune_random_forest_classifier(preprocessor, X_train, y_train_cls)
    _, tuned_rf_results = evaluate_classifier(
        "random_forest_classifier_tuned",
        tuned_rf_pipeline,
        X_train, y_train_cls,
        X_valid, y_valid_cls,
        X_test, y_test_cls
    )
    tuned_rf_results["tuning"] = tuned_rf_info
    classification_results.append(tuned_rf_results)

    if tuned_rf_results["f1"] > best_cls_metrics["f1"]:
        best_cls_metrics = tuned_rf_results
        best_cls_pipeline = tuned_rf_pipeline
        best_cls_name = "random_forest_classifier_tuned"

    # -------------------------
    # REGRESSION
    # -------------------------
    regression_models = {
        "linear_regression": LinearRegression(),
        "decision_tree_regressor": DecisionTreeRegressor(max_depth=5, random_state=42),
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=TRAIN_JOBS
        ),
        "xgboost_regressor": XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=TRAIN_JOBS
        ),
    }

    regression_results = []

    for model_name, estimator in regression_models.items():
        print(f"\n===== Régression : {model_name} =====")

        pipeline = Pipeline(steps=[
            ('preprocessor', clone(preprocessor)),
            ('model', estimator)
        ])

        _, results = evaluate_regressor(
            model_name,
            pipeline,
            pd.concat([X_train, X_valid], axis=0),
            pd.concat([y_train_reg, y_valid_reg], axis=0),
            X_test,
            y_test_reg
        )

        print("RMSE :", round(results["rmse"], 4))
        print("MAE :", round(results["mae"], 4))
        print("R2 :", round(results["r2"], 4))
        regression_results.append(results)

    # -------------------------
    # FEATURE IMPORTANCE
    # -------------------------
    importances = []
    model_obj = best_cls_pipeline.named_steps['model']

    if hasattr(model_obj, "feature_importances_"):
        try:
            importances = [
                {"feature": feature, "importance_mean": float(value), "importance_std": 0.0}
                for feature, value in zip(features, model_obj.feature_importances_[:len(features)])
            ]
            importances = sorted(importances, key=lambda x: x["importance_mean"], reverse=True)
        except Exception:
            importances = []

    # -------------------------
    # CORRELATION
    # -------------------------
    corr_df = build_correlation_matrix(df)
    if not corr_df.empty:
        corr_df.to_csv(MODEL_PATH / "correlation_matrix.csv", index=True)

    # -------------------------
    # SAVE BEST CLASSIFIER
    # -------------------------
    joblib.dump(best_cls_pipeline, MODEL_PATH / "model.pkl")
    joblib.dump(features, MODEL_PATH / "features.pkl")

    if best_cls_metrics.get("best_threshold") is not None:
        joblib.dump(best_cls_metrics["best_threshold"], MODEL_PATH / "threshold.pkl")

    # Keep inference metadata associated with this exact saved classifier.
    # Comparative models are not calibrated.
    joblib.dump({'type': 'none', 'object': None}, MODEL_PATH / "calibrator.pkl")
    reference_values = {}
    for feature in features:
        values = X_train[feature].dropna()
        if feature == "axe":
            reference_values[feature] = str(values.mode().iloc[0]) if not values.empty else "Inconnu"
        else:
            reference_values[feature] = float(values.median()) if not values.empty else 0.0
    with open(MODEL_PATH / "reference_values.json", "w", encoding="utf-8") as f:
        json.dump(reference_values, f, ensure_ascii=False, indent=4)

    with open(MODEL_PATH / "comparative_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset_used": filename,
            "features": features,
            "classification_results": classification_results,
            "best_classifier": best_cls_name,
            "best_classifier_metrics": best_cls_metrics,
            "regression_results": regression_results,
            "feature_importances": importances,
        }, f, ensure_ascii=False, indent=4)

    with open(MODEL_PATH / "regression_results.json", "w", encoding="utf-8") as f:
        json.dump(regression_results, f, ensure_ascii=False, indent=4)

    print("\n✅ Meilleur classifieur :", best_cls_name)
    print("✅ Résultats comparatifs sauvegardés dans ml_models/comparative_results.json")
    print("✅ Résultats régression sauvegardés dans ml_models/regression_results.json")
    print("✅ Matrice de corrélation sauvegardée dans ml_models/correlation_matrix.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîner et comparer les modèles RailPulse.")
    parser.add_argument("--dataset", type=Path, help="CSV prétraité explicite (facultatif)")
    args = parser.parse_args()
    main(args.dataset)
