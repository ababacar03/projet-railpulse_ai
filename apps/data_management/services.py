import os
from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings


def read_csv_with_fallbacks(file_path):
    read_attempts = [
        {'sep': ',', 'encoding': 'utf-8'},
        {'sep': ';', 'encoding': 'utf-8'},
        {'sep': ',', 'encoding': 'latin1'},
        {'sep': ';', 'encoding': 'latin1'},
    ]

    last_exception = None

    for params in read_attempts:
        try:
            return pd.read_csv(file_path, **params)
        except Exception as exc:
            last_exception = exc

    raise last_exception


def preprocess_railway_dataset(dataset):
    df = read_csv_with_fallbacks(dataset.file.path)

    required_columns = ['date', 'axe', 'taux_regularite']
    missing_required = [col for col in required_columns if col not in df.columns]

    if missing_required:
        raise ValueError(
            f"Colonnes obligatoires manquantes : {', '.join(missing_required)}"
        )

    df = df.copy()

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])

    df['axe'] = df['axe'].astype(str).str.strip()

    df['taux_regularite'] = pd.to_numeric(df['taux_regularite'], errors='coerce')
    df = df.dropna(subset=['taux_regularite'])

    # Normalisation automatique si le taux est en pourcentage
    if not df['taux_regularite'].empty and df['taux_regularite'].max() > 1.5:
        df['taux_regularite'] = df['taux_regularite'] / 100.0

    if 'nb_trains' in df.columns:
        df['nb_trains'] = pd.to_numeric(df['nb_trains'], errors='coerce')

    if 'nb_trains_en_retard' in df.columns:
        df['nb_trains_en_retard'] = pd.to_numeric(df['nb_trains_en_retard'], errors='coerce')

    df = df.sort_values(['axe', 'date']).reset_index(drop=True)

    # Variables calendaires
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['quarter'] = df['date'].dt.quarter

    # Encodage cyclique
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # Variables historiques
    grouped = df.groupby('axe')['taux_regularite']

    df['lag_1'] = grouped.shift(1)
    df['lag_2'] = grouped.shift(2)
    df['lag_3'] = grouped.shift(3)

    df['rolling_mean_3'] = grouped.transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=2).mean()
    )

    df['rolling_std_3'] = grouped.transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=2).std()
    )

    df['rolling_mean_6'] = grouped.transform(
        lambda s: s.shift(1).rolling(window=6, min_periods=3).mean()
    )

    # Tendance courte : moyenne récente - valeur précédente
    df['trend_3'] = df['rolling_mean_3'] - df['lag_1']

    # Si nb_trains existe, on peut créer une densité simple
    if 'nb_trains' in df.columns:
        df['nb_trains_lag_1'] = df.groupby('axe')['nb_trains'].shift(1)
        df['nb_trains_rolling_mean_3'] = df.groupby('axe')['nb_trains'].transform(
            lambda s: s.shift(1).rolling(window=3, min_periods=2).mean()
        )

    # Cible
    df['delay_flag'] = (df['taux_regularite'] < 0.90).astype(int)

    # Features retenues
    feature_columns = [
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
    ]

    if 'nb_trains' in df.columns:
        feature_columns.extend([
            'nb_trains',
            'nb_trains_lag_1',
            'nb_trains_rolling_mean_3',
        ])

    # On garde nb_trains_en_retard seulement pour analyse, pas pour le modèle
    kept_columns = ['date', 'axe', 'taux_regularite', 'delay_flag'] + feature_columns
    if 'nb_trains_en_retard' in df.columns:
        kept_columns.append('nb_trains_en_retard')

    kept_columns = list(dict.fromkeys(kept_columns))

    processed_df = df[kept_columns].dropna(subset=[
        'lag_1',
        'lag_2',
        'lag_3',
        'rolling_mean_3',
        'rolling_std_3',
        'rolling_mean_6',
        'trend_3',
    ]).copy()

    if processed_df.empty:
        raise ValueError(
            "Le dataset est trop petit après création des variables historiques avancées. "
            "Ajoute plus de lignes par axe."
        )

    processed_dir = Path(settings.MEDIA_ROOT) / 'processed'
    processed_dir.mkdir(parents=True, exist_ok=True)

    safe_name = dataset.name.lower().replace(' ', '_').replace('-', '_')
    output_filename = f"{safe_name}_processed.csv"
    output_path = processed_dir / output_filename

    processed_df.to_csv(output_path, index=False)

    relative_file_path = os.path.join('processed', output_filename).replace('\\', '/')

    return {
        'processed_df': processed_df,
        'relative_file_path': relative_file_path,
        'target_column': 'delay_flag',
        'feature_columns': feature_columns,
        'row_count': len(processed_df),
        'column_count': len(processed_df.columns),
        'columns': processed_df.columns.tolist(),
        'preview_rows': processed_df.head(10).to_dict(orient='records'),
    }