import os
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "media" / "processed"
MODEL_PATH = BASE_DIR / "ml_models"

MODEL_PATH.mkdir(parents=True, exist_ok=True)


def load_latest_dataset():
    files = list(DATA_PATH.glob("*.csv"))

    if not files:
        raise FileNotFoundError("Aucun dataset prétraité trouvé.")

    latest_file = max(files, key=os.path.getctime)
    print(f"Dataset utilisé : {latest_file.name}")

    return pd.read_csv(latest_file), latest_file.name


def train_model():
    df, filename = load_latest_dataset()

    target = "delay_flag"

    if target not in df.columns:
        raise ValueError("Colonne cible 'delay_flag' introuvable.")

    features = [col for col in df.columns if col not in ["delay_flag", "date", "axe"]]

    X = df[features]
    y = df[target]

    print("\nFeatures utilisées :", features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n===== Résultats =====")
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # Sauvegarde du modèle
    joblib.dump(model, MODEL_PATH / "model.pkl")

    # Sauvegarde des features
    joblib.dump(features, MODEL_PATH / "features.pkl")

    print("\n✅ Modèle sauvegardé dans ml_models/")


if __name__ == "__main__":
    train_model()