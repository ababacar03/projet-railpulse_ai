# RailPulse AI

Application web Django dédiée à l’analyse de la régularité ferroviaire et à la prédiction du risque de retard.

RailPulse AI permet de :

- importer et consulter des jeux de données CSV ;
- préparer des données de circulation et exploiter des indicateurs historiques ;
- entraîner des modèles de machine learning ;
- prédire le risque de retard pour une ligne et une période données ;
- réaliser des prédictions en lot à partir d’un fichier CSV ;
- consulter l’historique des prédictions, les métriques d’évaluation et le tableau de bord.

## Technologies

- Python et Django 5.2+
- SQLite pour la base de données locale
- pandas et NumPy pour la manipulation des données
- scikit-learn et XGBoost pour les modèles de machine learning
- joblib pour la sauvegarde des modèles
- Plotly et Matplotlib pour les visualisations
- HTML, CSS et JavaScript pour l’interface

## Structure du projet

```text
apps/core/              Accueil et pages générales
apps/data_management/   Import et gestion des datasets
apps/prediction/        Formulaires, prédictions et historique
apps/dashboard/         Tableau de bord
config/                 Configuration et routes Django
data/raw/               Données sources et exemples CSV
media/                  Fichiers importés, résultats et données traitées
ml_models/              Modèles et artefacts ML sauvegardés
scripts/                Prétraitement, entraînement et évaluation
templates/              Templates Django
static/                 CSS, JavaScript et images
```

## Prérequis

- Python 3.10 ou une version plus récente ;
- pip ;
- Git, si le projet est récupéré depuis un dépôt.

## Installation

Depuis le dossier du projet :

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloque l’activation de l’environnement virtuel, exécuter PowerShell avec une politique autorisant les scripts, ou lancer directement les commandes avec `.venv\Scripts\python.exe`.

### Linux ou macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Initialisation de la base de données

Appliquer les migrations Django :

```bash
python manage.py migrate
```

Pour accéder à l’administration Django, créer un compte administrateur :

```bash
python manage.py createsuperuser
```

La commande demande un identifiant, une adresse e-mail et un mot de passe.

## Lancer l’application

Démarrer le serveur de développement :

```bash
python manage.py runserver
```

Puis ouvrir [http://127.0.0.1:8000/](http://127.0.0.1:8000/) dans un navigateur.

Les principales pages sont :

- `/` : accueil ;
- `/about/` : présentation ;
- `/data/` : liste des datasets ;
- `/data/upload/` : import d’un fichier CSV ;
- `/prediction/` : prédiction manuelle ou en lot ;
- `/prediction/history/` : historique des prédictions ;
- `/prediction/evaluation/` : évaluation des modèles ;
- `/dashboard/` : tableau de bord ;
- `/admin/` : administration Django.

## Utilisation des données

Des exemples sont disponibles dans `data/raw/`. Depuis l’application, importer un fichier CSV via `/data/upload/`.

Pour les prédictions, le fichier doit au minimum contenir les informations suivantes (les noms français et anglais pris en charge par l’application sont acceptés) :

- ligne ou axe ferroviaire ;
- mois ;
- année ;
- régularité du mois précédent ;
- moyenne de régularité des trois derniers mois.

Les colonnes facultatives `nb_trains` et `nb_trains_en_retard` peuvent également être fournies. Un exemple de format est disponible dans `data/raw/sample_prediction_input.csv`.

## Entraînement des modèles

Les scripts d’entraînement recherchent un fichier CSV prétraité dans `media/processed/`. Après avoir placé ou généré ce fichier, lancer par exemple :

```bash
python scripts/train_model.py
```

Le modèle simple et la liste de ses variables sont sauvegardés dans :

```text
ml_models/model.pkl
ml_models/features.pkl
```

Le script avancé est disponible avec :

```bash
python scripts/train_advanced_model.py
```

Les résultats complémentaires peuvent être enregistrés dans `ml_models/` : métriques, importance des variables, valeurs de référence et résultats comparatifs. Vérifier qu’un dataset prétraité adapté est présent avant d’exécuter ces scripts.

## Tests et vérifications

Vérifier la configuration Django :

```bash
python manage.py check
```

Lancer les tests du projet :

```bash
python manage.py test
```

## Configuration et production

La configuration actuelle utilise `DEBUG = False` et SQLite. Pour le développement local, utiliser le serveur Django ; pour Render, utiliser Gunicorn. Avant un déploiement, il faut notamment :

- définir une `SECRET_KEY` sécurisée via une variable d’environnement ;
- désactiver `DEBUG` ;
- configurer `ALLOWED_HOSTS` ;
- utiliser une base de données adaptée à la production ;
- servir correctement les fichiers statiques et médias ;
- protéger les fichiers de données et les modèles selon leur niveau de sensibilité.


### Déploiement Render — modèles disponibles dès le lancement

Les fichiers `.pkl` ne sont pas versionnés : ils sont régénérés pendant le build, à partir du CSV prétraité versionné
`data/raw/sncf_dataset_master_rich_volume_10000plus_processed.csv`. Les artefacts de prédiction et d'évaluation sont écrits ensemble dans `ml_models/`, le répertoire lu par Django. Les anciens résultats inclus dans `media/ml_models/` ne sont donc pas utilisés pour servir le modèle réentraîné.

Dans les paramètres d'un service web Render Python existant :

- **Build Command** : `bash scripts/build_render.sh`
- **Start Command** : `python manage.py migrate --noinput && gunicorn config.wsgi:application --bind 0.0.0.0:$PORT`

Le build installe les dépendances, entraîne et compare les modèles à partir du CSV explicite, vérifie les artefacts et effectue une vraie prédiction, puis collecte les fichiers statiques. Un échec du test empêche le déploiement. L'entraînement peut prendre plusieurs minutes selon les ressources de l'instance Render ; le parallélisme est limité à un worker par défaut.

Pour reproduire la vérification en local (après installation des dépendances) :

```bash
python scripts/train_comparative_models.py --dataset data/raw/sncf_dataset_master_rich_volume_10000plus_processed.csv
python scripts/smoke_test_model.py
python manage.py check
```

La base SQLite et les fichiers générés à l'exécution restent soumis aux limites du stockage éphémère d'un service Render sans disque persistant.
