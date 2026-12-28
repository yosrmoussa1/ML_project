"""
model_pipeline.py
-----------------
Fonctions modulaires du pipeline ML - Jeu de données Adult (Census Income).
Objectif : prédire si un individu gagne >50K $/an (classification binaire).

Étapes : prepare_data -> train_model -> evaluate_model -> save_model / load_model
(Modèles du notebook : KNN et Gradient Boosting.)
"""

import os
import tempfile
import zipfile

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from monitoring import monitored_run

RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Configuration MLflow
# --------------------------------------------------------------------------- #

# Stockage local des expériences MLflow
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
)
mlflow.set_experiment("Adult Income")
COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

COLS_MANQUANTES = ["workclass", "occupation", "native_country"]

COLS_A_ENCODER = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "age_group",
]

COLS_A_NORMALISER = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]

AGE_BINS = [0, 25, 35, 45, 55, 65, 120]

AGE_LABELS = ["<=25", "26-35", "36-45", "46-55", "56-65", "65+"]

# Variables brutes attendues par l'API
INPUT_COLUMNS = [
    "age",
    "workclass",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
]


# --------------------------------------------------------------------------- #
# 1) Chargement et prétraitement
# --------------------------------------------------------------------------- #

def _trouver_fichier(dossier, nom):
    """Cherche récursivement un fichier dans un dossier."""
    for racine, _, fichiers in os.walk(dossier):
        if nom in fichiers:
            return os.path.join(racine, nom)

    raise FileNotFoundError(f"'{nom}' introuvable dans {dossier}")


def load_raw_data(data_path="adult.zip", extract_dir="adult_data"):
    """
    Charge adult.data et adult.test depuis un fichier ZIP ou un dossier.

    Returns:
        pd.DataFrame: données brutes fusionnées.
    """

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Chemin introuvable : {data_path}")

    if zipfile.is_zipfile(data_path):
        if not os.path.exists(extract_dir):
            with zipfile.ZipFile(data_path, "r") as z:
                z.extractall(extract_dir)

        dossier = extract_dir

    else:
        dossier = data_path

    kw = dict(
        header=None,
        names=COLUMNS,
        sep=r",\s*",
        engine="python",
        na_values="?",
    )

    df_train = pd.read_csv(
        _trouver_fichier(dossier, "adult.data"),
        **kw,
    )

    df_test = pd.read_csv(
        _trouver_fichier(dossier, "adult.test"),
        skiprows=1,
        **kw,
    )

    # Le fichier de test possède un point final sur l'étiquette
    df_test["income"] = df_test["income"].str.replace(
        ".", "", regex=False
    )

    return pd.concat([df_train, df_test], ignore_index=True)


def clean_data(df):
    """
    Nettoyage et feature engineering.

    Returns:
        pd.DataFrame: données encodées avec income_binary.
    """

    df = df.copy()

    # Remplacement des valeurs manquantes par le mode
    for col in COLS_MANQUANTES:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Suppression des colonnes redondantes
    df = df.drop(columns=["fnlwgt", "education"])

    # Indicateurs de capital
    df["has_capital_gain"] = (
        df["capital_gain"] > 0
    ).astype(int)

    df["has_capital_loss"] = (
        df["capital_loss"] > 0
    ).astype(int)

    # Plafonnement du capital_gain
    cap_99 = df.loc[
        df["capital_gain"] < 99999,
        "capital_gain"
    ].quantile(0.99)

    df["capital_gain"] = df["capital_gain"].clip(
        upper=cap_99
    )

    # Création des groupes d'âge
    df["age_group"] = pd.cut(
        df["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
    )

    # Indicateur USA
    df["is_us"] = (
        df["native_country"] == "United-States"
    ).astype(int)

    df = df.drop(columns=["native_country"])

    # Création de la cible binaire
    df["income_binary"] = (
        df["income"] == ">50K"
    ).astype(int)

    # Encodage des variables catégorielles
    df = pd.get_dummies(
        df,
        columns=COLS_A_ENCODER,
        drop_first=True,
    )

    df = df.drop(columns=["income"])

    # Conversion des colonnes booléennes en numériques
    bool_cols = df.select_dtypes(include="bool").columns

    df[bool_cols] = df[bool_cols].astype(int)

    return df


def prepare_data(
    data_path="adult.zip",
    test_size=0.25,
    random_state=RANDOM_STATE,
    save_clean_csv=None,
):
    """
    Prépare les données et réalise la séparation train/test.

    Returns:
        X_train, X_test, y_train, y_test, scaler
    """

    if data_path.endswith(".csv"):
        df = pd.read_csv(data_path)

        if "income_binary" not in df.columns:
            raise ValueError(
                "Le CSV doit contenir la colonne 'income_binary'."
            )

    else:
        df = clean_data(load_raw_data(data_path))

    if save_clean_csv:
        df.to_csv(save_clean_csv, index=False)

    X = df.drop(columns=["income_binary"])
    y = df["income_binary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()

    # Sauvegarde du plafond de capital_gain
    scaler.capital_gain_cap_ = float(
        df["capital_gain"].max()
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Normalisation des données
    X_train[COLS_A_NORMALISER] = scaler.fit_transform(
        X_train[COLS_A_NORMALISER]
    )

    X_test[COLS_A_NORMALISER] = scaler.transform(
        X_test[COLS_A_NORMALISER]
    )

    return X_train, X_test, y_train, y_test, scaler


# --------------------------------------------------------------------------- #
# 2) Entraînement avec MLflow
# --------------------------------------------------------------------------- #

def retrain(
    data_path="adult.zip",
    model_path="model.joblib",
    model_type="gb",
    hyperparams=None,
):
    """
    Réentraîne le modèle, l'évalue et enregistre les résultats dans MLflow.

    MLflow enregistre :
    - les paramètres ;
    - les métriques ;
    - le modèle ;
    - les fichiers du modèle et du scaler.

    Returns:
        tuple: model, scaler, metrics
    """

    hyperparams = hyperparams or {}

    # Création d'une exécution MLflow
    with monitored_run(run_name=f"retrain-{model_type}"):
        # 1. Préparation des données
        X_train, X_test, y_train, y_test, scaler = prepare_data(
            data_path
        )

        # 2. Enregistrement des paramètres
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("data_path", data_path)
        mlflow.log_param("test_size", 0.25)

        if hyperparams:
            mlflow.log_params(hyperparams)

        # 3. Entraînement du modèle
        model = train_model(
            X_train,
            y_train,
            model_type,
            **hyperparams,
        )

        # 4. Évaluation du modèle
        metrics = evaluate_model(
            model,
            X_test,
            y_test,
            name="Modèle réentraîné",
        )

        # 5. Enregistrement des métriques
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(
                metric_name,
                float(metric_value),
            )

        # 6. Enregistrement du modèle dans MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=f"AdultIncomeModel-{model_type}",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # Copie du modèle dans l'onglet Artifacts du run (dossier sklearn_model/)
        with tempfile.TemporaryDirectory() as tmp:
            dossier = os.path.join(tmp, "sklearn_model")
            mlflow.sklearn.save_model(
                model,
                dossier,
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
            mlflow.log_artifacts(dossier, artifact_path="sklearn_model")

        # 7. Sauvegarde locale du modèle et du scaler
        save_model(
            model,
            model_path,
            scaler=scaler,
        )

        # 8. Enregistrement des artefacts
        mlflow.log_artifact(model_path)

        scaler_path = (
            os.path.splitext(model_path)[0]
            + "_scaler.joblib"
        )

        if os.path.exists(scaler_path):
            mlflow.log_artifact(scaler_path)

        return (
            model,
            scaler,
            {k: float(v) for k, v in metrics.items()},
        )


# --------------------------------------------------------------------------- #
# 3) Recherche du meilleur K pour KNN
# --------------------------------------------------------------------------- #

def find_best_k(
    X_train,
    y_train,
    k_max=15,
    cv_splits=5,
    random_state=RANDOM_STATE,
):
    """
    Choisit k par validation croisée sur le jeu TRAIN.
    """

    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state,
    )

    scores = {
        k: cross_val_score(
            KNeighborsClassifier(n_neighbors=k),
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
        ).mean()
        for k in range(1, k_max)
    }

    best_k = max(scores, key=scores.get)

    print(
        f"Meilleur k (CV, ROC-AUC) = "
        f"{best_k} ({scores[best_k]:.3f})"
    )

    return best_k


# --------------------------------------------------------------------------- #
# 4) Entraînement du modèle
# --------------------------------------------------------------------------- #

def train_model(
    X_train,
    y_train,
    model_type="gb",
    n_neighbors=12,
    random_state=RANDOM_STATE,
    **hyperparams,
):
    """
    Entraîne un modèle Gradient Boosting ou KNN.
    """

    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train et y_train n'ont pas la même taille."
        )

    if model_type == "gb":
        model = GradientBoostingClassifier(
            random_state=random_state,
            **hyperparams,
        )

    elif model_type == "knn":
        model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            **hyperparams,
        )

    else:
        raise ValueError(
            "model_type doit être 'gb' ou 'knn'."
        )

    model.fit(X_train, y_train)

    return model


# --------------------------------------------------------------------------- #
# 5) Évaluation
# --------------------------------------------------------------------------- #

def evaluate_model(
    model,
    X_test,
    y_test,
    name="Modèle",
):
    """
    Évalue le modèle et retourne les métriques.
    """

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    resultats = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_test,
            y_pred,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_test,
            y_proba,
        ),
        "avg_precision": average_precision_score(
            y_test,
            y_proba,
        ),
    }

    print(f"\n=== {name} ===")

    for k, v in resultats.items():
        print(f"{k:<14}: {v:.3f}")

    print(
        "\nMatrice de confusion "
        "(lignes = réel, colonnes = prédit) :"
    )

    print(confusion_matrix(y_test, y_pred))

    print(
        "\n",
        classification_report(
            y_test,
            y_pred,
            zero_division=0,
            target_names=["<=50K", ">50K"],
        ),
    )

    return resultats


# --------------------------------------------------------------------------- #
# 6) Importance des variables
# --------------------------------------------------------------------------- #

def feature_importance(
    model,
    feature_names,
    top=15,
):
    """
    Retourne les variables les plus importantes.
    """

    if not hasattr(model, "feature_importances_"):
        raise ValueError(
            "Ce modèle n'expose pas feature_importances_ (ex. KNN)."
        )

    return (
        pd.Series(
            model.feature_importances_,
            index=feature_names,
        )
        .sort_values(ascending=False)
        .head(top)
    )


# --------------------------------------------------------------------------- #
# 7) Prédiction
# --------------------------------------------------------------------------- #

def predict_model(model, X):
    """
    Prédit la classe de revenu pour de nouvelles observations.
    """

    if len(X) == 0:
        raise ValueError(
            "X est vide : rien à prédire."
        )

    classes = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    return pd.DataFrame(
        {
            "prediction": [
                "<=50K" if c == 0 else ">50K"
                for c in classes
            ],
            "proba_>50K": proba.round(3),
        },
        index=X.index,
    )


# --------------------------------------------------------------------------- #
# 8) Encodage des données brutes
# --------------------------------------------------------------------------- #

def encode_raw_input(
    records,
    feature_columns,
    scaler,
):
    """
    Transforme des observations brutes en variables prêtes pour le modèle.
    """

    if isinstance(records, dict):
        records = [records]

    raw = pd.DataFrame(records)

    manquantes = [
        c for c in INPUT_COLUMNS
        if c not in raw.columns
    ]

    if manquantes:
        raise ValueError(
            f"Variables manquantes : {manquantes}"
        )

    X = pd.DataFrame(
        0.0,
        index=raw.index,
        columns=list(feature_columns),
    )

    # Variables numériques et indicateurs
    capital_gain = raw["capital_gain"].astype(float)

    cap = getattr(
        scaler,
        "capital_gain_cap_",
        None,
    )

    X["has_capital_gain"] = (
        capital_gain > 0
    ).astype(float)

    X["has_capital_loss"] = (
        raw["capital_loss"] > 0
    ).astype(float)

    X["capital_gain"] = (
        capital_gain
        if cap is None
        else capital_gain.clip(upper=cap)
    )

    for col in (
        "age",
        "education_num",
        "capital_loss",
        "hours_per_week",
    ):
        X[col] = raw[col].astype(float)

    X["is_us"] = (
        raw["native_country"] == "United-States"
    ).astype(float)

    # Encodage des variables catégorielles
    cat = raw.copy()

    cat["age_group"] = pd.cut(
        cat["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
    ).astype(str)

    for col in COLS_A_ENCODER:
        for idx, val in cat[col].items():
            nom = f"{col}_{val}"

            if nom in X.columns:
                X.loc[idx, nom] = 1.0

    # Normalisation
    X[COLS_A_NORMALISER] = scaler.transform(
        X[COLS_A_NORMALISER]
    )

    return X


# --------------------------------------------------------------------------- #
# 9) Sauvegarde et chargement
# --------------------------------------------------------------------------- #

def save_model(
    model,
    path="model.joblib",
    scaler=None,
):
    """
    Sauvegarde le modèle et éventuellement le scaler avec joblib.
    """

    joblib.dump(model, path)

    print(f"Modèle sauvegardé : {path}")

    if scaler is not None:
        scaler_path = (
            os.path.splitext(path)[0]
            + "_scaler.joblib"
        )

        joblib.dump(scaler, scaler_path)

        print(f"Scaler sauvegardé : {scaler_path}")


def load_model(path="model.joblib"):
    """
    Charge un modèle sauvegardé avec joblib.
    """

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Modèle introuvable : {path}"
        )

    return joblib.load(path)
