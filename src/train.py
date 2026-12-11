"""Entraînement du modèle + métriques + porte de qualité.

    python -m src.train

Les réglages viennent de params.yaml (rien n'est écrit en dur ici).
Si le modèle n'atteint pas les seuils de la porte de qualité, le programme
s'arrête avec le code 1 et le modèle n'est PAS sauvegardé.
"""
import json
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_PATH,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    TARGET,
    charger_params,
    chemin_relatif,
)


def creer_modele(params_modele, random_state):
    """Construit le modèle décrit dans params.yaml (section model)."""
    type_modele = params_modele["type"]
    if type_modele == "random_forest":
        return RandomForestClassifier(
            n_estimators=params_modele.get("n_estimators", 200),
            max_depth=params_modele.get("max_depth", 6),
            class_weight="balanced",  # les tumeurs malignes sont minoritaires
            random_state=random_state,
        )
    if type_modele == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        )
    raise ValueError(
        f"type de modèle inconnu : {type_modele} "
        "(choisir random_forest ou logistic_regression)"
    )


def entrainer(df, params):
    """Entraîne le modèle et renvoie (modele, metriques)."""
    p_data = params["data"]
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=p_data["test_size"],
        random_state=p_data["random_state"],
        stratify=y,
    )

    modele = creer_modele(params["model"], p_data["random_state"])
    modele.fit(X_train, y_train)

    y_pred = modele.predict(X_test)
    y_proba = modele.predict_proba(X_test)[:, 1]
    vn, fp, fn, vp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    metriques = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "vn": int(vn),
        "fp": int(fp),
        "fn": int(fn),
        "vp": int(vp),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "model_type": params["model"]["type"],
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    return modele, metriques


def porte_de_qualite(metriques, seuils):
    """True si le modèle respecte les seuils de params.yaml (section quality_gate)."""
    return (
        metriques["recall"] >= seuils["min_recall"]
        and metriques["accuracy"] >= seuils["min_accuracy"]
    )


def main():
    params = charger_params()
    df = pd.read_csv(DATA_PATH)

    modele, m = entrainer(df, params)

    print(f"Modèle : {m['model_type']} | train={m['n_train']} test={m['n_test']}")
    print(f"Accuracy  : {m['accuracy']:.3f}")
    print(f"Precision : {m['precision']:.3f}")
    print(f"Recall    : {m['recall']:.3f}   <- tumeurs malignes bien détectées")
    print(f"F1-score  : {m['f1']:.3f}")
    print(f"ROC AUC   : {m['roc_auc']:.3f}")
    print(
        f"Matrice de confusion : VN={m['vn']} FP={m['fp']} | FN={m['fn']} VP={m['vp']}"
    )

    seuils = params["quality_gate"]
    ok = porte_de_qualite(m, seuils)

    # Les métriques sont toujours sauvegardées (traçabilité), même en cas d'échec.
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)

    if not ok:
        print(f"Métriques sauvegardées : {chemin_relatif(METRICS_PATH)}")
        print(
            f"PORTE DE QUALITÉ ÉCHOUÉE : recall >= {seuils['min_recall']} "
            f"et accuracy >= {seuils['min_accuracy']} exigés."
        )
        print("Le modèle n'est pas sauvegardé : il ne doit pas être déployé.")
        sys.exit(1)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "modele": modele,
            "features": FEATURES,
            "model_type": m["model_type"],
            "trained_at": m["trained_at"],
        },
        MODEL_PATH,
    )
    print(f"Modèle sauvegardé : {chemin_relatif(MODEL_PATH)}")
    print(f"Métriques sauvegardées : {chemin_relatif(METRICS_PATH)}")
    print("PORTE DE QUALITÉ OK : le modèle peut être déployé.")


if __name__ == "__main__":
    main()
