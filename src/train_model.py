"""
Model Training Script for Customer Lead Scoring
=================================================
Trains and compares multiple classifiers:
  1. Logistic Regression (baseline)
  2. Random Forest
  3. Gradient Boosting (XGBoost)

Evaluation: Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC-AUC.
The best model is saved for deployment.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")

SEED = 42


# ---------------------------------------------------------------------------
# Load processed data
# ---------------------------------------------------------------------------
def load_processed_data(processed_dir: str, target: str = "converted"):
    train = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    test = pd.read_csv(os.path.join(processed_dir, "test.csv"))

    X_train = train.drop(columns=[target])
    y_train = train[target]
    X_test = test.drop(columns=[target])
    y_test = test[target]

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Define models
# ---------------------------------------------------------------------------
def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=SEED, class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=5,
            random_state=SEED, class_weight="balanced", n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, random_state=SEED,
        ),
    }


# ---------------------------------------------------------------------------
# Evaluate a single model
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
    }

    print(f"\n{'=' * 50}")
    print(f"  {model_name}")
    print(f"{'=' * 50}")
    print(classification_report(y_test, y_pred, target_names=["Not Converted", "Converted"]))
    print(f"  ROC-AUC: {metrics['roc_auc']}")

    return metrics


# ---------------------------------------------------------------------------
# Plot confusion matrices
# ---------------------------------------------------------------------------
def plot_confusion_matrices(results: list[dict], models: dict,
                            X_test, y_test, save_dir: str):
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4))
    if len(models) == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Not Conv.", "Converted"],
                    yticklabels=["Not Conv.", "Converted"])
        ax.set_title(name)
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrices.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Confusion matrices saved to {path}")


# ---------------------------------------------------------------------------
# Plot ROC curves
# ---------------------------------------------------------------------------
def plot_roc_curves(models: dict, X_test, y_test, save_dir: str):
    plt.figure(figsize=(8, 6))
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Model Comparison")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, "roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ROC curves saved to {path}")


# ---------------------------------------------------------------------------
# Plot feature importance (for tree models)
# ---------------------------------------------------------------------------
def plot_feature_importance(model, feature_names: list, model_name: str, save_dir: str):
    if not hasattr(model, "feature_importances_"):
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]

    plt.figure(figsize=(10, 6))
    plt.title(f"Feature Importance — {model_name}")
    plt.barh(range(len(indices)), importances[indices], align="center")
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.gca().invert_yaxis()
    plt.xlabel("Importance")
    plt.tight_layout()
    path = os.path.join(save_dir, f"feature_importance_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Feature importance saved to {path}")


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------
def train_and_evaluate(processed_dir: str, models_dir: str, plots_dir: str) -> str:
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    print("Loading processed data...")
    X_train, X_test, y_train, y_test = load_processed_data(processed_dir)
    feature_names = list(X_train.columns)

    models = get_models()
    results = []
    trained_models = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        metrics = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)

    # ---- Comparison table ----
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(results_df.to_string(index=False))

    # ---- Select best model (by F1-score) ----
    best_idx = results_df["f1_score"].idxmax()
    best_name = results_df.loc[best_idx, "model"]
    best_model = trained_models[best_name]

    print(f"\n>>> Best model: {best_name} (F1={results_df.loc[best_idx, 'f1_score']:.4f})")

    # ---- Save best model ----
    model_path = os.path.join(models_dir, "best_model.joblib")
    joblib.dump(best_model, model_path)
    print(f"  Best model saved to {model_path}")

    # Save model metadata
    meta = {
        "best_model": best_name,
        "metrics": results,
        "feature_columns": feature_names,
    }
    meta_path = os.path.join(models_dir, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # ---- Save comparison CSV ----
    results_df.to_csv(os.path.join(models_dir, "model_comparison.csv"), index=False)

    # ---- Plots ----
    print("\nGenerating plots...")
    plot_confusion_matrices(results, trained_models, X_test, y_test, plots_dir)
    plot_roc_curves(trained_models, X_test, y_test, plots_dir)
    for name, model in trained_models.items():
        plot_feature_importance(model, feature_names, name, plots_dir)

    return best_name


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(project_root, "data", "processed")
    models_dir = os.path.join(project_root, "models")
    plots_dir = os.path.join(project_root, "models", "plots")

    best = train_and_evaluate(processed_dir, models_dir, plots_dir)
    print(f"\nTraining complete. Best model: {best}")
