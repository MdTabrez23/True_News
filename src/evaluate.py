from typing import Dict

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classification(model, x_test, y_test) -> Dict[str, float]:
    y_pred = model.predict(x_test)
    try:
        y_proba = model.predict_proba(x_test)[:, 1]
    except AttributeError:
        y_proba = None

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }

    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_test, y_proba)

    print("Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    return metrics
