from typing import List, Optional

import numpy as np
import shap
from scipy.sparse import csr_matrix


def explain_text(
    transformed,
    model,
    vectorizer,
    top_k: int = 5,
) -> List[str]:
    """Return the top evidence terms that drive the model prediction."""
    if not hasattr(model, "coef_"):
        return []

    try:
        feature_names = vectorizer.get_feature_names_out()
    except AttributeError:
        feature_names = []

    # Attempt SHAP explanation for a linear model.
    try:
        background = np.zeros((1, transformed.shape[1]))
        explainer = shap.LinearExplainer(model, background, feature_perturbation="interventional")
        shap_values = explainer.shap_values(transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        if isinstance(transformed, csr_matrix):
            indices = transformed.indices
        else:
            indices = np.nonzero(transformed[0])[0]

        contributions = shap_values[0, indices] if shap_values.ndim == 2 else shap_values[indices]
        feature_contributions = [
            (feature_names[idx], float(contributions[i]))
            for i, idx in enumerate(indices)
            if idx < len(feature_names)
        ]
    except Exception:
        if isinstance(transformed, csr_matrix):
            indices = transformed.indices
            data = transformed.data
        else:
            indices = np.nonzero(transformed[0])[0]
            data = transformed[0, indices]

        coefs = model.coef_[0]
        feature_contributions = [
            (feature_names[idx], float(data[i] * coefs[idx]))
            for i, idx in enumerate(indices)
            if idx < len(feature_names)
        ]

    if not feature_contributions:
        return []

    if model.predict(transformed)[0] == 0:
        feature_contributions.sort(key=lambda item: item[1])
    else:
        feature_contributions.sort(key=lambda item: item[1], reverse=True)

    evidence_terms = [term for term, _ in feature_contributions[:top_k]]
    return evidence_terms
