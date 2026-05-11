import joblib
import torch
from typing import Dict

from src.data_processing import preprocess_text
from src.explain import explain_text
from src.federated import SimpleTextClassifier


def load_model_artifacts(
    model_path: str = "models/logistic_regression.joblib",
    vectorizer_path: str = "models/tfidf_vectorizer.joblib",
):
    vectorizer = joblib.load(vectorizer_path)
    if model_path.endswith(".pth"):
        model = SimpleTextClassifier(input_dim=getattr(vectorizer, "max_features", len(vectorizer.vocabulary_)))
        state_dict = torch.load(model_path, map_location=torch.device("cpu"))
        model.load_state_dict(state_dict)
        model.eval()
        return model, vectorizer

    model = joblib.load(model_path)
    return model, vectorizer


def predict_text(text: str, model, vectorizer) -> Dict[str, object]:
    cleaned_text = preprocess_text(text)
    transformed = vectorizer.transform([cleaned_text])

    if hasattr(model, "predict"):
        prediction = model.predict(transformed)[0]
        confidence = model.predict_proba(transformed).max() if hasattr(model, "predict_proba") else None
        evidence_terms = explain_text(transformed, model, vectorizer)
    else:
        with torch.no_grad():
            x_tensor = torch.from_numpy(transformed.toarray().astype(torch.float32))
            outputs = model(x_tensor)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            prediction = int(torch.argmax(outputs, dim=1).item())
            confidence = float(max(probabilities))
            evidence_terms = []

    label = "Needs Verification" if prediction == 0 else "Likely True"
    return {
        "prediction": label,
        "confidence": float(confidence) if confidence is not None else None,
        "raw_label": int(prediction),
        "evidence_terms": evidence_terms,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run inference with the trained true news model.")
    parser.add_argument("--text", type=str, required=True, help="Article text to classify.")
    args = parser.parse_args()

    model, vectorizer = load_model_artifacts()
    result = predict_text(args.text, model, vectorizer)
    print(result)
