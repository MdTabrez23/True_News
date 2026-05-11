import json
import os
import joblib
from sklearn.linear_model import LogisticRegression

from src.data_processing import build_tfidf_vectorizer, load_data, split_data
from src.evaluate import evaluate_classification


def train_and_save(
    model_path: str = "models/logistic_regression.joblib",
    vectorizer_path: str = "models/tfidf_vectorizer.joblib",
    fake_path: str = "data/Fake.csv",
    true_path: str = "data/True.csv",
    random_state: int = 42,
):
    x, y, _ = load_data(fake_path=fake_path, true_path=true_path, random_state=random_state)
    x_train, x_test, y_train, y_test = split_data(x, y, random_state=random_state)

    vectorizer = build_tfidf_vectorizer()
    x_train_transformed = vectorizer.fit_transform(x_train)

    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(x_train_transformed, y_train)

    x_test_transformed = vectorizer.transform(x_test)
    metrics = evaluate_classification(model, x_test_transformed, y_test)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    metrics_path = os.path.join(os.path.dirname(model_path), "tfidf_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    return metrics


if __name__ == "__main__":
    metrics = train_and_save()
    print("Training complete. Saved model and vectorizer to models/.")
    print(metrics)
