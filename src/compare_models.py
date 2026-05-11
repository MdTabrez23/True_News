from src.train import train_and_save as train_tfidf
from src.train_transformer import train_distilbert


def compare_models():
    print("Training TF-IDF baseline model...")
    tfidf_metrics = train_tfidf()
    print("TF-IDF metrics:\n", tfidf_metrics)

    print("\nTraining DistilBERT model... (this may take a few minutes)")
    distilbert_metrics = train_distilbert()
    print("DistilBERT metrics:\n", distilbert_metrics)

    return {
        "tfidf": tfidf_metrics,
        "distilbert": distilbert_metrics,
    }


if __name__ == "__main__":
    comparison = compare_models()
    print("\nComparison complete.")
    print(comparison)
