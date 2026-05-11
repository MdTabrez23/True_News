import json
import os
from typing import Dict

import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from transformers import (
    DataCollatorWithPadding,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
)

from src.data_processing import load_data


def compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    probabilities = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    positive_probs = probabilities[:, 1]

    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1_score": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, positive_probs),
    }
    return metrics


def prepare_dataset(
    texts,
    labels,
    tokenizer: DistilBertTokenizerFast,
    max_length: int = 256,
) -> Dataset:
    dataset = Dataset.from_dict({"text": texts, "label": labels})

    def tokenize_function(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    return dataset


def train_distilbert(
    model_name: str = "distilbert-base-uncased",
    output_dir: str = "models/distilbert-true-news",
    fake_path: str = "data/Fake.csv",
    true_path: str = "data/True.csv",
    test_size: float = 0.25,
    random_state: int = 42,
    num_train_epochs: int = 2,
    per_device_train_batch_size: int = 16,
    per_device_eval_batch_size: int = 32,
    max_length: int = 256,
    learning_rate: float = 2e-5,
):
    x, y, _ = load_data(fake_path=fake_path, true_path=true_path, random_state=random_state)
    x_train, x_eval, y_train, y_eval = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )

    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
    train_dataset = prepare_dataset(x_train.tolist(), y_train.tolist(), tokenizer, max_length=max_length)
    eval_dataset = prepare_dataset(x_eval.tolist(), y_eval.tolist(), tokenizer, max_length=max_length)

    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        num_train_epochs=num_train_epochs,
        weight_decay=0.01,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="f1_score",
        save_total_limit=2,
        remove_unused_columns=False,
        seed=random_state,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    os.makedirs(output_dir, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    eval_results = trainer.evaluate(eval_dataset=eval_dataset)
    metrics = {
        "accuracy": float(eval_results.get("eval_accuracy", 0.0)),
        "precision": float(eval_results.get("eval_precision", 0.0)),
        "recall": float(eval_results.get("eval_recall", 0.0)),
        "f1_score": float(eval_results.get("eval_f1_score", 0.0)),
        "roc_auc": float(eval_results.get("eval_roc_auc", 0.0)),
    }

    metrics_path = os.path.join(output_dir, "distilbert_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    return metrics


if __name__ == "__main__":
    metrics = train_distilbert()
    print("DistilBERT training complete. Saved model to models/distilbert-true-news.")
    print(metrics)
