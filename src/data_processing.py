import re
import string
from typing import List, Optional, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


def load_data(
    fake_path: str = "data/Fake.csv",
    true_path: str = "data/True.csv",
    drop_columns: Optional[List[str]] = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Load raw data, label it, drop unused columns, preprocess text, and return X/Y."""
    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)

    fake["class"] = 0
    true["class"] = 1

    if drop_columns is None:
        drop_columns = ["title", "subject", "date"]

    data = pd.concat([fake, true], axis=0)
    data = data.drop(columns=[column for column in drop_columns if column in data.columns], errors="ignore")
    data = data.sample(frac=1, random_state=random_state).reset_index(drop=True)
    data["text"] = data["text"].astype(str).apply(preprocess_text)

    x = data["text"]
    y = data["class"]
    return x, y, data


def preprocess_text(text: str) -> str:
    """Clean raw text for modeling."""
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"\\W", " ", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\w*\d\w*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_data(
    x: pd.Series,
    y: pd.Series,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    return train_test_split(x, y, test_size=test_size, random_state=random_state, stratify=y)


def build_tfidf_vectorizer(
    max_features: int = 10000,
    ngram_range: Tuple[int, int] = (1, 2),
    stop_words: str = "english",
) -> TfidfVectorizer:
    return TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words=stop_words)
