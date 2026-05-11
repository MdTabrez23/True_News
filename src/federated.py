import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from opacus import PrivacyEngine
    from opacus.validators import ModuleValidator
except ImportError:
    PrivacyEngine = None  # type: ignore
    ModuleValidator = None  # type: ignore
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data_processing import preprocess_text


@dataclass
class ClientData:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray


class FederatedClient(fl.client.NumPyClient):
    def __init__(self, model: nn.Module, client_data: ClientData, device: torch.device):
        self.model = model
        self.client_data = client_data
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.model.to(self.device)
        self.optimizer: Optional[optim.Optimizer] = None
        self.privacy_engine: Optional[Any] = None

    def get_parameters(self, config: Optional[Dict[str, object]] = None) -> List[np.ndarray]:
        return [val.detach().cpu().numpy() for val in self.model.parameters()]

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        params = [torch.tensor(parameter, dtype=torch.float32) for parameter in parameters]
        for param, new_param in zip(self.model.parameters(), params):
            param.data = new_param.data.clone()

    def _configure_optimizer(self, config: Dict[str, object], loader: torch.utils.data.DataLoader) -> torch.utils.data.DataLoader:
        lr = float(config.get("lr", 1e-3))
        dp_enabled = bool(config.get("dp_enabled", False))

        if not dp_enabled:
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
            return loader

        if PrivacyEngine is None or ModuleValidator is None:
            raise ImportError(
                "Opacus is required for differential privacy training. Install opacus and retry."
            )

        self.model = ModuleValidator.fix(self.model)
        self.model.to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        dataset_size = max(1, len(self.client_data.train_x))
        batch_size = int(config.get("batch_size", 16))
        sample_rate = float(batch_size) / dataset_size
        noise_multiplier = float(config.get("noise_multiplier", 1.0))
        max_grad_norm = float(config.get("max_grad_norm", 1.0))

        self.privacy_engine = PrivacyEngine()
        dp_result = self.privacy_engine.make_private(
            module=self.model,
            optimizer=optimizer,
            criterion=self.criterion,
            data_loader=loader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            batch_first=False,
        )

        self.model, self.optimizer = dp_result[0], dp_result[1]
        return dp_result[2]

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()

        x = torch.from_numpy(self.client_data.train_x).to(self.device)
        y = torch.from_numpy(self.client_data.train_y).long().to(self.device)
        batch_size = int(config.get("batch_size", 16))
        num_epochs = int(config.get("local_epochs", 1))

        dataset = torch.utils.data.TensorDataset(x, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        loader = self._configure_optimizer(config, loader)

        for _ in range(num_epochs):
            for xb, yb in loader:
                assert self.optimizer is not None
                self.optimizer.zero_grad()
                outputs = self.model(xb)
                loss = self.criterion(outputs, yb)
                loss.backward()
                self.optimizer.step()

        return self.get_parameters(), len(self.client_data.train_y), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()

        x = torch.from_numpy(self.client_data.val_x).to(self.device)
        y = torch.from_numpy(self.client_data.val_y).long().to(self.device)

        with torch.no_grad():
            outputs = self.model(x)
            loss = self.criterion(outputs, y).item()
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()
            labels = y.cpu().numpy()

        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
        f1 = f1_score(labels, predictions, zero_division=0)
        try:
            probabilities = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            roc_auc = roc_auc_score(labels, probabilities)
        except Exception:
            roc_auc = 0.0

        return float(loss), len(labels), {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
        }


class SimpleTextClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_dataset(fake_path: str = "data/Fake.csv", true_path: str = "data/True.csv") -> pd.DataFrame:
    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)
    fake["class"] = 0
    true["class"] = 1
    data = pd.concat([fake, true], ignore_index=True)
    data["text"] = data["text"].astype(str)
    data["subject"] = data["subject"].astype(str)
    return data


POLITICAL_KEYWORDS = [
    "politic",
    "government",
    "election",
    "senate",
    "president",
    "minister",
    "law",
    "policy",
    "vote",
    "campaign",
]
HEALTH_KEYWORDS = [
    "health",
    "medical",
    "virus",
    "vaccine",
    "hospital",
    "doctor",
    "disease",
    "covid",
    "mental",
    "wellness",
]
FINANCE_KEYWORDS = [
    "finance",
    "market",
    "stock",
    "economy",
    "bank",
    "investment",
    "dollar",
    "trade",
    "business",
    "crypto",
]


def assign_domain(text: str, subject: str) -> str:
    lower = f"{text} {subject}".lower()
    if any(keyword in lower for keyword in HEALTH_KEYWORDS):
        return "health"
    if any(keyword in lower for keyword in FINANCE_KEYWORDS):
        return "finance"
    return "political"


def create_client_splits(data: pd.DataFrame, seed: int = 42) -> Dict[str, pd.DataFrame]:
    data = data.copy()
    data["domain"] = data.apply(lambda row: assign_domain(row["text"], row["subject"]), axis=1)

    clients: Dict[str, pd.DataFrame] = {}
    for domain in ["political", "health", "finance"]:
        clients[domain] = data[data["domain"] == domain].copy()

        if len(clients[domain]) < 100:
            additional = data.sample(200, random_state=seed)
            clients[domain] = pd.concat([clients[domain], additional]).drop_duplicates().reset_index(drop=True)

    return clients


def build_vectorizer(data: pd.DataFrame, max_features: int = 1500) -> TfidfVectorizer:
    texts = data["text"].astype(str).apply(preprocess_text).tolist()
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 1), stop_words="english")
    vectorizer.fit(texts)
    return vectorizer


def prepare_client_data(
    client_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ClientData:
    texts = client_df["text"].astype(str).apply(preprocess_text).tolist()
    labels = client_df["class"].astype(int).values
    x = vectorizer.transform(texts).toarray().astype(np.float32)
    y = labels.astype(np.int64)
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=test_size, random_state=random_state, stratify=y)
    return ClientData(train_x=x_train, train_y=y_train, val_x=x_val, val_y=y_val)


def evaluate_global_model(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device) -> Dict[str, float]:
    model.eval()
    x_tensor = torch.from_numpy(x).to(device)
    y_tensor = torch.from_numpy(y).long().to(device)
    with torch.no_grad():
        outputs = model(x_tensor)
        predictions = torch.argmax(outputs, dim=1).cpu().numpy()
        probabilities = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)
    roc_auc = roc_auc_score(y, probabilities)
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
    }


class SavingFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latest_parameters = None

    def aggregate_fit(self, rnd, results, failures):
        aggregated_parameters = super().aggregate_fit(rnd, results, failures)
        self.latest_parameters = aggregated_parameters
        return aggregated_parameters


def train_federated(
    fake_path: str = "data/Fake.csv",
    true_path: str = "data/True.csv",
    max_features: int = 1500,
    num_rounds: int = 3,
    local_epochs: int = 1,
    batch_size: int = 16,
    output_dir: str = "models/federated",
    seed: int = 42,
) -> Dict[str, object]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    data = load_dataset(fake_path=fake_path, true_path=true_path)
    clients_raw = create_client_splits(data, seed=seed)
    vectorizer = build_vectorizer(data, max_features=max_features)

    client_data_map: Dict[str, ClientData] = {}
    for domain, client_df in clients_raw.items():
        client_data_map[domain] = prepare_client_data(client_df, vectorizer, random_state=seed)

    input_dim = max_features
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def client_fn(cid: str) -> fl.client.NumPyClient:
        domain = ["political", "health", "finance"][int(cid)]
        model = SimpleTextClassifier(input_dim=input_dim)
        return FederatedClient(model=model, client_data=client_data_map[domain], device=device)

    strategy = SavingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        evaluate_metrics_aggregation_fn=None,
        on_fit_config_fn=lambda rnd: {
            "batch_size": batch_size,
            "local_epochs": local_epochs,
            "dp_enabled": True,
            "noise_multiplier": 1.0,
            "max_grad_norm": 1.0,
            "lr": 1e-3,
        },
    )

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=3,
        strategy=strategy,
        config=fl.server.server_config.ServerConfig(num_rounds=num_rounds),
    )

    if strategy.latest_parameters is None:
        raise RuntimeError("Federated aggregation did not return final parameters.")

    global_model = SimpleTextClassifier(input_dim=input_dim)
    parameters = fl.common.parameters_to_ndarrays(strategy.latest_parameters)
    global_model.load_state_dict({
        name: torch.tensor(param, dtype=torch.float32)
        for name, param in zip(global_model.state_dict().keys(), parameters)
    })
    global_model.eval()

    x_all = vectorizer.transform(data["text"].astype(str).apply(preprocess_text).tolist()).toarray().astype(np.float32)
    y_all = data["class"].astype(int).values
    metrics = evaluate_global_model(global_model, x_all, y_all, device)

    os.makedirs(output_dir, exist_ok=True)
    torch.save(global_model.state_dict(), os.path.join(output_dir, "federated_model.pth"))
    vectorizer_path = os.path.join(output_dir, "federated_vectorizer.joblib")
    import joblib
    joblib.dump(vectorizer, vectorizer_path)

    metrics_path = os.path.join(output_dir, "federated_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    return {
        "history": history.metrics_centric,
        "metrics": metrics,
        "output_dir": output_dir,
        "clients": {domain: len(df) for domain, df in clients_raw.items()},
        "privacy": {
            "dp_enabled": True,
            "noise_multiplier": 1.0,
            "max_grad_norm": 1.0,
        },
    }


if __name__ == "__main__":
    result = train_federated()
    print("Federated training complete.")
    print(result)
