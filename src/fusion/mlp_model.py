
import random
import numpy as np
import torch
import torch.nn as nn

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class MLPNetwork(nn.Module):

    def __init__(self, input_dim, hidden_layers=(16, 8), dropout=0.2):
        super().__init__()

        layers = []
        previous_dim = input_dim

        for units in hidden_layers:
            layers.extend([
                nn.Linear(previous_dim, units),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            previous_dim = units

        layers.append(nn.Linear(previous_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(1)


class MLPDropoutClassifier(ClassifierMixin, BaseEstimator):

    def __init__(
        self,
        hidden_layers=(16, 8),
        dropout=0.2,
        learning_rate=0.001,
        weight_decay=0.001,
        batch_size=32,
        epochs=200,
        random_state=42
    ):
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, X, y):

        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        self.classes_ = np.array([0, 1])

        self.model_ = MLPNetwork(
            input_dim=X.shape[1],
            hidden_layers=self.hidden_layers,
            dropout=self.dropout
        )

        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)

        n0 = np.sum(y == 0)
        n1 = np.sum(y == 1)
        pos_weight = torch.tensor(
            [n0 / max(n1, 1)],
            dtype=torch.float32
        )

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        self.model_.train()

        n_samples = len(X_tensor)

        for epoch in range(self.epochs):

            indices = torch.randperm(n_samples)

            for start in range(0, n_samples, self.batch_size):

                batch_indices = indices[start:start + self.batch_size]

                X_batch = X_tensor[batch_indices]
                y_batch = y_tensor[batch_indices]

                optimizer.zero_grad()

                outputs = self.model_(X_batch)
                loss = criterion(outputs, y_batch)

                loss.backward()
                optimizer.step()

        self.model_.eval()
        return self

    def predict_proba(self, X):

        check_is_fitted(self, "model_")

        X = np.asarray(X, dtype=np.float32)

        X_tensor = torch.tensor(X, dtype=torch.float32)

        self.model_.eval()

        with torch.no_grad():
            logits = self.model_(X_tensor)
            probabilities = torch.sigmoid(logits).numpy()

        return np.column_stack([
            1 - probabilities,
            probabilities
        ])

    def predict(self, X):

        probabilities = self.predict_proba(X)[:, 1]

        return (probabilities >= 0.5).astype(int)
