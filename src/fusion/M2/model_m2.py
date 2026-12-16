"""Modèles candidats pour le benchmark M2."""

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

try:
    import torch
except Exception:
    torch = None


class DropoutMLPClassifier(ClassifierMixin, BaseEstimator):
    """Petit MLP PyTorch avec dropout et arrêt anticipé."""

    def __init__(
        self,
        hidden_sizes=(64, 32),
        dropout=0.30,
        learning_rate=0.001,
        weight_decay=0.01,
        batch_size=64,
        max_epochs=120,
        patience=15,
        validation_fraction=0.15,
        random_state=42,
        n_threads=1,
    ):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.n_threads = n_threads

    def fit(self, X, y):
        if torch is None:
            raise ImportError("PyTorch n'est pas installé.")

        from sklearn.model_selection import train_test_split

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        if X.ndim != 2:
            raise ValueError("X doit être une matrice à deux dimensions.")
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("Le MLP attend les classes 0=contrôle et 1=TSA.")

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]

        torch.manual_seed(int(self.random_state))
        torch.set_num_threads(int(self.n_threads))

        indices = np.arange(len(y))
        train_idx, val_idx = train_test_split(
            indices,
            test_size=self.validation_fraction,
            random_state=self.random_state,
            stratify=y,
        )

        X_train = torch.from_numpy(X[train_idx])
        y_train = torch.from_numpy(y[train_idx])
        X_val = torch.from_numpy(X[val_idx])
        y_val = torch.from_numpy(y[val_idx])

        layers = []
        input_size = X.shape[1]
        for hidden_size in self.hidden_sizes:
            layers.extend(
                [
                    torch.nn.Linear(input_size, hidden_size),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(self.dropout),
                ]
            )
            input_size = hidden_size
        layers.append(torch.nn.Linear(input_size, 2))
        self.model_ = torch.nn.Sequential(*layers)

        counts = np.bincount(y[train_idx], minlength=2)
        class_weights = len(train_idx) / (2.0 * np.maximum(counts, 1))
        class_weights = torch.tensor(class_weights, dtype=torch.float32)

        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        generator = torch.Generator()
        generator.manual_seed(int(self.random_state))
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )

        best_loss = float("inf")
        best_state = None
        best_epoch = 0
        stale_epochs = 0

        for epoch in range(1, self.max_epochs + 1):
            self.model_.train()
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                logits = self.model_(batch_X)
                loss = loss_fn(logits, batch_y)
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_logits = self.model_(X_val)
                val_loss = float(loss_fn(val_logits, y_val).item())

            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_state = {
                    name: value.detach().clone()
                    for name, value in self.model_.state_dict().items()
                }
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1

            if stale_epochs >= self.patience:
                break

        if best_state is not None:
            self.model_.load_state_dict(best_state)

        self.best_epoch_ = best_epoch
        return self

    def predict_proba(self, X):
        if torch is None or not hasattr(self, "model_"):
            raise RuntimeError("Le MLP doit être entraîné avant predict_proba().")

        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(X))
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        return probabilities

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]


def build_m2_models():
    """Retourne les modèles disponibles. Les dépendances facultatives sont ignorées."""

    models = {
        "LogisticRegression": LogisticRegression(
            C=0.1,
            solver="lbfgs",
            max_iter=5000,
            class_weight="balanced",
            random_state=42,
        ),
        "SVM_RBF": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
        "SVM_linear": SVC(
            kernel="linear",
            C=0.1,
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            max_depth=6,
            min_samples_leaf=4,
            max_features=0.3,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=4,
            max_features=0.3,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
        "MLP_no_dropout": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.05,
            batch_size=64,
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42,
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=2,
            learning_rate=0.03,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=10.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
    except Exception as exc:
        print(f"[M2] XGBoost ignoré : {exc}")

    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=-1,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=10.0,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
            verbosity=-1,
        )
    except Exception as exc:
        print(f"[M2] LightGBM ignoré : {exc}")

    if torch is not None:
        models["MLP_dropout"] = DropoutMLPClassifier(
            hidden_sizes=(64, 32),
            dropout=0.30,
            learning_rate=0.001,
            weight_decay=0.01,
            batch_size=64,
            max_epochs=120,
            patience=15,
            validation_fraction=0.15,
            random_state=42,
            n_threads=1,
        )
    else:
        print("[M2] MLP_dropout ignoré : installe PyTorch pour l'ajouter.")

    return models