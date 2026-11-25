"""Implementación propia desde cero de Random Forest Regression en Python/NumPy.

No emplea librerías externas de Machine Learning (sin scikit-learn).
Construye árboles de regresión CART exactos por reducción de varianza (MSE)
mediante sumas acumuladas vectorizadas y aplica la regla experimental del
70% de pruebas ejecutadas para entrenamiento y 30% para validación interna.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class _TreeNode:
    is_leaf: bool
    value: float
    feature_idx: int = -1
    threshold: float = 0.0
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None


@dataclass
class SurrogateFitMetrics:
    n_total: int
    n_train: int
    n_val: int
    train_rmse: float
    val_rmse: float
    val_mae: float
    val_r2: float


class DecisionTreeRegressorScratch:
    """Árbol de decisión de regresión CART implementado desde cero en NumPy."""

    def __init__(
        self,
        max_depth: int = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Optional[int] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = max(2, min_samples_split)
        self.min_samples_leaf = max(1, min_samples_leaf)
        self.max_features = max_features
        self.root: Optional[_TreeNode] = None

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> "DecisionTreeRegressorScratch":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        self.root = self._build_tree(X_arr, y_arr, depth=0, rng=rng)
        return self

    def _build_tree(
        self,
        X: np.ndarray,
        y: np.ndarray,
        depth: int,
        rng: np.random.Generator,
    ) -> _TreeNode:
        n_samples, n_features = X.shape
        mean_val = float(np.mean(y)) if n_samples > 0 else 0.0

        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or n_samples < 2 * self.min_samples_leaf
            or float(np.var(y)) <= 1.0e-12
        ):
            return _TreeNode(is_leaf=True, value=mean_val)

        m_feats = self.max_features or n_features
        m_feats = max(1, min(n_features, m_feats))
        feat_indices = rng.choice(n_features, size=m_feats, replace=False)

        best_feat = -1
        best_thresh = 0.0
        best_score = -np.inf

        tot_sum = float(np.sum(y))

        for f_idx in feat_indices:
            col = X[:, f_idx]
            order = np.argsort(col, kind="mergesort")
            xs = col[order]
            ys = y[order]

            # Posiciones válidas donde cambia el valor del atributo y se respeta min_samples_leaf
            diff_mask = xs[:-1] < (xs[1:] - 1.0e-12)
            if not np.any(diff_mask):
                continue

            valid_idx = np.flatnonzero(diff_mask)
            if self.min_samples_leaf > 1:
                valid_idx = valid_idx[
                    (valid_idx + 1 >= self.min_samples_leaf)
                    & (n_samples - (valid_idx + 1) >= self.min_samples_leaf)
                ]
            if valid_idx.size == 0:
                continue

            cum_y = np.cumsum(ys)
            sum_left = cum_y[valid_idx]
            n_left = (valid_idx + 1).astype(float)
            sum_right = tot_sum - sum_left
            n_right = float(n_samples) - n_left

            # Maximizar S_L^2 / n_L + S_R^2 / n_R equivale exactamente a minimizar MSE ponderado
            gains = (sum_left ** 2) / n_left + (sum_right ** 2) / n_right
            loc_best = int(np.argmax(gains))
            if gains[loc_best] > best_score:
                best_score = float(gains[loc_best])
                k_split = int(valid_idx[loc_best])
                best_feat = int(f_idx)
                best_thresh = 0.5 * float(xs[k_split] + xs[k_split + 1])

        # Ganancia nula respecto al nodo padre: retornar hoja
        parent_baseline = (tot_sum ** 2) / float(n_samples)
        if best_feat < 0 or best_score <= parent_baseline + 1.0e-12:
            return _TreeNode(is_leaf=True, value=mean_val)

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        if not np.any(left_mask) or not np.any(right_mask):
            return _TreeNode(is_leaf=True, value=mean_val)

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1, rng)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1, rng)

        return _TreeNode(
            is_leaf=False,
            value=mean_val,
            feature_idx=best_feat,
            threshold=best_thresh,
            left=left_child,
            right=right_child,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("El árbol debe entrenarse antes de llamar a predict().")
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        out = np.empty(X_arr.shape[0], dtype=float)
        indices = np.arange(X_arr.shape[0])
        self._predict_node(self.root, X_arr, indices, out)
        return out

    def _predict_node(
        self,
        node: _TreeNode,
        X: np.ndarray,
        indices: np.ndarray,
        out: np.ndarray,
    ) -> None:
        if indices.size == 0:
            return
        if node.is_leaf or node.left is None or node.right is None:
            out[indices] = node.value
            return
        mask_left = X[indices, node.feature_idx] <= node.threshold
        self._predict_node(node.left, X, indices[mask_left], out)
        self._predict_node(node.right, X, indices[~mask_left], out)


class RandomForestRegressorScratch:
    """Ensamble Random Forest Regression propio con regla de entrenamiento al 70%."""

    def __init__(
        self,
        n_estimators: int = 60,
        max_depth: int = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features_ratio: float = 0.75,
        train_fraction: float = 0.70,
    ) -> None:
        self.n_estimators = max(5, int(n_estimators))
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features_ratio = float(np.clip(max_features_ratio, 0.2, 1.0))
        self.train_fraction = float(np.clip(train_fraction, 0.5, 0.95))
        self.trees: list[DecisionTreeRegressorScratch] = []
        self.last_metrics: Optional[SurrogateFitMetrics] = None

    def fit_with_validation_split(
        self,
        X_all: np.ndarray,
        y_all: np.ndarray,
        rng: np.random.Generator,
    ) -> SurrogateFitMetrics:
        """Entrena usando siempre el 70% de las pruebas ejecutadas y valida en el 30%."""
        X_arr = np.atleast_2d(np.asarray(X_all, dtype=float))
        y_arr = np.asarray(y_all, dtype=float).ravel()
        n_total = X_arr.shape[0]
        if n_total < 2:
            raise ValueError("Se requieren al menos 2 observaciones válidas para entrenar el surrogate.")

        n_train = int(round(self.train_fraction * n_total))
        n_train = max(2, min(n_total - 1, n_train))
        n_val = n_total - n_train

        perm = rng.permutation(n_total)
        train_idx = perm[:n_train]
        val_idx = perm[n_train:]

        X_train, y_train = X_arr[train_idx], y_arr[train_idx]
        X_val, y_val = X_arr[val_idx], y_arr[val_idx]

        self._fit_forest(X_train, y_train, rng)

        pred_train = self.predict(X_train)
        pred_val = self.predict(X_val)

        train_rmse = float(np.sqrt(np.mean((y_train - pred_train) ** 2)))
        val_rmse = float(np.sqrt(np.mean((y_val - pred_val) ** 2)))
        val_mae = float(np.mean(np.abs(y_val - pred_val)))

        ss_tot = float(np.sum((y_val - np.mean(y_val)) ** 2))
        ss_res = float(np.sum((y_val - pred_val) ** 2))
        val_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1.0e-12 else 0.0

        metrics = SurrogateFitMetrics(
            n_total=n_total,
            n_train=n_train,
            n_val=n_val,
            train_rmse=train_rmse,
            val_rmse=val_rmse,
            val_mae=val_mae,
            val_r2=val_r2,
        )
        self.last_metrics = metrics
        return metrics

    def fit_all(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator):
        """Ajuste con todas las respuestas conocidas; evaluar error prospectivamente."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2 or len(X) != len(y) or len(y) < 2:
            raise ValueError("Se requieren al menos dos pares X/y.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Datos no finitos.")
        self._fit_forest(X, y, rng)
        self.last_metrics = None  # No confundir error de ajuste con validación.
        self.n_training_samples_ = len(y)
        return self

    def _fit_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        n_train, n_features = X_train.shape
        max_feats = max(1, int(round(self.max_features_ratio * n_features)))
        self.trees = []

        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n_train, size=n_train)
            tree = DecisionTreeRegressorScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feats,
            )
            tree.fit(X_train[boot_idx], y_train[boot_idx], rng)
            self.trees.append(tree)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.trees:
            raise RuntimeError("El bosque aleatorio no ha sido entrenado.")
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        preds = np.column_stack([t.predict(X_arr) for t in self.trees])
        return np.mean(preds, axis=1)

    def predict_with_std(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.trees:
            raise RuntimeError("El bosque aleatorio no ha sido entrenado.")
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        preds = np.column_stack([t.predict(X_arr) for t in self.trees])
        return np.mean(preds, axis=1), np.std(preds, axis=1)
