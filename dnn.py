"""
Basic Deep Neural Network (DNN) implemented from scratch with NumPy.

Architecture
------------
- Fully-connected (dense) layers with configurable sizes
- Activation functions: ReLU (hidden) / Sigmoid or Softmax (output)
- Loss functions: Binary Cross-Entropy and Categorical Cross-Entropy
- Optimizer: Mini-batch Stochastic Gradient Descent (SGD) with optional momentum
- Weight initialization: He initialization (ReLU) / Xavier initialization (Sigmoid/Softmax)

Usage
-----
    from dnn import DNN

    # Binary classification example
    model = DNN(layer_sizes=[2, 8, 4, 1], activations=["relu", "relu", "sigmoid"])
    model.train(X_train, y_train, epochs=1000, lr=0.01, batch_size=32)
    y_pred = model.predict(X_test)

    # Multi-class classification example
    model = DNN(layer_sizes=[4, 16, 8, 3], activations=["relu", "relu", "softmax"])
    model.train(X_train, y_train, epochs=500, lr=0.005, batch_size=64)
    y_pred = model.predict(X_test)
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional


# ---------------------------------------------------------------------------
# Activation functions and their derivatives
# ---------------------------------------------------------------------------

def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0, z)


def relu_grad(z: np.ndarray) -> np.ndarray:
    return (z > 0).astype(float)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_grad(z: np.ndarray) -> np.ndarray:
    s = sigmoid(z)
    return s * (1 - s)


def softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=0, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=0, keepdims=True)


_ACTIVATIONS = {
    "relu": (relu, relu_grad),
    "sigmoid": (sigmoid, sigmoid_grad),
    "softmax": (softmax, None),
}


# ---------------------------------------------------------------------------
# Weight initialization
# ---------------------------------------------------------------------------

def _init_weights(fan_in: int, fan_out: int, activation: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (W, b) with He or Xavier initialization."""
    if activation == "relu":
        scale = np.sqrt(2.0 / fan_in)
    else:
        scale = np.sqrt(2.0 / (fan_in + fan_out))
    W = np.random.randn(fan_out, fan_in) * scale
    b = np.zeros((fan_out, 1))
    return W, b


# ---------------------------------------------------------------------------
# DNN class
# ---------------------------------------------------------------------------

class DNN:
    """Fully-connected Deep Neural Network.

    Parameters
    ----------
    layer_sizes : list[int]
        Neuron counts for each layer including input and output.
        Example: [784, 256, 128, 10]
    activations : list[str]
        Activation for each layer after the input (length = len(layer_sizes) - 1).
        Supported: "relu", "sigmoid", "softmax".
    seed : int, optional
        Random seed for reproducibility.
    """

    def __init__(
        self,
        layer_sizes: List[int],
        activations: List[str],
        seed: Optional[int] = 42,
    ) -> None:
        assert len(activations) == len(layer_sizes) - 1, (
            "len(activations) must equal len(layer_sizes) - 1"
        )
        for act in activations:
            assert act in _ACTIVATIONS, f"Unsupported activation: {act!r}"

        self.layer_sizes = layer_sizes
        self.activations = activations
        self.n_layers = len(layer_sizes) - 1

        if seed is not None:
            np.random.seed(seed)

        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for i in range(self.n_layers):
            W, b = _init_weights(layer_sizes[i], layer_sizes[i + 1], activations[i])
            self.W.append(W)
            self.b.append(b)

        self.vW: List[np.ndarray] = [np.zeros_like(w) for w in self.W]
        self.vb: List[np.ndarray] = [np.zeros_like(bi) for bi in self.b]

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def _forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Run the forward pass.

        Parameters
        ----------
        X : shape (n_features, n_samples)

        Returns
        -------
        Zs : pre-activation values per layer
        As : post-activation values per layer; As[0] = X
        """
        As = [X]
        Zs = []
        A = X
        for i in range(self.n_layers):
            Z = self.W[i] @ A + self.b[i]
            Zs.append(Z)
            act_fn, _ = _ACTIVATIONS[self.activations[i]]
            A = act_fn(Z)
            As.append(A)
        return Zs, As

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return raw network output (probabilities).

        Parameters
        ----------
        X : shape (n_features, n_samples) or (n_features,) for a single sample
        """
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        _, As = self._forward(X)
        return As[-1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels.

        - Binary output (size 1): threshold 0.5, returns 0/1 array shape (n_samples,)
        - Multi-class output (size > 1): argmax, returns int array shape (n_samples,)
        """
        proba = self.predict_proba(X)
        if proba.shape[0] == 1:
            return (proba.squeeze() >= 0.5).astype(int)
        return np.argmax(proba, axis=0)

    # ------------------------------------------------------------------
    # Loss functions
    # ------------------------------------------------------------------

    @staticmethod
    def _binary_cross_entropy(A_out: np.ndarray, Y: np.ndarray) -> float:
        eps = 1e-12
        return float(-np.mean(Y * np.log(A_out + eps) + (1 - Y) * np.log(1 - A_out + eps)))

    @staticmethod
    def _categorical_cross_entropy(A_out: np.ndarray, Y: np.ndarray) -> float:
        eps = 1e-12
        return float(-np.mean(np.sum(Y * np.log(A_out + eps), axis=0)))

    def _loss(self, A_out: np.ndarray, Y: np.ndarray) -> float:
        if self.activations[-1] == "softmax":
            return self._categorical_cross_entropy(A_out, Y)
        return self._binary_cross_entropy(A_out, Y)

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def _backward(
        self, Zs: List[np.ndarray], As: List[np.ndarray], Y: np.ndarray
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Backpropagation.

        Returns
        -------
        dWs, dbs : gradient lists aligned with self.W / self.b
        """
        m = Y.shape[1]
        dWs: List[Optional[np.ndarray]] = [None] * self.n_layers
        dbs: List[Optional[np.ndarray]] = [None] * self.n_layers

        # Output gradient: for sigmoid+BCE and softmax+CCE simplifies to (A - Y)
        dA = As[-1] - Y

        for i in reversed(range(self.n_layers)):
            _, act_grad = _ACTIVATIONS[self.activations[i]]
            if i == self.n_layers - 1 and self.activations[i] in ("sigmoid", "softmax"):
                dZ = dA
            else:
                dZ = dA * act_grad(Zs[i])

            dWs[i] = (dZ @ As[i].T) / m
            dbs[i] = np.mean(dZ, axis=1, keepdims=True)
            dA = self.W[i].T @ dZ

        return dWs, dbs

    # ------------------------------------------------------------------
    # Parameter update — SGD with momentum
    # ------------------------------------------------------------------

    def _update(
        self,
        dWs: List[np.ndarray],
        dbs: List[np.ndarray],
        lr: float,
        momentum: float,
    ) -> None:
        for i in range(self.n_layers):
            self.vW[i] = momentum * self.vW[i] - lr * dWs[i]
            self.vb[i] = momentum * self.vb[i] - lr * dbs[i]
            self.W[i] += self.vW[i]
            self.b[i] += self.vb[i]

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        epochs: int = 1000,
        lr: float = 0.01,
        batch_size: int = 32,
        momentum: float = 0.9,
        verbose: bool = True,
        print_every: int = 100,
    ) -> List[float]:
        """Train the network with mini-batch SGD.

        Parameters
        ----------
        X : shape (n_features, n_samples)
        Y : shape (n_outputs, n_samples)
            One-hot encoded for multi-class; binary 0/1 labels for binary.
        epochs : int
        lr : float
            Learning rate.
        batch_size : int
            Mini-batch size; use -1 for full-batch gradient descent.
        momentum : float
            Momentum coefficient (0 disables momentum).
        verbose : bool
        print_every : int
            Print loss every this many epochs (when verbose=True).

        Returns
        -------
        loss_history : list[float]
            Full-batch loss recorded after each epoch.
        """
        m = X.shape[1]
        loss_history: List[float] = []

        for epoch in range(1, epochs + 1):
            perm = np.random.permutation(m)
            X_shuf = X[:, perm]
            Y_shuf = Y[:, perm]

            batch_sz = m if batch_size <= 0 else batch_size
            for start in range(0, m, batch_sz):
                end = min(start + batch_sz, m)
                X_batch = X_shuf[:, start:end]
                Y_batch = Y_shuf[:, start:end]

                Zs, As = self._forward(X_batch)
                dWs, dbs = self._backward(Zs, As, Y_batch)
                self._update(dWs, dbs, lr, momentum)

            _, As_full = self._forward(X)
            loss = self._loss(As_full[-1], Y)
            loss_history.append(loss)

            if verbose and epoch % print_every == 0:
                print(f"Epoch {epoch:5d}/{epochs} — loss: {loss:.6f}")

        return loss_history

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def accuracy(self, X: np.ndarray, Y: np.ndarray) -> float:
        """Classification accuracy.

        Parameters
        ----------
        X : shape (n_features, n_samples)
        Y : one-hot (n_classes, n_samples) or binary (1, n_samples)
        """
        preds = self.predict(X)
        labels = Y.squeeze().astype(int) if Y.shape[0] == 1 else np.argmax(Y, axis=0)
        return float(np.mean(preds == labels))

    def __repr__(self) -> str:
        layers = " -> ".join(
            f"{self.layer_sizes[i + 1]}({self.activations[i]})"
            for i in range(self.n_layers)
        )
        return f"DNN(input={self.layer_sizes[0]} -> {layers})"


# ---------------------------------------------------------------------------
# Demo / smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # ---- XOR binary classification ----
    print("=== XOR Binary Classification ===")
    X_xor = np.array([[0, 0, 1, 1],
                       [0, 1, 0, 1]], dtype=float)
    Y_xor = np.array([[0, 1, 1, 0]], dtype=float)

    model_xor = DNN(layer_sizes=[2, 8, 1], activations=["relu", "sigmoid"], seed=0)
    print(model_xor)
    model_xor.train(X_xor, Y_xor, epochs=2000, lr=0.05,
                    batch_size=-1, momentum=0.9, verbose=True, print_every=500)
    print(f"Predictions : {model_xor.predict(X_xor)}")
    print(f"Accuracy    : {model_xor.accuracy(X_xor, Y_xor) * 100:.1f}%\n")

    # ---- Synthetic 3-class classification ----
    print("=== Synthetic Multi-class Classification (3 classes) ===")
    np.random.seed(1)
    n_per_class, n_classes = 100, 3
    centers = [(0.0, 0.0), (3.0, 0.0), (1.5, 2.6)]
    Xs, Ys = [], []
    for c, (cx, cy) in enumerate(centers):
        Xc = np.random.randn(2, n_per_class) * 0.5 + np.array([[cx], [cy]])
        Yc = np.zeros((n_classes, n_per_class))
        Yc[c] = 1
        Xs.append(Xc)
        Ys.append(Yc)
    X_mc = np.concatenate(Xs, axis=1)
    Y_mc = np.concatenate(Ys, axis=1)

    perm = np.random.permutation(X_mc.shape[1])
    X_mc, Y_mc = X_mc[:, perm], Y_mc[:, perm]
    split = int(0.8 * X_mc.shape[1])
    X_tr, X_te = X_mc[:, :split], X_mc[:, split:]
    Y_tr, Y_te = Y_mc[:, :split], Y_mc[:, split:]

    model_mc = DNN(layer_sizes=[2, 16, 8, 3], activations=["relu", "relu", "softmax"], seed=42)
    print(model_mc)
    model_mc.train(X_tr, Y_tr, epochs=500, lr=0.01,
                   batch_size=32, momentum=0.9, verbose=True, print_every=100)
    print(f"Train accuracy: {model_mc.accuracy(X_tr, Y_tr) * 100:.1f}%")
    print(f"Test  accuracy: {model_mc.accuracy(X_te, Y_te) * 100:.1f}%")
