"""CNN and non-CNN models used in Task 7."""

import numpy as np
import torch
from torch import nn


class CharacterCNN(nn.Module):
    def __init__(self, n_classes: int = 7) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(96 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def hog_descriptor(image: np.ndarray, cells: int = 4, bins: int = 9) -> np.ndarray:
    """Compute a compact unsigned-gradient HOG descriptor without skimage."""
    image = image.astype(np.float32) / 255.0
    gy, gx = np.gradient(image)
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    h, w = image.shape
    cell_h, cell_w = h // cells, w // cells
    descriptor = []
    bin_pos = angle * bins / np.pi
    lower = np.floor(bin_pos).astype(int) % bins
    upper = (lower + 1) % bins
    frac = bin_pos - np.floor(bin_pos)
    for cy in range(cells):
        for cx in range(cells):
            sy = slice(cy * cell_h, (cy + 1) * cell_h)
            sx = slice(cx * cell_w, (cx + 1) * cell_w)
            hist = np.zeros(bins, dtype=np.float32)
            np.add.at(hist, lower[sy, sx].ravel(), (magnitude[sy, sx] * (1 - frac[sy, sx])).ravel())
            np.add.at(hist, upper[sy, sx].ravel(), (magnitude[sy, sx] * frac[sy, sx]).ravel())
            descriptor.append(hist)
    vector = np.concatenate(descriptor)
    return vector / (np.linalg.norm(vector) + 1e-8)


def feature_scale(x: np.ndarray) -> np.ndarray:
    # Constant features (e.g. always-white border pixels) keep unit scale so an
    # unseen value cannot be amplified by 1/epsilon.
    scale = x.std(axis=0)
    return np.where(scale > 1e-6, scale, 1.0).astype(x.dtype)


def rbf_kernel(a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
    sq = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1)[None, :] - 2.0 * a @ b.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


def smo_binary(kernel: np.ndarray, y: np.ndarray, c: float, tol: float = 1e-3, max_iter: int = 200000):
    """Soft-margin SVM dual solved by SMO with second-order working-set selection.

    Solves  min 0.5 a'Qa - 1'a  s.t.  0 <= a <= C,  y'a = 0,  Q_ij = y_i y_j K_ij
    (Fan, Chen and Lin, JMLR 2005).  Returns (alpha, b, iterations) for the
    decision function f(x) = sum_i alpha_i y_i K(x_i, x) + b.
    """
    n = len(y)
    alpha = np.zeros(n)
    grad = -np.ones(n)
    diag = np.diag(kernel).copy()
    pos = y > 0
    for iteration in range(1, max_iter + 1):
        up = (pos & (alpha < c)) | (~pos & (alpha > 0))
        low = (~pos & (alpha < c)) | (pos & (alpha > 0))
        score = -y * grad
        i = int(np.argmax(np.where(up, score, -np.inf)))
        m = score[i]
        big_m = np.min(np.where(low, score, np.inf))
        if m - big_m < tol:
            break
        b_it = m - score
        a_it = np.maximum(diag[i] + diag - 2.0 * kernel[i], 1e-12)
        candidate = low & (score < m)
        j = int(np.argmin(np.where(candidate, -(b_it * b_it) / a_it, np.inf)))
        # Move along d_i = y_i t, d_j = -y_j t, which keeps y'a = 0.
        t = b_it[j] / a_it[j]
        t = min(t, c - alpha[i] if y[i] > 0 else alpha[i])
        t = min(t, alpha[j] if y[j] > 0 else c - alpha[j])
        alpha[i] += y[i] * t
        alpha[j] -= y[j] * t
        grad += y * t * (kernel[:, i] - kernel[:, j])
    score = -y * grad
    free = (alpha > 1e-8) & (alpha < c - 1e-8)
    bias = float(score[free].mean()) if free.any() else float((m + big_m) / 2)
    return alpha, bias, iteration


class OneVsRestSVM:
    """K binary RBF-kernel SVMs, class k against the rest (lecture slide 287)."""

    def __init__(self, c: float = 10.0, gamma: float = None, kernel: str = "rbf") -> None:
        self.c = float(c)
        self.gamma = gamma
        self.kernel = kernel
        self.mean_ = None
        self.scale_ = None

    def _kernel(self, a, b):
        return rbf_kernel(a, b, self.gamma_) if self.kernel == "rbf" else a @ b.T

    def fit(self, x: np.ndarray, y: np.ndarray, n_classes: int) -> "OneVsRestSVM":
        self.mean_ = x.mean(axis=0)
        self.scale_ = feature_scale(x)
        features = (x - self.mean_) / self.scale_
        # "scale" heuristic: unit-variance features give E||a-b||^2 = 2d.
        self.gamma_ = float(self.gamma) if self.gamma else 1.0 / features.shape[1]
        kernel = self._kernel(features, features)
        self.coef_, self.bias_, self.iterations_ = [], [], []
        support = np.zeros(len(features), dtype=bool)
        for k in range(n_classes):
            target = np.where(y == k, 1.0, -1.0)
            alpha, bias, iterations = smo_binary(kernel, target, self.c)
            self.coef_.append(alpha * target)
            self.bias_.append(bias)
            self.iterations_.append(iterations)
            support |= alpha > 1e-8
        # Only support vectors are needed at test time.
        self.support_vectors_ = features[support]
        self.coef_ = np.stack(self.coef_, axis=1)[support]
        self.bias_ = np.asarray(self.bias_)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return self._kernel((x - self.mean_) / self.scale_, self.support_vectors_) @ self.coef_ + self.bias_

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.decision_function(x).argmax(axis=1)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLPClassifier:
    """One-hidden-layer perceptron (ReLU, soft-max output) in NumPy.

    Trained by mini-batch backpropagation of the cross-entropy loss with the
    Adam update rule; the gradients are derived by hand (see backward()).
    """

    def __init__(self, hidden: int = 128, epochs: int = 60, learning_rate: float = 1e-3, batch_size: int = 128,
                 weight_decay: float = 1e-4, seed: int = 0) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.seed = seed

    def forward(self, x: np.ndarray):
        w1, b1, w2, b2 = self.params_
        z1 = x @ w1 + b1
        h = np.maximum(z1, 0.0)
        return z1, h, softmax(h @ w2 + b2)

    def backward(self, x, onehot, z1, h, p):
        """Gradients of the mean cross-entropy loss with respect to (w1, b1, w2, b2)."""
        _, _, w2, _ = self.params_
        dz2 = (p - onehot) / len(x)        # d loss / d output logits (soft-max + cross-entropy)
        dh = dz2 @ w2.T                    # back through the output layer
        dz1 = dh * (z1 > 0)                # back through the ReLU
        return [x.T @ dz1, dz1.sum(axis=0), h.T @ dz2, dz2.sum(axis=0)]

    def fit(self, x: np.ndarray, y: np.ndarray, n_classes: int) -> "MLPClassifier":
        rng = np.random.default_rng(self.seed)
        self.mean_ = x.mean(axis=0)
        self.scale_ = feature_scale(x)
        features = ((x - self.mean_) / self.scale_).astype(np.float32)
        onehot = np.eye(n_classes, dtype=np.float32)[y]
        d = features.shape[1]
        # Uniform initialisation with bound 1/sqrt(fan_in), as for a standard linear layer.
        b_in, b_hid = 1.0 / np.sqrt(d), 1.0 / np.sqrt(self.hidden)
        self.params_ = [rng.uniform(-b_in, b_in, (d, self.hidden)), rng.uniform(-b_in, b_in, self.hidden),
                        rng.uniform(-b_hid, b_hid, (self.hidden, n_classes)), rng.uniform(-b_hid, b_hid, n_classes)]
        self.params_ = [p.astype(np.float32) for p in self.params_]
        # Adam moments.
        m = [np.zeros_like(p) for p in self.params_]
        v = [np.zeros_like(p) for p in self.params_]
        beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
        for _ in range(self.epochs):
            order = rng.permutation(len(features))
            for start in range(0, len(order), self.batch_size):
                index = order[start : start + self.batch_size]
                batch = features[index]
                grads = self.backward(batch, onehot[index], *self.forward(batch))
                step += 1
                for k, (param, grad) in enumerate(zip(self.params_, grads)):
                    grad = grad + self.weight_decay * param        # L2 weight decay
                    m[k] = beta1 * m[k] + (1 - beta1) * grad
                    v[k] = beta2 * v[k] + (1 - beta2) * grad * grad
                    m_hat = m[k] / (1 - beta1 ** step)
                    v_hat = v[k] / (1 - beta2 ** step)
                    param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return self.forward(((x - self.mean_) / self.scale_).astype(np.float32))[2]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.decision_function(x).argmax(axis=1)


class SOMClassifier:
    """Self-organizing map with neurons labelled by majority vote of the training data.

    Batch SOM: each epoch every input is assigned to its best-matching unit,
    then every neuron moves to the neighbourhood-weighted mean of the inputs.
    The neighbourhood width shrinks exponentially (competition, cooperation,
    adaptation as in the lecture slides).
    """

    def __init__(self, rows: int = 20, cols: int = 20, epochs: int = 30, sigma_end: float = 0.5, seed: int = 0) -> None:
        self.rows = rows
        self.cols = cols
        self.epochs = epochs
        self.sigma_end = sigma_end
        self.seed = seed

    def _bmu(self, features):
        sq = (features * features).sum(axis=1)[:, None] + (self.weights_ * self.weights_).sum(axis=1)[None, :] - 2.0 * features @ self.weights_.T
        return sq.argmin(axis=1)

    def fit(self, x: np.ndarray, y: np.ndarray, n_classes: int) -> "SOMClassifier":
        rng = np.random.default_rng(self.seed)
        self.mean_ = x.mean(axis=0)
        self.scale_ = feature_scale(x)
        features = (x - self.mean_) / self.scale_
        grid = np.stack(np.meshgrid(np.arange(self.rows), np.arange(self.cols), indexing="ij"), axis=-1).reshape(-1, 2)
        grid_sq = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(axis=-1)
        self.weights_ = features[rng.choice(len(features), len(grid), replace=False)].copy()
        sigma_start = max(self.rows, self.cols) / 2.0
        for epoch in range(self.epochs):
            sigma = sigma_start * (self.sigma_end / sigma_start) ** (epoch / max(1, self.epochs - 1))
            neighbourhood = np.exp(-grid_sq / (2.0 * sigma * sigma))
            h = neighbourhood[self._bmu(features)]
            self.weights_ = (h.T @ features) / (h.sum(axis=0)[:, None] + 1e-12)
        votes = np.zeros((len(grid), n_classes))
        np.add.at(votes, (self._bmu(features), y), 1)
        labelled = votes.sum(axis=1) > 0
        # Neurons that won no training sample are dropped from classification.
        self.weights_ = self.weights_[labelled]
        self.labels_ = votes[labelled].argmax(axis=1)
        self.purity_ = float(votes[labelled].max(axis=1).sum() / votes.sum())
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.labels_[self._bmu((x - self.mean_) / self.scale_)]


