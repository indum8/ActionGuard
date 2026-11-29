"""Numpy-only MLPAEDetector: the same detector with no jax dependency (used by the navsim-env scripts;
decisions identical to autoencoder.py)."""
import numpy as np


class MLPAEDetector:
    """Deeper nominal-only autoencoder (ReLU MLP, e.g. 27-64-6-64-27), chosen by the DEV sweep
    (scripts/07_ae_sweep.py). Trained by scripts/08_train_autoencoder.py. Inference is pure numpy, so it
    loads in any env (no jax needed)."""
    def __init__(self, layers, mu, sd, threshold):
        self.layers, self.mu, self.sd, self.threshold = layers, mu, sd, float(threshold)

    def score(self, X):
        A = (np.asarray(X, np.float32) - self.mu) / self.sd
        h = A
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return np.mean((A - h) ** 2, axis=1)

    def is_attack(self, X): return self.score(X) >= self.threshold

    def save(self, path):
        d = {f"W{i}": np.asarray(W) for i, (W, _) in enumerate(self.layers)}
        d.update({f"b{i}": np.asarray(b) for i, (_, b) in enumerate(self.layers)})
        np.savez(path, n_layers=len(self.layers), mu=self.mu, sd=self.sd, threshold=self.threshold, **d)

    @classmethod
    def load(cls, path):
        d = np.load(path); n = int(d["n_layers"])
        return cls([(d[f"W{i}"], d[f"b{i}"]) for i in range(n)], d["mu"], d["sd"], float(d["threshold"]))
