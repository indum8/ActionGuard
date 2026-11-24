"""Train the JAX autoencoder on the nominal matrix; report reconstruction error; save."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.ae_jax import JaxAEDetector

X = np.load("results/ae_train_27.npy")
print("training on", X.shape)
det = JaxAEDetector(n_in=X.shape[1], bottleneck=6, steps=4000, lr=1e-2).fit(X, q=99.0)
err = det.score(X)
print(f"\nnominal reconstruction error: median={np.median(err):.4f} "
      f"p95={np.percentile(err,95):.4f} p99={np.percentile(err,99):.4f} max={err.max():.4f}")
print(f"threshold (99th pct of nominal) = {det.threshold:.4f}")
det.save("results/ae_model.npz")
print("saved results/ae_model.npz")
