"""Autoencoder detector. Trained with JAX/optax (scripts/train_ae_mlp.py, scripts/ae_sweep.py);
the trained weights are scored in numpy so the same detector loads in both envs."""
from .ae_jax_np import MLPAEDetector  # noqa: F401
