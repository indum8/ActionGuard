"""ActionGuard feature layer (pure numpy). Trajectory standardized to first 10 points
(the 5 s plan PDM scores).
  traj_to_vector(traj)   -> 27-dim per-step motion (AUTOENCODER input)
  traj_to_vectors(trajs) -> the same, batched
"""
import numpy as np

def traj_to_vector(traj):
    t = np.asarray(traj, dtype=np.float64)[:10]   # first 10 points
    d_pos  = np.diff(t[:, :2], axis=0)            # (9,2)
    d_head = np.diff(np.unwrap(t[:, 2]))          # (9,)
    return np.concatenate([d_pos.ravel(), d_head])   # (27,)

def traj_to_vectors(trajs):
    """Batched traj_to_vector: (B, >=10, 3) -> (B, 27). Same values and order as traj_to_vector per row."""
    t = np.asarray(trajs, dtype=np.float64)[:, :10]
    d_pos  = np.diff(t[:, :, :2], axis=1).reshape(len(t), 18)
    d_head = np.diff(np.unwrap(t[:, :, 2], axis=1), axis=1)
    return np.concatenate([d_pos, d_head], axis=1)
