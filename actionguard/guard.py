"""ActionGuard feature layer (pure numpy). Trajectory standardized to first 10 points
(the 5 s plan PDM scores). Two views:
  features(traj)       -> 6 scalar physical signals  (KINEMATIC + SMOOTHNESS rules)
  traj_to_vector(traj) -> 27-dim per-step motion     (AUTOENCODER input)
"""
import numpy as np
DT = 0.5
FEATURE_NAMES = ["max_speed", "mean_speed", "max_abs_accel",
                 "max_abs_jerk", "max_abs_turn", "max_step_jump"]

def _kinematics(traj):
    p    = np.asarray(traj)[:10, :2]          # first 10 points = 5 s plan
    step = np.diff(p, axis=0)
    jump = np.linalg.norm(step, axis=1)
    speed = jump / DT
    accel = np.diff(speed) / DT
    jerk  = np.diff(accel) / DT
    ang   = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    turn  = np.diff(ang) / DT
    return speed, accel, jerk, turn, jump

def features(traj):
    speed, accel, jerk, turn, jump = _kinematics(traj)
    return np.array([
        speed.max(), speed.mean(),
        np.abs(accel).max() if len(accel) else 0.0,
        np.abs(jerk).max()  if len(jerk)  else 0.0,
        np.abs(turn).max()  if len(turn)  else 0.0,
        jump.max(),
    ], dtype=np.float64)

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
