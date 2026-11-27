"""Physical-feasibility baseline (not part of ActionGuard): reject plans a real vehicle could not drive.
Friction circle |a| <= mu*g (9.81 m/s^2 for mu = 1) and a 36 m/s speed cap, checked on velocity vectors between
consecutive poses. The plan is prefixed with the vehicle's CURRENT motion (speed v0 along heading 0, known at
decision time), so the transition from the current state to the first plan point is checked as well.
Pure numpy."""
import numpy as np

DT, MU_G, V_MAX = 0.5, 9.81, 36.0


def physics_flags(plans, v0, a_max=MU_G, v_max=V_MAX, dt=DT):
    """plans: (10, 3) or (B, 10, 3) ego-frame plans; v0: current speed (m/s).
    Returns True (or a bool array) where the plan violates the friction circle or the speed cap."""
    P = np.asarray(plans, dtype=np.float64)
    single = P.ndim == 2
    P = P[None] if single else P
    pre = np.broadcast_to(np.array([[-v0 * dt, 0.0], [0.0, 0.0]]), (len(P), 2, 2))
    p = np.concatenate([pre, P[:, :10, :2]], axis=1)
    vel = np.diff(p, axis=1) / dt                                    # (B, 11, 2) velocity vectors
    acc = np.linalg.norm(np.diff(vel, axis=1), axis=2) / dt          # |dv/dt| incl. change of direction
    flags = (acc.max(axis=1) > a_max) | (np.linalg.norm(vel, axis=2).max(axis=1) > v_max)
    return bool(flags[0]) if single else flags
