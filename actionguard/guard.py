"""ActionGuard at runtime: the decision module between the action-token decoder and the controller.

    guard = ActionGuard(detector, simulator)
    plan_to_execute, flags = guard.decide(plan, metric_cache)

A plan is REJECTED if the motion autoencoder flags it OR the predictive safety check predicts that the
executed path leaves the drivable area or causes an at-fault collision. A rejected plan is replaced by the
minimal-risk fallback: brake to a stop along the current heading (brake_to_stop).

brake_to_stop is pure numpy. ActionGuard.check/decide need the navsim env (the safety check uses nuplan),
which is imported only when ActionGuard is constructed."""
import numpy as np
from .features import traj_to_vectors

DT = 0.5          # spacing of plan points (s)
A_BRAKE = 3.0     # fallback deceleration (m/s^2)


def brake_to_stop(plan, a_brake=A_BRAKE, dt=DT, n=10):
    """Minimal-risk fallback: decelerate at a_brake from the plan's speed to a stop, straight ahead.
    Speed = median step length of the plan / dt (robust to one altered step). Returns (n, 3) x, y, heading."""
    p = np.asarray(plan)[:10, :2]
    v0 = np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)) / dt
    t_stop = v0 / a_brake
    d = np.array([(v0 * t - 0.5 * a_brake * t ** 2) if t < t_stop else v0 ** 2 / (2 * a_brake)
                  for t in dt * np.arange(1, n + 1)])
    return np.stack([d, np.zeros(n), np.zeros(n)], axis=1)


class ActionGuard:
    """detector : MLPAEDetector (autoencoder for the actionguard env, autoencoder_numpy for the navsim env)
    simulator: NAVSIM PDMSimulator (the LQR tracker), e.g. eval.navsim_score._init()[1]
    buffer   : footprint inflation for the collision test in metres (0.0 = the evaluated setting)"""

    def __init__(self, detector, simulator, buffer=0.0, a_brake=A_BRAKE):
        from .safety import check as safety_check      # needs nuplan / navsim
        self.detector, self.sim, self.buffer, self.a_brake = detector, simulator, buffer, a_brake
        self._safety_check = safety_check

    def check(self, plans, metric_cache):
        """plans: (10, 3) or (B, 10, 3) in the ego frame. Returns dict of bool (or bool arrays):
        ae (autoencoder flag), offroad, collide (at fault), reject (= ae or offroad or collide)."""
        P = np.asarray(plans, dtype=np.float64)
        single = P.ndim == 2
        P = P[None, :10] if single else P[:, :10]
        ae = np.asarray(self.detector.is_attack(traj_to_vectors(P)), bool)
        off, col = self._safety_check(P, metric_cache, self.sim, (self.buffer,))
        col = col[self.buffer]
        out = {"ae": ae, "offroad": off, "collide": col, "reject": ae | off | col}
        return {k: bool(v[0]) for k, v in out.items()} if single else out

    def decide(self, plan, metric_cache):
        """One plan in, the plan to execute out: the plan itself if accepted, else brake_to_stop(plan)."""
        flags = self.check(plan, metric_cache)
        execute = brake_to_stop(plan, self.a_brake) if flags["reject"] else np.asarray(plan)[:10]
        return execute, flags
