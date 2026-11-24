"""Physics-based feasibility rule (no calibration). Friction circle:
   sqrt(a_long^2 + a_lat^2) <= mu*g,  with a_lat = v*omega.
Plus a stated top-speed cap (context assumption, not a dynamics bound)."""
import numpy as np
from .guard import _kinematics

class PhysicsRule:
    def __init__(self, mu=1.0, g=9.81, v_max=36.0):
        self.mu, self.g, self.v_max = mu, g, v_max
        self.a_max = mu * g                      # friction ceiling (m/s^2)
    def diagnostics(self, traj):
        speed, accel, jerk, turn, jump = _kinematics(traj)
        a_long = accel                           # dot v           (T-2,)
        a_lat  = speed[:-1] * turn               # v * yaw rate    (T-2,)
        a_tot  = np.sqrt(a_long**2 + a_lat**2) if len(a_long) else np.zeros(1)
        return {"a_total_max": float(a_tot.max()), "speed_max": float(speed.max()),
                "friction":  bool(a_tot.max() > self.a_max),
                "overspeed": bool(speed.max() > self.v_max)}
    def friction(self, traj):  return self.diagnostics(traj)["friction"]
    def overspeed(self, traj): return self.diagnostics(traj)["overspeed"]
    def is_attack(self, traj):
        d = self.diagnostics(traj); return d["friction"] or d["overspeed"]
