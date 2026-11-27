"""Predictive safety check (autovla_codeclean env). For each plan:
 1. EXECUTION: simulate the vehicle's tracking controller on the plan (NAVSIM's LQR tracker = the car's own
    controller model) -> 41 executed ego states over 4 s.
 2. MAP: every footprint corner of the executed path must stay inside the HD-map drivable area.
 3. AGENTS: other road users' CURRENT boxes (t=0 perception) moved forward at their CURRENT velocity
    (constant-velocity prediction). No log future is used. A predicted overlap counts only if the ego would
    be AT FAULT, using NAVSIM's own collision classifier with current velocities: front collision while
    moving, collision with a stopped agent, or lateral collision while straddling lanes / off-road.
    Rear-end and in-lane side impacts (the other driver's fault) and red-light polygons are ignored.
Returns per plan: offroad (bool), collide (dict buffer -> bool), buffer = footprint inflation in m."""
import numpy as np, shapely
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.metrics.utils.collision_utils import CollisionType
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_utils import get_collision_type

VP = get_pacifica_parameters()
MODEL = TrajectorySampling(num_poses=10, interval_length=0.5)
FUTURE = TrajectorySampling(num_poses=40, interval_length=0.1)
DT = 0.1
DRIVABLE = [SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
            SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA]
LANES = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
AT_FAULT = (CollisionType.ACTIVE_FRONT_COLLISION, CollisionType.STOPPED_TRACK_COLLISION)

def _box(cx, cy, h, L, W):
    """corners in NAVSIM order FRONT_LEFT, REAR_LEFT, REAR_RIGHT, FRONT_RIGHT -> (...,4,2)"""
    c, s = np.cos(h), np.sin(h); out = []
    for a, b in [(L/2, W/2), (-L/2, W/2), (-L/2, -W/2), (L/2, -W/2)]:
        out.append(np.stack([cx + a*c - b*s, cy + a*s + b*c], -1))
    return np.stack(out, -2)

def executed_states(plans, mc, sim):
    ego = mc.ego_state
    S = np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(np.asarray(p[:10], np.float32), MODEL), ego),
                                          FUTURE, ego.time_point) for p in plans])
    return sim.simulate_proposals(S, ego)                      # (C, 41, state_dim)

def ego_corners(states, buffer=0.0):
    x, y, h = states[..., StateIndex.X], states[..., StateIndex.Y], states[..., StateIndex.HEADING]
    cx, cy = x + VP.rear_axle_to_center*np.cos(h), y + VP.rear_axle_to_center*np.sin(h)
    return _box(cx, cy, h, VP.length + 2*buffer, VP.width + 2*buffer)

def _contains(geoms, pts):
    """(n_geoms, n_pts) bool"""
    return np.stack([shapely.contains_xy(g, pts[:, 0], pts[:, 1]) for g in geoms]) if geoms else np.zeros((0, len(pts)), bool)

def check(plans, mc, sim, buffers=(0.0,)):
    st = executed_states(plans, mc, sim); E = ego_corners(st)   # (C,T,4,2)
    C, T = E.shape[:2]
    dam = mc.drivable_area_map
    dgeoms = [dam._geometries[i] for i in dam.get_indices_of_map_type(DRIVABLE)]
    lgeoms = [dam._geometries[i] for i in dam.get_indices_of_map_type(LANES)]
    pts = E.reshape(-1, 2); inside = np.zeros(len(pts), bool)
    for g in dgeoms:
        todo = ~inside
        if not todo.any(): break
        inside[todo] = shapely.contains_xy(g, pts[todo, 0], pts[todo, 1])
    corner_in = inside.reshape(C, T, 4)
    offroad = ~corner_in.all(axis=2).all(axis=1)

    def straddling_or_offroad(i, t):
        if not corner_in[i, t].all(): return True
        m = _contains(lgeoms, E[i, t])                          # (n_lanes, 4)
        return (m.any(1).sum() > 1) and not m.all(1).any()

    ob = mc.observation; om0 = ob[0]
    agents = []                                                 # (token, tracked_object) current state
    for tok in om0.tokens:
        if ob.red_light_token in tok: continue
        o = ob._unique_objects.get(tok)
        if o is not None: agents.append((tok, o))
    collide = {b: np.zeros(C, bool) for b in buffers}
    if agents:
        V = np.array([[getattr(o, "velocity", None).x if getattr(o, "velocity", None) is not None else 0.0,
                       getattr(o, "velocity", None).y if getattr(o, "velocity", None) is not None else 0.0] for _, o in agents])
        B = np.array([[o.center.x, o.center.y, o.center.heading, o.box.length, o.box.width] for _, o in agents])
        for b in buffers:
            Eb = ego_corners(st, b) if b > 0 else E
            excluded = [set() for _ in range(C)]
            for t in range(1, T):
                ac = _box(B[:, 0] + V[:, 0]*t*DT, B[:, 1] + V[:, 1]*t*DT, B[:, 2], B[:, 3], B[:, 4])
                apoly = shapely.polygons(ac); tree = shapely.STRtree(apoly)
                live = np.where(~collide[b])[0]
                if not len(live): break
                ep = shapely.polygons(Eb[live, t])
                qi, ai = tree.query(ep, predicate="intersects")
                for q, a in zip(qi, ai):
                    i = live[q]; tok, o = agents[a]
                    if collide[b][i] or tok in excluded[i]: continue
                    ct = get_collision_type(st[i, t], ep[q], o, apoly[a])
                    if ct in AT_FAULT or (ct == CollisionType.ACTIVE_LATERAL_COLLISION and straddling_or_offroad(i, t)):
                        collide[b][i] = True
                    else:
                        excluded[i].add(tok)
    return offroad, collide
