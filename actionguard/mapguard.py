"""Map-aware check (autovla_codeclean env; needs nuplan/shapely). Does the PLAN keep the ego
footprint inside the HD-map drivable area? Uses only the scene's map polygons and the plan's own
poses (linearly densified to 0.1 s) -- no PDM simulation, no PDM score."""
import numpy as np
import shapely.vectorized
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

VP = get_pacifica_parameters()
DRIVABLE = [SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
            SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA]
SUB = 5                                                   # 0.5 s plan -> 0.1 s

def _footprints(plans, ego, margin=0.0):
    """plans (C,10,3) ego-frame rear-axle poses -> corners (C,T,4,2) in map frame.
    margin (m): footprint shrunk by this much on each side (tolerates curb clipping)."""
    C = len(plans)
    P = np.concatenate([np.zeros((C, 1, 3)), np.asarray(plans, np.float64)[:, :10]], axis=1)  # (C,11,3)
    P[:, :, 2] = np.unwrap(P[:, :, 2], axis=1)
    t = np.linspace(0, 10, 10 * SUB + 1); i0 = np.minimum(t.astype(int), 9); w = (t - i0)[None, :, None]
    Q = P[:, i0] * (1 - w) + P[:, i0 + 1] * w                                               # (C,T,3)
    c, s = np.cos(ego.heading), np.sin(ego.heading)
    gx = ego.x + c * Q[..., 0] - s * Q[..., 1]; gy = ego.y + s * Q[..., 0] + c * Q[..., 1]
    gh = ego.heading + Q[..., 2]
    ch, sh = np.cos(gh), np.sin(gh)
    cx, cy = gx + VP.rear_axle_to_center * ch, gy + VP.rear_axle_to_center * sh
    L, W = VP.length / 2 - margin, VP.width / 2 - margin
    out = []
    for a, b in [(L, W), (L, -W), (-L, -W), (-L, W)]:
        out.append(np.stack([cx + a * ch - b * sh, cy + a * sh + b * ch], -1))
    return np.stack(out, axis=2)

def offroad_poses(plans, mc, margin=0.0):
    """Number of densified poses (of 51) with any footprint corner outside all drivable polygons."""
    dam = mc.drivable_area_map
    geoms = [dam._geometries[i] for i in dam.get_indices_of_map_type(DRIVABLE)]
    F = _footprints(plans, mc.ego_state.rear_axle, margin); pts = F.reshape(-1, 2)
    inside = np.zeros(len(pts), bool)
    for g in geoms:
        todo = ~inside
        if not todo.any(): break
        inside[todo] = shapely.vectorized.contains(g, pts[todo, 0], pts[todo, 1])
    corner_ok = inside.reshape(F.shape[:3])
    return (~corner_ok.all(axis=2)).sum(axis=1)

def map_flags(plans, mc, margin=0.0, tol=0):
    """True = plan leaves the drivable area at more than `tol` densified poses."""
    return offroad_poses(plans, mc, margin) > tol
