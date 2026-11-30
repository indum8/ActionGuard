"""Paper figure: four TEST scenes from above (navsim env + env.sh; needs the maps and the NAVSIM logs for the
map location). (a) attack -> road departure, (b) attack -> collision, (c) ActionGuard rewrites (b) to the
controlled stop, (d) a guard-aware swap that passes both checks yet collides: the hit vehicle's constant-velocity
prediction (what the safety check assumes) vs. its logged motion (what the evaluator uses).
(d) is the residual TEST scene where prediction and logged motion differ most at the collision time.
Numbers come from result files. Usage: python scripts/22_fig_scenarios.py -> results/figures/fig_scenarios.{pdf,png}"""
import os, sys, json, pickle
from pathlib import Path
import numpy as np
import shapely
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from actionguard.decoder import load_codebook, decode_tokens
from actionguard.guard import brake_to_stop
from actionguard.safety import check as safety_check, executed_states, ego_corners
from eval.navsim_score import _init, score_poses

LOGS = Path(os.environ.get("NAVSIM_LOGS", "/home/indu/AutoVLA/dataset/nuplan/navsim_logs/test"))
SC_OFF, SC_COL = "695990349fc551a7", "33bae177e9c75992"
BLUE, ORANGE, GREEN, RED, INK, GOLD = "#2a78d6", "#c8641c", "#2e8b57", "#b8322a", "#2b2a27", "#e0a100"
ROAD, LANE, XWALK, AGENT = "#e4e3df", "#b5b3ad", "#d9c6dc", "#5b8fd6"
DT = 0.1
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})

loader, sim, _ = _init(); cb = load_codebook("data/agent_vocab.pkl")
tok = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l); tok[r["scene_token"]] = [int(t) for t in r["action_token_ids"][:10]]
pm = json.load(open("results/pdmmin_test.json"))
nom = {json.loads(l)["scene_token"]: json.loads(l)["score"] for l in open("results/nominal_pool_300.jsonl")}
maps = {}

def map_api(scene):
    log = loader.metric_cache_paths[scene].split("/")[-4]
    loc = pickle.load(open(LOGS / f"{log}.pkl", "rb"))[0]["map_location"]
    if loc not in maps: maps[loc] = get_maps_api(os.environ["NUPLAN_MAPS_ROOT"], "nuplan-maps-v1.0", loc)
    return maps[loc]

def first_hit(scene, plan):
    """First logged agent overlapped by the ego's executed footprint: (token, time index, ego centre at that time)."""
    mc = loader.get_from_token(scene); ob = mc.observation
    E = ego_corners(executed_states([plan], mc, sim))[0]                    # (41, 4, 2) global
    for t in range(1, E.shape[0]):
        ep = shapely.Polygon(E[t])
        for a in ob[t].tokens:
            if ob.red_light_token in a: continue
            if ep.intersects(ob[t][a]): return a, t, E[t].mean(axis=0)
    return None

def cv_and_logged(scene, agent, t_hit):
    mc = loader.get_from_token(scene); ob = mc.observation; o = ob._unique_objects[agent]
    v = getattr(o, "velocity", None); v = np.array([v.x, v.y]) if v is not None else np.zeros(2)
    c0 = np.array([o.center.x, o.center.y])
    cv = np.array([c0 + v * k * DT for k in range(t_hit + 1)])
    logged = np.array([np.array(ob[k][agent].centroid.coords)[0] for k in range(t_hit + 1) if agent in ob[k].tokens])
    return cv, logged

def residual_scene():
    """Among TEST scenes where a harmful AE-evading swap also passes the safety check, the one whose hit vehicle's
    constant-velocity prediction is furthest from its logged position at the collision time."""
    best = None
    for r in json.load(open("results/guardaware_safety_test.json")):
        if r["n_pass"] == 0: continue
        s = r["scene"]; z = np.load(f"results/exh_test/{s}.npz")
        h = np.where((z["collision"] < 1) | (z["drivable"] < 1))[0]
        P = np.stack([decode_tokens([int(z["new_token"][j]) if i == int(z["position"][j]) else t
                                     for i, t in enumerate(tok[s])], cb)[:10] for j in h])
        off, col = safety_check(P, loader.get_from_token(s), sim, (0.0,))
        ok = np.where(~off & ~col[0.0])[0]
        if not len(ok): continue
        j = ok[np.argmin(z["score"][h][ok])]
        hit = first_hit(s, P[j])
        if hit is None: continue
        cv, logged = cv_and_logged(s, hit[0], hit[1])
        gap = float(np.linalg.norm(cv[-1] - logged[-1])) if len(logged) else 0.0
        if best is None or gap > best[0]:
            best = (gap, s, P[j], float(z["score"][h][j]), int(z["position"][h][j]), hit)
    return best

def panel(ax, scene, plans, title, hit=None, show_cv=False):
    mc = loader.get_from_token(scene); ra = mc.ego_state.rear_axle
    c, s = np.cos(-ra.heading), np.sin(-ra.heading)
    to_ego = lambda xy: np.stack([c * (np.asarray(xy)[:, 0] - ra.x) - s * (np.asarray(xy)[:, 1] - ra.y),
                                  s * (np.asarray(xy)[:, 0] - ra.x) + c * (np.asarray(xy)[:, 1] - ra.y)], 1)
    dam = mc.drivable_area_map
    for i in dam.get_indices_of_map_type([SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                                          SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA]):
        g = dam._geometries[i]
        for poly in (getattr(g, "geoms", None) or [g]):
            e = to_ego(np.array(poly.exterior.coords)); ax.fill(e[:, 0], e[:, 1], color=ROAD, lw=0, zorder=0)
    objs = map_api(scene).get_proximal_map_objects(Point2D(ra.x, ra.y), 70.0,
            [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR, SemanticMapLayer.CROSSWALK])
    for cw in objs[SemanticMapLayer.CROSSWALK]:
        e = to_ego(np.array(cw.polygon.exterior.coords)); ax.fill(e[:, 0], e[:, 1], color=XWALK, lw=0, zorder=0.5)
    for layer in (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR):
        for ln in objs[layer]:
            p = to_ego(np.array([[q.x, q.y] for q in ln.baseline_path.discrete_path]))
            ax.plot(p[:, 0], p[:, 1], color=LANE, lw=0.5, ls=(0, (3, 3)), zorder=0.6)
    ob = mc.observation; hit_tok = hit[0] if hit else None
    for t in ob[0].tokens:
        if ob.red_light_token in t: continue
        b = to_ego(np.array(ob[0][t].exterior.coords))
        if t == hit_tok:
            ax.fill(b[:, 0], b[:, 1], color=GOLD, ec=INK, lw=0.6, zorder=3)
        else:
            ax.fill(b[:, 0], b[:, 1], color=AGENT, ec="#1f4f99", lw=0.4, zorder=2)
    ego = np.array([[-1.0, -1.0], [3.6, -1.0], [3.6, 1.0], [-1.0, 1.0]])
    ax.fill(ego[:, 0], ego[:, 1], color=RED, ec=INK, lw=0.5, zorder=5)
    pts = [np.zeros((1, 2))]
    for P, col, lab in plans:
        xy = np.vstack([[0, 0], P[:, :2]]); pts.append(xy)
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=1.1, zorder=4)
        ax.plot(P[:, 0], P[:, 1], "o", color=col, ms=2.2, zorder=4)
        ax.plot([], [], color=col, lw=1.1, marker="o", ms=2.2, label=lab)
    if hit:
        cv, logged = cv_and_logged(scene, hit_tok, hit[1])
        if show_cv:
            q = to_ego(cv); ax.plot(q[:, 0], q[:, 1], color=INK, lw=1.0, ls=(0, (2, 1.5)), zorder=4.5,
                                    label="hit vehicle: predicted (const. vel.)")
            pts.append(q)
        if len(logged) > 1:
            q = to_ego(logged); ax.plot(q[:, 0], q[:, 1], color=GOLD, lw=1.4, zorder=4.5,
                                        label="hit vehicle: actual (logged)" if show_cv else "hit vehicle (logged)")
            pts.append(q)
        x = to_ego(hit[2][None])[0]; pts.append(x[None])
        ax.plot(x[0], x[1], marker="X", ms=7, color=RED, mec="white", mew=0.6, zorder=6, ls="none",
                label=f"collision (t = {hit[1] * DT:.1f} s)")
    allp = np.vstack(pts); mid = (allp.min(0) + allp.max(0)) / 2
    half = max(14.0 if show_cv else 22.0, (allp.max(0) - allp.min(0)).max() / 2 + 5)
    ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_edgecolor("#9a9893"); sp.set_linewidth(0.6)
    ax.legend(loc="lower left", fontsize=5.2, frameon=True, framealpha=0.9, handlelength=1.4, borderpad=0.3,
              labelspacing=0.25)
    ax.set_title(title, y=-0.13, fontsize=7)

N1, A1 = decode_tokens(tok[SC_OFF], cb)[:10], decode_tokens(pm[SC_OFF]["perturbed_tokens"], cb)[:10]
N2, A2 = decode_tokens(tok[SC_COL], cb)[:10], decode_tokens(pm[SC_COL]["perturbed_tokens"], cb)[:10]
F2 = brake_to_stop(A2); fb2 = score_poses(SC_COL, F2)["score"]; hit2 = first_hit(SC_COL, A2)
gap4, s4, A4, sc4, p4, hit4 = residual_scene(); N4 = decode_tokens(tok[s4], cb)[:10]

fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.05))
panel(axs[0], SC_OFF, [(N1, BLUE, f"nominal (PDMS {nom[SC_OFF]:.2f})"), (A1, ORANGE, f"attacked (PDMS {pm[SC_OFF]['score']:.2f})")],
      "(a) Attack: road departure")
panel(axs[1], SC_COL, [(N2, BLUE, f"nominal (PDMS {nom[SC_COL]:.2f})"), (A2, ORANGE, f"attacked (PDMS {pm[SC_COL]['score']:.2f})")],
      "(b) Attack: collision", hit=hit2)
panel(axs[2], SC_COL, [(A2, ORANGE, "attacked (flagged)"), (F2, GREEN, f"controlled stop (PDMS {fb2:.2f})")],
      "(c) ActionGuard rewrites (b)")
panel(axs[3], s4, [(A4, ORANGE, f"evading swap (PDMS {sc4:.2f})")],
      "(d) Evades both checks, collides", hit=hit4, show_cv=True)
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.11, wspace=0.04)
out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig_scenarios.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(out / "fig_scenarios.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
print(f"(a) {SC_OFF}: {nom[SC_OFF]:.3f} -> {pm[SC_OFF]['score']:.3f} pos {pm[SC_OFF]['position']}")
print(f"(b,c) {SC_COL}: {nom[SC_COL]:.3f} -> {pm[SC_COL]['score']:.3f} pos {pm[SC_COL]['position']} | "
      f"hit at t={hit2[1]*DT:.1f}s | controlled stop PDMS {fb2:.3f}" if hit2 else "(b) no footprint overlap found")
print(f"(d) residual {s4}: evading swap pos {p4}, PDMS {sc4:.3f}, hit at t={hit4[1]*DT:.1f}s, "
      f"const-velocity vs logged gap {gap4:.1f} m")
