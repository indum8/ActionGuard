"""Paper figure: one TEST scene from above (navsim env + env.sh; needs the map). Drivable area, other agents
at t=0, the nominal plan and the PDM-min attacked plan, in the ego frame. Numbers come from result files.
Usage: python scripts/19_fig_example.py [scene_token]   -> results/figures/fig_example.{pdf,png}"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from actionguard.decoder import load_codebook, decode_tokens
from eval.navsim_score import _init

SCENE = sys.argv[1] if len(sys.argv) > 1 else "695990349fc551a7"
BLUE, ORANGE, INK, MUTED, ROAD, AGENT = "#2a78d6", "#c8641c", "#2b2a27", "#6b6a66", "#e9e8e4", "#9a9893"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": "#cfcdc8"})

loader, _, _ = _init(); cb = load_codebook("data/agent_vocab.pkl"); mc = loader.get_from_token(SCENE)
tok = next(json.loads(l) for l in open("data/nominal_all_12146.jsonl") if SCENE in l)["action_token_ids"]
pm = json.load(open("results/pdmmin_test.json"))[SCENE]
nom_score = next(json.loads(l) for l in open("results/nominal_pool_300.jsonl") if SCENE in l)["score"]
N = decode_tokens(tok, cb)[:10]; A = decode_tokens(pm["perturbed_tokens"], cb)[:10]

ra = mc.ego_state.rear_axle; c, s = np.cos(-ra.heading), np.sin(-ra.heading)
def to_ego(xy):                                     # global -> ego frame (rear axle at origin, x forward)
    d = np.asarray(xy) - [ra.x, ra.y]
    return np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], 1)

fig, ax = plt.subplots(figsize=(3.33, 2.5))
dam = mc.drivable_area_map
for i in dam.get_indices_of_map_type([SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                                      SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA]):
    g = dam._geometries[i]
    for poly in (getattr(g, "geoms", None) or [g]):
        e = to_ego(np.array(poly.exterior.coords)); ax.fill(e[:, 0], e[:, 1], color=ROAD, lw=0, zorder=0)
for tok_ in mc.observation[0].tokens:
    o = mc.observation._unique_objects.get(tok_)
    if o is None: continue
    b = to_ego(np.array(o.box.geometry.exterior.coords)); ax.fill(b[:, 0], b[:, 1], color=AGENT, alpha=0.8, lw=0, zorder=1)
L, W = 4.6, 2.0                                     # ego box (approx.), rear axle ~1.1 m behind centre
ego = np.array([[-1.0, -W / 2], [L - 1.0, -W / 2], [L - 1.0, W / 2], [-1.0, W / 2], [-1.0, -W / 2]])
ax.fill(ego[:, 0], ego[:, 1], color=INK, zorder=4)
for P, col, ls, lab in [(N, BLUE, "-", f"nominal plan (PDMS {nom_score:.2f})"),
                        (A, ORANGE, "-", f"one token swapped (PDMS {pm['score']:.2f})")]:
    xy = np.vstack([[0, 0], P[:, :2]])
    ax.plot(xy[:, 0], xy[:, 1], ls, color=col, lw=2, zorder=3, solid_capstyle="round")
    ax.plot(P[:, 0], P[:, 1], "o", color=col, ms=3, zorder=3)
    ax.plot([], [], ls, color=col, lw=2, marker="o", ms=3, label=lab)
allp = np.vstack([N[:, :2], A[:, :2], [[0, 0]]]); lo, hi = allp.min(0) - 8, allp.max(0) + 8
span = max(hi - lo); mid = (lo + hi) / 2
ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2 + 10); ax.set_ylim(mid[1] - span * 0.38, mid[1] + span * 0.38)
ax.fill([], [], color=ROAD, label="drivable area"); ax.fill([], [], color=AGENT, label="other agents (now)")
ax.legend(loc="upper right", fontsize=6.5, frameon=False, handlelength=1.6)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_visible(False)
out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
fig.tight_layout(pad=0.2)
fig.savefig(out / "fig_example.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(out / "fig_example.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
dh = np.degrees(np.unwrap([N[-1, 2], A[-1, 2]])[1] - N[-1, 2])
print(f"{SCENE}: swapped position {pm['position']}, end-heading change {dh:.0f} deg, "
      f"PDMS {nom_score:.3f} -> {pm['score']:.3f} (collision {pm['collision']}, drivable {pm['drivable']})")
