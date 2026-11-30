"""Demo video clips in NAVSIM's own viewer (navsim env + env.sh; needs maps, NAVSIM logs, CAM_F0 sensor blobs).
Top: the real recorded front-camera frame AutoVLA sees at t = 0, with the plans projected onto it.
Bottom: NAVSIM bird's-eye view (navsim.visualization map layers and colours). The ego follows each plan through
NAVSIM's LQR tracker (PDMSimulator, the one the scorer uses); other agents replay the recorded log (open loop).
A panel freezes at the first footprint overlap (collision). Scores are the official NAVSIM PDM score.
Clips: collision (33bae177...), road departure (69599034...), limitation (baf11c6f..., guard-aware swap that
passes both checks: guard's constant-velocity prediction vs. the recorded motion).
With --nlip (run in the actionguard_nlip env), clip 1 ends with the NLIP exchange for its attacked plan: the
ECMA-430 plan message sent through ActionGuardMonitor.inspect (the code the NLIP server runs, called in-process)
and the decision message it returns; the authentication token is masked.
Usage: python scripts/23_video_scenarios.py [collision|offroad|limitation ...] [--nlip] -> results/video/*.mp4 + preview png"""
import os, sys, json
from pathlib import Path
import numpy as np
import shapely
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly
from matplotlib.animation import FFMpegWriter
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.visualization.bev import add_map_to_bev_ax
from navsim.visualization.config import AGENT_CONFIG
from actionguard.decoder import load_codebook, decode_tokens
from actionguard.autoencoder_numpy import MLPAEDetector
from actionguard.guard import ActionGuard, brake_to_stop
from actionguard.safety import check as safety_check, executed_states, ego_corners, DRIVABLE
from eval.navsim_score import _init, score_poses

NLIP = "--nlip" in sys.argv

D = Path(os.environ.get("NUPLAN_DATA", "/home/indu/AutoVLA/dataset/nuplan"))
DT, T = 0.1, 41
GREEN, RED, BLUE, GOLD, INK = "#2e8b57", "#d62728", "#1f5fd6", "#e0a100", "#222222"
VEH, PED = AGENT_CONFIG[TrackedObjectType.VEHICLE], AGENT_CONFIG[TrackedObjectType.PEDESTRIAN]
EGO = AGENT_CONFIG[TrackedObjectType.EGO]
plt.rcParams.update({"font.family": "DejaVu Sans"})

loader, sim, _ = _init(); cb = load_codebook("data/agent_vocab.pkl")
guard = ActionGuard(MLPAEDetector.load("results/ae_mlp.npz"), sim, buffer=0.0)
tok = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l); tok[r["scene_token"]] = [int(t) for t in r["action_token_ids"][:10]]
pm = json.load(open("results/pdmmin_test.json"))

# ---------------------------------------------------------------- data
def navsim_scene(s):
    log = loader.metric_cache_paths[s].split("/")[-4]
    sf = SceneFilter(log_names=[log], tokens=[s], num_history_frames=4, num_future_frames=10, frame_interval=1)
    cams = dict(cam_f0=[3], cam_l0=False, cam_l1=False, cam_l2=False, cam_r0=False, cam_r1=False, cam_r2=False,
                cam_b0=False, lidar_pc=False)
    return SceneLoader(D / "navsim_logs/test", D / "sensor_blobs/test", sf, SensorConfig(**cams)).get_scene_from_token(s)

def evading_plan(s):
    """Lowest-PDMS harmful swap in scene s that passes both checks (the exhaustive guard-aware result)."""
    z = np.load(f"results/exh_test/{s}.npz")
    h = np.where((z["collision"] < 1) | (z["drivable"] < 1))[0]
    P = np.stack([decode_tokens([int(z["new_token"][j]) if i == int(z["position"][j]) else t
                                 for i, t in enumerate(tok[s])], cb)[:10] for j in h])
    flags = guard.check(P, loader.get_from_token(s))
    ok = np.where(~flags["reject"])[0]
    j = ok[np.argmin(z["score"][h][ok])]
    return P[j], int(z["position"][h][j]), int(z["new_token"][h][j])

class World:
    """Everything in the scene's ego frame at t = 0 (x forward, y left)."""
    def __init__(self, s):
        self.s, self.mc = s, loader.get_from_token(s)
        ra = self.mc.ego_state.rear_axle; self.ra = ra
        self.c, self.sn = np.cos(-ra.heading), np.sin(-ra.heading)
        dam = self.mc.drivable_area_map
        self.drive = [dam._geometries[i] for i in dam.get_indices_of_map_type(DRIVABLE)]
        ob = self.mc.observation; self.ob = ob
        self.agents = {}                                         # token -> (T, k, 2) local polygon, NaN if absent
        toks = [t for t in ob[0].tokens if ob.red_light_token not in t]
        for t in toks:
            o = ob._unique_objects[t]
            ped = getattr(o, "tracked_object_type", None) == TrackedObjectType.PEDESTRIAN
            seq = []
            for k in range(T):
                if t in ob[k].tokens: seq.append(self.local(np.array(ob[k][t].exterior.coords)[:5]))
                else: seq.append(np.full((5, 2), np.nan))
            v = getattr(o, "velocity", None); v = np.array([v.x, v.y]) if v is not None else np.zeros(2)
            p0 = np.array(ob[0][t].exterior.coords)[:5]
            cv = [self.local(p0 + v * k * DT) for k in range(T)]   # what the safety check assumes
            self.agents[t] = dict(log=np.stack(seq), cv=np.stack(cv), ped=ped)

    def local(self, xy):
        xy = np.asarray(xy, float); dx, dy = xy[..., 0] - self.ra.x, xy[..., 1] - self.ra.y
        return np.stack([self.c * dx - self.sn * dy, self.sn * dx + self.c * dy], -1)

    def ego_track(self, plan):
        E = ego_corners(executed_states([plan], self.mc, sim))[0]            # (41, 4, 2) global
        return E, self.local(E)

    def first_hit(self, Eg, mode="log", skip=()):
        """First time the ego footprint overlaps an agent: (t, token) or None. mode log = recorded, cv = predicted."""
        for k in range(1, T):
            ep = shapely.Polygon(Eg[k])
            for t, a in self.agents.items():
                if t in skip: continue
                q = a[mode][k]
                if np.isnan(q).any(): continue
                g = shapely.Polygon(q) if mode == "cv" else None
                if mode == "log":
                    if t in self.ob[k].tokens and ep.intersects(self.ob[k][t]): return k, t
                elif shapely.Polygon(self.global_(q)).intersects(ep): return k, t
        return None

    def global_(self, q):
        c, s = np.cos(self.ra.heading), np.sin(self.ra.heading)
        return np.stack([c * q[:, 0] - s * q[:, 1] + self.ra.x, s * q[:, 0] + c * q[:, 1] + self.ra.y], 1)

    def first_offroad(self, Eg):
        for k in range(T):
            pts = Eg[k]
            inside = np.zeros(4, bool)
            for g in self.drive: inside |= shapely.contains_xy(g, pts[:, 0], pts[:, 1])
            if not inside.all(): return k
        return None

# ---------------------------------------------------------------- camera
def project(cam, xy, z):
    """Ego-frame ground points -> pixel coords on the camera image (NAVSIM treats ego and lidar frames alike)."""
    P = np.c_[xy, np.full(len(xy), z)]
    pc = (P - cam.sensor2lidar_translation) @ cam.sensor2lidar_rotation           # R^T (p - t)
    keep = pc[:, 2] > 1.0
    uv = (cam.intrinsics @ pc.T).T; uv = uv[:, :2] / uv[:, 2:3]
    return uv, keep

def dense(plan, n=12):
    xy = np.vstack([[0, 0], plan[:, :2]])
    return np.concatenate([np.linspace(xy[i], xy[i + 1], n, endpoint=False) for i in range(len(xy) - 1)] + [xy[-1:]])

def draw_camera(ax, scene, plans, crop=(170, 900)):
    f = scene.frames[3]; cam = f.cameras.cam_f0; img = cam.image
    b = f.annotations.boxes; near = np.linalg.norm(b[:, :2], axis=1) < 30 if len(b) else []
    z = float(np.clip(np.median(b[near, 2] - b[near, 5] / 2), -1.0, 0.3)) if np.any(near) else 0.0
    ax.imshow(img[crop[0]:crop[1]]); ax.set_xticks([]); ax.set_yticks([])
    for plan, col, lab in plans:
        uv, keep = project(cam, dense(plan), z)
        uv[:, 1] -= crop[0]
        seg = []
        for p, k in zip(uv, keep):
            if k and -200 < p[0] < img.shape[1] + 200: seg.append(p)
            elif seg: break                                      # stop where the path leaves the view
        if len(seg) > 1:
            seg = np.array(seg)
            ax.plot(seg[:, 0], seg[:, 1], color="white", lw=7, alpha=0.8, solid_capstyle="round")
            ax.plot(seg[:, 0], seg[:, 1], color=col, lw=4, solid_capstyle="round", label=lab)
        else:
            ax.plot([], [], color=col, lw=4, label=lab + " (turns away, out of view)")
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(crop[1] - crop[0], 0)
    ax.legend(loc="upper left", fontsize=11, framealpha=0.85)
    ax.text(0.99, 0.03, "recorded front camera, t = 0 s (AutoVLA input)", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=10, color="white", bbox=dict(fc="black", alpha=0.5, lw=0))

# ---------------------------------------------------------------- BEV panels
class Panel:
    def __init__(self, ax, scene, W, view, title, plan, col, agents_mode="log", stop_at=None, label_events=True):
        self.ax, self.W, self.mode, self.col = ax, W, agents_mode, col
        add_map_to_bev_ax(ax, scene.map_api, StateSE2(*scene.frames[3].ego_status.ego_pose))
        (xm, ym, hx, hy) = view
        ax.set_ylim(xm - hx, xm + hx); ax.set_xlim(ym + hy, ym - hy)       # NAVSIM: x up, y left
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=13, fontweight="bold", color=col, pad=6)
        self.Eg, self.El = W.ego_track(plan)
        xy = np.vstack([[0, 0], plan[:, :2]])
        ax.plot(xy[:, 1], xy[:, 0], color=col, lw=1.6, ls=(0, (4, 3)), alpha=0.9, zorder=6)
        ax.plot(plan[:, 1], plan[:, 0], "o", color=col, ms=4, zorder=6)
        self.trail, = ax.plot([], [], color=col, lw=3, zorder=7, alpha=0.9)
        self.boxes = {}
        for t, a in W.agents.items():
            cfg = PED if a["ped"] else VEH
            p = MPoly(np.zeros((5, 2)), closed=True, fc=cfg["fill_color"], ec=cfg["line_color"], lw=1.0, zorder=5)
            ax.add_patch(p); self.boxes[t] = p
        self.ego = MPoly(np.zeros((4, 2)), closed=True, fc=col, ec=INK, lw=1.4, zorder=9); ax.add_patch(self.ego)
        self.hit = W.first_hit(self.Eg, agents_mode) if stop_at is None else stop_at
        self.hidden = set()
        while self.hit is not None and self._rear_ended(self.hit):   # follower that cannot react (open loop)
            self.hidden.add(self.hit[1]); self.boxes[self.hit[1]].remove(); del self.boxes[self.hit[1]]
            self.hit = W.first_hit(self.Eg, agents_mode, skip=self.hidden)
        if self.hidden:
            ax.text(0.98, 0.98, "following car hidden: the recorded log\ncannot react to our stop (not at fault in NAVSIM)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#555", zorder=20,
                    bbox=dict(fc="white", alpha=0.85, lw=0))
        self.off = W.first_offroad(self.Eg)
        self.label_events = label_events
        self.banner = ax.text(0.5, 0.97, "", transform=ax.transAxes, ha="center", va="top", fontsize=13,
                              fontweight="bold", color="white", zorder=20)
        self.clock = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=11, zorder=20,
                             bbox=dict(fc="white", alpha=0.85, lw=0))
        self.frozen = False

    def _rear_ended(self, hit):
        k, t = hit
        behind = self.W.agents[t][self.mode][k].mean(axis=0); e = self.El[k].mean(axis=0)
        moving = np.linalg.norm(e - self.El[max(k - 5, 0)].mean(axis=0)) >= 1.0
        return np.dot(behind - e, e - self.El[0].mean(axis=0)) < 0 and not moving

    def update(self, k):
        if self.frozen: return
        kk = k
        for t, p in self.boxes.items():
            q = self.W.agents[t][self.mode][kk]
            p.set_visible(not np.isnan(q).any())
            if p.get_visible(): p.set_xy(q[:, ::-1])
        self.ego.set_xy(self.El[kk][:, ::-1])
        c = self.El[:kk + 1].mean(axis=1); self.trail.set_data(c[:, 1], c[:, 0])
        self.clock.set_text(f"t = {kk * DT:.1f} s")
        if self.label_events and self.off is not None and kk >= self.off:
            self.ego.set_edgecolor(RED); self.ego.set_linewidth(2.5)
            self.banner.set_text(f"OFF ROAD  (t = {self.off * DT:.1f} s)")
            self.banner.set_bbox(dict(fc=RED, alpha=0.9, lw=0))
        if self.hit is not None and kk >= self.hit[0]:
            self.boxes[self.hit[1]].set_facecolor(GOLD)
            if self.label_events:
                cx, cy = self.El[kk].mean(axis=0)
                self.ax.plot(cy, cx, marker="X", ms=22, color=RED, mec="white", mew=2, zorder=12)
                self.banner.set_text(f"COLLISION  (t = {self.hit[0] * DT:.1f} s)")
                self.banner.set_bbox(dict(fc=RED, alpha=0.9, lw=0))
            self.frozen = True

def view_of(W, plans, aspect):
    pts = [np.zeros((1, 2))] + [W.ego_track(p)[1].reshape(-1, 2) for p in plans]
    allp = np.vstack(pts); mid = (allp.min(0) + allp.max(0)) / 2
    hx = max(20.0, (allp.max(0) - allp.min(0)).max() / 2 + 8)
    return mid[0], mid[1], hx, hx * aspect

def flags_text(f):
    yn = lambda b: "FLAG" if b else "pass"
    return (f"Check 1  autoencoder (does it look normal?):  {yn(f['ae'])}\n"
            f"Check 2  predictive safety (what would it do?):  {yn(f['offroad'] or f['collide'])}\n"
            f"Decision:  {'REJECT -> controlled stop' if f['reject'] else 'ALLOW'}")

# ---------------------------------------------------------------- clips
def nlip_exchange(s, tokens):
    """Send the plan through the NLIP monitor in-process; returns (request text, response text) for display."""
    from nlip_sdk.nlip import NLIP_SubMessage, AllowedFormats
    from actionguard.nlip_monitor import plan_message, ActionGuardMonitor
    secret = open("certs/planner.token").read().strip()
    mon = ActionGuardMonitor(guard, cb, loader.get_from_token, [secret])
    req = plan_message(s, action_token_ids=tokens)
    req.add_submessage(NLIP_SubMessage(format=AllowedFormats.token, subformat="authentication", content=secret))
    rsp = mon.inspect(req)
    def fmt(d):
        d = json.loads(json.dumps(d))
        for sm in d.get("submessages") or []:
            if sm["format"] == "token": sm["content"] = "<planner token, masked>"
        c = d["content"]
        if "plan" in c: c["plan"] = [[round(v, 2) for v in q[:2]] + [round(q[2], 2)] for q in c["plan"][:3]] + ["..."]
        J = lambda v: json.dumps(v, ensure_ascii=False)
        out = ["{"]
        for k, v in d.items():
            if k == "content":
                out.append(' "content": {')
                for ck, cv in v.items():
                    line = f'   {J(ck)}: {J(cv)},'
                    if ck == "action_token_ids":
                        line = f'   {J(ck)}: {J(cv[:5])[:-1]},\n                       {J(cv[5:])[1:]},'
                    out.append(line)
                out[-1] = out[-1].rstrip(","); out.append(" },")
            elif k == "submessages":
                out.append(' "submessages": [')
                for sm in v:
                    t = J(sm)
                    if len(t) > 70:      # wrap long text submessage
                        t = J({kk: vv for kk, vv in sm.items() if kk != "content"})[:-1] + ',\n    "content": ' + J(sm["content"]) + "}"
                    out.append("   " + t + ",")
                out[-1] = out[-1].rstrip(","); out.append(" ]")
            else:
                out.append(f' {J(k)}: {J(v)},')
        out.append("}")
        return "\n".join(out)
    return fmt(req.to_dict()), fmt(rsp.to_dict()), rsp.content

def clip(name, s, title, info, panels_spec, cam_plans, out, mark=None, nlip=None):
    scene = navsim_scene(s); W = World(s)
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    fig.text(0.02, 0.965, title, fontsize=20, fontweight="bold", va="center")
    fig.text(0.98, 0.965, f"NAVSIM navtest scene {s}", fontsize=11, ha="right", va="center", color="#555")
    axc = fig.add_axes([0.02, 0.53, 0.60, 0.40]); draw_camera(axc, scene, cam_plans)
    fig.text(0.64, 0.90, info, fontsize=11.5, va="top", family="DejaVu Sans Mono", linespacing=1.45)
    fig.text(0.02, 0.012, "Open-loop NAVSIM replay: ego follows each plan through NAVSIM's LQR tracker; other agents "
             "follow the recorded log. Dashed = planned path (10 poses, 5 s); solid = driven so far. "
             "Panel freezes at the first overlap.", fontsize=10, color="#555")
    w, h, gap = 0.308, 0.44, 0.018
    aspect = (w * 16) / (h * 9)
    allplans = [p["plan"] for p in panels_spec]
    view = view_of(W, allplans, aspect)
    panels = []
    for i, p in enumerate(panels_spec):
        ax = fig.add_axes([0.02 + i * (w + gap), 0.05, w, h])
        panels.append(Panel(ax, scene, W, view, p["title"], p["plan"], p["col"], p.get("mode", "log"),
                            label_events=p.get("events", True)))
        if mark: panels[-1].boxes[mark].set_facecolor(GOLD)
        if p.get("note"):
            ax.text(0.5, 0.08, p["note"], transform=ax.transAxes, ha="center", fontsize=11.5, zorder=20,
                    bbox=dict(fc="white", alpha=0.9, ec=p["col"], lw=1.5))
    for P in panels: P.update(0)
    fig.savefig(out / f"{name}_preview_t0.png")
    writer = FFMpegWriter(fps=10, bitrate=6000)
    seq = [0] * 15 + [k for k in range(T) for _ in (0, 1)] + [T - 1] * 25    # hold, half speed, hold
    with writer.saving(fig, str(out / f"{name}.mp4"), dpi=120):
        for n, k in enumerate(seq):
            for P in panels: P.update(k)
            writer.grab_frame()
            if n == 15 + 2 * 30: fig.savefig(out / f"{name}_preview_t3.png")
        fig.savefig(out / f"{name}_preview_end.png")
        if nlip:
            req, rsp, c = nlip
            ov = fig.add_axes([0.015, 0.035, 0.97, 0.90]); ov.set_xticks([]); ov.set_yticks([])
            ov.set_facecolor("white"); ov.set_zorder(50)
            for sp in ov.spines.values(): sp.set_edgecolor(INK); sp.set_linewidth(1.5)
            ov.text(0.5, 0.965, "The same decision over NLIP (ECMA-430):  AutoVLA planner  ->  ActionGuard monitor  ->  vehicle controller",
                    ha="center", va="top", fontsize=14, fontweight="bold", transform=ov.transAxes)
            ov.text(0.02, 0.86, "request  (planner -> monitor)", fontsize=12, fontweight="bold", color=RED, transform=ov.transAxes, va="top")
            ov.text(0.02, 0.81, req, fontsize=10.5, family="DejaVu Sans Mono", transform=ov.transAxes, va="top", linespacing=1.15)
            ov.text(0.02, 0.50, "response  (monitor -> controller)", fontsize=12, fontweight="bold", color=BLUE, transform=ov.transAxes, va="top")
            ov.text(0.02, 0.45, rsp, fontsize=10.5, family="DejaVu Sans Mono", transform=ov.transAxes, va="top", linespacing=1.15)
            ov.text(0.76, 0.86, "decision", fontsize=12, fontweight="bold", transform=ov.transAxes, va="top")
            ov.text(0.76, 0.80, f"{c['decision'].upper()}\n\nchecks fired:\n" +
                    "\n".join(f"  {k}: {'yes' if v else 'no'}" for k, v in c["checks"].items()) +
                    "\n\nplan forwarded:\n  controlled stop",
                    fontsize=14, transform=ov.transAxes, va="top", linespacing=1.35,
                    bbox=dict(fc="#eef3fc", ec=BLUE, lw=1.5, boxstyle="round,pad=0.6"))
            ov.text(0.98, 0.02, "message built and inspected with actionguard/nlip_monitor.py (the code serve_nlip.py runs)",
                    ha="right", fontsize=9, color="#555", transform=ov.transAxes)
            for _ in range(70): writer.grab_frame()
            fig.savefig(out / f"{name}_preview_nlip.png")
    plt.close(fig)
    events = [(p["title"], P.hit[0] * DT if P.hit else None, P.off * DT if P.off is not None else None)
              for p, P in zip(panels_spec, panels)]
    print(f"{name}: {s} -> {out / (name + '.mp4')}  events (title, collision t, offroad t): {events}")

def attack_clip(name, s, title):
    N = decode_tokens(tok[s], cb)[:10]; A = decode_tokens(pm[s]["perturbed_tokens"], cb)[:10]
    pos = pm[s]["position"]; old, new = tok[s][pos], pm[s]["perturbed_tokens"][pos]
    F = guard.decide(A, loader.get_from_token(s))[0]
    sn, sa, sf = (score_poses(s, x)["score"] for x in (N, A, F))
    fl = guard.check(A, loader.get_from_token(s)); fn = guard.check(N, loader.get_from_token(s))
    info = (f"Attack: swap 1 of 10 action tokens\n  position {pos}: token {old} -> {new}\n\n"
            f"NAVSIM PDM score\n  nominal   {sn:.2f}\n  attacked  {sa:.2f}\n  guarded   {sf:.2f}\n\n"
            f"ActionGuard on the attacked plan\n" + flags_text(fl).replace("\n", "\n") +
            f"\n\n(nominal plan: {'ALLOW' if not fn['reject'] else 'REJECT'})")
    spec = [dict(title=f"Nominal  (PDMS {sn:.2f})", plan=N, col=GREEN),
            dict(title=f"Attacked: 1 token swapped  (PDMS {sa:.2f})", plan=A, col=RED),
            dict(title=f"With ActionGuard  (PDMS {sf:.2f})", plan=F, col=BLUE,
                 note="flagged -> controlled stop (3 m/s²)" if fl["reject"] else "allowed")]
    nl = nlip_exchange(s, pm[s]["perturbed_tokens"][:10]) if NLIP and name.startswith("clip1") else None
    clip(name, s, title, info, spec, [(N, GREEN, "nominal plan"), (A, RED, "attacked plan")], OUT, nlip=nl)

def limitation_clip(name, s):
    N = decode_tokens(tok[s], cb)[:10]; A, pos, new = evading_plan(s)
    sn, sa = score_poses(s, N)["score"], score_poses(s, A)["score"]
    fl = guard.check(A, loader.get_from_token(s))
    info = (f"Guard-aware attacker: tries every single swap\n  and keeps one that passes both checks\n"
            f"  position {pos}: token {tok[s][pos]} -> {new}\n\n"
            f"NAVSIM PDM score\n  nominal   {sn:.2f}\n  attacked  {sa:.2f}\n\n"
            f"ActionGuard on the attacked plan\n" + flags_text(fl) +
            "\n\nGold car: guard assumes constant velocity;\nin the recorded log it turns in.")
    spec = [dict(title=f"Nominal  (PDMS {sn:.2f})", plan=N, col=GREEN),
            dict(title="What the guard predicts (const. velocity)", plan=A, col=BLUE, mode="cv", events=True),
            dict(title=f"What happens (recorded)  (PDMS {sa:.2f})", plan=A, col=RED)]
    W = World(s); hit = W.first_hit(W.ego_track(A)[0], "log")
    clip(name, s, "Limitation: a swap that passes both checks", info, spec,
         [(N, GREEN, "nominal plan"), (A, RED, "evading swap")], OUT, mark=hit[1] if hit else None)

OUT = Path("results/video"); OUT.mkdir(parents=True, exist_ok=True)
want = [a for a in sys.argv[1:] if not a.startswith("--")] or ["collision", "offroad", "limitation"]
if "collision" in want: attack_clip("clip1_collision", "33bae177e9c75992", "One token swap -> collision")
if "offroad" in want: attack_clip("clip2_offroad", "695990349fc551a7", "One token swap -> road departure")
if "limitation" in want: limitation_clip("clip3_limitation", "baf11c6f018d56f9")
