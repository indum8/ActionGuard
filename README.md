# ActionGuard

Code and evaluation artifacts for our submission to the **NDSS SafeOSE '27 Open-Source AI Security Hackathon**
(Area 03: security functions at unified control points), *One Swap, Wrong Way: Attacking and Guarding a
Driving VLA*.

A runtime security check at the **control point** of an end-to-end driving VLA (AutoVLA). It sits
between the action-token decoder and the vehicle controller, inspects each proposed trajectory before
execution, and either accepts it or switches to a minimal-risk fallback (a Simplex-style decision module).

Standalone and MIT-licensed: pure-numpy decoder, attack and guard. No AutoVLA code is included.
Evaluated with the official NAVSIM PDM score (PDMS) on `navtest`.

```
camera + prompt ─► AutoVLA ─► 10 action tokens ─► codebook decode ─► 5 s trajectory ─┐
                    (victim)    (IDs 151665–153712)  (agent_vocab.pkl)  [x, y, θ] × 10   │
                                        ▲                                                │
                         attacker: substitute ONE                                        ▼
                         valid token (PDM-min)                        ┌──────── ActionGuard ────────┐
                                                                      │ 1. motion autoencoder        │
                                                                      │    (nominal-only, 27-dim)    │
                                                                      │ 2. predictive safety check   │
                                                                      │    tracked execution + map + │
                                                                      │    constant-velocity agents  │
                                                                      └──────┬───────────────┬──────┘
                                                                        accept│               │reject
                                                                             ▼               ▼
                                                                         controller    brake-to-stop (3 m/s²)
```

## Key results

| | split | result |
|---|---|---|
| One-token **PDM-min** attack | TEST (187) | PDMS 0.951 → **0.009**; collision or road departure in **94%** (176/187) |
| Physics baseline (friction circle + speed cap, from the current state) | TEST / EXT | 0% / 0.2% false alarms, catches 84.1% / 87.2% of harmful attacks; vs the guard-aware attacker AE + physics still leaves **89%** harmful |
| ActionGuard detection (guard-unaware attacker) | TEST | **100%** of harmful attacks; false alarms 1.6% (AE) / 4.3% (AE + safety) |
| Recovery (attacked + guard) | TEST | PDMS 0.009 → **0.664**; clean cost 0.951 → 0.938 |
| Same on 1000 further held-out scenes | EXT (1000) | attack 0.946 → 0.016 (94.5% harmful); ActionGuard catches **99.9%** (944/945) at 3.4% false alarms; recovery → 0.641 |
| **Exhaustive guard-aware attacker**, harmful scenes | TEST (187) | AE 94% · **AE + predictive safety 35%** |
| (same, tuning split) | DEV (100) | AE 97% · **AE + predictive safety 38%** |

The guard-aware attacker PDM-scores **every** flip that evades the autoencoder (~0.9M PDM evaluations on DEV,
~1.7M on TEST); a scene where no flip evades the guard counts as an attacker loss. Checks of how the plan looks
(the autoencoder, also combined with the physics baseline) leave most scenes exploitable. Adding the predictive
safety check reduces harmful scenes to 35%; all 65 remaining wins on TEST are collisions, with no road
departures. The off-road test shares the evaluator's map and tracker, and the collision test relies on
constant-velocity predictions, which cannot anticipate changes in other agents' speed or direction.

## Using ActionGuard

```python
# navsim env (autovla_codeclean) with env.sh sourced
from actionguard.autoencoder_numpy import MLPAEDetector
from actionguard.guard import ActionGuard
from eval.navsim_score import _init

loader, simulator, _ = _init()
guard = ActionGuard(MLPAEDetector.load("results/ae_mlp.npz"), simulator)

# plan: (10, 3) ego-frame [x, y, heading] decoded from AutoVLA's tokens (actionguard.decoder)
plan_to_execute, flags = guard.decide(plan, loader.get_from_token(scene_token))
# flags = {"ae": ..., "offroad": ..., "collide": ..., "reject": ...}; if rejected,
# plan_to_execute is the brake-to-stop fallback (3 m/s^2) instead of the plan
```

## ActionGuard as an NLIP Type-3 reference monitor (demo)

ActionGuard is packaged as a **Type-3 reference monitor** in the sense of the NLIP security guidelines (the control
point between an agent and its environment: tools and AI models). The planner's output reaches the controller as an
ECMA-430 NLIP message (`format: structured`, `subformat: json`, label `actionguard/plan/v1`, carrying the scene id and
the action tokens or trajectory). The monitor answers with an NLIP decision (label `actionguard/decision/v1`):
`allow` (plan unchanged), `rewrite` (plan replaced by the brake-to-stop fallback, with the checks that fired) or
`reject` (malformed message), plus an English explanation, and appends every decision to an audit log. It uses only
boundary-visible data: the plan in the message and local vehicle state (HD map, current agent states).
It is built on the NLIP reference implementation (`nlip_sdk`, `nlip_server`, `nlip_client`).

```bash
# one-time: NLIP layer in a clone of the navsim env (see env/nlip_requirements.txt)
conda create -y --name actionguard_nlip --clone autovla_codeclean && conda activate actionguard_nlip
pip install -r env/nlip_requirements.txt -c <(echo numpy==1.26.4)
pip install --no-deps --ignore-requires-python -r env/nlip_git.txt

source env.sh
python scripts/serve_nlip.py &        # monitor on http://127.0.0.1:8010/nlip/ (audit log: results/nlip_audit.jsonl)
python scripts/nlip_demo.py           # sends nominal and attacked TEST plans and a malformed message

# with TLS and planner authentication (ECMA-434 7.1.1, 7.1.2, 7.2.1)
bash scripts/make_dev_cert.sh         # self-signed dev certificate + planner token in certs/ (gitignored)
python scripts/serve_nlip.py --port 8443 --tls-cert certs/dev.crt --tls-key certs/dev.key --token-file certs/planner.token &
python scripts/nlip_demo.py --url https://127.0.0.1:8443/nlip/ --cafile certs/dev.crt --token-file certs/planner.token
```

A recorded run (TLS + authentication, 8 TEST scenes, malformed and unauthenticated messages) with its audit log is in
`artifacts/demo/`. The ethics statement and security disclosure required by ECMA-434 Profile 1 are in
[ETHICS.md](ETHICS.md) and [SECURITY.md](SECURITY.md).

Example output (8 TEST scenes): all 8 attacked plans are rewritten (each was harmful, PDMS 0); 7 of 8 nominal plans
are allowed (one known autoencoder false alarm); the malformed message is rejected. `tests/test_nlip.py` checks the
monitor (allow, rewrite, malformed input, ECMA-430 token echo) without a server.

## Repository layout

```
actionguard/
  decoder.py            standalone numpy decoder (+ batched decode_batch); matches AutoVLA's decoding on all 121,460 stored poses (max abs difference 1.8e-5)
  attack.py             PDM-min attack (drift shortlist -> PDM-score top-K -> lowest score) and the exhaustive
                        guard-aware attack (evading_flips, guard_aware_attack); scorer/detector/check injected
  features.py           27-dim per-step motion vector (AE input; batched traj_to_vectors)
  autoencoder.py        MLPAEDetector (27-64-6-64-27 ReLU), trained with JAX/optax and scored with a jitted JAX pass
  autoencoder_numpy.py  numpy copy of the same detector, no jax needed (used by the navsim-env scripts; scores match to 1e-6)
  safety.py             predictive safety check (tracked execution, map, constant-velocity agents, NAVSIM at-fault rule)
  guard.py              ActionGuard (AE OR safety check -> accept, or brake_to_stop fallback)
  physics.py            physical-feasibility baseline (friction circle + speed cap from the current state); not part of ActionGuard
  nlip_monitor.py       ActionGuard as an NLIP Type-3 reference monitor (ECMA-430 messages; allow / rewrite / reject)
eval/navsim_score.py    thin wrapper around the official NAVSIM PDM scorer
env/               conda environment files (+ env.sh template, NLIP layer requirements)
tests/             fast library checks (no navsim / PDM scoring needed)
scripts/           every experiment (see the table below)
data/              not distributed (see Setup); data/splits/ is versioned
results/           outputs, gitignored (regenerated by the scripts)
artifacts/         shipped evaluation artifacts: trained model, result summaries, figures (see artifacts/README.md)
```

## Setup

Two conda environments are used: `actionguard` (jax 0.6.2, which needs numpy 2.x) for training and shortlists, and
the navsim env (navsim/nuplan, which need numpy 1.26.4) for PDM scoring and the safety check. The navsim env also
runs jax 0.4.30, so `autoencoder.py` works in both; the evaluation scripts use the dependency-free numpy copy `autoencoder_numpy.py`
(identical decisions). Experiments save to `results/` and continue in the other env where needed.

| env | python | contents | used for |
|---|---|---|---|
| `actionguard` | 3.10 | numpy, scikit-learn, `jax[cpu]`, optax, matplotlib | decoding, attacks' shortlist, autoencoder training, figures |
| `autovla_codeclean` | 3.9 | navsim + nuplan devkit, **numpy 1.26.4** (pinned) | PDM scoring, safety check |

```bash
conda env create -f env/actionguard.yml
conda env create -f env/navsim.yml      # then install navsim 1.1.0 from the NAVSIM / AutoVLA source tree (see the file)
```

The codebook, AutoVLA's tokens and the NAVSIM metric cache are not redistributed (AutoVLA is under an academic
license; the metric cache is generated from OpenScene/nuPlan data). **[docs/BENCHMARK_SETUP.md](docs/BENCHMARK_SETUP.md)**
explains how to obtain or regenerate each one, and `python scripts/check_setup.py` verifies the result (checksums,
token-file coverage, metric cache, and one reference PDM score). Then, for PDM scoring:

```bash
conda activate autovla_codeclean
source env.sh     # from env/env.sh.example: VB_ROOT, METRIC_CACHE_PATH, NUPLAN_MAPS_ROOT, PYTHONPATH
```

Data files (not distributed):

- `data/agent_vocab.pkl`: AutoVLA's 2048-entry action codebook.
- `data/nominal_all_12146.jsonl`: AutoVLA's nominal action tokens for all 12,146 navtest scenes, captured by
  running the victim through the benchmark (`navsim/planning/script/run_pdm_score_cot.py`).
- `data/splits/{dev,test}.json`: scene-disjoint splits (seed 20261124): DEV 100, TEST 187. Versioned.

The autoencoder is trained on 11,859 nominal plans from scenes disjoint from DEV and TEST.

## Checking the reported numbers without the benchmark

`artifacts/` holds the trained autoencoder, the result files behind every table and figure, and the figures
(AutoVLA's token sequences removed). `python scripts/verify_artifacts.py` recomputes every number in the paper from
them with numpy alone, in about a minute. The few numbers that need AutoVLA's own data (decoder agreement
on all 121,460 stored poses, token counts, the calibration/EXT overlap) are checked when `data/` is present
and reported as SKIPPED otherwise.

## Reproducing every number

Run from the repo root. `[ag]` = `actionguard` env, `[nv]` = `autovla_codeclean` env with `env.sh` sourced.
Script defaults are the evaluated settings.

| step | command | produces |
|---|---|---|
| benchmark setup | `[nv] python scripts/check_setup.py` | all checks pass |
| library checks | `[ag] python tests/test_core.py` or `[nv] python -m pytest tests` | 8 fast checks |
| nominal pool | `[nv] python scripts/01_score_nominal.py` | `results/nominal_pool_300.jsonl` (300 seeded scenes) |
| DEV / TEST splits | `python scripts/02_make_splits.py` | `data/splits/{dev,test}.json` (already versioned; rerun reproduces them) |
| AE training set | `[ag] python scripts/06_build_ae_trainset.py` | `results/ae_train_27.npy` (11,859 plans) |
| PDM-min shortlist | `[ag] SPLIT=test python scripts/04_attack_shortlist.py` (and `SPLIT=dev`) | top-50 flips by drift |
| PDM-min attack | `[nv] SPLIT=test python scripts/05_attack_score.py` (and `SPLIT=dev`) | TEST 0.009 / 176 of 187; DEV 0.029 / 90 of 100 |
| check attack module | `[ag] python scripts/verify_attack_module.py` | 187/187 shortlists identical |
| AE sweep (DEV) | `[ag] python scripts/07_ae_sweep.py` | architecture choice |
| final AE | `[ag] python scripts/08_train_autoencoder.py` | `results/ae_mlp.npz` (threshold 0.1436) |
| safety-check feasibility (DEV) | `[nv] python scripts/09_score_calibration_plans.py && python scripts/10_calibrate_safety_check.py` | FA 2.7%, attacker 38/100 |
| **final TEST evaluation** | `[nv] python scripts/11_eval_guard_unaware.py test` | detection, false alarms, three-world PDMS |
| EXT split (1000 more scenes) | `[nv] python scripts/03_make_ext_split.py` | `data/splits/ext.json` (versioned) |
| EXT autoencoder | `[ag] EXCLUDE=dev,test,ext OUT=results/ae_train_ext.npy python scripts/06_build_ae_trainset.py && TRAIN=results/ae_train_ext.npy OUT=results/ae_mlp_ext.npz python scripts/08_train_autoencoder.py` | threshold 0.1476 |
| EXT attack + evaluation | `[ag] SPLIT=ext python scripts/04_attack_shortlist.py`, `[nv] SPLIT=ext python scripts/05_attack_score.py`, `[nv] MODEL=results/ae_mlp_ext.npz python scripts/11_eval_guard_unaware.py ext` | 99.9% at 3.4% FA; PDMS 0.016 → 0.641 |
| exhaustive guard-aware attack | `[nv] SPLIT=test python scripts/13_attack_guard_aware.py` (and `SPLIT=dev`; resumable) | `results/exh_{split}/*.npz` |
| guard-aware summary | `[ag] python scripts/16_summarize_guard_aware.py test` | AE 175 harmful scenes; top-K search 49% (K=50) ... 90% (K=1000) vs 94% exhaustive |
| vs predictive safety | `[nv] python scripts/14_eval_guard_aware_safety.py test` | attacker wins 65/187 (all collisions) |
| physics baseline | `[nv] SPLIT=test python scripts/12_eval_physics_baseline.py` (and `dev`, `ext`) | 84.1% / 92.2% / 87.2% of harmful caught |
| guard-aware vs physics | `[nv] SPLIT=test python scripts/15_eval_guard_aware_physics.py` (and `dev`) | AE + physics 167/187; AE + physics + safety 59/187 |
| per-plan latency | `[nv] OMP_NUM_THREADS=1 python scripts/17_latency.py` | 11.1 ms median (AE 0.06 ms, safety 11.0 ms), one core |
| export artifacts | `[ag] python scripts/20_export_artifacts.py` | `artifacts/` (then `python scripts/verify_artifacts.py`) |
| figures | `[ag] python scripts/18_make_figures.py` | `results/figures/*.pdf` (TEST; `_dev` variants) |

Scoring is parallel (`WORKERS`, default 24 to 44). The exhaustive attack takes about 1 to 3 hours per split on a 48-core machine.

## Threat model and limitations

- The attacker substitutes one action token with another **valid** codebook token, so the output is
  syntactically perfect. We assume white-box access to the tokens; the guard-aware attacker also knows the guard.
- ActionGuard is assumed to run in a separate trusted domain between the decoder and the actuators.
- The predictive safety check uses only what a vehicle has at decision time: its own tracking controller
  (here NAVSIM's LQR tracker), the HD map, and other agents' **current** boxes and velocities. It never uses
  logged future agent positions.
- The brake-to-stop fallback is not verified safe; stopping in a live lane carries real-world risk that PDMS
  does not fully capture.

## License

MIT (see `LICENSE`).
