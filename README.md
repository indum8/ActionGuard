# ActionGuard

<div align="justify">

Code and artifacts for *One Swap, Wrong Way: Attacking and Guarding a Driving VLA*, our submission to the
**NDSS SafeOSE '27 Open-Source AI Security Hackathon** (Area 03: security functions at unified control points).

**The attack.** AutoVLA plans the next 5 s as 10 action tokens. Swapping **one** token for another valid one
(chosen by our attack) drops the NAVSIM driving score (PDMS) from 0.951 to 0.009 and causes a collision or road
departure in 94% of held-out scenes.

**The defense.** ActionGuard sits between the decoder and the vehicle controller and checks every plan:
(1) an autoencoder asks *does the plan look normal?*, (2) a predictive safety check asks *what would the plan do?*
(simulated with NAVSIM's LQR tracker, the HD map and other agents at constant velocity). If either check fires,
the plan is replaced by a controlled stop. It runs as an NLIP Type-3 monitor (ECMA-430 messages over TLS).

![ActionGuard architecture](docs/architecture.png)

**Demo video (5 min):** https://youtu.be/kZjvPO6JF44

## Key results (TEST, 187 held-out navtest scenes)

| | result |
|---|---|
| One-token attack | PDMS 0.951 → **0.009**; 176/187 scenes harmful (94%) |
| ActionGuard vs this attack | **176/176** detected, 4.3% false alarms; PDMS under attack 0.009 → **0.664**; ~11 ms per plan |
| 1,000 more scenes (EXT) | 944/945 detected at 3.4% false alarms |
| Attacker who knows the guard (every swap tried, 1.7M simulations) | harmful scenes: autoencoder alone **94%**, + predictive safety **35%** (all collisions) |

## 1. Check every number (no benchmark needed, ~1 minute)

```bash
git clone https://github.com/indum8/ActionGuard.git && cd ActionGuard
pip install numpy
python scripts/verify_artifacts.py        # recomputes every number in the paper from artifacts/
```

`artifacts/` holds the trained autoencoder, the per-scene results behind every table and figure, and the figures
([artifacts/README.md](artifacts/README.md) maps each file to the paper). Checks that need AutoVLA's own data
are reported as SKIPPED.

## 2. Setup (to run the experiments)

```bash
conda env create -f env/actionguard.yml   # [ag] numpy + JAX: decoding, shortlists, autoencoder training, figures
conda env create -f env/navsim.yml        # [nv] navsim + nuplan: PDM scoring and the safety check
cp env/env.sh.example env.sh              # set VB_ROOT, then: conda activate autovla_codeclean && source env.sh
```

AutoVLA's codebook and tokens and the NAVSIM metric cache are not redistributed (licenses).
[docs/BENCHMARK_SETUP.md](docs/BENCHMARK_SETUP.md) explains how to get each one; then check the setup:

```bash
[nv] python scripts/check_setup.py        # checksums, token coverage, metric cache, one reference PDM score
[nv] python -m pytest tests               # fast library checks
```

## 3. Use ActionGuard

```python
# [nv] env with env.sh sourced
from actionguard.autoencoder_numpy import MLPAEDetector
from actionguard.guard import ActionGuard
from eval.navsim_score import _init

loader, simulator, _ = _init()
guard = ActionGuard(MLPAEDetector.load("artifacts/model/ae_mlp.npz"), simulator)
plan_to_execute, flags = guard.decide(plan, loader.get_from_token(scene_token))
# plan: (10, 3) [x, y, heading] decoded from AutoVLA's tokens (actionguard.decoder.decode_tokens)
# flags: {"ae", "offroad", "collide", "reject"}; if rejected, plan_to_execute is the controlled stop
```

## 4. NLIP monitor demo

```bash
# one-time: add the NLIP layer to a copy of the navsim env
conda create -y --name actionguard_nlip --clone autovla_codeclean && conda activate actionguard_nlip
pip install -r env/nlip_requirements.txt -c <(echo numpy==1.26.4)
pip install --no-deps --ignore-requires-python -r env/nlip_git.txt
bash scripts/make_dev_cert.sh             # dev certificate + planner token in certs/

python scripts/serve_nlip.py --port 8443 --tls-cert certs/dev.crt --tls-key certs/dev.key --token-file certs/planner.token &
python scripts/nlip_demo.py --url https://127.0.0.1:8443/nlip/ --cafile certs/dev.crt --token-file certs/planner.token
```

The client sends AutoVLA's nominal and attacked plans for TEST scenes: nominal plans are allowed, attacked plans are
rewritten to a controlled stop, malformed or unauthenticated messages are rejected, and every decision goes to the
audit log. A recorded run is in `artifacts/demo/`; `bash scripts/nlip_video_demo.sh` runs the same demo side by side
in tmux. ETHICS.md and SECURITY.md are the statements ECMA-434 Profile 1 asks for.

## 5. Reproduce the paper

Run from the repo root (`[ag]` / `[nv]` = which env). Results go to `results/`.

| paper | command |
|---|---|
| splits and nominal scores | `[nv] python scripts/01_score_nominal.py` · `python scripts/02_make_splits.py` (splits are already in `data/splits/`) |
| attack (Table 2) | `[ag] SPLIT=test python scripts/04_attack_shortlist.py` → `[nv] SPLIT=test python scripts/05_attack_score.py` |
| autoencoder | `[ag] python scripts/06_build_ae_trainset.py` → `python scripts/07_ae_sweep.py` (DEV) → `python scripts/08_train_autoencoder.py` |
| safety-check calibration (DEV) | `[nv] python scripts/09_score_calibration_plans.py` → `python scripts/10_calibrate_safety_check.py` |
| ActionGuard vs the attack (Table 3) | `[nv] python scripts/11_eval_guard_unaware.py test` |
| physics baseline | `[nv] SPLIT=test python scripts/12_eval_physics_baseline.py` |
| EXT (1,000 scenes) | `[nv] python scripts/03_make_ext_split.py` → `[ag] EXCLUDE=dev,test,ext OUT=results/ae_train_ext.npy python scripts/06_build_ae_trainset.py` → `[ag] TRAIN=results/ae_train_ext.npy OUT=results/ae_mlp_ext.npz python scripts/08_train_autoencoder.py` → `[ag] SPLIT=ext python scripts/04_attack_shortlist.py` → `[nv] SPLIT=ext python scripts/05_attack_score.py` → `[nv] MODEL=results/ae_mlp_ext.npz python scripts/11_eval_guard_unaware.py ext` |
| guard-aware attacker (Figure 4) | `[nv] SPLIT=test python scripts/13_attack_guard_aware.py` → `[nv] python scripts/14_eval_guard_aware_safety.py test` → `[nv] SPLIT=test python scripts/15_eval_guard_aware_physics.py` → `[ag] python scripts/16_summarize_guard_aware.py test` |
| latency | `[nv] OMP_NUM_THREADS=1 python scripts/17_latency.py` |
| figures 2–4 | `[ag] python scripts/18_make_figures.py` · `[nv] python scripts/22_fig_scenarios.py` |
| artifacts | `[ag] python scripts/20_export_artifacts.py` → `python scripts/verify_artifacts.py` |
| demo video clips | `[nv] python scripts/23_video_scenarios.py` (add `--nlip` in the `actionguard_nlip` env) |

DEV runs use `SPLIT=dev` / `dev`. The guard-aware attack takes 1 to 3 hours per split on a 48-core machine.

## Code

```
actionguard/  decoder.py (tokens -> poses)  attack.py  features.py  autoencoder.py / autoencoder_numpy.py
              safety.py (predictive safety check)  guard.py (ActionGuard + controlled stop)
              physics.py (baseline)  nlip_monitor.py (NLIP Type-3 monitor)
eval/         navsim_score.py (official NAVSIM PDM scorer)
scripts/      every experiment (table above)     tests/  library checks     env/  environments
```

## Limitations

The attacker swaps one valid token and knows the tokens (and, for the guard-aware attack, the guard). ActionGuard is
assumed to run in a trusted domain. The safety check predicts other agents at constant velocity, so it cannot
foresee sudden turns or braking; the remaining 35% are all collisions. The controlled stop is not verified safe
in live traffic. Results are open-loop on NAVSIM.

MIT license (see `LICENSE`). No AutoVLA code is included.

</div>
