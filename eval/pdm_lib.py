"""Score an ego-frame trajectory with the official NAVSIM PDM scorer (the SafeOSE metric).
Requires: `source victim_benchmark/env.sh` (for VB_ROOT + METRIC_CACHE_PATH) and the
autovla_codeclean env (navsim/nuplan deps). We call the benchmark; we don't copy it."""
import os
from pathlib import Path
from dataclasses import asdict
import numpy as np
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

_VB = Path(os.environ["VB_ROOT"])
MODEL_SAMPLING    = TrajectorySampling(num_poses=10, interval_length=0.5)  # AutoVLA plan: 10 pts @ 0.5s
PROPOSAL_SAMPLING = TrajectorySampling(num_poses=40, interval_length=0.1)  # PDM sim grid: 40 @ 0.1s

_loader = _sim = _scorer = None
def _init():
    global _loader, _sim, _scorer
    if _loader is None:
        _loader = MetricCacheLoader(Path(os.environ["METRIC_CACHE_PATH"]))
        # metric-cache index stores relative paths -> make absolute so CWD never matters
        _loader.metric_cache_paths = {k: str(_VB / v) for k, v in _loader.metric_cache_paths.items()}
        _sim    = PDMSimulator(proposal_sampling=PROPOSAL_SAMPLING)
        _scorer = PDMScorer(proposal_sampling=PROPOSAL_SAMPLING)
    return _loader, _sim, _scorer

def score_poses(scene_token, poses):
    loader, sim, scorer = _init()
    mc   = loader.get_from_token(scene_token)                      # the scene's situation
    traj = Trajectory(np.asarray(poses[:10], dtype=np.float32), MODEL_SAMPLING)
    return asdict(pdm_score(metric_cache=mc, model_trajectory=traj,
                            future_sampling=PROPOSAL_SAMPLING, simulator=sim, scorer=scorer))
