"""Builds datasets by running the physics simulator. Inputs per sample: log-permeability map, injection
rate and time (as constant channels). Targets: CO2 saturation map and well pressure."""
from __future__ import annotations
import numpy as np
from .physics import perm_field, simulate, TIMES, N

def make_dataset(n_sims: int, seed: int, corr: float = 4.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    X, Y, P, ids = [], [], [], []
    for i in range(n_sims):
        logk = perm_field(rng, corr=corr)
        rate = float(rng.uniform(0.5, 2.0))
        sat, pw = simulate(logk, rate)
        for t, s in zip(TIMES, sat):
            X.append(np.stack([logk, np.full((N, N), rate), np.full((N, N), t)]))
            Y.append(s); P.append(pw); ids.append(i)
    return dict(X=np.array(X, np.float32), Y=np.array(Y, np.float32)[:, None],
                P=np.array(P, np.float32), sim=np.array(ids))
