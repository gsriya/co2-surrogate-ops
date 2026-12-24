"""Slow 'reference' simulator: CO2 injected at a well spreads through a heterogeneous rock layer.

1. Random log-permeability field (Gaussian random field, smoothed white noise).
2. Steady Darcy pressure: div(k grad p) = q, with the injector at the centre and fixed pressure on the edges.
3. CO2 saturation advected by the Darcy velocity with an explicit upwind scheme (plume front).
The well pressure is the 'surface measurement' used for monitoring.
A deliberately simple 2D toy, not a reservoir simulator."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import gaussian_filter

N = 48                      # grid cells per side
WELL = (N // 2, N // 2)
TIMES = (0.25, 0.5, 0.75, 1.0)   # fractions of the injection period that are saved

def perm_field(rng: np.random.Generator, corr: float = 4.0, sigma: float = 1.0) -> np.ndarray:
    """log10 permeability, mean 0, correlation length ~corr cells."""
    f = gaussian_filter(rng.normal(size=(N, N)), corr, mode="wrap")
    return sigma * (f - f.mean()) / (f.std() + 1e-9)

def pressure(logk: np.ndarray, rate: float) -> np.ndarray:
    """Solve div(k grad p) = -rate at the well, p = 0 on the boundary (5-point finite volume)."""
    k = 10.0 ** logk
    idx = np.arange(N * N).reshape(N, N)
    rows, cols, vals = [], [], []
    b = np.zeros(N * N)
    for i in range(N):
        for j in range(N):
            r = idx[i, j]
            diag = 0.0
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, c = i + di, j + dj
                if 0 <= a < N and 0 <= c < N:
                    t = 2 * k[i, j] * k[a, c] / (k[i, j] + k[a, c])   # harmonic mean transmissibility
                    rows.append(r); cols.append(idx[a, c]); vals.append(-t); diag += t
                else:
                    diag += 2 * k[i, j]                               # Dirichlet p = 0 at the edge
            rows.append(r); cols.append(r); vals.append(diag)
    b[idx[WELL]] = rate
    A = sp.csr_matrix((vals, (rows, cols)), shape=(N * N, N * N))
    return spla.spsolve(A, b).reshape(N, N)

def simulate(logk: np.ndarray, rate: float, t_end: float = 400.0) -> tuple[np.ndarray, float]:
    """Constant injection at the well up to physical time t_end. Returns saturation maps at TIMES
    (len(TIMES) x N x N) and the well pressure (the 'surface' measurement)."""
    k = 10.0 ** logk
    p = pressure(logk, rate)
    kx = 2 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1]); vx = -kx * (p[:, 1:] - p[:, :-1])
    ky = 2 * k[1:, :] * k[:-1, :] / (k[1:, :] + k[:-1, :]); vy = -ky * (p[1:, :] - p[:-1, :])
    vmax = max(np.abs(vx).max(), np.abs(vy).max())
    steps = int(np.ceil(t_end * vmax / 0.4))
    dt = t_end / steps
    s = np.zeros((N, N)); out = []
    save = {max(0, int(round(t * steps)) - 1) for t in TIMES}
    for n in range(steps):
        s[WELL] = 1.0                                             # constant injection
        fx = np.where(vx > 0, vx * s[:, :-1], vx * s[:, 1:])     # upwind fluxes
        fy = np.where(vy > 0, vy * s[:-1, :], vy * s[1:, :])
        ds = np.zeros_like(s)
        ds[:, :-1] -= fx; ds[:, 1:] += fx
        ds[:-1, :] -= fy; ds[1:, :] += fy
        s = np.clip(s + dt * ds, 0, 1)
        if n in save:
            out.append(s.copy())
    return np.stack(out), float(p[WELL])
