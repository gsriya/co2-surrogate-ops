"""Model execution service: loads the registry's production model and serves predictions.
Every response carries the model version and a monitoring flag (pressure residual vs the field-measured
well pressure), so engineers know when to fall back to the physics simulator."""
from __future__ import annotations
import json, os
import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from .model import Surrogate
from .monitor import pressure_residual

REG = os.environ.get("CO2_REGISTRY", "registry")
app = FastAPI(title="co2-surrogate-ops")
_state: dict = {}

def _load() -> dict:
    idx = json.load(open(f"{REG}/index.json"))
    v = idx["production"]
    if _state.get("version") != v:
        cfg = idx["versions"][v]["config"]
        m = Surrogate(cfg["width"]); m.load_state_dict(torch.load(f"{REG}/{v}.pt")); m.eval()
        _state.update(version=v, model=m, norm=cfg["pressure_norm"], threshold=cfg["alert_threshold"])
    return _state

class Case(BaseModel):
    log_permeability: list[list[float]]      # 48 x 48, log10 k
    injection_rate: float
    time_fraction: float
    measured_well_pressure: float | None = None

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": _load()["version"]}

@app.post("/predict")
def predict(c: Case) -> dict:
    st = _load()
    k = np.asarray(c.log_permeability, np.float32)
    x = np.stack([k, np.full_like(k, c.injection_rate), np.full_like(k, c.time_fraction)])[None]
    with torch.no_grad():
        s, p = st["model"](torch.from_numpy(x))
    mu, sd = st["norm"]; p_well = float(np.exp(p.item() * sd + mu))
    out = {"model_version": st["version"], "saturation": s[0, 0].numpy().round(4).tolist(),
           "plume_area_cells": int((s[0, 0] > 0.1).sum()), "predicted_well_pressure": p_well}
    if c.measured_well_pressure is not None:
        r = float(pressure_residual(np.array([p_well]), np.array([c.measured_well_pressure]))[0])
        out.update(pressure_residual=r, alert=r > st["threshold"],
                   action="run physics simulator" if r > st["threshold"] else "surrogate OK")
    return out
