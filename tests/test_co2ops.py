import json
import numpy as np
import torch
from co2ops.physics import perm_field, pressure, simulate, N, WELL
from co2ops.model import Surrogate, plume_metrics
from co2ops.registry import Registry
from co2ops.monitor import pressure_residual, calibrate_threshold

def test_pressure_peaks_at_well_and_is_zero_at_edges():
    p = pressure(np.zeros((N, N)), 1.0)
    assert p.argmax() == WELL[0] * N + WELL[1] and p.min() >= 0

def test_plume_grows_over_time_and_with_rate():
    k = perm_field(np.random.default_rng(0))
    s1, _ = simulate(k, 1.0); s2, _ = simulate(k, 2.0)
    areas = [(s > 0.1).sum() for s in s1]
    assert all(a < b for a, b in zip(areas, areas[1:])) and (s2[-1] > 0.1).sum() > areas[-1]

def test_metrics_perfect_prediction():
    y = np.random.rand(3, 1, 8, 8); m = plume_metrics(y, y)
    assert m["iou"] == 1.0 and m["mae"] == 0.0 and m["area_rel_err"] == 0.0

def test_registry_gate_promote_and_rollback(tmp_path):
    reg = Registry(tmp_path)
    a = reg.register(Surrogate(4), {"iou": 0.9, "area_rel_err": 0.1}, {"width": 4})
    assert reg.promote_if_better(a, {"iou": 0.8})[0] and reg.production() == a
    torch.manual_seed(1); b = reg.register(Surrogate(4), {"iou": 0.85, "area_rel_err": 0.1}, {"width": 4})
    ok, msg = reg.promote_if_better(b, {"iou": 0.8})
    assert not ok and "does not beat production" in msg
    torch.manual_seed(2); c = reg.register(Surrogate(4), {"iou": 0.95, "area_rel_err": 0.1}, {"width": 4})
    assert reg.promote_if_better(c, {"iou": 0.8})[0] and reg.rollback() == a

def test_monitor_threshold():
    r = pressure_residual(np.array([1.0, 1.1, 2.0]), np.array([1.0, 1.0, 1.0]))
    assert np.allclose(r, [0, 0.1, 1.0]) and abs(calibrate_threshold(np.linspace(0, 1, 101)) - 0.95) < 1e-9

def test_service_end_to_end(tmp_path, monkeypatch):
    reg = Registry(tmp_path); torch.manual_seed(0)
    v = reg.register(Surrogate(4), {"iou": 0.9, "area_rel_err": 0.1}, {"width": 4, "pressure_norm": [0.0, 1.0], "alert_threshold": 0.2})
    reg.promote_if_better(v, {"iou": 0.5})
    monkeypatch.setenv("CO2_REGISTRY", str(tmp_path))
    import importlib, co2ops.serve as serve
    importlib.reload(serve)
    from fastapi.testclient import TestClient
    cl = TestClient(serve.app)
    assert cl.get("/health").json()["model_version"] == v
    out = cl.post("/predict", json={"log_permeability": np.zeros((N, N)).tolist(), "injection_rate": 1.0,
                                    "time_fraction": 0.5, "measured_well_pressure": 1000.0}).json()
    assert out["model_version"] == v and len(out["saturation"]) == N and out["alert"] is True
