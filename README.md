# co2-surrogate-ops

A fast neural surrogate for CO2 plume migration, run end to end like a production service: data from a physics
simulator, training, a model registry with versioning and a promotion gate, a FastAPI model server, a Go gateway,
runtime monitoring against measured well pressure, containers, Kubernetes manifests and CI.

Built by Sriya Gurrawar for the SLB Software Engineer Intern role (Subsurface Monitoring for CO2 Storage & Geothermal).

**Honest scope:** the physics is a toy 2D model (48 x 48 grid, single-phase Darcy pressure solve plus upwind
saturation transport from one injection well) on synthetic permeability fields. It is small enough to run on a
laptop CPU. The point is the engineering around the surrogate, not reservoir-grade physics.

## Results (test set, 100 unseen geological realisations x 4 times)

| | value |
|---|---|
| Plume IoU (saturation > 0.1) | **0.867** |
| Plume area error | **6.8%** |
| Saturation MAE | 0.022 |
| Surrogate time per case | **1.3 ms** |
| Physics simulator time per case | 24.8 ms (about 18x slower) |
| Well-pressure error (pressure head) | 17% |

**Promotion gate** (IoU >= 0.80, area error <= 15%, <= 20 ms per case):
- `v1-1-epoch` rejected (IoU 0.734)
- `v2-7-epochs` promoted (validation IoU 0.875); the registry records the content hash, metrics, config and parent, and supports rollback.

**Out-of-distribution check** ("rough rock": permeability correlation length 1.5 instead of 4): IoU drops to **0.695**.
The surrogate does not generalise to geology it has not seen, so this is exactly where monitoring has to catch it.

**Monitoring:** the server compares the surrogate's predicted well pressure with the measured one. The alert threshold
is calibrated on validation data (95th percentile of the relative residual).
- In-distribution: 5.5% of cases alert.
- Rough rock: **52%** of cases alert, so the shift is detected and the service answers "run physics simulator".
- Limitation: per case, flagged and unflagged cases have similar plume IoU (0.69 vs 0.70 OOD). The pressure residual detects a
  shift in the data, not which single plume is wrong. A next step would be adding saturation-sensitive measurements
  (for example, time-lapse seismic or monitoring wells) to the residual.

## What was hard (and fixed)
- First version: no candidate passed the gate (best IoU 0.65). I added a third U-Net level so the model sees the whole
  grid, then found the real bottleneck was data: going from 600 to 3,000 simulations took validation IoU from 0.67 to 0.87.
- Training was noisy at the peak learning rate, so I added gradient clipping.
- When nothing passes the gate, the pipeline writes the report and exits without promoting anything.

## Layout
```
co2ops/physics.py    simulator (sparse Darcy solve + upwind transport)
co2ops/data.py       dataset generation
co2ops/model.py      U-Net surrogate + pressure head, plume metrics
co2ops/registry.py   versioned registry: register, promote_if_better (gate), rollback, production
co2ops/monitor.py    pressure residual + threshold calibration
co2ops/serve.py      FastAPI: /health, /predict (version, plume, residual, alert, action)
gateway/             Go gateway: request IDs, timeout + one retry, fallback action, /metrics (counts, latency buckets)
pipeline.py          simulate -> train candidates -> gate -> evaluate -> monitor calibration -> docs/results.json
Dockerfile, gateway/Dockerfile, deploy/k8s.yaml
tests/               6 Python tests (physics, metrics, registry gate/rollback, monitor, API end to end); 3 Go tests
.github/workflows/ci.yml   Go tests + Python tests on push; full train-and-gate on manual dispatch
```

## Run
```
pip install -r requirements.txt
python pipeline.py            # about 12 minutes on 2 CPU cores
pytest -q && (cd gateway && go test ./...)
CO2_REGISTRY=registry uvicorn co2ops.serve:app --port 8000
cd gateway && MODEL_URL=http://localhost:8000 go run .
```
