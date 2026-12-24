"""End-to-end pipeline (what CI runs): simulate data -> train candidates -> evaluate -> registry gate ->
monitoring calibration -> report. Writes docs/results.json. About 12 minutes on 2 CPU cores."""
from __future__ import annotations
import json, time, shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from co2ops.data import make_dataset
from co2ops.model import Surrogate, plume_metrics
from co2ops.physics import perm_field, simulate
from co2ops.registry import Registry
from co2ops.monitor import pressure_residual, calibrate_threshold

torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
GATE = {"iou": 0.80, "area_rel_err": 0.15, "ms_per_case": 20.0}

def load(name, n, seed, corr=4.0):
    f = Path(f"data/{name}.npz")
    if f.exists():
        return dict(np.load(f))
    f.parent.mkdir(exist_ok=True); d = make_dataset(n, seed, corr); np.savez_compressed(f, **d); return d

t0 = time.time()
train, val = load("train", 3000, 1), load("val", 100, 2)
test, ood = load("test", 100, 3), load("ood_rough_rock", 100, 4, corr=1.5)
print(f"data: {len(train['X'])} train samples, simulated in {time.time()-t0:.0f}s")
pmu, psd = np.log(train["P"]).mean(), np.log(train["P"]).std()

def predict(m, d, bs=256):
    m.eval(); S, P = [], []
    with torch.no_grad():
        for i in range(0, len(d["X"]), bs):
            s, p = m(torch.from_numpy(d["X"][i:i + bs])); S.append(s.numpy()); P.append(np.exp(p.numpy() * psd + pmu))
    return np.concatenate(S), np.concatenate(P)

def fit(epochs, width, seed):
    torch.manual_seed(seed); m = Surrogate(width)
    X, Y = torch.from_numpy(train["X"]), torch.from_numpy(train["Y"])
    Pn = torch.from_numpy(((np.log(train["P"]) - pmu) / psd).astype(np.float32))
    opt = torch.optim.AdamW(m.parameters(), 2e-3); steps = epochs * (len(X) // 32)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    m.train(); g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X) - 31, 32):
            b = perm[i:i + 32]; s, p = m(X[b])
            loss = F.binary_cross_entropy(s, Y[b]) + 0.1 * F.mse_loss(p, Pn[b])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        print(f"  width {width} epoch {ep+1}/{epochs} loss {loss.item():.4f}", flush=True)
    return m

def evaluate(m, d):
    S, P = predict(m, d)
    t = time.perf_counter(); predict(m, {"X": d["X"][:200]}); ms = (time.perf_counter() - t) / 200 * 1e3
    return dict(plume_metrics(S, d["Y"]), ms_per_case=ms,
                pressure_rel_err=float(np.mean(np.abs(P - d["P"]) / d["P"])))

shutil.rmtree("registry", ignore_errors=True); reg = Registry("registry")
R: dict = {"gate": GATE, "candidates": []}
for name, ep, w in (("v1-1-epoch", 1, 16), ("v2-7-epochs", 7, 16)):
    print("training", name, flush=True)
    m = fit(ep, w, seed=len(name)); met = evaluate(m, val)
    v = reg.register(m, met, {"name": name, "epochs": ep, "width": w, "train_sims": 3000})
    ok, msg = reg.promote_if_better(v, GATE)
    R["candidates"].append(dict(name=name, version=v, val=met, promoted=ok, decision=msg)); print(" ", msg, flush=True)

prod = reg.production()
if prod is None:
    json.dump(R, open("docs/results.json", "w"), indent=2); raise SystemExit("no candidate passed the gate")
cfg = json.load(open("registry/index.json"))["versions"][prod]["config"]
best = Surrogate(cfg["width"]); best.load_state_dict(torch.load(f"registry/{prod}.pt")); best.eval()
R["production"] = prod
R["test_in_distribution"] = evaluate(best, test)
R["test_rough_rock_ood"] = evaluate(best, ood)

# physics vs surrogate time per case (same 50 cases)
rng = np.random.default_rng(9); ks = [perm_field(rng) for _ in range(50)]
t = time.perf_counter(); [simulate(k, 1.0) for k in ks]; phys_ms = (time.perf_counter() - t) / 50 * 1e3
R["physics_ms_per_case"] = phys_ms

# monitoring: threshold from validation, alert rates and error of flagged vs unflagged predictions
Sv, Pv = predict(best, val); thr = calibrate_threshold(pressure_residual(Pv, val["P"]))
mon = {"threshold_rel_residual": thr}
for name, d in (("test_in_distribution", test), ("test_rough_rock_ood", ood)):
    S, P = predict(best, d); res = pressure_residual(P, d["P"]); flag = res > thr
    iou_each = [plume_metrics(S[i:i+1], d["Y"][i:i+1])["iou"] for i in range(len(S))]
    iou_each = np.array(iou_each)
    mon[name] = dict(alert_rate=float(flag.mean()),
                     iou_flagged=float(iou_each[flag].mean()) if flag.any() else None,
                     iou_not_flagged=float(iou_each[~flag].mean()) if (~flag).any() else None)
R["monitoring"] = mon
idx = json.load(open("registry/index.json"))
idx["versions"][prod]["config"].update(pressure_norm=[float(pmu), float(psd)], alert_threshold=thr)
json.dump(idx, open("registry/index.json", "w"), indent=2)
Path("docs").mkdir(exist_ok=True)
json.dump(R, open("docs/results.json", "w"), indent=2)
np.savez_compressed("docs/viz_cases.npz", X=test["X"][:16], Y=test["Y"][:16], S=predict(best, {"X": test["X"][:16]})[0])
print(json.dumps(R, indent=2))
