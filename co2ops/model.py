"""Surrogate: a small U-Net that maps (log-permeability, rate, time) to the CO2 saturation map,
with a second head for the well pressure used by the runtime monitor."""
from __future__ import annotations
import torch
import torch.nn as nn

def block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GELU())

class Surrogate(nn.Module):
    def __init__(self, w: int = 24) -> None:
        super().__init__()
        self.e1, self.e2, self.e3 = block(3, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.e4 = block(4 * w, 4 * w)                       # 6x6 bottleneck: sees the whole rock layer
        self.pool = nn.MaxPool2d(2)
        self.u3, self.d3 = nn.ConvTranspose2d(4 * w, 4 * w, 2, 2), block(8 * w, 4 * w)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), block(4 * w, 2 * w)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), block(2 * w, w)
        self.out = nn.Conv2d(w, 1, 1)
        self.p_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.e1(x); b = self.e2(self.pool(a)); c = self.e3(self.pool(b)); z = self.e4(self.pool(c))
        c2 = self.d3(torch.cat([self.u3(z), c], 1))
        d = self.d2(torch.cat([self.u2(c2), b], 1)); e = self.d1(torch.cat([self.u1(d), a], 1))
        return torch.sigmoid(self.out(e)), self.p_head(z).squeeze(-1)

def plume_metrics(pred, true, thr: float = 0.1) -> dict[str, float]:
    """MAE, plume IoU (cells above thr) and relative error of plume area, averaged over samples."""
    import numpy as np
    pm, tm = pred > thr, true > thr
    inter = (pm & tm).sum((1, 2, 3)); union = (pm | tm).sum((1, 2, 3))
    area_t = tm.sum((1, 2, 3)); area_p = pm.sum((1, 2, 3))
    return dict(mae=float(np.abs(pred - true).mean()), iou=float((inter / np.maximum(union, 1)).mean()),
                area_rel_err=float((np.abs(area_p - area_t) / np.maximum(area_t, 1)).mean()))
