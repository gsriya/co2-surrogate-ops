"""Minimal model registry: every trained model is stored under a content-hash version with its metrics,
data/config fingerprint and parent version. A model is promoted to 'production' only if it passes the
quality gate and beats the current production model; rollback restores the previous one."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import torch

class Registry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "index.json"
        if not self.index.exists():
            self.index.write_text(json.dumps({"versions": {}, "production": None, "history": []}, indent=2))

    def _load(self) -> dict: return json.loads(self.index.read_text())
    def _save(self, d: dict) -> None: self.index.write_text(json.dumps(d, indent=2))

    def register(self, model: torch.nn.Module, metrics: dict, config: dict) -> str:
        buf = b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())
        version = hashlib.sha256(buf).hexdigest()[:12]
        torch.save(model.state_dict(), self.root / f"{version}.pt")
        d = self._load()
        d["versions"][version] = dict(metrics=metrics, config=config, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                      parent=d["production"])
        self._save(d)
        return version

    def promote_if_better(self, version: str, gate: dict, key: str = "iou") -> tuple[bool, str]:
        """Gate: every metric in `gate` must be met (min for iou, max for errors/latency); then the
        candidate must beat production on `key`."""
        d = self._load(); m = d["versions"][version]["metrics"]
        for name, limit in gate.items():
            ok = m[name] >= limit if name in ("iou",) else m[name] <= limit
            if not ok:
                return False, f"rejected: {name}={m[name]:.4g} fails gate {limit}"
        prod = d["production"]
        if prod and d["versions"][prod]["metrics"][key] >= m[key]:
            return False, f"rejected: {key} {m[key]:.4f} does not beat production {prod} ({d['versions'][prod]['metrics'][key]:.4f})"
        d["history"].append(prod); d["production"] = version; self._save(d)
        return True, f"promoted {version} (previous: {prod})"

    def rollback(self) -> str | None:
        d = self._load()
        if not d["history"]:
            return None
        d["production"] = d["history"].pop(); self._save(d)
        return d["production"]

    def production(self) -> str | None: return self._load()["production"]
