"""Add a demo-only "scaled" mode to an artifact directory (not the shipped artifact): balanced's rule replaced by the
time-scaled score q x (1 + X (time score - mean)); the no-task, simple-request and stakes gates apply to it as to
balanced. Usage: python scripts/scaled_demo_mode.py ARTIFACT_DIR [X]"""
import json
import sys
from pathlib import Path

art, X = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
meta = json.loads((art / "router.json").read_text())
mode = {**meta["modes"]["balanced"], "name": "scaled", "time_curve": "scaled", "scale_x": X, "per_doubling": 0.0,
        "lam": 0.0, "beyond_s": 0.0, "max_gap": None,
        "notes": f"demo trial: accuracy x (1 + {X:.2f} (time score - mean)), time score = 1 - log2(slowdown)/3"}
meta["modes"]["scaled"] = mode
if "basic_modes" in meta:
    meta["basic_modes"]["scaled"] = {**mode}
(art / "router.json").write_text(json.dumps(meta, indent=2))
for name in ("no_task.json", "simple.json", "consequence.json"):
    p = art / name
    if not p.exists():
        continue
    m = json.loads(p.read_text())
    for block in (m, m.get("policy") or {}):
        if isinstance(block.get("applies_to"), list) and "balanced" in block["applies_to"] and "scaled" not in block["applies_to"]:
            block["applies_to"].append("scaled")
    p.write_text(json.dumps(m, indent=2))
print("modes:", list(meta["modes"]))
