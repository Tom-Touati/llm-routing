"""Package a trained router + basic router + fitted modes into artifacts/router/."""
from __future__ import annotations

import json
from pathlib import Path

from .arms import Pool
from .io_utils import repo_path
from .modes_fit import fit_modes
from .routers.base import QualityRouter, RouterData


def package(router: QualityRouter, basic: QualityRouter | None, fit_data: RouterData, val: RouterData, pool: Pool,
            out_dir: str | Path | None = None, provenance: dict | None = None, fast_budget_s: float | None = None) -> Path:
    out = Path(out_dir or repo_path("artifacts", "router"))
    out.mkdir(parents=True, exist_ok=True)
    # Modes are fitted on validation with the router trained on train only (caller's responsibility
    # to pass a router fitted on train for this call); the shipped router is then refit on fit_data.
    modes, info = fit_modes(router, val, pool, fast_budget_s=fast_budget_s)
    shipped = router.clone().fit(fit_data)
    shipped.save(out / "router.pkl")
    if basic is not None:
        basic.clone().fit(fit_data).save(out / "basic.pkl")
    meta = {
        "router_name": shipped.name, "basic_name": None if basic is None else basic.name,
        "arm_ids": list(fit_data.arm_ids), "n_train": len(fit_data),
        "modes": {k: v.to_dict() for k, v in modes.items()}, "mode_fit": info,
        "embedder": pool.embedder, **(provenance or {}),
    }
    (out / "router.json").write_text(json.dumps(meta, indent=2, default=str))
    return out
