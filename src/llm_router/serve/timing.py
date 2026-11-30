"""How predicted answer lengths become seconds on the machine that runs the demo.

Two timings, chosen with `--timing`:

  relative (default)  Decisions use the reference speed profile (artifacts/cpu_profile.json, the machine the router
                      was evaluated on), so every laptop makes the same choices as the evaluation and uses the models
                      in the same proportions, however fast or slow it is. `llm-router bench` measures this machine
                      and stores one speed factor; predicted seconds are shown in this machine's time.
  absolute            Decisions use this machine's measured speeds, with the two speed-dependent mode settings
                      refitted on the shipped calibration set: the balanced quality-per-second rate (knee of the
                      quality-latency curve) and the fast planning budget for the "90% within 11.8 s" promise.
                      A model that is relatively fast here gets used more.

Files: artifacts/cpu_profile.local.json (this machine's speeds, written by bench_cpu.py) and
artifacts/router/local_calibration.json (written by `MachineCalibration.fit`). Both are local, never committed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..arms import Pool, load_pool
from ..eval import curves as C
from ..io_utils import repo_path
from ..policy import ModeConfig, arm_mask, decide, predicted_latency
from ..routers.base import Prediction

TIMINGS = ("relative", "absolute")
LOCAL_PROFILE = repo_path("artifacts", "cpu_profile.local.json")
CALIBRATION_FILE = "local_calibration.json"
SPEED_MODES = ("fast", "balanced")          # the modes whose settings depend on seconds


@dataclass
class Timing:
    kind: str                      # "relative" or "absolute"
    pool: Pool                     # speed profile the decisions use
    modes: dict[str, ModeConfig]   # mode settings the decisions use
    scale: float = 1.0             # decision seconds x scale + offset[model] = this machine's seconds
    calibrated: bool = False       # False: no `llm-router bench` on this machine yet
    offset: dict | None = None     # per-model fixed cost per call here, minus the reference's (scaled)

    def offset_row(self, arm_ids: list[str]) -> np.ndarray:
        return np.array([(self.offset or {}).get(a, 0.0) for a in arm_ids])

    @classmethod
    def load(cls, art_dir: Path, arm_ids: list[str], modes: dict[str, ModeConfig], kind: str = "relative") -> "Timing":
        if kind not in TIMINGS:
            raise ValueError(f"timing must be one of {TIMINGS}")
        cal_path = Path(art_dir) / CALIBRATION_FILE
        cal = json.loads(cal_path.read_text()) if cal_path.exists() else None
        if cal is None:
            return cls(kind, load_pool(arm_ids=arm_ids), modes)
        if kind == "relative":
            return cls(kind, load_pool(arm_ids=arm_ids), modes, float(cal["speed_factor"]), True, cal.get("offset_s"))
        local = dict(modes)
        for name, fields in cal["absolute_modes"].items():
            local[name] = replace(modes[name], **fields)
        return cls(kind, load_pool(arm_ids=arm_ids, profile_path=cal["profile"]), local, 1.0, True)

    def describe(self) -> str:
        if not self.calibrated:
            return "timing: reference speeds (run `llm-router bench` once to show this machine's seconds)"
        if self.kind == "relative":
            return f"timing: relative (same choices as the evaluation; this machine is {_speed_words(self.scale)})"
        return "timing: absolute (choices follow this machine's own model speeds)"


def _speed_words(scale: float) -> str:
    return f"{scale:.1f}x slower than the reference" if scale >= 1 else f"{1 / scale:.1f}x faster than the reference"


class MachineCalibration:
    """Fits both timings for this machine on the calibration set shipped in the artifact (calib.npz: the router's
    predictions and the real outcomes for labelled questions it was not trained on)."""

    def __init__(self, art_dir: str | Path, local_profile: str | Path = LOCAL_PROFILE, target_share: float = 0.9):
        self.art = Path(art_dir)
        self.local_profile = Path(local_profile)
        self.target_share = target_share
        self.meta = json.loads((self.art / "router.json").read_text())
        z = np.load(self.art / "calib.npz", allow_pickle=False)
        self.arms = [str(a) for a in z["arm_ids"]]
        self.pred = Prediction(q=z["q_hat"], tokens=z["tok_hat"])
        self.pt = z["prompt_tokens"].astype(float)
        self.Q = np.where(np.isfinite(z["Q"]), z["Q"], 0.0)
        self.T = np.where(np.isfinite(z["T"]), z["T"], z["tok_hat"])
        self.modes = {k: ModeConfig(**v) for k, v in self.meta["modes"].items()}
        ref, loc = load_pool(arm_ids=self.arms), load_pool(arm_ids=self.arms, profile_path=self.local_profile)
        self.mask = arm_mask(ModeConfig("x", "tradeoff"), self.arms, [ref.arm(a).deep_capable for a in self.arms])
        self.ref = self._latencies(ref)
        self.loc = self._latencies(loc)
        self.ov_ref = np.array([ref.profile_for_arm(a).overhead_s for a in self.arms])
        self.ov_loc = np.array([loc.profile_for_arm(a).overhead_s for a in self.arms])

    def _latencies(self, pool: Pool) -> dict[str, np.ndarray]:
        return {"predicted": predicted_latency(pool, self.arms, self.pt, self.pred.tokens),
                "real": predicted_latency(pool, self.arms, self.pt, self.T)}

    def _choose(self, cfg: ModeConfig, lat: np.ndarray) -> np.ndarray:
        return np.asarray(decide(cfg, self.pred, lat, self.mask), int)

    def _usage(self, choice: np.ndarray) -> dict[str, float]:
        return {a: float((choice == k).mean()) for k, a in enumerate(self.arms)}

    def _knee(self, lat_hat: np.ndarray, lat_real: np.ndarray) -> float:
        i = np.arange(len(self.Q))
        pts = []
        for lam in C.LAM_GRID:
            c = self._choose(ModeConfig("b", "tradeoff", lam=lam), lat_hat)
            pts.append((lam, lat_real[i, c].mean(), self.Q[i, c].mean()))
        pts = np.array(pts)
        ln = (pts[:, 1] - pts[:, 1].min()) / max(np.ptp(pts[:, 1]), 1e-9)
        qn = (pts[:, 2] - pts[:, 2].min()) / max(np.ptp(pts[:, 2]), 1e-9)
        return float(pts[int(np.argmax(qn - ln)), 0])

    def _fast_budget(self, promise_s: float, lat_hat: np.ndarray, lat_real: np.ndarray) -> tuple[float, float]:
        i = np.arange(len(self.Q))
        share = 0.0
        for s in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
            c = self._choose(ModeConfig("fast", "budget", budget_s=promise_s * s, lam=1e-3), lat_hat)
            share = float((lat_real[i, c] <= promise_s).mean())
            if share >= self.target_share:
                break
        return promise_s * s, share

    def fit(self) -> dict:
        promise = float(self.meta.get("mode_fit", {}).get("fast_budget_s") or self.modes["fast"].budget_s)
        i = np.arange(len(self.Q))
        bal_ref = self._choose(self.modes["balanced"], self.ref["predicted"])
        # one factor for reading and writing speed (this machine's over the reference's, on the answers balanced mode
        # actually gives), plus each model's own fixed cost per call as measured here
        var_loc = self.loc["real"][i, bal_ref] - self.ov_loc[bal_ref]
        var_ref = self.ref["real"][i, bal_ref] - self.ov_ref[bal_ref]
        scale = float(var_loc.mean() / var_ref.mean())
        offset = {a: float(self.ov_loc[k] - scale * self.ov_ref[k]) for k, a in enumerate(self.arms)}
        lam = self._knee(self.loc["predicted"], self.loc["real"])
        budget, share = self._fast_budget(promise, self.loc["predicted"], self.loc["real"])
        b = self.modes["balanced"]
        if b.time_curve == "log_ratio":       # the per-doubling part is scale-free; a seconds part moves to this machine's seconds
            bal = {"notes": "per-doubling rule: scale-free, the same setting on this machine's speeds"}
            if b.lam > 0:
                bal.update(lam=b.lam / scale, beyond_s=b.beyond_s * scale)
        else:
            bal = {"lam": lam, "notes": "knee of this machine's calibration curve"}
        abs_modes = {"balanced": bal,
                     "fast": {"budget_s": budget, "notes": f"product budget {promise:.2f}s on this machine's speeds"}}
        usage = {}
        for name in SPEED_MODES:
            ref_cfg, abs_cfg = self.modes[name], replace(self.modes[name], **abs_modes[name])
            usage[name] = {"evaluation": self._usage(self._choose(ref_cfg, self.ref["predicted"])),
                           "absolute": self._usage(self._choose(abs_cfg, self.loc["predicted"]))}
        fast_ref = self._choose(self.modes["fast"], self.ref["predicted"])
        out = {"profile": str(self.local_profile), "n_calibration": int(len(self.Q)), "speed_factor": scale, "offset_s": offset,
               "absolute_modes": abs_modes, "usage": usage, "fast_promise_s": promise,
               "fast_share_relative": float((self.ref["real"][i, fast_ref] <= promise).mean()),
               "fast_share_absolute": share}
        (self.art / CALIBRATION_FILE).write_text(json.dumps(out, indent=2))
        return out
