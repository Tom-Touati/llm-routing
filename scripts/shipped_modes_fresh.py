"""The SHIPPED artifact (artifacts/router, trained on the first wave only) on the fresh test set, mode by mode.

  python scripts/shipped_modes_fresh.py  -> reports/shipped/fresh/{decisions.jsonl,modes.json,modes.md}
                                            (then: python scripts/fresh_ratios.py reports/shipped/fresh/decisions.jsonl)

No refitting: the packaged router and the packaged basic router (trained topic routing) make every decision with
the packaged mode settings, exactly as the CLI would, on the 1,584 fresh-test questions (never used to build the
artifact). Deep mode is left out: its thinking arm was not labelled on the fresh set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.io_utils import write_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402

ART = ROOT / "artifacts" / "router"
OUT = ROOT / "reports" / "shipped" / "fresh"


def boot_ci(d, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main():
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    te, tr2 = np.flatnonzero(s2 == "fresh_test"), np.flatnonzero(s2 == "train")
    # same near-duplicate filter as scripts/fresh_test.py (cosine >= 0.95 to any training question) -> 1,584 questions
    d1, _ = build_router_data(pool, arms, quality_source="auto_only", embedder=emb)
    ref = np.vstack([d1.emb, d2.emb[tr2]])
    X = d2.emb[te]
    dup = np.zeros(len(X), dtype=bool)
    for s in range(0, len(X), 1024):
        dup[s:s + 1024] = (X[s:s + 1024] @ ref.T).max(1) >= 0.95
    x = d2.subset(te[~dup])
    Q, L = x.Q, x.L
    print(f"fresh test: {len(x)} questions, arms {arms}", flush=True)
    deep_capable = [pool.arm(a).deep_capable for a in arms]
    routers = {"ours": (QualityRouter.load(ART / "router.pkl"), meta["modes"]),
               "topic": (QualityRouter.load(ART / "basic.pkl"), meta.get("basic_modes", meta["modes"]))}
    chosen, res = {}, {}
    for who, (r, modes) in routers.items():
        pred = r.predict(x)
        lat = predicted_latency(pool, arms, x.prompt_tokens, pred.tokens)
        for name, cfg in modes.items():
            if name == "deep":
                continue
            cfg = ModeConfig(**cfg)
            ch = np.asarray(decide(cfg, pred, lat, arm_mask(cfg, arms, deep_capable)), int)
            chosen[(who, name)] = ch
            q = Q[np.arange(len(x)), ch]
            l = L[np.arange(len(x)), ch]
            res.setdefault(name, {})[who] = {"quality": float(np.nanmean(q)), "latency_s": float(np.mean(l)),
                                             "share_by_arm": {a: float(np.mean(ch == k)) for k, a in enumerate(arms)}}
            if cfg.kind == "budget":
                budget = float(cfg.notes.split("product budget ")[1].split("s")[0]) if "product budget" in cfg.notes else cfg.budget_s
                res[name][who]["within_budget"] = float(np.mean(l <= budget))
                res[name][who]["budget_s"] = budget
    for name in res:
        a, b = chosen[("ours", name)], chosen[("topic", name)]
        i = np.arange(len(x))
        dq = np.nan_to_num(Q[i, a]) - np.nan_to_num(Q[i, b])
        res[name]["quality_gain"] = float(dq.mean())
        res[name]["quality_gain_ci"] = boot_ci(dq)
        res[name]["latency_diff_s"] = float((L[i, a] - L[i, b]).mean())
        res[name]["agree"] = float(np.mean(a == b))
    for k, a in enumerate(arms):
        res.setdefault("always", {})[a] = {"quality": float(np.nanmean(Q[:, k])), "latency_s": float(L[:, k].mean())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "modes.json").write_text(json.dumps(res, indent=1))
    rows = []
    for i in range(len(x)):
        rows.append({"prompt_id": str(x.ids[i]), "use_case": str(x.use_case[i]),
                     "chosen": {f"{n}" if w == "ours" else f"{n}_topic": arms[int(c[i])] for (w, n), c in chosen.items()},
                     "true_q": {a: (None if not np.isfinite(Q[i, k]) else float(Q[i, k])) for k, a in enumerate(arms)},
                     "latency_s": {a: round(float(L[i, k]), 2) for k, a in enumerate(arms)}})
    write_jsonl(OUT / "decisions.jsonl", rows)
    md = ["# Shipped router on the fresh test, mode by mode", "",
          f"{len(x)} fresh-test questions (near-duplicates of training questions removed, as in reports/fresh_test) never used to build the artifact; packaged router vs packaged topic routing, "
          "same mode settings as the CLI. Quality = mean graded score (0-1); latency = predicted CPU seconds from the "
          "measured speed profile and the real answer length.", "",
          "| mode | ours: quality / latency | topic routing: quality / latency | quality gain (95% CI) | same pick |",
          "|---|---|---|---|---|"]
    for name in ("fast", "balanced", "accurate"):
        if name not in res:
            continue
        v = res[name]
        o, t = v["ours"], v["topic"]
        extra = lambda z: (f", {z['within_budget']:.0%} within {z['budget_s']:.1f}s" if "within_budget" in z else "")
        md.append(f"| {name} | {o['quality']:.3f} / {o['latency_s']:.1f}s{extra(o)} | {t['quality']:.3f} / {t['latency_s']:.1f}s{extra(t)} | "
                  f"{v['quality_gain']:+.3f} [{v['quality_gain_ci'][0]:+.3f}, {v['quality_gain_ci'][1]:+.3f}] | {v['agree']:.0%} |")
    md += ["", "| always one model | quality | latency |", "|---|---|---|"]
    for a, v in res["always"].items():
        md.append(f"| {a} | {v['quality']:.3f} | {v['latency_s']:.1f}s |")
    (OUT / "modes.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
