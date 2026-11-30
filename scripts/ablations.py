"""Ablation appendix: each moving part of the shipped routing system changed or switched off, one at a time.

  python scripts/ablations.py [--B 1000]   -> reports/ablations/results.{md,json}

Everything is trained exactly as scripts/build_artifact.py builds the shipped artifact, but without the test set,
and scored on it: fresh test 3 by default, or with --test fresh the second-wave fresh test (trained on wave 1 and
second-wave train). Test questions are never used for training or tuning; near-duplicates of training
questions removed). Each variant is a RoutingSystem (llm_router/system.py), the same object the demo routes with.

Metrics: path AUC (mean quality over every latency budget between the fastest and the slowest single model), and
balanced mode (lambda at the knee of each variant's own validation curve): quality and mean seconds. Differences
vs the shipped system come from one stratified paired bootstrap (by use case); p is two-sided from the bootstrap
distribution; * p < 0.05, ** p < 0.01.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace

import numpy as np

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER, ArtifactBuilder, Recipe, risk_model
from llm_router.corpus import ARMS, Corpus, annotations, concat
from llm_router.eval import curves as C
from llm_router.eval.ratios import default_tau
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import repo_path
from llm_router.novelty import LocalDensity
from llm_router.routers.baselines import ArmMeanRouter
from llm_router.routers.difficulty import TopicDifficulty
from llm_router.routers.hybrid import ClusterRouter
from llm_router.routers.tokens import TokenModel
from llm_router.system import HallucinationRisk, NoveltyGate, RoutingSystem

RECIPE = Recipe()
GATE = RECIPE.gate
OUT = repo_path("reports", "ablations")


def stars(p: float) -> str:
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def p_two_sided(d: np.ndarray) -> float:
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


@dataclass
class Variant:
    name: str
    group: str          # shipped | ablation | baseline | reference
    part: str           # the moving part it changes
    system: RoutingSystem | None = None
    oracle: bool = False


class AblationStudy:
    def __init__(self, corpus: Corpus, pool, test: str = "fresh3", smoke: bool = False):
        self.pool, self.test_name = pool, test
        if test == "ood":       # the seven never-used datasets; trained on waves 1-2 (prereg_ood amendment 1)
            train = concat([corpus.waves["wave 1"], corpus.waves["wave 2"]])
            test = Corpus.reserve_ood(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
            test = replace(test, use_case=np.asarray(test.source))   # bootstrap strata: the seven datasets
        else:
            train, test = corpus.holdout(test)
        if smoke:                                   # plumbing check: small subsamples
            rng = np.random.default_rng(0)
            train = train.subset(np.sort(rng.choice(len(train), 3000, replace=False)))
            test = test.subset(np.sort(rng.choice(len(test), 800, replace=False)))
        self.test = test.subset(np.flatnonzero((test.emb @ train.emb.T).max(1) < 0.95))
        self.train, self.corpus = train, corpus
        self.b = ArtifactBuilder(train, pool, RECIPE)
        print(f"train {len(train)}, inner train {len(self.b.tr)}, val {len(self.b.va)}, test {len(self.test)}", flush=True)
        ours, basic = self.b.routers()
        self.ours_cfg, self.basic_cfg = ours, basic
        # every component fitted twice: on the inner train split (to place balanced mode on validation) and on all
        # training data (scored on the test)
        self.fit = {"va": self._components(self.b.tr), "test": self._components(train)}

    def _components(self, data) -> dict:
        router, basic = self.ours_cfg.clone().fit(data), self.basic_cfg.clone().fit(data)
        H, graders = annotations(data)
        A = np.repeat(np.isfinite(H).any(1, keepdims=True).astype(float), len(data.arm_ids), 1)
        return {"data": data, "router": router, "basic": basic,
                "halluc": [risk_model(router).fit(replace(data, Q=Y, D=None)) for Y in (H, A)],
                "difficulty": TopicDifficulty().fit(data, basic, default_tau(graders)),
                "own": LocalDensity(GATE["k"]).fit(data.emb).own.astype(np.float32)}

    def gate(self, c: dict, **cfg) -> NoveltyGate:
        settings = {**GATE, "modes": list(RECIPE.gate_modes), **cfg}
        flag = settings.pop("flag_familiar")
        threshold = self.threshold(flag)
        return NoveltyGate(c["data"].emb.astype(np.float32), c["own"], {**settings, "threshold": threshold}, c["difficulty"])

    def threshold(self, flag: float) -> float:
        """Flags `flag` of familiar (validation) questions, as in the build."""
        if not hasattr(self, "_val_scores"):
            self._val_scores = LocalDensity(GATE["k"]).fit(self.b.tr.emb).score(self.b.va.emb)
        return float(np.quantile(self._val_scores, 1 - flag))

    def system(self, split: str, router=None, halluc=True, gate=True, **gate_cfg) -> RoutingSystem:
        c = self.fit[split]
        h = HallucinationRisk(*c["halluc"], RECIPE.halluc_penalty, None) if halluc else None
        return RoutingSystem(router(c) if router else c["router"], self.pool, c["basic"], h,
                             self.gate(c, **gate_cfg) if gate else None)

    @staticmethod
    def refit(make, keep_ids=None):
        """A router variant fitted on each split's training data (optionally only the questions in `keep_ids`)."""
        cache = {}

        def build(c):
            key = id(c["data"])
            if key not in cache:
                d = c["data"] if keep_ids is None else c["data"].subset(np.flatnonzero(np.isin(c["data"].ids, keep_ids)))
                cache[key] = make().fit(d)
            return cache[key]
        return build

    def variants(self) -> list[Variant]:
        k, s = self.ours_cfg.n_clusters, self.ours_cfg.smoothing
        waves = self.corpus.waves

        def subset_router(parts):
            return self.refit(self.ours_cfg.clone, keep_ids=concat(parts).ids)

        def single_models():
            r = ArmMeanRouter()
            r.token_model = TokenModel("mean")
            return r

        def with_tokens(kind):
            def make():
                r = self.ours_cfg.clone()
                r.token_model = TokenModel(kind)
                return r
            return self.refit(make)

        def no_guard():
            r = self.ours_cfg.clone()
            r.ood_guard = False
            return r

        V = [Variant("shipped system", "shipped", "everything below on")]
        both = lambda **kw: {sp: self.system(sp, **kw) for sp in ("va", "test")}
        V[0].system = both()
        spec = [
            ("topic table instead of clusters", "quality predictor", dict(router=lambda c: c["basic_with_knn"])),
            (f"{max(16, k // 4)} clusters instead of {k}", "number of clusters",
             dict(router=self.refit(lambda: ClusterRouter(n_clusters=max(16, k // 4), smoothing=s)))),
            ("no shrinkage toward the topic table", "shrinkage", dict(router=self.refit(lambda: ClusterRouter(n_clusters=k, smoothing=1e-3)))),
            ("no out-of-distribution guard", "guard", dict(router=self.refit(no_guard))),
            ("lengths: per-model median (no kNN)", "length predictor", dict(router=with_tokens("mean"))),
            ("lengths: ridge regression", "length predictor", dict(router=with_tokens("ridge"))),
            ("no hallucination penalty", "hallucination penalty", dict(halluc=False)),
            ("no unfamiliar-question gate", "unfamiliar gate", dict(gate=False)),
            ("gate fallback: topic without difficulty", "difficulty measure", dict(fallback="topic")),
            ("gate: no caution premium (x1.0)", "caution premium", dict(heavy_weight=1.0)),
            ("gate: caution premium x1.5", "caution premium", dict(heavy_weight=1.5)),
            ("gate: send flagged questions to Qwen3-4B", "gate fallback", dict(fallback="heavy")),
            ("gate flags 20% of familiar questions", "gate threshold", dict(flag_familiar=0.20)),
            ("router trained on wave 1 only", "training data", dict(router=subset_router([waves["wave 1"]]))),
        ]
        if "wave 3" in waves:
            spec.append(("router trained on waves 1-2", "training data",
                         dict(router=subset_router([waves["wave 1"], waves["wave 2"]]))))
        for sp in ("va", "test"):
            c = self.fit[sp]
            b = c["basic"].clone()
            b.token_model = TokenModel("knn")
            c["basic_with_knn"] = b.fit(c["data"])
        for name, part, kw in spec:
            v = Variant(name, "ablation", part)
            v.system = both(**kw)
            V.append(v)
        for name, part, router in (("topic routing (basic router)", "baseline", lambda c: c["basic"]),
                                   ("no routing (best single model per budget)", "baseline", self.refit(single_models))):
            v = Variant(name, "baseline", part)
            v.system = {sp: RoutingSystem(router(self.fit[sp]), self.pool) for sp in ("va", "test")}
            V.append(v)
        V.append(Variant("oracle (hindsight)", "reference", "ceiling", oracle=True))
        return V

    # ------------------------------------------------------------------ scoring
    @staticmethod
    def decision_inputs(system: RoutingSystem, x) -> tuple[np.ndarray, np.ndarray]:
        s = system.score(x, "balanced")
        q = s.q.copy()
        if s.forced is not None:
            rows = s.forced >= 0
            q[rows, s.forced[rows]] = 1e6     # the heavy fallback always answers
        return q, s.latency

    @staticmethod
    def knee(q, lat, Q, L) -> float:
        ps = C.sweep_tradeoff("v", q, lat, Q, L)
        ln_, qn_ = ps.means()
        ln = (ln_ - ln_.min()) / max(np.ptp(ln_), 1e-9)
        qn = (qn_ - qn_.min()) / max(np.ptp(qn_), 1e-9)
        return float(C.LAM_GRID[int(np.argmax(qn - ln))])

    def run(self, B: int) -> dict:
        t = self.test
        Qz = np.where(np.isfinite(t.Q), t.Q, 0.0)
        lo, hi = C.latency_range(C.single_arm_policies(t.Q, t.L, t.arm_ids))
        W = stratified_bootstrap_weights(t.use_case, B=B, seed=0)
        rows, curves, plots = [], {}, {}
        va = self.b.va
        for v in self.variants():
            t0 = time.time()
            if v.oracle:
                ps = C.sweep_tradeoff(v.name, Qz, t.L, t.Q, t.L)
                ch = np.argmax(Qz - 1e-9 * t.L, axis=1)
            else:
                qv, lv = self.decision_inputs(v.system["va"], va)
                lam = self.knee(qv, lv, va.Q, va.L)
                q, lat = self.decision_inputs(v.system["test"], t)
                ps = C.sweep_tradeoff(v.name, q, lat, t.Q, t.L)
                ch = np.argmax(q - lam * lat - 1e-9 * lat, axis=1)
            i = np.arange(len(t))
            bq, bl = Qz[i, ch], t.L[i, ch]
            auc_b = np.array([C.path_area(*C.path_curve(ps, w)[:2], lo, hi) for w in W])
            if v.group != "ablation":
                x, y, _ = C.path_curve(ps)
                plots[v.name] = {"seconds": x.round(3).tolist(), "quality": y.round(4).tolist()}
            curves[v.name] = {"auc": float(C.path_area(*C.path_curve(ps)[:2], lo, hi)), "auc_b": auc_b,
                              "bq_b": W @ bq / W.sum(1), "bl_b": W @ bl / W.sum(1)}
            rows.append({"name": v.name, "group": v.group, "part": v.part, "auc": curves[v.name]["auc"],
                         "balanced_quality": float(bq.mean()), "balanced_seconds": float(bl.mean()),
                         "usage": {a: float((ch == k).mean()) for k, a in enumerate(t.arm_ids)}})
            print(f"{v.name:45s} AUC {curves[v.name]['auc']:.4f}  balanced {bq.mean():.3f} @ {bl.mean():.1f}s  ({time.time() - t0:.0f}s)", flush=True)
        ref = curves["shipped system"]
        for r in rows:
            c = curves[r["name"]]
            for key, metric in (("auc", "auc_b"), ("balanced_quality", "bq_b"), ("balanced_seconds", "bl_b")):
                d = c[metric] - ref[metric]
                r[f"d_{key}"] = float(r[key] - {"auc": ref["auc"], "balanced_quality": rows[0]["balanced_quality"],
                                                  "balanced_seconds": rows[0]["balanced_seconds"]}[key])
                r[f"d_{key}_ci"] = [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
                r[f"d_{key}_p"] = p_two_sided(d) if r["name"] != "shipped system" else 1.0
        singles = C.single_arm_policies(t.Q, t.L, t.arm_ids).means()
        plots["single models"] = {a: [float(singles[0][k]), float(singles[1][k])] for k, a in enumerate(t.arm_ids)}
        return {"test": self.test_name, "n_train": len(self.train), "n_test": len(t), "B": B, "cluster_config": self.ours_cfg.name,
                "latency_range_s": [lo, hi], "rows": rows, "curves": plots}


def write_report(res: dict, out=OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    L = ["# Ablations: every moving part of the shipped system", "",
         f"Trained as the shipped artifact but without the test set ({res['n_train']:,} questions), scored on "
         f"{dict(fresh3='fresh test 3', fresh='the second-wave fresh test', ood='the seven never-used datasets').get(res.get('test', 'fresh3'))} "
         f"({res['n_test']:,} questions never used for training or tuning). Router: {res['cluster_config']}. "
         f"Paired stratified bootstrap, B = {res['B']}; differences are variant minus shipped; * p < 0.05, ** p < 0.01.", "",
         "Path AUC = mean quality over every latency budget between the fastest and the slowest single model (higher is "
         "better). Balanced = each variant at the knee of its own validation curve.", "",
         "| group | variant | moving part | path AUC | vs shipped | balanced quality | vs shipped | balanced seconds | vs shipped |",
         "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda r, k, nd: "" if r["name"] == "shipped system" else (
        f"{r['d_' + k]:+.{nd}f}{stars(r['d_' + k + '_p'])} [{r['d_' + k + '_ci'][0]:+.{nd}f}, {r['d_' + k + '_ci'][1]:+.{nd}f}]")
    for r in res["rows"]:
        name = f"**{r['name']}**" if r["group"] == "shipped" else r["name"]
        L.append(f"| {r['group']} | {name} | {r['part']} | {r['auc']:.4f} | {fmt(r, 'auc', 4)} | {r['balanced_quality']:.3f} | "
                 f"{fmt(r, 'balanced_quality', 3)} | {r['balanced_seconds']:.1f} | {fmt(r, 'balanced_seconds', 1)} |")
    L += ["", "Model usage in balanced mode:", "", "| variant | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for r in res["rows"]:
        L.append(f"| {r['name']} | " + " | ".join(f"{r['usage'][a]:.0%}" for a in ARMS) + " |")
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true", help="small subsamples, B=20, nothing written")
    ap.add_argument("--test", choices=["fresh3", "fresh", "ood"], default="fresh3",
                    help="fresh3: third-wave fresh test; fresh: the second-wave fresh test (waves 1-2 only); "
                         "ood: the seven never-used datasets (trained on waves 1-2)")
    ap.add_argument("--out", default=None, help="report folder (default reports/ablations, or reports/ablations_ood)")
    a = ap.parse_args()
    t0 = time.time()
    pool = load_pool(arm_ids=ARMS)
    corpus = Corpus.load(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    res = AblationStudy(corpus, pool, a.test, smoke=a.smoke).run(20 if a.smoke else a.B)
    if not a.smoke:
        out = repo_path("reports", a.out or ("ablations_ood" if a.test == "ood" else "ablations"))
        write_report(res, out)
        print(f"-> {out}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
