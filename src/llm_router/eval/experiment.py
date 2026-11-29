"""End-to-end comparison of router families under one protocol.

1. Each family gets the same small hyper-parameter grid budget, tuned on validation by the
   normalised area under its quality-latency curve (AUC).
2. The selected configuration is refit on train+val (every family alike).
3. On test: path curves (each lam is a policy fixed before seeing test labels; no hull or max
   over test outcomes, see curves.path_curve), AUC, gap recovered vs no-routing and vs the strongest *basic* router
   (chosen on validation, never on test), matched-latency comparisons with paired permutation
   tests, stratified paired bootstrap CIs, per-use-case breakdown and calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..arms import Pool
from ..policy import predicted_latency
from ..routers import (AbilityKNNRouter, ArmMeanRouter, CategoryTableRouter, EnsembleRouter, FeatureLogisticRouter, KNNRouter,
                       MFRouter, MLPRouter, QualityRouter, RouterData)
from . import curves as C
from .cascade import CascadeModel
from .stats import (brier, ci, cohens_dz, ece, holm, paired_permutation_pvalue, stratified_bootstrap_weights)


@dataclass
class RouterSpec:
    family: str
    basic: bool
    configs: list[Callable[[], QualityRouter]]
    deployable: bool = True   # False for the true-category upper bound (needs the gold use case)
    note: str = ""


def _with_tokens(router, kind: str):
    """Same router, different answer-length model (isolates the latency lever)."""
    from ..routers.tokens import TokenModel

    router.token_model = TokenModel(kind)
    router.name = f"{router.name}+{kind}len"
    return router


def default_specs(centroids: dict | None = None, fast: bool = False, external: dict | None = None,
                  skills: dict | None = None) -> list[RouterSpec]:
    """Router families. Basic = rule-based and topic routing (plus no routing); every family gets
    a small hyper-parameter grid tuned on validation. `external` adds published routers whose
    per-prompt outputs were precomputed (see routers/external.py)."""
    from ..routers import TopicRouter

    sm = (1.0, 5.0, 20.0)
    specs = [
        RouterSpec("no_routing", True, [ArmMeanRouter], note="arm averages only; traces single arms and random mixes"),
        RouterSpec("rules_length", True, [lambda c=c: FeatureLogisticRouter("length", C=c) for c in (0.1, 1.0, 10.0)],
                   note="prompt length -> per-model success (data-tuned length rule)"),
        RouterSpec("rules_keywords", True, [lambda c=c: FeatureLogisticRouter("keywords", C=c) for c in (0.1, 1.0, 10.0)],
                   note="regex keyword rules + length -> per-model success (data-tuned rules)"),
        RouterSpec("topic_trained", True, [lambda s=s, c=c: TopicRouter("trained", smoothing=s, C=c) for s in sm for c in (0.3, 3.0)],
                   note="trained topic classifier + best-model-per-topic table (production-style topic routing)"),
        RouterSpec("topic_trained_knnlen", True, [lambda s=s, c=c: _with_tokens(TopicRouter("trained", smoothing=s, C=c), "knn")
                                                  for s in sm for c in (0.3, 3.0)],
                   note="topic routing given the kNN answer-length model the learned routers use (length-matched rival)"),
        RouterSpec("topic_trained_ridgelen", True, [lambda s=s, c=c: _with_tokens(TopicRouter("trained", smoothing=s, C=c), "ridge")
                                                    for s in sm for c in (0.3, 3.0)],
                   note="topic routing with the ridge answer-length model"),
        RouterSpec("topic_gold", True, [lambda s=s: TopicRouter("gold", smoothing=s) for s in sm], deployable=False,
                   note="true topic + best-model-per-topic table (upper bound for any topic router)"),
    ]
    if centroids:
        specs.append(RouterSpec("topic_zeroshot", True, [lambda s=s: TopicRouter("zeroshot", centroids=centroids, smoothing=s) for s in sm],
                                note="exemplar-centroid topic recognition (semantic-router style) + table"))
    for fam, mk in (external or {}).items():
        specs.append(RouterSpec(fam, True, [mk], note="published router, untuned"))
    ks = (16, 32) if fast else (16, 32, 64)
    specs += [
        RouterSpec("knn", False, [lambda k=k, t=t, sh=sh: KNNRouter(k=k, temperature=t, shrink=sh, prior="topic")
                                  for k in ks for t in (0.03, 0.1) for sh in (2.0, 8.0, 32.0, 128.0)]),
        RouterSpec("knn_global_prior", False, [lambda k=k, t=t: KNNRouter(k=k, temperature=t, prior="global") for k in ks for t in (0.03, 0.1)],
                   note="ablation: kNN shrunk to the global arm mean instead of the topic estimate"),
        RouterSpec("logreg_emb", False, [lambda c=c: FeatureLogisticRouter("emb+hand", C=c) for c in ((0.3, 1.0) if fast else (0.1, 0.3, 1.0, 3.0))]),
        RouterSpec("mlp", False, [lambda h=h, a=a: MLPRouter(hidden=h, alpha=a) for h in ((256,),) + (() if fast else ((512, 128),)) for a in (1e-3, 1e-2)]),
        RouterSpec("mf", False, [lambda d=d: MFRouter(dim=d, epochs=20 if fast else 60) for d in ((16,) if fast else (16, 64))]),
        RouterSpec("topic_plus", False, [lambda c=c, ix=ix: _hybrid().TopicPlusRouter(C=c, interactions=ix)
                                         for c in (0.1, 0.3, 1.0) for ix in (False, True)],
                   note="trained-topic probabilities + cheap question features (within-topic difficulty)"),
        RouterSpec("cluster", False, [lambda k=k, s=s: _hybrid().ClusterRouter(n_clusters=k, smoothing=s)
                                      for k in (16, 32, 64) for s in (5.0, 20.0)],
                   note="fine-grained embedding clusters, shrunk toward the topic table"),
        RouterSpec("ability_knn", False, [lambda d=d, k=k: AbilityKNNRouter(dim=d, k=k, epochs=20 if fast else 60)
                                          for d in ((16,) if fast else (16, 32)) for k in ((32,) if fast else (16, 32, 64))],
                   note="kNN in a learned ability space (close when the same models succeed on them)"),
        RouterSpec("ability_knn_mlp", False, [lambda d=d, k=k: AbilityKNNRouter(dim=d, k=k, projector="mlp")
                                              for d in ((64,) if fast else (64, 128)) for k in ((32,) if fast else (16, 32, 64))],
                   note="kNN on the hidden layer of an MLP trained to predict each model's success"),
    ]
    if skills:
        from ..routers.skills import SkillProfileRouter

        specs.append(RouterSpec("skill_profile", False,
                                [lambda c=c, t=t: SkillProfileRouter(skills, C=c, use_topic=t)
                                 for c in ((0.3, 1.0) if fast else (0.1, 0.3, 1.0, 3.0)) for t in (True, False)],
                                note="predicted requirement types (+ topic) -> per-model success"))
    return specs


def _path_auc(ps: C.PolicySet, lo: float, hi: float, w=None) -> float:
    x, y, _ = C.path_curve(ps, w)
    return C.path_area(x, y, lo, hi)


def router_policies(router: QualityRouter, data: RouterData, pool: Pool, mask=None, lams=C.LAM_GRID) -> tuple[C.PolicySet, object, np.ndarray]:
    pred = router.predict(data)
    lat_hat = predicted_latency(pool, data.arm_ids, data.prompt_tokens, pred.tokens)
    ps = C.sweep_tradeoff(router.name, pred.q, lat_hat, data.Q, data.L, lams, mask=mask)
    return ps, pred, lat_hat


@dataclass
class TunedRouter:
    family: str
    basic: bool
    deployable: bool
    router: QualityRouter
    val_auc: float
    grid: list = field(default_factory=list)


def tune_family(spec: RouterSpec, train: RouterData, val: RouterData, pool: Pool, mask=None) -> TunedRouter:
    singles = C.single_arm_policies(val.Q, val.L, val.arm_ids)
    lo, hi = C.latency_range(singles)
    best, grid = None, []
    for make in spec.configs:
        r = make().fit(train)
        ps, _, _ = router_policies(r, val, pool, mask)
        auc = _path_auc(ps, lo, hi)
        grid.append({"name": r.name, "val_auc": auc})
        if best is None or auc > best[1]:
            best = (make, auc)
    return TunedRouter(spec.family, spec.basic, spec.deployable, best[0](), best[1], grid)


def run_comparison(train: RouterData, val: RouterData, test: RouterData, pool: Pool, specs: list[RouterSpec],
                   B: int = 1000, seed: int = 0, ensemble: bool = True, mask=None, refit_on_trainval: bool = True,
                   latency_targets: dict[str, float] | None = None, rival: str | None = "topic_trained") -> dict:
    tuned = [tune_family(s, train, val, pool, mask) for s in specs]

    # Ensemble of the tuned learned families (built from their selected configs).
    if ensemble:
        members = [t for t in tuned if not t.basic and t.family in ("knn", "logreg_emb", "mlp")]
        if len(members) >= 2:
            ens = EnsembleRouter([m.router for m in members], name="ensemble")
            ens.fit(train)
            singles_v = C.single_arm_policies(val.Q, val.L, val.arm_ids)
            lo_v, hi_v = C.latency_range(singles_v)
            ps_v, _, _ = router_policies(ens, val, pool, mask)
            tuned.append(TunedRouter("ensemble", False, True,
                                     EnsembleRouter([m.router.clone() for m in members], name="ensemble"),
                                     _path_auc(ps_v, lo_v, hi_v)))

    fit_data = concat_data(train, val) if refit_on_trainval else train
    for t in tuned:
        t.router.fit(fit_data)

    # Pre-registered roles, all decided on validation.
    basic_deployable = [t for t in tuned if t.basic and t.deployable and t.family != "no_routing"]
    strongest_basic = max(basic_deployable, key=lambda t: t.val_auc).family if basic_deployable else "no_routing"
    sb_val = strongest_basic
    # Pre-registered rival (default: trained topic routing). All "vs rival" numbers use it.
    if rival and rival in {t.family for t in tuned}:
        strongest_basic = rival
    learned = [t for t in tuned if not t.basic]
    selected = max(learned, key=lambda t: t.val_auc).family if learned else None

    # ---- test-set outcomes
    singles = C.single_arm_policies(test.Q, test.L, test.arm_ids)
    oracle = C.oracle_policies(test.Q, test.L)
    lo, hi = C.latency_range(singles)
    fam_ps, preds = {}, {}
    for t in tuned:
        ps, pred, lat_hat = router_policies(t.router, test, pool, mask)
        ps.name = t.family
        fam_ps[t.family] = ps
        preds[t.family] = (pred, lat_hat)
    if test.conf is not None and np.isfinite(test.conf).any():
        # Cascade over the arms that carry a confidence signal (cheapest first), escalating to the
        # arm with the best training quality as the final fallback.
        tr_lat, tr_q = C.single_arm_policies(fit_data.Q, fit_data.L, fit_data.arm_ids).means()
        has_conf = [a for a in range(len(test.arm_ids)) if np.isfinite(fit_data.conf[:, a]).mean() > 0.9]
        final = int(np.argmax(tr_q))
        order = [a for a in sorted(has_conf, key=lambda a: tr_lat[a]) if a != final] + [final]
        if len(order) >= 2:
            casc = CascadeModel(order).fit(fit_data.conf)
            fam_ps["cascade"] = casc.simulate(test.Q, test.L, test.conf)

    oracle_all = oracle

    def auc_of(ps, w=None):
        x, y, _ = C.path_curve(ps, w)
        return C.path_area(x, y, lo, hi)

    point = {f: auc_of(ps) for f, ps in fam_ps.items()}
    point["oracle"] = auc_of(oracle_all)

    # ---- stratified paired bootstrap (same resamples for every family)
    W = stratified_bootstrap_weights(test.use_case, B=B, seed=seed)
    boot = {f: np.array([auc_of(ps, W[b]) for b in range(B)]) for f, ps in fam_ps.items()}
    boot["oracle"] = np.array([auc_of(oracle_all, W[b]) for b in range(B)])

    summary = {}
    for f in fam_ps:
        d_nr = boot[f] - boot["no_routing"]
        d_sb = boot[f] - boot[strongest_basic]
        summary[f] = {
            "auc": point[f], "auc_ci": ci(boot[f]),
            "gain_vs_no_routing": point[f] - point["no_routing"], "gain_vs_no_routing_ci": ci(d_nr),
            "gain_vs_rival": point[f] - point[strongest_basic], "gain_vs_rival_ci": ci(d_sb),
            "p_boot_le_rival": float((d_sb <= 0).mean()),
            "gap_recovered": C.gap_recovered(point[f], point["no_routing"], point["oracle"]),
            "gap_recovered_ci": ci((boot[f] - boot["no_routing"]) / np.maximum(boot["oracle"] - boot["no_routing"], 1e-9)),
        }

    # ---- matched-latency comparisons (per-prompt, permutation-tested)
    single_lat, single_q = singles.means()
    targets = latency_targets or {lab.replace("always:", "at_latency_of_"): float(l)
                                  for lab, l in zip(singles.labels, single_lat)}
    matched, pvals = {}, {}
    for tname, tl in targets.items():
        if not (lo < tl <= hi):
            continue
        q_base, l_base, _ = C.path_mixture_at_latency(fam_ps[strongest_basic], tl)
        for f, ps in fam_ps.items():
            if f == strongest_basic:
                continue
            q_f, l_f, info = C.path_mixture_at_latency(ps, tl)
            d = q_f - q_base
            key = f"{f}|{tname}"
            pvals[key] = paired_permutation_pvalue(d, seed=seed)
            matched[key] = {"family": f, "target": tname, "latency_s": tl, "quality": float(q_f.mean()),
                            "rival_quality": float(q_base.mean()), "diff": float(d.mean()),
                            "diff_ci": ci([np.dot(W[b], d) / W[b].sum() for b in range(min(B, 500))]),
                            "cohens_dz": cohens_dz(d), "p": pvals[key], "policy": info}
    adj = holm(pvals)
    for k in matched:
        matched[k]["p_holm"] = adj[k]

    # ---- latency needed to match the best single arm's quality
    best_single_q = float(single_q.max())
    best_single_lat = float(single_lat[int(np.argmax(single_q))])
    latency_at_best_quality = {}
    for f, ps in list(fam_ps.items()) + [("oracle", oracle_all)]:
        x, y, _ = C.path_curve(ps)
        reach = np.flatnonzero(y >= best_single_q - 1e-12)
        if len(reach):
            j = reach[0]
            l_need = x[0] if j == 0 else x[j - 1] + (best_single_q - y[j - 1]) / (y[j] - y[j - 1]) * (x[j] - x[j - 1])
            latency_at_best_quality[f] = {"latency_s": float(l_need), "saving": float(1 - l_need / best_single_lat)}

    # ---- per use case (AUC gain vs strongest basic, bootstrap within the slice)
    per_uc = {}
    for uc in np.unique(test.use_case):
        m = test.use_case == uc
        sub_singles = C.PolicySet("s", singles.Qsel[:, m], singles.Lsel[:, m], singles.labels)
        slo, shi = C.latency_range(sub_singles)
        def sub_auc(ps, w=None):
            sp = C.PolicySet(ps.name, ps.Qsel[:, m], ps.Lsel[:, m], ps.labels)
            x, y, _ = C.path_curve(sp, w)
            return C.path_area(x, y, slo, shi)
        Wm = W[:, m]
        row = {"n": int(m.sum())}
        for f in fam_ps:
            row[f] = sub_auc(fam_ps[f])
        for f in fam_ps:
            if f == strongest_basic:
                continue
            diffs = np.array([sub_auc(fam_ps[f], Wm[b]) - sub_auc(fam_ps[strongest_basic], Wm[b]) for b in range(min(B, 300))])
            lo_ci, hi_ci = ci(diffs)
            row[f"{f}_vs_rival"] = {"diff": row[f] - row[strongest_basic], "ci": (lo_ci, hi_ci),
                                    "verdict": "win" if lo_ci > 0 else ("loss" if hi_ci < 0 else "tie")}
        per_uc[str(uc)] = row

    # ---- calibration of quality predictions (test)
    calib = {}
    Qt = test.Q
    for f, (pred, _) in preds.items():
        calib[f] = {"ece": ece(pred.q, Qt), "brier": brier(pred.q, Qt)}

    curves_out = {}
    for f, ps in list(fam_ps.items()) + [("oracle", oracle_all)]:
        x, y, _ = C.path_curve(ps)
        curves_out[f] = {"lat": x.tolist(), "q": y.tolist()}

    return {
        "arms": test.arm_ids,
        "n": {"train": len(train), "val": len(val), "test": len(test)},
        "latency_range": [lo, hi],
        "single_arms": {lab: {"latency_s": float(l), "quality": float(q)} for lab, l, q in zip(singles.labels, single_lat, single_q)},
        "tuning": {t.family: {"basic": t.basic, "deployable": t.deployable, "val_auc": t.val_auc, "selected": t.router.name, "grid": t.grid} for t in tuned},
        "rival": strongest_basic, "strongest_basic_on_val": sb_val,
        "selected_learned": selected,
        "summary": summary,
        "oracle_auc": point["oracle"],
        "matched_latency": matched,
        "latency_to_match_best_single": {"best_single_quality": best_single_q, "best_single_latency_s": best_single_lat, **latency_at_best_quality},
        "per_use_case": per_uc,
        "calibration": calib,
        "curves": curves_out,
        "_tuned": tuned,
    }


def concat_data(a: RouterData, b: RouterData) -> RouterData:
    cat = lambda x, y: None if x is None or y is None else np.concatenate([x, y])
    return RouterData(
        ids=np.concatenate([a.ids, b.ids]), texts=list(a.texts) + list(b.texts),
        use_case=np.concatenate([a.use_case, b.use_case]), source=np.concatenate([a.source, b.source]),
        emb=np.vstack([a.emb, b.emb]), hand=np.vstack([a.hand, b.hand]),
        prompt_tokens=np.concatenate([a.prompt_tokens, b.prompt_tokens]), arm_ids=a.arm_ids,
        Q=cat(a.Q, b.Q), D=cat(a.D, b.D), T=cat(a.T, b.T), conf=cat(a.conf, b.conf), L=cat(a.L, b.L),
        emb_q=cat(getattr(a, "emb_q", None), getattr(b, "emb_q", None)))


def _hybrid():
    from ..routers import hybrid

    return hybrid
