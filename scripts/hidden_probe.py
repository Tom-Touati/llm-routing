"""Hidden-state probe: do Qwen3-0.6B's own activations on the prompt (before it answers) tell which questions it handles?

  python scripts/difficulty_models/qwen06_hidden.py [--variant serve]     (GPU box: the activations)
  python scripts/hidden_probe.py [--variant label|serve]
      -> reports/hidden_probe/results[_serve].{md,json}, data/external/difficulty/qwen3-0.6b-hidden[_serve].jsonl

Protocol of scripts/difficulty_models_eval.py: fresh test (trained on wave 1 + second-wave train; test = second-wave
fresh test, near-duplicates of training removed) and the never-used datasets (trained on waves 1-2). Targets, per question:
  right   Qwen3-0.6B's answer is right (score >= tau)
  safe    Qwen3-0.6B does at least as well as the model the router's balanced mode picks (router family as shipped,
          trained on the same data; on training data the pick comes from cross-fitted router predictions)
Layer, pooling and L2 strength are chosen on an inner validation split of the training data only; the threshold for
"send to the 0.6B" is chosen on cross-fitted training scores (quality loss <= LOSS_BUDGET) and then applied to the test.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER
from llm_router.corpus import ARMS, Corpus, benchmark_records, concat
from llm_router.eval import curves as C
from llm_router.eval.ratios import default_tau
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import read_jsonl, repo_path
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency
from llm_router.routers.base import QualityRouter
from llm_router.routers.irt import DifficultyHead
from llm_router.splits import split_assign

K = 5
CS = (0.003, 0.03, 0.3)
LOSS_BUDGET = 0.01
COVERAGES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
B = 400
B_WITHIN = 200
YES_NO = {"ik_06": "yes/no: 0.6B P(IK) 'can you answer?'", "simple_06": "yes/no: 0.6B 'simple request?'",
          "small_17": "yes/no: 1.7B 'could a 0.6B answer?'", "nli": "NLI zero-shot (deberta-v3-base)"}
SMALL = "qwen3-0.6b"
# zero-shot anchors: cosine between the question's bge-small embedding (the router's own) and anchor texts
ANCHOR = "a very easy prompt or task for the smallest language model"
EASY = ["a simple question anyone can answer", "a trivial request", "small talk or a one-step task",
        "an easy factual question with a short answer", "a basic beginner exercise"]
HARD = ["a hard multi-step problem that needs a large expert model", "a difficult reasoning or coding task",
        "a complex question that needs careful expert analysis", "an advanced math proof or algorithm",
        "a long, detailed task with many precise requirements"]
QPREFIX = "Represent this sentence for searching relevant passages: "
_ANCHORS = {}


def anchor_vectors():
    if not _ANCHORS:
        from llm_router.features import get_embedder
        E = get_embedder(EMBEDDER["name"], EMBEDDER["backend"])
        enc = lambda ts: (lambda X: X / np.linalg.norm(X, axis=1, keepdims=True))(np.asarray(E.encode(ts), np.float32))
        for pre, tag in (("", ""), (QPREFIX, ", query prefix")):
            _ANCHORS[tag] = (enc([pre + ANCHOR]), enc([pre + t for t in EASY]), enc([pre + t for t in HARD]))
    return _ANCHORS


def anchor_scores(emb) -> dict[str, np.ndarray]:
    """Every zero-shot variant (higher = easier); no training."""
    out = {}
    for tag, (a, e, h) in anchor_vectors().items():
        out[f"single anchor{tag}"] = emb @ a[0]
        out[f"easy anchors (mean of 5){tag}"] = (emb @ e.T).mean(1)
        out[f"easy minus hard anchors{tag}"] = (emb @ e.T).mean(1) - (emb @ h.T).mean(1)
    return out


def centroid_score(trn_emb, trn_Q, tau, emb):
    """Cosine to the centroid of training questions all five models answered right minus the cosine to the centroid of
    those none answered right."""
    Q = np.asarray(trn_Q, float)
    known = np.isfinite(Q)
    S = np.nan_to_num(Q) >= np.asarray(tau)[:, None] - 1e-9
    enough = known.sum(1) >= 3
    allr = np.where(known, S, True).all(1) & enough
    none = np.where(known, ~S, True).all(1) & enough
    unit = lambda v: v / np.linalg.norm(v)
    return emb @ unit(trn_emb[allr].mean(0)) - emb @ unit(trn_emb[none].mean(0))


def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def boot_p(diffs):
    return float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))


def demean(x, groups):
    out = np.asarray(x, float).copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] -= np.nanmean(out[m])
    return out


def within_auroc(y, s, groups):
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        if len(set(y[m])) == 2:
            num += m.sum() * roc_auc_score(y[m], s[m])
            den += m.sum()
    return float(num / den) if den else float("nan")


def logreg(C_):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_, max_iter=3000))


class Hidden:
    def __init__(self, variant):
        z = np.load(repo_path("data", "external", "difficulty", "hidden",
                              "qwen3-0.6b" + ("" if variant == "label" else "_serve") + ".npz"))
        self.row = {str(i): k for k, i in enumerate(z["ids"])}
        self.keys = [k for k in z.files if k.startswith(("last_", "mean_"))]
        self.arr = {k: z[k] for k in self.keys}

    def X(self, ids, key):
        idx = [self.row[str(i)] for i in ids]
        return self.arr[key][idx].astype(np.float32)


class Setting:
    """One train/test pair: router predictions, balanced choices and the two targets."""

    def __init__(self, name, trn, d, proto, pool, cfg, tau_of):
        self.name, self.trn, self.d, self.pool, self.cfg = name, trn, d, pool, cfg
        self.s = ARMS.index(SMALL)
        self.mask = arm_mask(cfg, ARMS, [pool.arm(a).deep_capable for a in ARMS])
        rng = np.random.default_rng(0)
        self.fold = rng.permutation(len(trn)) % K
        q, tok = np.zeros_like(np.asarray(trn.Q, float)), np.zeros_like(np.asarray(trn.Q, float))
        for f in range(K):
            a, b = np.flatnonzero(self.fold != f), np.flatnonzero(self.fold == f)
            p = proto.clone().fit(trn.subset(a)).predict(trn.subset(b))
            q[b], tok[b] = p.q, p.tokens
        self.router = proto.clone().fit(trn)
        self.p_te = self.router.predict(d)
        self.q_tr, self.q_te = q, self.p_te.q
        self.lat_tr = predicted_latency(pool, ARMS, trn.prompt_tokens, tok)
        self.lat_te = predicted_latency(pool, ARMS, d.prompt_tokens, self.p_te.tokens)
        self.c_tr = decide(cfg, SimpleNamespace(q=q, q_std=None, depth=None), self.lat_tr, self.mask)
        self.c_te = decide(cfg, self.p_te, self.lat_te, self.mask)
        self.tau_tr, self.tau_te = np.asarray(tau_of(trn)), np.asarray(tau_of(d))
        self.y_tr, self.ok_tr = self.targets(trn, self.c_tr, self.tau_tr)
        self.y_te, self.ok_te = self.targets(d, self.c_te, self.tau_te)
        n = np.arange(len(d))
        Q = np.asarray(d.Q, float)
        self.delta_te = np.nan_to_num(Q[:, self.s]) - np.nan_to_num(Q[n, self.c_te])     # 0.6B minus balanced pick
        self.saved_te = np.nan_to_num(d.L[n, self.c_te] - d.L[:, self.s])                  # seconds, reference profile
        Qt = np.asarray(trn.Q, float)
        nt = np.arange(len(trn))
        self.delta_tr = np.nan_to_num(Qt[:, self.s]) - np.nan_to_num(Qt[nt, self.c_tr])
        self.strata = np.asarray(d.source if name != "fresh test" else d.use_case)
        self.W = stratified_bootstrap_weights(self.strata, B=B, seed=0)
        inner = split_assign(trn.ids, trn.use_case, seed=14, frac=(0.82, 0.18, 0.0))
        self.in_tr, self.in_va = np.flatnonzero(inner == "train"), np.flatnonzero(inner == "val")

    def targets(self, data, choice, tau):
        Q = np.asarray(data.Q, float)
        qs, qc = Q[:, self.s], Q[np.arange(len(data)), choice]
        ok = np.isfinite(qs) & np.isfinite(qc)
        return {"right": np.nan_to_num(qs) >= tau - 1e-9, "safe": np.nan_to_num(qs) >= np.nan_to_num(qc) - 1e-9}, ok


def select(st: Setting, Xfn, keys, target):
    """(key, C) with the best inner-validation AUROC: keys screened at the middle C, then C tuned for the best key."""
    y, ok = st.y_tr[target], st.ok_tr
    tr, va = st.in_tr[ok[st.in_tr]], st.in_va[ok[st.in_va]]

    def val_auc(key, C_):
        X = Xfn(key)
        m = logreg(C_).fit(X[tr], y[tr])
        return roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
    scr = {k: val_auc(k, CS[1]) for k in keys}
    best = max(scr, key=scr.get)
    cs = {CS[1]: scr[best], **{c: val_auc(best, c) for c in CS if c != CS[1]}}
    c = max(cs, key=cs.get)
    return best, c, {"screen_val_auroc": scr, "C_val_auroc": cs}


def crossfit(st: Setting, Xtr, Xte, target, C_, Xextra=None):
    """Out-of-fold training scores, test scores from the model fitted on all training data (and any extra rows)."""
    y, ok = st.y_tr[target], st.ok_tr
    oof = np.zeros(len(Xtr))
    for f in range(K):
        a, b = np.flatnonzero((st.fold != f) & ok), np.flatnonzero(st.fold == f)
        oof[b] = logreg(C_).fit(Xtr[a], y[a]).predict_proba(Xtr[b])[:, 1]
    m = logreg(C_).fit(Xtr[ok], y[ok])
    te = m.predict_proba(Xte)[:, 1]
    ex = m.predict_proba(Xextra)[:, 1] if Xextra is not None else None
    return oof, te, ex


def auroc_rows(st: Setting, scores: dict, target: str, ref: str):
    y, ok = st.y_te[target], st.ok_te
    src = np.asarray(st.d.source)
    idx_by = {g: np.flatnonzero((st.strata == g) & ok) for g in np.unique(st.strata)}
    rng = np.random.default_rng(1)
    boots = [np.concatenate([rng.choice(v, len(v)) for v in idx_by.values()]) for _ in range(B)]
    out = {}
    for name, s in scores.items():
        m = ok & np.isfinite(s)
        r = {"auroc": float(roc_auc_score(y[m], s[m])), "within": within_auroc(y[m], s[m], src[m]), "n": int(m.sum())}
        mm = m & (st.c_te != st.s)                  # the decisions that matter: balanced did not already pick the 0.6B
        r["auroc_off_small"] = float(roc_auc_score(y[mm], s[mm])) if len(set(y[mm])) == 2 else float("nan")
        out[name] = r
    sref = scores[ref]
    for name, s in scores.items():
        if name == ref:
            continue
        m = np.isfinite(s) & np.isfinite(sref)
        diffs, wdiffs = [], []
        for b_, bi in enumerate(boots):
            bi = bi[m[bi]]
            if len(set(y[bi])) == 2:
                diffs.append(roc_auc_score(y[bi], s[bi]) - roc_auc_score(y[bi], sref[bi]))
                if b_ < B_WITHIN:
                    wdiffs.append(within_auroc(y[bi], s[bi], src[bi]) - within_auroc(y[bi], sref[bi], src[bi]))
        diffs, wdiffs = np.array(diffs), np.array(wdiffs)
        mw = m & ok
        out[name]["vs_ref"] = {"diff": out[name]["auroc"] - out[ref]["auroc"], "ci": [float(np.quantile(diffs, .025)),
                               float(np.quantile(diffs, .975))], "p": boot_p(diffs)}
        wd = within_auroc(y[mw], s[mw], src[mw]) - within_auroc(y[mw], sref[mw], src[mw])
        out[name]["within_vs_ref"] = {"diff": float(wd), "ci": [float(np.quantile(wdiffs, .025)), float(np.quantile(wdiffs, .975))],
                                      "p": boot_p(wdiffs)}
    return out


def curve(st: Setting, s_te, s_tr):
    """Send the top-scored share of test questions to the 0.6B instead of the balanced pick."""
    n = len(s_te)
    rng = np.random.default_rng(2)
    order = np.lexsort((rng.random(n), -np.nan_to_num(s_te, nan=-np.inf)))
    rows = {}
    for c in COVERAGES:
        flag = np.zeros(n)
        flag[order[: int(round(c * n))]] = 1
        rows[f"{c:.2f}"] = flagged_stats(st, flag)
    cum = np.cumsum(st.delta_te[order]) / np.arange(1, n + 1)
    good = np.flatnonzero(cum >= -LOSS_BUDGET)
    k_ok = int(good.max()) + 1 if len(good) else 0
    # deployable: threshold chosen on cross-fitted training scores, applied to the test
    o_tr = np.argsort(-np.nan_to_num(s_tr, nan=-np.inf), kind="stable")
    cum_tr = np.cumsum(st.delta_tr[o_tr]) / np.arange(1, len(o_tr) + 1)
    g_tr = np.flatnonzero(cum_tr >= -LOSS_BUDGET)
    thr = float(s_tr[o_tr[g_tr.max()]]) if len(g_tr) else float("inf")
    chosen = flagged_stats(st, (np.nan_to_num(s_te, nan=-np.inf) >= thr).astype(float))
    chosen["threshold"] = thr
    chosen["train_coverage"] = float((g_tr.max() + 1) / len(o_tr)) if len(g_tr) else 0.0
    return {"by_coverage": rows, "max_coverage_within_budget_test": k_ok / n, "threshold_from_training": chosen}


def flagged_stats(st: Setting, flag):
    already = (st.c_te == st.s).astype(float)
    W = st.W
    nf = max(flag.sum(), 1)
    dl = float((flag * st.delta_te).sum() / nf)
    db = (W @ (flag * st.delta_te)) / np.maximum(W @ flag, 1)
    overall = (W @ (flag * st.delta_te)) / W.sum(1)
    return {"coverage": float(flag.mean()), "newly_moved": float((flag * (1 - already)).mean()),
            "delta_flagged": dl, "delta_ci": [float(np.quantile(db, .025)), float(np.quantile(db, .975))],
            "p_delta": boot_p(db),
            "delta_all_questions": float((flag * st.delta_te).sum() / len(flag)),
            "delta_all_ci": [float(np.quantile(overall, .025)), float(np.quantile(overall, .975))],
            "saved_s_flagged": float((flag * st.saved_te).sum() / nf), "saved_s_per_question": float((flag * st.saved_te).mean())}


def path_auc(st: Setting, q, w=None):
    d = st.d
    lo, hi = C.latency_range(C.single_arm_policies(d.Q, d.L, d.arm_ids))
    ps = C.sweep_tradeoff("x", q, st.lat_te, d.Q, d.L)
    return ps, lo, hi, float(C.path_area(*C.path_curve(ps)[:2], lo, hi))


def router_plus(st: Setting, x_tr, x_te):
    """Harness method: the router's cluster estimate plus a per-model shift for this question's within-cluster difficulty
    (x larger = harder); slopes fitted on cross-fitted training predictions."""
    trn, d = st.trn, st.d
    km = st.router.km_
    ctr, cte = km.predict(trn.emb), km.predict(d.emb)
    means = {c: np.nanmean(x_tr[ctr == c]) for c in np.unique(ctr)}
    g = float(np.nanmean(x_tr))
    wtr = x_tr - np.array([means.get(c, g) for c in ctr])
    wte = x_te - np.array([means.get(c, g) for c in cte])
    sd = float(np.nanstd(wtr)) or 1.0
    wtr, wte = wtr / sd, wte / sd
    R = np.asarray(trn.Q, float) - st.q_tr
    b = np.array([np.nansum(wtr * R[:, a]) / max(1e-9, np.sum(wtr[np.isfinite(R[:, a])] ** 2)) for a in range(R.shape[1])])
    qa = st.q_te + wte[:, None] * b[None, :]
    return compare_paths(st, qa, st.q_te)


def compare_paths(st: Setting, qa, qb):
    ps_a, lo, hi, auc_a = path_auc(st, qa)
    ps_b, _, _, auc_b = path_auc(st, qb)
    dd = np.array([C.path_area(*C.path_curve(ps_a, w)[:2], lo, hi) - C.path_area(*C.path_curve(ps_b, w)[:2], lo, hi) for w in st.W])
    return {"auc": auc_a, "base": auc_b, "gain": auc_a - auc_b, "ci": [float(np.quantile(dd, .025)), float(np.quantile(dd, .975))],
            "p": boot_p(dd)}


def yes_no_col(yn, ids, fld):
    v = np.array([yn.get(str(i), {}).get(fld, np.nan) for i in ids], float)
    return np.where(np.isfinite(v), v, np.nanmean(v))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="label", choices=["label", "serve"])
    args = ap.parse_args()
    pool = load_pool(arm_ids=ARMS)
    meta = json.loads(repo_path("artifacts", "router", "router.json").read_text())
    cfg = ModeConfig(**meta["modes"]["balanced"])
    proto = QualityRouter.load(repo_path("artifacts", "router", "router.pkl"))
    proto = type(proto)(n_clusters=proto.n_clusters, smoothing=proto.smoothing)
    corpus = Corpus.load(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    rr = {**benchmark_records(), **{r["id"]: r for r in read_jsonl(repo_path("data", "reserve", "reserve_ood.jsonl"))}}
    tau_of = lambda d: default_tau([rr[str(i)]["grader"] for i in d.ids])
    train, test = corpus.holdout("fresh")
    test = test.subset(np.flatnonzero((test.emb @ train.emb.T).max(1) < 0.95))
    full12 = concat([corpus.waves["wave 1"], corpus.waves["wave 2"]])
    ood = Corpus.reserve_ood(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    ood = ood.subset(np.flatnonzero((ood.emb @ full12.emb.T).max(1) < 0.95))
    H = Hidden(args.variant)
    yn_path = repo_path("data", "external", "difficulty", "yes_no.jsonl")
    yn = {r["id"]: r for r in read_jsonl(yn_path)} if yn_path.exists() else {}
    yn_fields = set(next(iter(yn.values()))) if yn else set()
    extra_ids = sorted(set(H.row) - {str(i) for i in full12.ids})          # harness file: everything else
    res = {"variant": args.variant, "loss_budget": LOSS_BUDGET, "settings": {}}
    harness = {}
    for name, trn, d in (("fresh test", train, test), ("never-used datasets", full12, ood)):
        print(f"== {name}: train {len(trn)}, test {len(d)}", flush=True)
        st = Setting(name, trn, d, proto, pool, cfg, tau_of)
        out = {"n_train": len(trn), "n_test": len(d), "share_balanced_picks_small_test": float((st.c_te == st.s).mean()),
               "rate_right_test": float(st.y_te["right"][st.ok_te].mean()), "rate_safe_test": float(st.y_te["safe"][st.ok_te].mean()),
               "selection": {}, "auroc": {}, "curve": {}}
        scores_te, scores_tr = {"right": {}, "safe": {}}, {"right": {}, "safe": {}}
        best_key = {}
        for target in ("right", "safe"):
            Xh = lambda key: H.X(trn.ids, key)
            key, C_, info = select(st, Xh, H.keys, target)
            best_key[target] = key
            out["selection"][target] = {"key": key, "C": C_, **info}
            print(f"  {target}: best {key} C={C_} (val AUROC {info['C'][C_]:.3f})", flush=True)
            Xtr, Xte = H.X(trn.ids, key), H.X(d.ids, key)
            ex = H.X(extra_ids, key) if name == "never-used datasets" else None
            oof, te, exs = crossfit(st, Xtr, Xte, target, C_, ex)
            scores_tr[target]["probe (hidden state)"], scores_te[target]["probe (hidden state)"] = oof, te
            if exs is not None:
                for i, v in zip(extra_ids, exs):
                    harness.setdefault(i, {"id": i})[f"p_{target}"] = float(v)
                for i, v in zip(trn.ids, oof):
                    harness.setdefault(str(i), {"id": str(i)})[f"p_{target}"] = float(v)
            # final layer, last token: what llama.cpp's embedding output gives without a second runtime
            _, c28, _ = select(st, Xh, ["last_28"], target)
            o, t, _ = crossfit(st, H.X(trn.ids, "last_28"), H.X(d.ids, "last_28"), target, c28)
            scores_tr[target]["probe (final layer, last token)"], scores_te[target]["probe (final layer, last token)"] = o, t
            # baselines: the bge-small embedding the router already uses, and both together
            _, cb, _ = select(st, lambda k: trn.emb.astype(np.float32), ["bge"], target)
            o, t, _ = crossfit(st, trn.emb.astype(np.float32), d.emb.astype(np.float32), target, cb)
            scores_tr[target]["bge-small embedding (logistic)"], scores_te[target]["bge-small embedding (logistic)"] = o, t
            cat = lambda data: np.hstack([data.emb.astype(np.float32), H.X(data.ids, key)])
            o, t, _ = crossfit(st, cat(trn), cat(d), target, C_)
            scores_tr[target]["bge + hidden state"], scores_te[target]["bge + hidden state"] = o, t
            n_tr, n_te = np.arange(len(trn)), np.arange(len(d))
            if target == "right":
                o, t = st.q_tr[:, st.s], st.q_te[:, st.s]
            else:
                o, t = st.q_tr[:, st.s] - st.q_tr[n_tr, st.c_tr], st.q_te[:, st.s] - st.q_te[n_te, st.c_te]
            scores_tr[target]["router's own estimate"], scores_te[target]["router's own estimate"] = o, t
            # zero-shot anchors: the variant with the best inner-validation AUROC for this target
            an_tr, an_te = anchor_scores(trn.emb), anchor_scores(d.emb)
            y, ok = st.y_tr[target], st.ok_tr
            va = st.in_va[ok[st.in_va]]
            an_val = {v: float(roc_auc_score(y[va], an_tr[v][va])) for v in an_tr}
            an_best = max(an_val, key=an_val.get)
            m_te = st.ok_te
            out["selection"][target]["anchor"] = {"chosen": an_best, "val_auroc": an_val,
                                                  "test_auroc": {v: float(roc_auc_score(st.y_te[target][m_te], an_te[v][m_te]))
                                                                 for v in an_te}}
            print(f"  {target}: anchor variant {an_best} (val AUROC {an_val[an_best]:.3f})", flush=True)
            scores_tr[target]["zero-shot easy anchor"], scores_te[target]["zero-shot easy anchor"] = an_tr[an_best], an_te[an_best]
            # data-derived contrast: centroid of all-right minus centroid of none-right (cross-fitted on training data)
            tau_tr_arr = np.asarray(tau_of(trn))
            o = np.zeros(len(trn))
            for f in range(K):
                a, b = np.flatnonzero(st.fold != f), np.flatnonzero(st.fold == f)
                o[b] = centroid_score(trn.emb[a], trn.Q[a], tau_tr_arr[a], trn.emb[b])
            t = centroid_score(trn.emb, trn.Q, tau_tr_arr, d.emb)
            scores_tr[target]["centroid: all-right minus none-right"], scores_te[target]["centroid: all-right minus none-right"] = o, t
            # yes/no self-assessment (one prefill, P(Yes) vs P(No); scripts/difficulty_models/yes_no.py): raw, and as an
            # extra feature next to the bge embedding (same L2 strength as the bge logistic)
            for fld, label in YES_NO.items():
                if fld not in yn_fields:
                    continue
                ytr, yte = yes_no_col(yn, trn.ids, fld), yes_no_col(yn, d.ids, fld)
                scores_tr[target][label], scores_te[target][label] = ytr, yte
                o, t, _ = crossfit(st, np.hstack([trn.emb, logit(ytr)[:, None]]).astype(np.float32),
                                   np.hstack([d.emb, logit(yte)[:, None]]).astype(np.float32), target, cb)
                scores_tr[target][f"bge + {label}"], scores_te[target][f"bge + {label}"] = o, t
            conf_tr = trn.conf[:, st.s] if trn.conf is not None else np.full(len(trn), np.nan)
            conf_te = d.conf[:, st.s] if d.conf is not None else np.full(len(d), np.nan)
            scores_tr[target]["0.6B confidence (after answering)"] = conf_tr
            scores_te[target]["0.6B confidence (after answering)"] = conf_te
            out["auroc"][target] = auroc_rows(st, scores_te[target], target, "bge-small embedding (logistic)")
        for target in ("safe", "right"):
            out["curve"][target] = {}
            for nm in scores_te[target]:
                s_tr, s_te = scores_tr[target][nm], scores_te[target][nm]
                if not np.isfinite(s_tr).any():
                    s_tr = np.full(len(trn), -np.inf)
                out["curve"][target][nm] = curve(st, s_te, np.nan_to_num(s_tr, nan=-np.inf))
        # item-response difficulty head with the hidden state in place of the embedding, and router + within-cluster shift
        key = best_key["right"]
        pca = make_pipeline(StandardScaler(), PCA(256, svd_solver="randomized", random_state=0)).fit(H.X(trn.ids, key))
        Z = lambda data: (pca.transform(H.X(data.ids, key)) / 4.0).astype(np.float32)
        tau_tr = tau_of(trn)
        heads = {"embedding (shipped head)": (trn, d),
                 "hidden state (PCA 256)": (replace(trn, emb=Z(trn)), replace(d, emb=Z(d))),
                 "embedding + hidden state": (replace(trn, emb=np.hstack([trn.emb, Z(trn)]).astype(np.float32)),
                                              replace(d, emb=np.hstack([d.emb, Z(d)]).astype(np.float32)))}
        out["irt_head"] = {}
        for hn, (a, b) in heads.items():
            h = DifficultyHead().fit(a, tau_tr)
            out["irt_head"][hn] = compare_paths(st, h.proba(b), st.q_te)
            print(f"  head {hn}: path AUC {out['irt_head'][hn]['auc']:.4f} (router {out['irt_head'][hn]['base']:.4f})", flush=True)
        out["router_plus"] = {}
        for nm in ("probe (hidden state)", "bge-small embedding (logistic)", "bge + hidden state"):
            out["router_plus"][nm] = router_plus(st, -logit(scores_tr["right"][nm]), -logit(scores_te["right"][nm]))
        res["settings"][name] = out
    probes = {i: harness[i] for i in sorted(harness) if i.startswith("probe:")}
    res["probes"] = probes
    out_dir = repo_path("reports", "hidden_probe")
    out_dir.mkdir(parents=True, exist_ok=True)
    sfx = "" if args.variant == "label" else "_serve"
    (out_dir / f"results{sfx}.json").write_text(json.dumps(res, indent=2))
    with open(repo_path("data", "external", "difficulty", f"qwen3-0.6b-hidden{sfx}.jsonl"), "w", encoding="utf-8") as f:
        for r in harness.values():
            f.write(json.dumps(r) + "\n")
    md = report(res)
    (out_dir / f"results{sfx}.md").write_text(md, encoding="utf-8")
    print(md)


def _fmt_ci(ci):
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def report(res) -> str:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent / "difficulty_models"))
    from common import PROBES
    v = res["variant"]
    L = [f"# Hidden-state probe on Qwen3-0.6B ({'prompt as labelled' if v == 'label' else 'demo system prompt'})", "",
         "Qwen3-0.6B reads the prompt once (prefill, no answer); a logistic regression on one layer's hidden state predicts "
         "(right) whether its answer will be right and (safe) whether it will do at least as well as the model the shipped "
         "router's balanced mode picks. Layer, pooling and regularisation chosen on an inner validation split of the "
         "training data. Paired stratified bootstrap; * p < 0.05, ** p < 0.01 (difference to the bge-small logistic "
         "baseline for AUROC; the 0.6B confidence row needs the answer first and is a reference only).", ""]
    for name, o in res["settings"].items():
        L += [f"## {name} (train {o['n_train']}, test {o['n_test']})", "",
              f"0.6B right on {o['rate_right_test']:.0%} of test questions; at least as good as the balanced pick on "
              f"{o['rate_safe_test']:.0%}; balanced already picks the 0.6B for {o['share_balanced_picks_small_test']:.0%}.",
              f"Chosen: right -> {o['selection']['right']['key']} (C={o['selection']['right']['C']}), "
              f"safe -> {o['selection']['safe']['key']} (C={o['selection']['safe']['C']}).", "",
              "| score | AUROC right | within-dataset | AUROC safe | within-dataset | safe, where balanced picks another model | "
              "right vs bge | right vs bge, within-dataset | safe vs bge | safe vs bge, within-dataset |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for nm, r in o["auroc"]["right"].items():
            s = o["auroc"]["safe"][nm]
            vr, vs = r.get("vs_ref"), s.get("vs_ref")
            f = lambda x: f"{x['diff']:+.3f}{stars(x['p'])} {_fmt_ci(x['ci'])}" if x else "-"
            L.append(f"| {nm} | {r['auroc']:.3f} | {r['within']:.3f} | {s['auroc']:.3f} | {s['within']:.3f} | "
                     f"{s['auroc_off_small']:.3f} | {f(vr)} | {f(r.get('within_vs_ref'))} | {f(vs)} | {f(s.get('within_vs_ref'))} |")
        an = o["selection"]["right"]["anchor"]
        L += ["", "Zero-shot anchor variants (cosine of the bge-small embedding to anchor texts; no training): AUROC for "
                  "the 0.6B right, inner validation / test; the starred variant was chosen on inner validation.", "",
              "| anchor variant | right: val | right: test | safe: val | safe: test |", "|---|---|---|---|---|"]
        sa = o["selection"]["safe"]["anchor"]
        for vname in an["val_auroc"]:
            mark = (" (chosen: right)" if vname == an["chosen"] else "") + (" (chosen: safe)" if vname == sa["chosen"] else "")
            L.append(f"| {vname}{mark} | {an['val_auroc'][vname]:.3f} | {an['test_auroc'][vname]:.3f} | "
                     f"{sa['val_auroc'][vname]:.3f} | {sa['test_auroc'][vname]:.3f} |")
        for tg in ("safe", "right"):
            cvs = o["curve"][tg]
            L += ["", f"Send-to-0.6B curve, scores trained for target {tg}: the 0.6B's quality minus the balanced pick's on the "
                      f"top-scored share of the test (negative = a loss; * the loss is significant).", "",
                  "| score | " + " | ".join(f"{float(c):.0%}" for c in next(iter(cvs.values()))["by_coverage"]) +
                  f" | largest share with loss <= {res['loss_budget']} (test) |",
                  "|---|" + "---|" * (len(COVERAGES) + 1)]
            for nm, cv in cvs.items():
                cells = [f"{r['delta_flagged']:+.3f}{stars(r['p_delta'])}" for r in cv["by_coverage"].values()]
                L.append(f"| {nm} | " + " | ".join(cells) + f" | {cv['max_coverage_within_budget_test']:.0%} |")
            L += ["", f"Deployable version (target {tg}): threshold chosen on cross-fitted training scores for loss <= "
                      f"{res['loss_budget']}, then applied to the test.", "",
                  "| score | train share | test share | newly moved off the balanced pick | quality change on flagged | "
                  "quality change, all questions | seconds saved per flagged question | per question |",
                  "|---|---|---|---|---|---|---|---|"]
            for nm, cv in cvs.items():
                t = cv["threshold_from_training"]
                L.append(f"| {nm} | {t['train_coverage']:.0%} | {t['coverage']:.0%} | {t['newly_moved']:.0%} | "
                         f"{t['delta_flagged']:+.3f}{stars(t['p_delta'])} {_fmt_ci(t['delta_ci'])} | "
                         f"{t['delta_all_questions']:+.4f} {_fmt_ci(t['delta_all_ci'])} | {t['saved_s_flagged']:.1f} | {t['saved_s_per_question']:.2f} |")
        L += ["", "Item-response difficulty head and router + within-cluster difficulty (path AUC; gain vs the router alone):", "",
              "| variant | path AUC | router | gain |", "|---|---|---|---|"]
        for nm, r in o["irt_head"].items():
            L.append(f"| head: {nm} | {r['auc']:.4f} | {r['base']:.4f} | {r['gain']:+.4f}{stars(r['p'])} {_fmt_ci(r['ci'])} |")
        for nm, r in o["router_plus"].items():
            L.append(f"| router + within-cluster {nm} | {r['auc']:.4f} | {r['base']:.4f} | {r['gain']:+.4f}{stars(r['p'])} {_fmt_ci(r['ci'])} |")
        L.append("")
    L += ["## Probes (model trained on waves 1-2)", "", "| probe | P(0.6B right) | P(0.6B as good as balanced pick) |", "|---|---|---|"]
    for i, p in enumerate(PROBES):
        r = res["probes"].get(f"probe:{i}", {})
        L.append(f"| {p} | {r.get('p_right', float('nan')):.2f} | {r.get('p_safe', float('nan')):.2f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
