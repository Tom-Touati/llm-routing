"""Cross-validated development lab (exploratory; rival = trained topic routing).

The pre-registered test is spent, so for further development every labelled prompt is
development data, scored by grouped, stratified K-fold cross-validation: every prompt gets an
out-of-fold (OOF) prediction from routers that never saw it or its near-duplicates. That puts
~2,900 prompts in the evaluation instead of the 397 of a single dev split. Inside each fold,
each family is tuned on an inner validation split (existing `tune_family`), then refit on the
fold's full training part, exactly as in the main protocol. Any claim made from this lab must
be confirmed on a fresh held-out set (reports/prereg_fresh.md).

  python scripts/cv_lab.py [--families ...] [--folds 5] [--B 500] [--tag NAME] [--analysis]

Writes reports/cv/<tag>/{results.json,results.md,oof.npz} and, with --analysis, error_analysis.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.eval.experiment import concat_data, default_specs, tune_family  # noqa: E402
from llm_router.eval.stats import ci, stratified_bootstrap_weights  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import predicted_latency  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

MAIN_ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
DEFAULT_FAMILIES = ["no_routing", "topic_trained", "topic_gold", "knn", "cluster", "topic_plus", "mlp"]


def extra_specs():
    """New families (routers/residual.py); imported lazily so the lab runs without them."""
    try:
        from llm_router.routers.residual import residual_specs
        return residual_specs()
    except ImportError:
        return []


def dup_groups(emb: np.ndarray, thresh: float = 0.95) -> np.ndarray:
    """Connected components of the 'near-duplicate' graph (cosine >= thresh): a group never
    straddles two folds, so kNN-style routers cannot read a near-copy's label."""
    n = len(emb)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s in range(0, n, 1024):
        S = emb[s:s + 1024] @ emb.T
        for a, b in zip(*np.nonzero(S >= thresh)):
            a += s
            if a < b:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    return np.array([find(i) for i in range(n)])


def make_folds(ids, strata, groups, k: int, seed: int = 21) -> np.ndarray:
    """Stratified, grouped fold ids: groups are ranked by a hash of their first member within
    each stratum and dealt round-robin."""
    fold = np.empty(len(ids), dtype=int)
    first = {}
    for i, g in enumerate(groups):
        first.setdefault(g, i)
    g_stratum = {g: strata[i] for g, i in first.items()}
    by_s: dict = {}
    for g, s in g_stratum.items():
        by_s.setdefault(s, []).append(g)
    g_fold = {}
    off = 0
    for s in sorted(by_s):
        gs = sorted(by_s[s], key=lambda g: hashlib.sha1(f"{seed}:{ids[first[g]]}".encode()).hexdigest())
        for j, g in enumerate(gs):
            g_fold[g] = (j + off) % k
        off += len(gs)
    for i, g in enumerate(groups):
        fold[i] = g_fold[g]
    return fold


def load(quality_source="auto_only", embedder=None):
    """`embedder` changes only what learned routers see (data.emb); topic classifiers, the near-duplicate
    groups and therefore the folds always use bge-small (data.emb_q), so the rival and folds stay fixed."""
    pool = load_pool(arm_ids=MAIN_ARMS)
    data, _ = build_router_data(pool, MAIN_ARMS, quality_source=quality_source,
                                embedder=("BAAI/bge-small-en-v1.5", "fastembed"))
    from dataclasses import replace
    q = data.emb
    emb = q
    if embedder:
        d2, _ = build_router_data(pool, MAIN_ARMS, quality_source=quality_source, embedder=tuple(embedder))
        assert (d2.ids == data.ids).all()
        emb = d2.emb
    data = replace(data, emb=emb, emb_q=q, D=None)  # depth is not scored here; skips the depth refits
    return pool, data


def run_cv(pool, data, specs, folds, k, log=print, train_frac: float = 1.0):
    """OOF q / token / latency predictions per family, plus the configuration picked per fold."""
    n, A = data.Q.shape
    oof = {s.family: {"q": np.full((n, A), np.nan), "tok": np.full((n, A), np.nan)} for s in specs}
    picked = {s.family: [] for s in specs}
    for f in range(k):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        if train_frac < 1.0:  # learning curve: keep a nested, stratified fraction of the training folds
            keep = split_assign(data.ids[tr], data.use_case[tr], seed=99, frac=(train_frac, 1 - train_frac, 0.0)) == "train"
            tr = tr[keep]
        dtr = data.subset(tr)
        inner = split_assign(dtr.ids, dtr.use_case, seed=14 + f, frac=(0.82, 0.18, 0.0))
        itr, iva = dtr.subset(np.flatnonzero(inner == "train")), dtr.subset(np.flatnonzero(inner == "val"))
        dte = data.subset(te)
        for s in specs:
            t0 = time.time()
            t = tune_family(s, itr, iva, pool)
            t.router.fit(dtr)
            p = t.router.predict(dte)
            oof[s.family]["q"][te] = p.q
            oof[s.family]["tok"][te] = p.tokens
            picked[s.family].append(t.router.name)
            log(f"  fold {f} {s.family:22s} {t.router.name:40s} val_auc={t.val_auc:.4f} ({time.time() - t0:.0f}s)")
    for fam, o in oof.items():
        o["lat"] = predicted_latency(pool, data.arm_ids, data.prompt_tokens, o["tok"])
    return oof, picked


def score(data, oof, rival="topic_trained", B=500, seed=0):
    singles = C.single_arm_policies(data.Q, data.L, data.arm_ids)
    lo, hi = C.latency_range(singles)
    ps = {f: C.sweep_tradeoff(f, o["q"], o["lat"], data.Q, data.L) for f, o in oof.items()}
    ps["oracle"] = C.oracle_policies(data.Q, data.L)

    def auc(p, w=None):
        x, y, _ = C.path_curve(p, w)
        return C.path_area(x, y, lo, hi)

    W = stratified_bootstrap_weights(data.use_case, B=B, seed=seed)
    point = {f: auc(p) for f, p in ps.items()}
    boot = {f: np.array([auc(p, W[b]) for b in range(B)]) for f, p in ps.items()}
    out = {}
    for f in ps:
        d = boot[f] - boot[rival]
        out[f] = {"auc": point[f], "gain_vs_rival": point[f] - point[rival], "ci": ci(d),
                  "p_le_0": float((d <= 0).mean()),
                  "gap_recovered": (point[f] - point[rival]) / max(point["oracle"] - point[rival], 1e-9)}
    # per use case (descriptive)
    per_uc = {}
    for u in np.unique(data.use_case):
        m = data.use_case == u
        w = m.astype(float)
        per_uc[u] = {f: auc(p, w) - auc(ps[rival], w) for f, p in ps.items() if f not in ("oracle",)}
    return out, per_uc, ps, (lo, hi)


# ------------------------------------------------------------------------------- error analysis
def error_analysis(data, oof, ps, rng_lohi, focus: list[str], rival="topic_trained") -> list[str]:
    Q = np.where(np.isfinite(data.Q), data.Q, 0.0)
    n, A = Q.shape
    L = []
    # 1) What part of the label matrix can routing use at all?
    mu = Q.mean(1, keepdims=True)
    R = Q - mu                                   # relative quality: the only part that changes argmax
    src = data.source
    src_mean = np.zeros_like(R)
    for s in np.unique(src):
        m = src == s
        src_mean[m] = R[m].mean(0)
    tot, diff_var = Q.var(), mu.var()
    rel_var, between = R.var(), src_mean.var()
    L += ["## 1. Where is the routable signal?", "",
          "Adding the same number to every model's score for a prompt never changes which model is picked, so only "
          "*relative* quality (score minus the prompt's mean over models) matters for routing.", "",
          "| component | variance | share |", "|---|---|---|",
          f"| total (per prompt x model) | {tot:.4f} | 100% |",
          f"| prompt difficulty (mean over models) | {diff_var:.4f} | {diff_var / tot:.0%} |",
          f"| relative quality | {rel_var:.4f} | {rel_var / tot:.0%} |",
          f"| - of which between datasets (what topic routing can see) | {between:.4f} | {between / tot:.0%} |",
          f"| - of which within dataset (what a learned router must add) | {rel_var - between:.4f} | {(rel_var - between) / tot:.0%} |", ""]
    # 2) How much of the within-dataset relative signal does each family capture (OOF R^2)?
    L += ["## 2. Out-of-fold R^2 on relative quality", "",
          "R^2 of each router's predicted relative quality (prediction minus its mean over models) against the "
          "realised relative quality; 'within' is computed after removing each dataset's mean, i.e. only the part "
          "topic routing cannot see.", "",
          "| family | R^2 relative | R^2 within dataset |", "|---|---|---|"]
    Rw = R - src_mean
    for f in focus:
        P = oof[f]["q"]
        Pr = P - P.mean(1, keepdims=True)
        Ps = np.zeros_like(Pr)
        for s in np.unique(src):
            m = src == s
            Ps[m] = Pr[m].mean(0)
        r2 = 1 - ((R - Pr) ** 2).sum() / (R ** 2).sum()
        r2w = 1 - ((Rw - (Pr - Ps)) ** 2).sum() / (Rw ** 2).sum()
        L.append(f"| {f} | {r2:+.4f} | {r2w:+.4f} |")
    L.append("")
    # 3) Decision-level comparison at the balanced operating point (rival's lam at the curve knee:
    #    the lam whose mean latency is closest to the middle of the single-arm latency range).
    lo, hi = rng_lohi
    lams = C.LAM_GRID
    lat_r = ps[rival].Lsel.mean(1)
    j = int(np.argmin(np.abs(lat_r - (lo + hi) / 2)))
    L += [f"## 3. Per-prompt decisions at a mid-latency operating point (lam = {lams[j]:.3g})", ""]
    feats = {
        "nearest-neighbour similarity": None,
        "prompt tokens": data.prompt_tokens.astype(float),
    }
    E = data.emb
    nn = np.empty(n)
    for s in range(0, n, 1024):
        S = E[s:s + 1024] @ E.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -9
        nn[s:s + 1024] = S.max(1)
    feats["nearest-neighbour similarity"] = nn
    for f in [x for x in focus if x != rival]:
        # match latency: pick f's lam whose mean latency is closest to the rival's
        lat_f = ps[f].Lsel.mean(1)
        jf = int(np.argmin(np.abs(lat_f - lat_r[j])))
        qf, qr = ps[f].Qsel[jf], ps[rival].Qsel[j]
        cf = np.argmax(oof[f]["q"] - lams[jf] * oof[f]["lat"] - 1e-9 * oof[f]["lat"], 1)
        cr = np.argmax(oof[rival]["q"] - lams[j] * oof[rival]["lat"] - 1e-9 * oof[rival]["lat"], 1)
        dif = cf != cr
        win, loss = ((qf > qr) & dif).sum(), ((qf < qr) & dif).sum()
        L += [f"### {f} vs {rival} (latency {lat_f[jf]:.1f}s vs {lat_r[j]:.1f}s; quality {qf.mean():.4f} vs {qr.mean():.4f})", "",
              f"Different model chosen on {dif.mean():.0%} of prompts; of those, {f} better on {win}, worse on {loss}, "
              f"tie on {dif.sum() - win - loss} (net {win - loss:+d} prompts).", "",
              "| use case | n | differ | wins | losses | net |", "|---|---|---|---|---|---|"]
        for u in np.unique(data.use_case):
            m = data.use_case == u
            w_, l_ = ((qf > qr) & dif & m).sum(), ((qf < qr) & dif & m).sum()
            L.append(f"| {u} | {m.sum()} | {(dif & m).sum()} | {w_} | {l_} | {w_ - l_:+d} |")
        L.append("")
        for name, x in feats.items():
            qs = np.quantile(x, [0.25, 0.5, 0.75])
            b = np.digitize(x, qs)
            L += [f"By {name} quartile:", "", "| quartile | range | differ | net wins |", "|---|---|---|---|"]
            for k in range(4):
                m = b == k
                rng_ = f"{x[m].min():.3g}-{x[m].max():.3g}"
                L.append(f"| Q{k + 1} | {rng_} | {(dif & m).mean() / max(m.mean(), 1e-9):.0%} | "
                         f"{((qf > qr) & dif & m).sum() - ((qf < qr) & dif & m).sum():+d} |")
            L.append("")
        # which arm swaps cost/gain the most
        pairs: dict = {}
        for i in np.flatnonzero(dif):
            key = (data.arm_ids[cr[i]], data.arm_ids[cf[i]])
            d = pairs.setdefault(key, [0, 0, 0])
            d[0] += 1
            d[1] += int(qf[i] > qr[i])
            d[2] += int(qf[i] < qr[i])
        L += [f"Model swaps ({rival} choice -> {f} choice), most frequent:", "",
              "| rival picks | we pick | n | we win | we lose | net |", "|---|---|---|---|---|---|"]
        for (a, b2), (c, w_, l_) in sorted(pairs.items(), key=lambda kv: -kv[1][0])[:10]:
            L.append(f"| {a} | {b2} | {c} | {w_} | {l_} | {w_ - l_:+d} |")
        L.append("")
    # 4) Calibration of relative predictions: binned predicted vs realised advantage of the 4B
    a4 = data.arm_ids.index("qwen3-4b")
    a17 = data.arm_ids.index("qwen3-1.7b")
    L += ["## 4. Can routers tell when the 4B is needed? (qwen3-4b minus qwen3-1.7b)", "",
          "Prompts where the two models disagree carry all the signal for this decision. "
          "AUC = how well the predicted advantage ranks prompts where the 4B succeeds and the 1.7B fails "
          "above the reverse.", "", "| family | AUC (disagreements) | n |", "|---|---|---|"]
    real = Q[:, a4] - Q[:, a17]
    m = np.abs(real) > 0.5
    from sklearn.metrics import roc_auc_score
    for f in focus:
        pred = oof[f]["q"][:, a4] - oof[f]["q"][:, a17]
        L.append(f"| {f} | {roc_auc_score(real[m] > 0, pred[m]):.3f} | {m.sum()} |")
    L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=DEFAULT_FAMILIES)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--quality-source", default="auto_only")
    ap.add_argument("--analysis", action="store_true")
    ap.add_argument("--loso", action="store_true", help="leave-one-source-out folds (out-of-distribution check)")
    ap.add_argument("--embedder", nargs=2, help="NAME BACKEND for what learned routers see (default bge-small)")
    ap.add_argument("--merge", nargs="*", help="score the union of earlier runs' OOF predictions (tags) instead of fitting")
    ap.add_argument("--blend", nargs="*", default=[], help="with --merge: NAME=fam1+fam2 averages OOF predictions")
    ap.add_argument("--train-frac", type=float, default=1.0, help="learning curve: fraction of training folds used")
    a = ap.parse_args()
    t0 = time.time()
    pool, data = load(a.quality_source, a.embedder)
    groups = dup_groups(data.emb_q)
    folds = make_folds(data.ids, np.array([f"{u}|{s}" for u, s in zip(data.use_case, data.source)]), groups, a.folds)
    if a.loso:
        srcs = sorted(set(data.source))
        folds = np.array([srcs.index(s) for s in data.source])
        a.folds = len(srcs)
    print(f"{len(data)} prompts, {len(np.unique(groups))} near-duplicate groups, folds {np.bincount(folds).tolist()}", flush=True)
    if a.merge:
        oof, picked = {}, {}
        for t in a.merge:
            z = np.load(ROOT / "reports" / "cv" / t / "oof.npz", allow_pickle=False)
            assert (z["ids"] == data.ids).all() and (z["folds"] == folds).all(), f"{t}: different prompts or folds"
            for key in z.files:
                if "__" in key:
                    f, k = key.split("__")
                    oof.setdefault(f, {})[k] = z[key]
            picked.update(json.loads((ROOT / "reports" / "cv" / t / "results.json").read_text())["picked"])
        for b in a.blend:  # selected after looking at CV scores: exploratory, needs the fresh test
            name, members = b.split("=")
            ms = members.split("+")
            oof[name] = {k: np.mean([oof[m][k] for m in ms], axis=0) for k in ("q", "tok", "lat")}
            picked[name] = ms
        fams = list(dict.fromkeys(["no_routing", "topic_trained"] + [f for f in oof if f not in ("no_routing", "topic_trained")]))
        oof = {f: oof[f] for f in fams}
        return finish(a, data, folds, oof, picked, fams, t0)
    specs = {s.family: s for s in default_specs(None, fast=True) + extra_specs()}
    fams = list(dict.fromkeys(["no_routing", "topic_trained"] + a.families))
    oof, picked = run_cv(pool, data, [specs[f] for f in fams], folds, a.folds, log=lambda m: print(m, flush=True),
                         train_frac=a.train_frac)
    return finish(a, data, folds, oof, picked, fams, t0)


def finish(a, data, folds, oof, picked, fams, t0):
    res, per_uc, ps, lohi = score(data, oof, B=a.B)
    dest = ROOT / "reports" / "cv" / a.tag
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "oof.npz", ids=data.ids, folds=folds,
                        **{f"{f}__{k}": v for f, o in oof.items() for k, v in o.items()})
    (dest / "results.json").write_text(json.dumps({"n": len(data), "folds": a.folds, "train_frac": a.train_frac, "summary": res, "per_use_case": per_uc,
                                                   "picked": picked, "elapsed_s": time.time() - t0}, indent=1, default=float))
    Lr = [f"# Cross-validated comparison ({a.tag}; {a.folds}-fold, n={len(data)}, quality {a.quality_source})", "",
          "| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |", "|---|---|---|---|---|---|"]
    for f, v in sorted(res.items(), key=lambda kv: -kv[1]["auc"]):
        Lr.append(f"| {f} | {v['auc']:.4f} | {v['gain_vs_rival']:+.4f} | [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | "
                  f"{v['p_le_0']:.3f} | {v['gap_recovered']:.1%} |")
    Lr += ["", "Per use case (AUC gain vs topic_trained, descriptive):", "",
           "| use case | " + " | ".join(f for f in fams if f != "topic_trained") + " |", "|---|" + "---|" * (len(fams) - 1)]
    for u, d in per_uc.items():
        Lr.append(f"| {u} | " + " | ".join(f"{d[f]:+.4f}" for f in fams if f != "topic_trained") + " |")
    (dest / "results.md").write_text("\n".join(Lr), encoding="utf-8")
    print("\n".join(Lr), flush=True)
    if a.analysis:
        focus = [f for f in fams if f != "no_routing"]
        La = ["# Error analysis (cross-validated, out-of-fold predictions)", ""] + error_analysis(data, oof, ps, lohi, focus)
        (dest / "error_analysis.md").write_text("\n".join(La), encoding="utf-8")
        print(f"wrote {dest / 'error_analysis.md'}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
