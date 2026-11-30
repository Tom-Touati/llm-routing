"""Short-prompt rule: send prompts of at most N words (or M tokens) to Qwen3-0.6B. Is it safe, and up to what length?

  python scripts/short_prompt_rule.py   -> reports/short_prompt_rule/results.{json,md}

Sets: every labelled benchmark question (waves 1-3; the router's choice cross-fitted in 5 folds, so no question is
routed by a router that saw it) and the seven never-used datasets (router trained on waves 1-3; near-duplicates of
training questions, cosine >= 0.95, removed). For each threshold, on the prompts it covers: Qwen3-0.6B's quality
against the router's balanced and fast choices and against Qwen3-4B (automatic graders, paired bootstrap by dataset),
and the time saved (realised latency on the reference CPU profile).

Requirement, stated before looking (the rule ships only up to the longest threshold meeting it, in both sets):
  on the covered prompts the 0.6B is at most 0.02 below the balanced choice, the 95% interval of that difference
  stays above -0.05, and the threshold covers at least 30 prompts.
The router's choice here is the cluster router with the shipped mode settings, without the hallucination penalty and
the gates (they rarely change which model answers a short prompt).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER
from llm_router.corpus import ARMS, Corpus
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.features import approx_tokens
from llm_router.io_utils import repo_path
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency
from llm_router.routers.base import QualityRouter

OUT = repo_path("reports", "short_prompt_rule")
WORDS = list(range(1, 13))
TOKENS = [4, 6, 8, 10, 12, 16, 20, 24, 32, 40]
MAX_LOSS, CI_FLOOR, MIN_N = 0.02, -0.05, 30
SMALL, BIG = "qwen3-0.6b", "qwen3-4b"
NOTE = ('None means no threshold meets it: the rule ships switched off (router.json has no "rules.short_prompt"). To turn it on anyway, add "rules": {"short_prompt": {"max_words": 2, "arm": "qwen3-0.6b", "applies_to": ["fast", "balanced"]}} to artifacts/router/router.json. Short is not the same as easy: most short benchmark prompts are tool commands and trivia questions, and on short trivia the 0.6B is far behind (it lacks the facts); on short xlam function calls it is level.')


def choices(router, trn, d, pool, modes):
    pred = router.clone().fit(trn).predict(d)
    lat = predicted_latency(pool, d.arm_ids, d.prompt_tokens, pred.tokens)
    out = {}
    for name in ("fast", "balanced"):
        cfg = ModeConfig(**modes[name])
        mask = arm_mask(cfg, d.arm_ids, [pool.arm(a).deep_capable for a in d.arm_ids])
        out[name] = np.asarray(decide(cfg, pred, lat, mask), int)
    return out


def cross_fitted(router, d, pool, modes, k=5, seed=0):
    fold = np.random.default_rng(seed).permutation(len(d)) % k
    out = {m: np.zeros(len(d), int) for m in ("fast", "balanced")}
    for f in range(k):
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        c = choices(router, d.subset(tr), d.subset(te), pool, modes)
        for m in out:
            out[m][te] = c[m]
    return out


def compare(d, pick, covered, B=1000):
    """Mean quality of the 0.6B, the routed choice and the 4B on the covered prompts; paired difference 0.6B - routed."""
    s, g = d.arm_ids.index(SMALL), d.arm_ids.index(BIG)
    rows = np.arange(len(d))
    qs, qp, qg = d.Q[:, s], d.Q[rows, pick], d.Q[:, g]
    ok = covered & np.isfinite(qs) & np.isfinite(qp) & np.isfinite(qg)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0}
    idx = np.flatnonzero(ok)
    diff = qs[idx] - qp[idx]
    W = stratified_bootstrap_weights(np.asarray(d.source)[idx], B=B, seed=0)
    boot = (W @ diff) / W.sum(1)
    t_saved = d.L[idx, pick[idx]] - d.L[idx, s]
    return {"n": n, "small": float(qs[idx].mean()), "routed": float(qp[idx].mean()), "big": float(qg[idx].mean()),
            "diff": float(diff.mean()), "ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "p": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))),
            "already_small": float((pick[idx] == s).mean()), "seconds_saved": float(np.nanmean(t_saved))}


def meets(r):
    return r.get("n", 0) >= MIN_N and r["diff"] >= -MAX_LOSS and r["ci"][0] >= CI_FLOOR


def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def main():
    pool = load_pool(arm_ids=ARMS)
    art = Path(os.environ.get("LLMR_ARTIFACT_DIR", repo_path("artifacts", "router")))     # the shipped artifact
    meta = json.loads((art / "router.json").read_text())
    proto = QualityRouter.load(art / "router.pkl")
    proto = type(proto)(n_clusters=proto.n_clusters, smoothing=proto.smoothing)
    corpus = Corpus.load(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    bench = corpus.all()
    ood = Corpus.reserve_ood(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    ood = ood.subset(np.flatnonzero((ood.emb @ bench.emb.T).max(1) < 0.95))
    sets = {"benchmark (waves 1-3, cross-fitted)": (bench, cross_fitted(proto, bench, pool, meta["modes"])),
            "never-used datasets": (ood, choices(proto, bench, ood, pool, meta["modes"]))}
    res = {"requirement": {"max_loss": MAX_LOSS, "ci_floor": CI_FLOOR, "min_n": MIN_N}, "sets": {}}
    for name, (d, picks) in sets.items():
        words = np.array([len(t.split()) for t in d.texts])
        toks = np.array([approx_tokens(t) for t in d.texts])
        r = {"n": len(d), "words": {}, "tokens": {}, "examples": {}}
        for W_ in WORDS:
            cov = words <= W_
            r["words"][W_] = {"share": float(cov.mean()), **{m: compare(d, picks[m], cov) for m in picks}}
        for T_ in TOKENS:
            cov = toks <= T_
            r["tokens"][T_] = {"share": float(cov.mean()), **{m: compare(d, picks[m], cov) for m in picks}}
        # exploratory (after the requirement was applied): which kinds of short prompts the 0.6B handles
        src = np.asarray(d.source)
        r["by_dataset_10_words"] = {}
        for so in np.unique(src[words <= 10]):
            v = compare(d, picks["balanced"], (words <= 10) & (src == so), B=300)
            if v.get("n", 0) >= 10:
                r["by_dataset_10_words"][str(so)] = v
        s, g = d.arm_ids.index(SMALL), d.arm_ids.index(BIG)
        short = np.flatnonzero(words <= 4)
        miss = [i for i in short if np.isfinite(d.Q[i, s]) and d.Q[i, s] < d.Q[i, picks["balanced"][i]] - 0.5]
        hit = [i for i in short if np.isfinite(d.Q[i, s]) and d.Q[i, s] >= 0.99]
        r["examples"] = {"small_fails": [{"text": d.texts[i][:120], "source": str(d.source[i]),
                                          "routed_to": d.arm_ids[picks["balanced"][i]]} for i in miss[:12]],
                         "small_ok": [{"text": d.texts[i][:120], "source": str(d.source[i])} for i in hit[:12]]}
        res["sets"][name] = r
        print(name, "done", flush=True)

    def pick_threshold(kind):
        ok = [t for t in (WORDS if kind == "words" else TOKENS)
              if all(meets(res["sets"][k][kind][t]["balanced"]) for k in res["sets"])]
        best = None
        for t in (WORDS if kind == "words" else TOKENS):          # longest threshold such that it and every shorter one pass
            if t in ok:
                best = t
            else:
                break
        return best

    res["chosen"] = {"max_words": pick_threshold("words"), "max_tokens": pick_threshold("tokens")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))

    L = ["# Short-prompt rule: do the shortest prompts go to the smallest model?", "",
         "Rule: a prompt of at most N words (or about M tokens) is answered by Qwen3-0.6B. On the prompts each threshold "
         "covers: the 0.6B's quality, the router's balanced choice, Qwen3-4B, the 0.6B minus balanced (95% paired "
         "bootstrap by dataset; * p < 0.05, ** p < 0.01), how often balanced already picks the 0.6B, and the seconds saved "
         "per covered prompt (reference CPU profile).", "",
         f"Requirement, stated before looking: 0.6B at most {MAX_LOSS} below balanced, interval above {CI_FLOOR}, at "
         f"least {MIN_N} prompts, in both sets. **Chosen: max_words = {res['chosen']['max_words']}, max_tokens = "
         f"{res['chosen']['max_tokens']}.**", "", NOTE, ""]
    for name, r in res["sets"].items():
        for kind, unit in (("words", "words"), ("tokens", "tokens")):
            L += [f"## {name}, by {unit} (n = {r['n']:,})", "",
                  f"| at most | share | n | 0.6B | balanced | 4B | 0.6B - balanced | balanced already 0.6B | s saved | 0.6B - fast | meets |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for t, v in r[kind].items():
                b, f = v["balanced"], v["fast"]
                if b.get("n", 0) == 0:
                    L.append(f"| {t} | {v['share']:.1%} | 0 | | | | | | | | |")
                    continue
                L.append(f"| {t} | {v['share']:.1%} | {b['n']:,} | {b['small']:.3f} | {b['routed']:.3f} | {b['big']:.3f} | "
                         f"{b['diff']:+.3f}{stars(b['p'])} [{b['ci'][0]:+.3f}, {b['ci'][1]:+.3f}] | {b['already_small']:.0%} | "
                         f"{b['seconds_saved']:.1f} | {f['diff']:+.3f}{stars(f['p'])} | {'yes' if meets(b) else 'no'} |")
            L.append("")
        bd = sorted(r["by_dataset_10_words"].items(), key=lambda kv: -kv[1]["diff"])
        if bd:
            L += [f"Exploratory, after the requirement was applied: prompts of at most 10 words by dataset ({name}, datasets "
                  "with at least 10 such prompts)", "",
                  "| dataset | n | 0.6B | balanced | 0.6B - balanced | balanced already 0.6B |", "|---|---|---|---|---|---|"]
            L += [f"| {so} | {v['n']} | {v['small']:.3f} | {v['routed']:.3f} | {v['diff']:+.3f}{stars(v['p'])} "
                  f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | {v['already_small']:.0%} |" for so, v in bd]
            L.append("")
        ex = r["examples"]
        L += [f"Short prompts (at most 4 words) the 0.6B fails while balanced's choice succeeds ({name}):", ""]
        L += [f"- `{e['text']}` ({e['source']}, balanced sent it to {e['routed_to']})" for e in ex["small_fails"]] or ["- none"]
        L += ["", "Short prompts the 0.6B answers right:", ""]
        L += [f"- `{e['text']}` ({e['source']})" for e in ex["small_ok"]] or ["- none"]
        L.append("")
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
