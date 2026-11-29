"""Data files for the error-analysis dashboard, built only from committed report files.

  python scripts/build_dashboard_data.py  -> reports/dashboard_data/<name>.json  (each: {"rows": [...], "meta": [...]})
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
OUT = R / "dashboard_data"


def load(p):
    return json.loads((R / p).read_text(encoding="utf-8"))


def put(name, rows, source):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = [{"label": "Built by", "value": "scripts/build_dashboard_data.py"}, {"label": "From", "value": source}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=1), encoding="utf-8")


def claims():
    rows = []
    t = load("test/results.json")["main"]["summary"]
    c = t["cluster"]
    rows.append({"test": "Original test (479 q)", "router": "Cluster routing (shipped)", "rival": "Topic routing",
                 "status": "Pre-registered primary", "gain": c["gain_vs_rival"], "lo": c["gain_vs_rival_ci"][0], "hi": c["gain_vs_rival_ci"][1]})
    f = load("fresh_test/results.json")
    for fam, label, status in (("fine_resid_knn", "Finer topics + neighbours", "Pre-registered primary"),
                               ("cluster", "Cluster routing (shipped)", "Secondary")):
        v = f["summary"][fam]
        rows.append({"test": "Fresh test (1,584 q)", "router": label, "rival": "Topic routing", "status": status,
                     "gain": v["gain_vs_rival"], "lo": v["ci"][0], "hi": v["ci"][1]})
    p = load("fresh_test/posthoc_length.json")["by_rival"]
    for fam, label in (("topic_trained_ridgelen", "Topic routing + ridge length model"),
                       ("fine_resid_knn_ridgelen", "Finer topics + neighbours + ridge lengths")):
        v = p["topic_trained"][fam]
        rows.append({"test": "Fresh test (1,584 q)", "router": label, "rival": "Topic routing", "status": "Post-hoc",
                     "gain": v["gain"], "lo": v["ci"][0], "hi": v["ci"][1]})
    v = p["topic_trained_ridgelen"]["cluster"]
    rows.append({"test": "Fresh test (1,584 q)", "router": "Cluster routing (shipped)", "rival": "Topic routing + ridge lengths",
                 "status": "Post-hoc", "gain": v["gain"], "lo": v["ci"][0], "hi": v["ci"][1]})
    a = load("answer_space/fresh/results.json")
    fam = a["candidate"]
    for key, label, status in ((fam, "Answer space + density MLP", "Pre-registered primary"),
                               (f"{fam}__no_density", "Answer space MLP, no density", "Ablation")):
        v = a["primary"][key]
        rows.append({"test": "Fresh test (1,584 q)", "router": label, "rival": "Topic routing", "status": status,
                     "gain": v["gain"], "lo": v["ci"][0], "hi": v["ci"][1]})
    put("claims", rows, "reports/test, reports/fresh_test (results, posthoc_length), reports/answer_space/fresh/results.json")


def levers():
    L = load("headroom/length.json")
    names = {"mean": "Global average (topic routing)", "knn": "Similar past questions", "ridge": "Ridge regression",
             "blend": "Ridge + neighbours", "true lengths": "Perfect (true lengths)"}
    rows = []
    for k, v in L.items():
        r2 = v.get("r2_log_tokens")
        rows.append({"length_model": names.get(k, k), "r2_mean": (sum(r2.values()) / len(r2)) if r2 else 1.0,
                     "topic_quality": v["topic quality"], "best_router_quality": v["best router quality"]})
    put("levers", rows, "reports/headroom/length.json (development CV, first wave)")
    g = load("headroom/headroom.json")["granularity"]
    rows = [{"grouping": k, "in_sample": v["in_sample"], "learnable": v["cross_fitted"]} for k, v in g.items()]
    put("granularity", rows, "reports/headroom/headroom.json (development CV, first wave)")


def modes():
    r = load("answer_space/fresh/ratios.json")
    m = load("answer_space/fresh/results.json")["modes"]
    rows = []
    for mode in ("economic", "balanced", "performance"):
        x = r[mode]
        rows.append({"mode": mode.capitalize(), "quality": m[mode]["quality"], "latency_s": m[mode]["latency_s"],
                     "r1": x["quality_vs_heavy"]["value"], "r1_lo": x["quality_vs_heavy"]["ci"][0], "r1_hi": x["quality_vs_heavy"]["ci"][1],
                     "r2": x["quality_vs_target"]["value"], "r3": x["latency_vs_target"]["value"],
                     "lat_vs_heavy": x["latency_vs_heavy"]["value"], "on_target": x["routed_is_target"]})
    for arm, label in (("always_qwen3-0.6b", "Always Qwen3-0.6B"), ("always_qwen3-1.7b", "Always Qwen3-1.7B"),
                       ("always_qwen3-4b", "Always Qwen3-4B")):
        rows.append({"mode": label, "quality": m[arm]["quality"], "latency_s": m[arm]["latency_s"]})
    put("modes", rows, "reports/answer_space/fresh/ratios.json and results.json (fresh test, 1,584 q)")


def patterns():
    rows = [
        {"pattern": "Balanced mode downgrades Qwen3-4B to 1.7B on reasoning and recall questions", "mode": "Balanced",
         "cases": 188, "harmful": 25, "detail": "1.7B slips on arithmetic setup and option mismatches; harmful and harmless cases look alike"},
        {"pattern": "Fast mode sends questions the 1.7B solves to the 0.6B (gsm8k, computational multiple choice)", "mode": "Fast",
         "cases": 115, "harmful": 26, "detail": "0.6B answers with a bare letter or contradicts its own working"},
        {"pattern": "Fast mode picks Granite when its answer length is under-predicted", "mode": "Fast",
         "cases": 40, "harmful": None, "detail": "predicted 4.3 s, realised 41.9 s: 7.8x on the chosen questions vs 1.1x overall"},
    ]
    put("patterns", rows, "reports/eval_framework/patterns.md (fork's agent-written analysis of the fresh test, cluster router)")
    rows = []
    for line in (R / "eval_framework" / "demo" / "agreement.md").read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) == 5 and parts[2].endswith("%") and parts[0] != "source":
            rows.append({"dataset": parts[0], "pairs": int(parts[1]), "agreement": float(parts[2][:-1]) / 100,
                         "judge_mean": float(parts[3]), "auto_mean": float(parts[4])})
    put("judge_agreement", rows, "reports/eval_framework/demo/agreement.md (120 fresh-test questions, Claude judge vs graders)")


def literature():
    s = load("standard/dev.json")
    names = {"no_routing": "No routing", "topic_trained": "Topic routing", "fine_topic": "Finer topics",
             "fine_resid_knn": "Finer topics + neighbours", "qa_resid_aw1_nodens": "Answer-space MLP", "oracle": "Oracle"}
    rows = [{"router": names.get(k, k), "gain_best": v["Gain@Best"], "cost_save": v["CostSave"], "apgr": v["APGR"],
             "cpt80": v["CPT(80%)"], "gap_oracle": v["Gap@Oracle"]} for k, v in s.items() if isinstance(v, dict) and "APGR" in v]
    put("literature", rows, "reports/standard/dev.json (development CV, first wave)")
    r = load("standard/routellm.json")
    names = {"routellm_bert_released": "RouteLLM BERT (released)", "routellm_sw": "RouteLLM SW (paper setting)",
             "routellm_sw_g1e4": "RouteLLM SW (sharpest)", "routellm_mf": "RouteLLM MF (retrained)",
             "routellm_bert_retrained": "RouteLLM BERT (retrained)", "topic_trained": "Topic routing",
             "fine_topic": "Finer topics", "fine_resid_knn": "Finer topics + neighbours"}
    rows = [{"router": names[k], "apgr": r[k]["APGR"], "lo": r[k]["APGR"] - r["topic_trained"]["APGR"] + r[k]["APGR_minus_topic_ci"][0] - (r[k]["APGR"] - r["topic_trained"]["APGR"]),
             "vs_topic": r[k]["APGR"] - r["topic_trained"]["APGR"], "vs_topic_lo": r[k]["APGR_minus_topic_ci"][0],
             "vs_topic_hi": r[k]["APGR_minus_topic_ci"][1]} for k in names if k in r]
    for x in rows:
        x.pop("lo")
    put("routellm", rows, "reports/standard/routellm.json (development CV, Qwen3-0.6B vs Qwen3-4B)")


def robustness():
    c = load("standard/calibration_mix.json")
    rows = [{"mix": k, "gain": v["fine_resid_knn"]["gain"], "lo": v["fine_resid_knn"]["ci"][0], "hi": v["fine_resid_knn"]["ci"][1]}
            for k, v in c["mix"].items()]
    put("traffic_mix", rows, "reports/standard/calibration_mix.json (development CV; finer topics + neighbours vs topic routing)")
    rows = [{"router": fam, "model": arm, "ece": v["ECE"]} for fam, arms in c["calibration"].items() for arm, v in arms.items()]
    put("calibration", rows, "reports/standard/calibration_mix.json (development CV)")
    p = load("standard/pool_subsets.json")
    best = {}
    for x in p:
        n = len(x["arms"])
        if n not in best or x["task_router"] > best[n]["task_router"]:
            best[n] = x
    rows = [{"pool_size": n, "best_pool": ", ".join(v["arms"]), "auc": v["task_router"], "oracle": v["oracle"]} for n, v in sorted(best.items())]
    put("pool_sizes", rows, "reports/standard/pool_subsets.json (development CV, every subset of 7 models)")
    o = load("standard/onboarding.json")
    rows = []
    for model, v in o.items():
        for n, auc in v["curve"].items():
            rows.append({"model": model, "labels": 3426 if n == "all" else int(n), "labels_text": n, "auc": auc,
                         "five_model_router": v["five_arm_router"]})
    put("onboarding", rows, "reports/standard/onboarding.json (development CV)")
    d = load("standard/dev.json")
    rows = []
    for k in range(6):
        row = {"solvers": k, "share": d["best_single_recall"][str(k)]["share"],
               "best_single": d["best_single_recall"][str(k)]["solved"]}
        for fam, label in (("topic_trained", "topic"), ("fine_resid_knn", "best_router")):
            row[label] = d[fam]["recall_by_solvers@best_single_latency"][str(k)]["solved"]
        rows.append(row)
    put("recall_solvers", rows, "reports/standard/dev.json (development CV)")


def gaps():
    rows = []
    in_table = False
    for line in (ROOT / "docs" / "gap_analysis.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| gap | status"):
            in_table = True
            continue
        if in_table and line.startswith("|---"):
            continue
        if in_table and line.startswith("|"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            state = "closed" if parts[1].startswith("closed") else ("running" if any(w in parts[1] for w in ("running", "queued", "moved", "re-queued", "pre-registered")) else "open")
            rows.append({"gap": parts[0], "state": state, "status": parts[1], "evidence": parts[2]})
        elif in_table and not line.startswith("|"):
            in_table = False
    put("gaps", rows, "docs/gap_analysis.md (status table)")


if __name__ == "__main__":
    claims()
    levers()
    modes()
    patterns()
    literature()
    robustness()
    gaps()
    print(sorted(p.name for p in OUT.glob("*.json")))
