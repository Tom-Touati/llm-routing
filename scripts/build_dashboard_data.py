"""Data files for the error-analysis dashboard, built only from committed report files.

  python scripts/build_dashboard_data.py  -> reports/dashboard_data/<name>.json  (each: {"rows": [...], "meta": [...]})
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
OUT = R / "dashboard_data"


NAMES = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B", "qwen2.5-coder-1.5b": "Qwen2.5-Coder-1.5B",
         "granite-4.2-3b": "Granite-4.2-3B", "llama-3.2-1b": "Llama-3.2-1B", "phi-4-mini": "Phi-4-mini"}
LLM_FAMILIES = {"llm_pick_raw": "LLM picks the model", "llm_pick_cal": "LLM pick, calibrated",
                "llm_difficulty": "LLM rates difficulty", "topic_llm_difficulty": "Topic routing + LLM difficulty"}
MODES = ("fast", "balanced", "accurate")


def load(p):
    return json.loads((R / p).read_text(encoding="utf-8"))


def put(name, rows, source):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = [{"label": "Built by", "value": "scripts/build_dashboard_data.py"}, {"label": "From", "value": source}]
    with open(OUT / f"{name}.json", "w", encoding="utf-8", newline="\n") as fh:  # LF on every OS
        fh.write(json.dumps({"rows": rows, "meta": meta}, indent=1))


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
    s = load("llm_router/results.json")["summary"]
    for model in ("qwen3-1.7b", "qwen3-4b"):
        for fam in LLM_FAMILIES:
            v = s[f"{fam}@{model}"]
            rows.append({"test": "Fresh test (1,584 q)", "router": f"{LLM_FAMILIES[fam]} ({NAMES[model]})", "rival": "Topic routing",
                         "status": "Exploratory", "gain": v["gain_vs_topic_trained"], "lo": v["gain_vs_topic_trained_ci"][0],
                         "hi": v["gain_vs_topic_trained_ci"][1]})
    put("claims", rows, "reports/test, reports/fresh_test (results, posthoc_length), reports/answer_space/fresh/results.json, "
        "reports/llm_router/results.json (LLM-as-router rows, without the router's own CPU time)")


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
    """The shipped router mode by mode on the fresh test, beside topic routing at the same settings."""
    m = load("shipped/fresh/modes.json")
    r = load("shipped/fresh/ratios.json")
    rows = []

    def ratios(x):
        out = {}
        for key, col in (("quality_vs_heavy", "r1"), ("quality_vs_target", "r2"), ("latency_vs_target", "r3"),
                         ("latency_vs_heavy", "lat_vs_heavy")):
            out[col], out[f"{col}_lo"], out[f"{col}_hi"] = x[key]["value"], x[key]["ci"][0], x[key]["ci"][1]
        out["on_target"] = x["routed_is_target"]
        return out

    for mode in MODES:
        v = m[mode]
        rows.append({"mode": mode.capitalize(), "router": "Cluster routing (shipped)", "quality": v["ours"]["quality"],
                     "latency_s": v["ours"]["latency_s"], "gain": v["quality_gain"], "gain_lo": v["quality_gain_ci"][0],
                     "gain_hi": v["quality_gain_ci"][1], "same_pick": v["agree"], **ratios(r[mode])})
    for mode in MODES:
        v = m[mode]["topic"]
        rows.append({"mode": f"{mode.capitalize()} (topic routing)", "router": "Topic routing", "quality": v["quality"],
                     "latency_s": v["latency_s"], **ratios(r[f"{mode}_topic"])})
    for arm, v in m["always"].items():
        rows.append({"mode": f"Always {NAMES[arm]}", "router": "One model", "quality": v["quality"], "latency_s": v["latency_s"]})
    put("modes", rows, "reports/shipped/fresh/modes.json and ratios.json (shipped router, fresh test, 1,584 q; "
        "ratios against Qwen3-4B and against the cheapest model that answered satisfactorily, in hindsight)")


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
    rows.sort(key=lambda r: int(r["gap"].split()[0]))
    put("gaps", rows, "docs/gap_analysis.md (status table, sorted by gap number)")


def domains():
    """Where routing loses, by dataset, with the report's diagnosis (balanced mode, fresh test)."""
    d = load("error_analysis/domains.json")
    rows = []
    for ds, v in d["by_source"].items():
        rows.append({"dataset": ds, "use_case": v["use_case"], "n_train": v["n_train"], "n_test": v["n_test"],
                     "regret_share": v["regret_share"], "regret_ours": v["regret_ours"], "regret_topic": v["regret_topic"],
                     "nobody": v["nobody"], "missed_cheaper": v["missed_cheaper"], "diversity": v["diversity"],
                     "regret_25": v["regret_by_data"]["25%"], "regret_100": v["regret_by_data"]["100%"],
                     "format_fail": v["chosen_format_fail"], "diagnosis": v["diagnosis"]})
    rows.sort(key=lambda r: -r["regret_share"])
    put("domains", rows, "reports/error_analysis/domains.json (by_source; fresh test, balanced mode; regret = best possible "
        "(quality - 0.0146 x seconds) minus the router's)")


def hallucination():
    h = load("hallucination/results.json")
    v = h["validation_vs_judge"]
    put("halluc_label", [{"n_judged": v["n"], "agreement": v["agreement"], "kappa": v["kappa"], "auto_rate": v["auto_rate"],
                          "judge_rate": v["judge_rate"], "checkable_share": h["checkable_share"], "n_test": h["n_test"]}],
        "reports/hallucination/results.json (validation_vs_judge, checkable_share)")
    put("halluc_models", [{"model": NAMES[k], "rate": r} for k, r in h["overall_rate_by_model"].items()],
        "reports/hallucination/results.json (overall_rate_by_model; checkable answers, fresh test)")
    rows = [{"dataset": ds, "model": NAMES[k], "rate": x["rate"], "n": x["n"]} for ds, arms in h["rates_by_domain"].items() for k, x in arms.items()]
    put("halluc_domains", rows, "reports/hallucination/results.json (rates_by_domain; checkable answers, fresh test)")
    rows = []
    for variant, by_mode in h["routing"].items():
        for mode, x in by_mode.items():
            rows.append({"penalty": variant, "mode": mode, "quality": x["quality"], "halluc_rate": x["halluc_rate"],
                         "d_quality": x["d_quality"], "d_quality_lo": x["d_quality_ci"][0], "d_quality_hi": x["d_quality_ci"][1],
                         "d_halluc": x["d_halluc"], "d_halluc_lo": x["d_halluc_ci"][0], "d_halluc_hi": x["d_halluc_ci"][1]})
    put("halluc_sweep", rows, "reports/hallucination/results.json (routing: penalty sweep at each mode's latency, fresh test)")

    s = load("hallucination/shipped.json")
    rows = []
    for name, x in s["modes"].items():
        row = {"mode": name, "quality": x["quality"], "latency_s": x["latency_s"], "halluc_rate": x["halluc_rate"],
               "n_checkable": x["n_checkable_answers"]}
        if "d_halluc" in x:
            row.update({"d_halluc": x["d_halluc"], "d_halluc_lo": x["d_halluc_ci"][0], "d_halluc_hi": x["d_halluc_ci"][1],
                        "d_quality": x["d_quality"], "d_quality_lo": x["d_quality_ci"][0], "d_quality_hi": x["d_quality_ci"][1],
                        "d_latency_s": x["d_latency_s"], "mu": x["mu"]})
        rows.append(row)
    put("halluc_shipped", rows, "reports/hallucination/shipped.json (modes: shipped router with and without its penalty, fresh test)")
    rows = []
    for name, steps in s["abstention"].items():
        setting, rule = name.split(", decline by ")
        a = steps["answer_all"]
        rows.append({"setting": setting, "rule": rule, "declined": 0.0, "accuracy": a["accuracy"], "halluc": a["halluc"],
                     "random_accuracy": a["accuracy"], "random_halluc": a["halluc"], "avoided": 0.0})
        for k, x in steps.items():
            if k == "answer_all":
                continue
            rows.append({"setting": setting, "rule": rule, "declined": x["declined"], "accuracy": x["accuracy_answered"],
                         "halluc": x["halluc_answered"], "random_accuracy": x["random_accuracy_answered"],
                         "random_halluc": x["random_halluc_answered"], "avoided": x["hallucinations_avoided_share"]})
    put("abstention", rows, "reports/hallucination/shipped.json (abstention; the 0% rows are answer_all, where random equals answering all)")
    rows = [{"mode": k, "warned": x["warned"], "halluc_warned": x["halluc_warned"], "halluc_not_warned": x["halluc_not_warned"],
             "accuracy_warned": x["accuracy_warned"], "accuracy_not_warned": x["accuracy_not_warned"],
             "share_warned": x["share_of_hallucinations_warned"]} for k, x in s["warning"].items()]
    put("halluc_warning", rows, "reports/hallucination/shipped.json (warning: chosen model's hallucination risk >= 0.18)")


def guard():
    g = load("error_analysis/guard.json")
    rows = []
    for name, x in g["modes"].items():
        mode, checks = name.split(" (", 1)
        n, b = x["guard_next"], x["guard_4b"]
        rows.append({"setting": name, "mode": mode, "checks": checks.rstrip(")"), "fires": x["fires"], "false_alarm": x["false_alarm"],
                     "quality": x["no_guard"]["quality"], "latency_s": x["no_guard"]["latency_s"],
                     "next_quality": n["quality"], "next_latency_s": n["latency_s"], "next_gain": n["quality_gain"],
                     "next_gain_lo": n["quality_gain_ci"][0], "next_gain_hi": n["quality_gain_ci"][1], "next_extra_s": n["extra_latency_s"],
                     "big_quality": b["quality"], "big_latency_s": b["latency_s"], "big_gain": b["quality_gain"],
                     "big_gain_lo": b["quality_gain_ci"][0], "big_gain_hi": b["quality_gain_ci"][1], "big_extra_s": b["extra_latency_s"],
                     "causes": ", ".join(f"{k} {c}" for k, c in x["causes"].items())})
    put("guard", rows, "reports/error_analysis/guard.json (fresh test, shipped router; retry on the next-best model or on Qwen3-4B)")


def llm_router():
    d = load("llm_router/results.json")
    s, o = d["summary"], d["overhead"]
    rows = []
    for fam, label in (("no_routing", "No routing"), ("cluster", "Cluster routing (shipped)"),
                       ("topic_trained_knnlen", "Topic routing + neighbour lengths")):
        v = s[fam]
        rows.append({"router": label, "router_model": "none", "auc": v["auc"], "gain": v["gain_vs_topic_trained"],
                     "lo": v["gain_vs_topic_trained_ci"][0], "hi": v["gain_vs_topic_trained_ci"][1],
                     "vs_cluster": v["gain_vs_cluster"], "vs_cluster_lo": v["gain_vs_cluster_ci"][0], "vs_cluster_hi": v["gain_vs_cluster_ci"][1]})
    for model in ("qwen3-1.7b", "qwen3-4b"):
        for fam, label in LLM_FAMILIES.items():
            key = f"{fam}@{model}"
            v, w, c = s[key], s[f"{key}+overhead"], s[f"{key}+overhead_cached"]
            rows.append({"router": f"{label} ({NAMES[model]})", "router_model": NAMES[model], "auc": v["auc"],
                         "gain": v["gain_vs_topic_trained"], "lo": v["gain_vs_topic_trained_ci"][0], "hi": v["gain_vs_topic_trained_ci"][1],
                         "vs_cluster": v["gain_vs_cluster"], "vs_cluster_lo": v["gain_vs_cluster_ci"][0], "vs_cluster_hi": v["gain_vs_cluster_ci"][1],
                         "auc_cost": w["auc"], "gain_cost": w["gain_vs_topic_trained"], "gain_cost_lo": w["gain_vs_topic_trained_ci"][0],
                         "gain_cost_hi": w["gain_vs_topic_trained_ci"][1], "overhead_s": o[key]["overhead_mean_s"],
                         "gain_cached": c["gain_vs_topic_trained"], "gain_cached_lo": c["gain_vs_topic_trained_ci"][0],
                         "gain_cached_hi": c["gain_vs_topic_trained_ci"][1], "overhead_cached_s": o[key]["overhead_cached_mean_s"]})
    put("llm_router", rows, "reports/llm_router/results.json (summary, overhead; fresh test, exploratory; gains vs topic routing, "
        "without and with the router LLM's own CPU time)")
    a = d["agreement"]
    rows = [{"who": "Cheapest model that was right (hindsight)", "model": NAMES[k], "share": v} for k, v in a["target_share"].items()]
    for model in ("qwen3-1.7b", "qwen3-4b"):
        rows += [{"who": f"{NAMES[model]} as router", "model": NAMES[k], "share": v} for k, v in a[model]["pick_share"].items()]
    put("llm_router_picks", rows, "reports/llm_router/results.json (agreement: target_share on the 1,245 answerable questions, "
        "pick_share on all 1,584)")


def fewshot():
    f = load("answer_space/fresh/results.json")["extras"]["fewshot_lift"]
    rows = []
    for arm, bins in f.items():
        for b, x in bins.items():
            rows.append({"model": NAMES[arm], "similarity": b, "n": x["n"], "without": x["without"], "with": x["with"],
                         "lift": x["with"] - x["without"], "lift_lo": x["lift_ci"][0], "lift_hi": x["lift_ci"][1],
                         "latency_without": x["latency_without"], "latency_with": x["latency_with"]})
    put("fewshot", rows, "reports/answer_space/fresh/results.json (extras.fewshot_lift; lift = with - without; fresh test)")


def noise_and_memorisation():
    n = load("standard/noise_ceiling.json")
    st, sh = n["stability"], n["split_half"]
    rows = [{"model": "All five models", "disagree": st["cells_where_samples_disagree"], "split_half_r": sh["r_two_vs_two_samples"],
             "r_four_samples": sh["spearman_brown_4_samples"], "greedy_is_majority": st["greedy_equals_sample_majority"]}]
    rows += [{"model": NAMES[k], "disagree": st["per_arm_disagree"][k], "split_half_r": sh["per_arm_r"][k]} for k in n["arms"]]
    put("noise", rows, f"reports/standard/noise_ceiling.json (stability, split_half; {n['n_questions']} first-wave questions x 4 samples at T=0.7)")
    names = {"on_greedy_labels": ("Oracle", "Greedy labels"), "on_one_sample": ("Oracle", "One sample"),
             "on_success_rates (expected-success ceiling)": ("Oracle", "Success rates"), "best_single_on_rates": ("Best single model", "Success rates")}
    rows = [{"router": names[k][0], "scored_on": names[k][1], "auc": v} for k, v in n["oracles"].items()]
    rnames = {"no_routing": "No routing", "topic_trained": "Topic routing", "fine_topic": "Finer topics", "fine_resid_knn": "Finer topics + neighbours"}
    for k, v in n["routers"].items():
        rows += [{"router": rnames[k], "scored_on": "Greedy labels", "auc": v["vs_greedy"]},
                 {"router": rnames[k], "scored_on": "Success rates", "auc": v["vs_rates"]}]
    put("noise_auc", rows, "reports/standard/noise_ceiling.json (oracles, routers: out-of-fold path AUC on the 600 questions)")
    c = load("standard/contamination.json")
    rows = [{"model": NAMES[k], "verbatim_public": v["verbatim_public"], "verbatim_agent": v["verbatim_agent"], "lcs_public": v["lcs_public"],
             "lcs_agent": v["lcs_agent"], "gap": v["lcs_public"] - v["lcs_agent"], "gap_lo": v["lcs_gap_ci"][0], "gap_hi": v["lcs_gap_ci"][1],
             "n_public": v["n_public"], "n_agent": v["n_agent"]} for k, v in c["per_model"].items()]
    put("contamination", rows, "reports/standard/contamination.json (per_model; gap = lcs_public - lcs_agent)")
    rows = [{"dataset": k, "n": v["n"], "verbatim": v["verbatim"], "lcs": v["lcs"]} for k, v in c["per_dataset"].items()]
    rows.sort(key=lambda r: -r["verbatim"])
    put("contamination_domains", rows, "reports/standard/contamination.json (per_dataset, all models)")


if __name__ == "__main__":
    claims()
    levers()
    modes()
    patterns()
    literature()
    robustness()
    gaps()
    domains()
    hallucination()
    guard()
    llm_router()
    fewshot()
    noise_and_memorisation()
    print(sorted(p.name for p in OUT.glob("*.json")))
