"""Skill-profile router on synthetic data with a planted skill structure."""
import json

import numpy as np

from llm_router.routers.skills import SKILL_TYPES, SkillProfileRouter, load_decomp
from llm_router.synthetic import USE_CASES, make_synthetic, split_indices

UC_SKILLS = {"developer": ["code"], "analyst": ["arithmetic", "reasoning"], "summarization": ["summary_coverage"],
             "triage_extraction": ["classification", "extraction"], "general_knowledge": ["factual_recall"],
             "tool_calling": ["tool_call", "format_constraint"]}


def _fake_decomp(data, path, rng):
    with open(path, "w", encoding="utf-8") as f:
        for pid, uc in zip(data.ids, data.use_case):
            types = list(UC_SKILLS[uc]) + (["reasoning"] if rng.random() < 0.3 else [])
            reqs = [{"id": f"r{i + 1}", "text": "x", "type": t} for i, t in enumerate(types)]
            f.write(json.dumps({"prompt_id": pid, "use_case": uc, "requirements": reqs, "n_requirements": len(reqs)}) + "\n")


def test_load_and_route(tmp_path):
    data, pool = make_synthetic(n=1500, seed=7)
    rng = np.random.default_rng(0)
    path = tmp_path / "decomp.jsonl"
    _fake_decomp(data, path, rng)
    decomp = load_decomp(path)
    assert len(decomp) == len(data) and decomp[data.ids[0]][0].shape == (len(SKILL_TYPES),)
    tr, va, te = split_indices(len(data), seed=1)
    train = data.subset(tr)
    # leakage rule: the router only knows decompositions of training questions
    train_only = {k: v for k, v in decomp.items() if k in set(train.ids)}
    r = SkillProfileRouter(train_only, C=1.0).fit(train)
    pred = r.predict(data.subset(te))
    assert pred.q.shape == (len(te), len(pool.arm_ids))
    assert np.isfinite(pred.q).all()
    assert "code" in r.skill_table_ and set(pool.arm_ids) <= set(r.skill_table_["code"])
    coefs = r.coefficient_table()
    assert set(coefs) == set(pool.arm_ids)
