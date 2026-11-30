"""Every labelled question, by labelling wave.

  wave 1  data/benchmark.jsonl       runs/labels         auto-graded + judge-graded (open-ended tasks)
  wave 2  data/benchmark_more.jsonl  runs/labels_more    auto-graded; data/more_split.json: train / fresh_test
  wave 3  data/benchmark_more.jsonl  runs/labels_wave3   auto-graded; same split file (fresh_test = fresh test 3)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np

from .arms import Pool
from .eval.experiment import concat_data
from .hallucination import h_matrix
from .io_utils import read_jsonl, repo_path
from .matrix import build_router_data
from .routers.base import RouterData

ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]   # the shipped pool
BENCHMARKS = ("benchmark.jsonl", "benchmark_more.jsonl")
LABEL_DIRS = ("labels", "labels_more", "labels_wave3")


@dataclass
class Corpus:
    waves: dict[str, RouterData]
    split: dict[str, str]          # second/third-wave id -> "train" | "fresh_test"

    @staticmethod
    def reserve_ood(pool: Pool, arm_ids: list[str], embedder: tuple[str, str]) -> RouterData:
        """The seven never-used public datasets (data/reserve/reserve_ood.jsonl, reports/prereg_ood.md)."""
        d, _ = build_router_data(pool, arm_ids, bench=str(repo_path("data", "reserve", "reserve_ood.jsonl")),
                                 label_dir=str(repo_path("runs", "labels_ood")), quality_source="auto_only", embedder=embedder)
        return d

    @classmethod
    def load(cls, pool: Pool, arm_ids: list[str], embedder: tuple[str, str]) -> "Corpus":
        more = str(repo_path("data", "benchmark_more.jsonl"))
        w1, _ = build_router_data(pool, arm_ids, embedder=embedder)
        w2, _ = build_router_data(pool, arm_ids, bench=more, label_dir=str(repo_path("runs", "labels_more")),
                                  quality_source="auto_only", embedder=embedder)
        waves = {"wave 1": w1, "wave 2": w2}
        if (repo_path("runs", "labels_wave3") / f"{arm_ids[0]}.jsonl").exists():
            w3, _ = build_router_data(pool, arm_ids, bench=more, label_dir=str(repo_path("runs", "labels_wave3")),
                                      quality_source="auto_only", embedder=embedder)
            waves["wave 3"] = w3.subset(np.flatnonzero(~np.isin(w3.ids, w2.ids)))
        return cls(waves, json.loads(repo_path("data", "more_split.json").read_text()))

    def part(self, wave: str, part: str) -> RouterData:
        d = self.waves[wave]
        return d.subset(np.flatnonzero(np.array([self.split.get(i) == part for i in d.ids])))

    def all(self) -> RouterData:
        return concat(list(self.waves.values()))

    def holdout(self, test: str = "fresh3") -> tuple[RouterData, RouterData]:
        """(training data, test) for fresh test 3 (third-wave fresh_test; trained on everything else) or the
        original fresh test (second-wave fresh_test; trained on wave 1 and second-wave train)."""
        if test == "fresh3":
            return (concat([self.waves["wave 1"], self.waves["wave 2"], self.part("wave 3", "train")]),
                    self.part("wave 3", "fresh_test"))
        return concat([self.waves["wave 1"], self.part("wave 2", "train")]), self.part("wave 2", "fresh_test")


def concat(parts: list[RouterData]) -> RouterData:
    """Concatenate; depth (judge completeness, wave 1 only) is kept, missing elsewhere (NaN)."""
    if any(p.D is not None for p in parts):
        parts = [p if p.D is not None else replace(p, D=np.full_like(p.Q, np.nan)) for p in parts]
    out = parts[0]
    for p in parts[1:]:
        out = concat_data(out, p)
    return out


def benchmark_records() -> dict[str, dict]:
    return {r["id"]: r for p in BENCHMARKS for r in read_jsonl(repo_path("data", p))}


def generation_records(arm_ids: list[str]) -> dict[tuple[str, str], dict]:
    out = {}
    for d in LABEL_DIRS:
        for f in sorted(repo_path("runs", d).glob("*.jsonl")):
            for r in read_jsonl(f):
                if r["arm"] in arm_ids:
                    out[(r["prompt_id"], r["arm"])] = r
    return out


def annotations(data: RouterData) -> tuple[np.ndarray, list[str]]:
    """The hallucination label per (question, model) and each question's grader, for ArtifactBuilder."""
    recs = benchmark_records()
    return h_matrix(data, recs, generation_records(list(data.arm_ids))), [recs[str(i)]["grader"] for i in data.ids]
