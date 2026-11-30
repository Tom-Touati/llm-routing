"""Build the shipped router artifact from every labelled question (waves 1-3). Recipe: src/llm_router/build.py.

  python scripts/build_artifact.py [--out artifacts/router]
"""
from __future__ import annotations

import argparse
import time

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER, ArtifactBuilder
from llm_router.corpus import ARMS, Corpus, annotations
from llm_router.io_utils import repo_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(repo_path("artifacts", "router")))
    a = ap.parse_args()
    t0 = time.time()
    pool = load_pool(arm_ids=ARMS)
    corpus = Corpus.load(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    print({k: len(v) for k, v in corpus.waves.items()}, flush=True)
    data = corpus.all()
    H, graders = annotations(data)
    meta = ArtifactBuilder(data, pool, halluc_labels=H, graders=graders).build(a.out, source="scripts/build_artifact.py (waves 1-3)")
    print(f"built {meta['router_name']} on {meta['n_train']} questions -> {a.out} in {time.time() - t0:.0f}s")
    for k, v in meta["modes"].items():
        print(f"  {k:9s} {v}")


if __name__ == "__main__":
    main()
