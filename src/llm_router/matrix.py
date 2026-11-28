"""Assemble the labelled matrix (prompts x arms) from benchmark + label + judge files, and
build RouterData for experiments.

Quality source per prompt:
  auto-graded prompts  -> grader score (exact/numeric/execution/...)
  judge-graded prompts -> judge correctness, rescaled to [0, 1]
Depth (for `deep` mode) comes from the judge's completeness score where available.
Realised latency = the arm's CPU profile applied to its real prompt and output token counts.
"""
from __future__ import annotations

import glob
import os
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .arms import Pool, load_pool
from .features import Embedder, hand_features
from .io_utils import read_jsonl, repo_path
from .routers.base import RouterData


def load_benchmark(path=None) -> pd.DataFrame:
    recs = list(read_jsonl(path or repo_path("data", "benchmark.jsonl")))
    return pd.DataFrame(recs)


def load_labels(arm_ids: list[str], label_dir=None) -> pd.DataFrame:
    frames = []
    for arm in arm_ids:
        p = Path(label_dir or os.environ.get("LLMR_LABEL_DIR") or repo_path("runs", "labels")) / f"{arm}.jsonl"
        rows = list(read_jsonl(p))
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.DataFrame(columns=["prompt_id", "arm"])
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(["prompt_id", "arm"], keep="last")


def load_judgements(judge_dir=None, judge_id: str | None = None) -> pd.DataFrame:
    files = glob.glob(str(Path(judge_dir or repo_path("runs", "judge")) / "*.jsonl"))
    rows = [r for f in files for r in read_jsonl(f)]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["prompt_id", "arm", "judge", "correctness", "completeness"])
    if judge_id:
        df = df[df["judge"] == judge_id]
    return df


def _emb_cache_path(name: str, backend: str) -> Path:
    # Server-backed embedders are named "<label>@<url>": the URL is not part of the identity, and
    # characters like ':' are invalid in Windows filenames.
    label = name.split("@", 1)[0]
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in label.replace("/", "__"))
    return repo_path("data", "cache", f"emb_{backend}_{safe}.npz")


def embed_cached(ids: list[str], texts: list[str], name: str, backend: str) -> np.ndarray:
    """Per-prompt embedding cache (one .npz per embedder), so any subset reuses earlier work."""
    path = _emb_cache_path(name, backend)
    path.parent.mkdir(parents=True, exist_ok=True)
    have: dict[str, np.ndarray] = {}
    if path.exists():
        z = np.load(path, allow_pickle=False)
        have = dict(zip(z["ids"].tolist(), z["emb"]))
    missing = [(i, t) for i, t in zip(ids, texts) if i not in have]
    if missing:
        new = Embedder(name, backend).encode([t for _, t in missing])
        for (i, _), v in zip(missing, new):
            have[i] = v
        all_ids = list(have)
        np.savez(path, ids=np.asarray(all_ids), emb=np.stack([have[i] for i in all_ids]))
    return np.stack([have[i] for i in ids]).astype(np.float32)


def build_router_data(pool: Pool | None = None, arm_ids: list[str] | None = None, bench=None, label_dir=None,
                      judge_dir=None, judge_id: str | None = None, quality_source: str = "auto+judge",
                      require_complete: bool = True, embedder: tuple[str, str] | None = None) -> tuple[RouterData, pd.DataFrame]:
    """quality_source: 'auto+judge' (default), 'auto_only' (drop judge-graded prompts),
    'judge_only' (judge correctness everywhere it exists)."""
    pool = pool or load_pool()
    arm_ids = arm_ids or pool.arm_ids
    bdf = load_benchmark(bench).set_index("id")
    lab = load_labels(arm_ids, label_dir)
    jdg = load_judgements(judge_dir, judge_id)

    Qp = lab.pivot(index="prompt_id", columns="arm", values="score").reindex(columns=arm_ids)
    Tp = lab.pivot(index="prompt_id", columns="arm", values="completion_tokens").reindex(columns=arm_ids)
    Pp = lab.pivot(index="prompt_id", columns="arm", values="prompt_tokens").reindex(columns=arm_ids)
    Cp = lab.pivot(index="prompt_id", columns="arm", values="mean_logprob").reindex(columns=arm_ids)

    if not jdg.empty:
        jm = jdg.groupby(["prompt_id", "arm"])[["correctness", "completeness"]].mean()
        Jc = ((jm["correctness"] - 1) / 4).unstack().reindex(columns=arm_ids)
        Jd = ((jm["completeness"] - 1) / 4).unstack().reindex(columns=arm_ids)
    else:
        Jc = Jd = pd.DataFrame(columns=arm_ids, dtype=float)

    ids = [i for i in Qp.index if i in bdf.index]
    graders = bdf.loc[ids, "grader"]
    judged = graders.isin(["judge_reference"]).values
    Q = np.array(Qp.loc[ids].to_numpy(dtype=float), copy=True)  # writable (pandas CoW returns read-only views)
    Jc_al = Jc.reindex(index=ids).to_numpy(dtype=float)
    if quality_source in ("auto+judge",):
        Q[judged] = Jc_al[judged]
    elif quality_source == "auto_only":
        Q[judged] = np.nan
    elif quality_source == "judge_only":
        Q = np.where(np.isfinite(Jc_al), Jc_al, np.nan)
    D = Jd.reindex(index=ids).to_numpy(dtype=float)
    T = Tp.loc[ids].to_numpy(dtype=float)
    P = Pp.loc[ids].to_numpy(dtype=float)
    conf = Cp.loc[ids].to_numpy(dtype=float)

    keep = np.ones(len(ids), dtype=bool)
    if require_complete:
        keep &= np.isfinite(Q).all(1) & np.isfinite(T).all(1)
    ids = [i for i, k in zip(ids, keep) if k]
    Q, D, T, P, conf = Q[keep], D[keep], T[keep], P[keep], conf[keep]
    meta = bdf.loc[ids]
    texts = meta["user"].tolist()
    name, backend = embedder or (pool.embedder.get("name", "BAAI/bge-small-en-v1.5"), pool.embedder.get("backend", "fastembed"))
    emb = embed_cached(ids, texts, name, backend)
    Pfill = np.where(np.isfinite(P), P, np.nanmedian(P, axis=1, keepdims=True))
    L = np.column_stack([pool.profile_for_arm(a).latency(Pfill[:, i], T[:, i]) for i, a in enumerate(arm_ids)])
    data = RouterData(
        ids=np.asarray(ids), texts=texts, use_case=meta["use_case"].to_numpy(), source=meta["source"].to_numpy(),
        emb=emb, hand=hand_features(texts), prompt_tokens=np.nanmedian(Pfill, axis=1), arm_ids=list(arm_ids),
        Q=Q, D=D if np.isfinite(D).any() else None, T=T, conf=conf if np.isfinite(conf).any() else None, L=L)
    return data, meta


def matrix_long(data: RouterData) -> pd.DataFrame:
    """Long-format table for committing to the repo and for analysis notebooks."""
    rows = []
    for i, pid in enumerate(data.ids):
        for a, arm in enumerate(data.arm_ids):
            rows.append({"prompt_id": pid, "use_case": data.use_case[i], "source": data.source[i], "arm": arm,
                         "quality": data.Q[i, a], "depth": None if data.D is None else data.D[i, a],
                         "out_tokens": data.T[i, a], "latency_s": data.L[i, a],
                         "mean_logprob": None if data.conf is None else data.conf[i, a]})
    return pd.DataFrame(rows)
