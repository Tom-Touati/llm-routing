"""Download GGUF files for pool models (and optionally judges) into models/<id>.gguf.

  python scripts/download_models.py                 # all pool models
  python scripts/download_models.py --ids qwen3.5-2b
  python scripts/download_models.py --judges --max-vram-gb 15
  python scripts/download_models.py --fallbacks
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.io_utils import load_yaml  # noqa: E402


def resolve_file(repo: str, pattern: str) -> str:
    from huggingface_hub import list_repo_files

    files = [f for f in list_repo_files(repo) if f.endswith(".gguf")]
    hits = [f for f in files if fnmatch.fnmatch(f.lower(), pattern.lower()) or fnmatch.fnmatch(os.path.basename(f).lower(), pattern.lower())]
    hits = [h for h in hits if "mmproj" not in h.lower()]
    if not hits:
        raise FileNotFoundError(f"{repo}: nothing matches {pattern}; available: {files[:20]}")
    # Prefer single-file over split shards, then the shortest name (no '-UD-' style variants).
    hits.sort(key=lambda f: ("-of-" in f, len(f)))
    return hits[0]


def fetch(entry: dict, out_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest = out_dir / f"{entry['id']}.gguf"
    if dest.exists():
        print(f"ok    {entry['id']} (cached)")
        return dest
    fname = resolve_file(entry["repo"], entry["file"])
    path = hf_hub_download(entry["repo"], fname)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    os.symlink(path, dest)
    print(f"got   {entry['id']} <- {entry['repo']}/{fname} ({Path(path).stat().st_size / 1e9:.2f} GB)")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--judges", action="store_true")
    ap.add_argument("--fallbacks", action="store_true")
    ap.add_argument("--max-vram-gb", type=float, default=1e9)
    ap.add_argument("--out", default=str(ROOT / "models"))
    a = ap.parse_args()
    cfg = load_yaml(ROOT / "configs" / "models.yaml")
    entries = cfg["fallback_models"] if a.fallbacks else cfg["models"]
    if a.judges:
        entries = [j for j in cfg["judges"] if j.get("min_vram_gb", 0) <= a.max_vram_gb]
    if a.ids:
        allm = cfg["models"] + cfg.get("extra_models", []) + cfg.get("fallback_models", []) + cfg.get("judges", [])
        entries = [m for m in allm if m["id"] in a.ids]
    failed = []
    for e in entries:
        try:
            fetch(e, Path(a.out))
        except Exception as ex:
            print(f"FAIL  {e['id']}: {ex}")
            failed.append(e["id"])
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
