import os
import sys
import shutil
from pathlib import Path

def find_cache_snapshots():
    user = os.environ.get("USERPROFILE") or os.environ.get("HOME")
    if not user:
        return []
    base = Path(user) / ".cache" / "huggingface" / "hub" / "models--microsoft--codebert-base" / "snapshots"
    if not base.exists():
        return []
    snaps = [p for p in base.iterdir() if p.is_dir()]
    # sort by modified time desc
    snaps.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return snaps

def copy_files_from_snapshot(snap_dir: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    copied = []

    # Try direct names at root
    direct_candidates = [
        "model.safetensors",
        "pytorch_model.bin",
        "config.json",
    ]
    for name in direct_candidates:
        src = snap_dir / name
        if src.exists():
            shutil.copy2(src, dest / src.name)
            copied.append(src.name)

    # Recursive search as fallback (some caches may place files in subfolders)
    needed_patterns = [
        "**/model.safetensors",
        "**/pytorch_model.bin",
        "**/config.json",
        "**/pytorch_model.bin.index.json",  # occasionally present
    ]
    for pattern in needed_patterns:
        for p in snap_dir.glob(pattern):
            tgt = dest / p.name
            if not tgt.exists():
                try:
                    shutil.copy2(p, tgt)
                    copied.append(p.name)
                except Exception:
                    pass

    # Also copy any other model.* files to be safe
    for p in snap_dir.glob("**/model.*"):
        tgt = dest / p.name
        if not tgt.exists():
            try:
                shutil.copy2(p, tgt)
                copied.append(p.name)
            except Exception:
                pass

    return sorted(set(copied))

def main():
    dest_env = os.environ.get("PRETRAINED_CODEBERT_DIR")
    if dest_env:
        dest = Path(dest_env)
    else:
        dest = Path(__file__).resolve().parent.parent / "models" / "pretrained" / "codebert-base"
    dest.mkdir(parents=True, exist_ok=True)
    snaps = find_cache_snapshots()
    if not snaps:
        print("ERROR: HuggingFace cache not found for microsoft/codebert-base. Please pre-download on a machine with internet and copy snapshot directory here.")
        print("Expected cache path under: %USERPROFILE%\\.cache\\huggingface\\hub\\models--microsoft--codebert-base\\snapshots")
        print("Destination:", str(dest))
        sys.exit(2)
    # choose latest snapshot
    snap = snaps[0]
    copied = copy_files_from_snapshot(snap, dest)
    print("Using snapshot:", str(snap))
    print("Copied files:", copied)
    # List dest
    print("Dest files:", [p.name for p in dest.glob("*")])

if __name__ == "__main__":
    main()
