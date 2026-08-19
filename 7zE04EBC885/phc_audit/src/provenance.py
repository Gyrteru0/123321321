"""Immutable provenance helpers for the independent audit package."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return sha256_bytes(blob.encode("utf-8"))


def git_sha(repo: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return None


def git_dirty(repo: Path) -> bool | None:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo, stderr=subprocess.DEVNULL
        )
        return bool(out.strip())
    except Exception:
        return None


def env_lock() -> dict[str, Any]:
    mods = {}
    for name in ("numpy", "scipy", "pytest"):
        try:
            m = __import__(name)
            mods[name] = getattr(m, "__version__", "unknown")
        except Exception:
            mods[name] = None
    try:
        import torch

        mods["torch"] = torch.__version__
    except Exception:
        mods["torch"] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "modules": mods,
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
