"""Split hashing — tensors may be built, never forwarded through a model here."""
from __future__ import annotations

import hashlib

import numpy as np


def tensor_hash(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr.astype(np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()


def split_hash(Xtr, ytr, Xva, yva, Xte, yte) -> str:
    h = hashlib.sha256()
    for t in (Xtr, ytr, Xva, yva, Xte, yte):
        h.update(tensor_hash(np.asarray(t)).encode())
        h.update(b"|")
    return h.hexdigest()
