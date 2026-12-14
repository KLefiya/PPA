"""Novelty gate for the deployed classifier, shared by Python and the C++ runtime.

Confidence alone auto-labels most images of an unseen defect type (round 1: 73-100%
of the rare-class images at a 1% risk target). The gate scores each image by its
cosine distance to the k-th nearest training embedding in the model's own feature
space (Sun et al., 2022) and sends anything past a cut-off to a human as *novel*
before the confidence threshold is looked at. Routes, in order:

1. ``novel``: kNN distance above ``cutoff``;
2. ``auto``: max calibrated probability at least ``threshold``;
3. ``review``: everything else.

``build_gate`` fits both numbers exactly as :func:`reliable_adc.sem.novelty.gated_routing`
does: the cut-off keeps a share ``keep`` of the closed-set validation images, and
the confidence threshold meets the risk target on the validation images that pass
the gate.

The file format is plain little-endian so the C++ side needs no extra library::

    b"SEMGATE1"  int32 n  int32 d  int32 k  float64 cutoff  float64 threshold
    float32 bank[n * d]   (training embeddings, rows L2-normalised)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reliable_adc.sem.novelty import gate_cutoff
from reliable_adc.sem.reliability import knn_scores
from reliable_adc.uncertainty.selective import threshold_for_risk

MAGIC = b"SEMGATE1"
_HEADER = struct.Struct("<8siiidd")
ROUTES = ("auto", "review", "novel")
AUTO, REVIEW, NOVEL = range(3)


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


@dataclass
class Gate:
    bank: np.ndarray  # [n, d] float32, rows L2-normalised
    k: int
    cutoff: float
    threshold: float

    def scores(self, features: np.ndarray) -> np.ndarray:
        """kNN cosine distance of each row of ``features`` to the bank."""
        return knn_scores(self.bank, features, self.k)

    def route(self, proba: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Route code per image: ``AUTO``, ``REVIEW`` or ``NOVEL``."""
        out = np.where(np.asarray(proba).max(1) >= self.threshold, AUTO, REVIEW)
        out[self.scores(features) > self.cutoff] = NOVEL
        return out

    def save(self, path: Path) -> Path:
        n, d = self.bank.shape
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(_HEADER.pack(MAGIC, n, d, self.k, self.cutoff, self.threshold))
            f.write(np.ascontiguousarray(self.bank, dtype="<f4").tobytes())
        return path

    @classmethod
    def load(cls, path: Path) -> Gate:
        raw = path.read_bytes()
        magic, n, d, k, cutoff, threshold = _HEADER.unpack_from(raw)
        if magic != MAGIC:
            raise ValueError(f"{path} is not a gate file")
        bank = np.frombuffer(raw, dtype="<f4", count=n * d, offset=_HEADER.size)
        return cls(bank.reshape(n, d).astype(np.float32), k, cutoff, threshold)


def build_gate(
    train_features: np.ndarray,
    val_features: np.ndarray,
    p_val: np.ndarray,
    y_val: np.ndarray,
    k: int = 10,
    keep: float = 0.95,
    target: float = 0.01,
) -> Gate:
    """Gate from training embeddings and a held-out closed-set validation slice."""
    if len(train_features) == 0:
        raise ValueError("the gate needs training embeddings")
    bank = _l2(train_features).astype(np.float32)
    s_val = knn_scores(bank, val_features, k)
    cutoff = gate_cutoff(s_val, keep)
    passed = s_val <= cutoff
    correct = np.asarray(p_val).argmax(1) == np.asarray(y_val)
    threshold = threshold_for_risk(np.asarray(p_val).max(1)[passed], correct[passed], target)
    return Gate(bank, k, cutoff, float(threshold))


def onnx_outputs(
    path: Path, images: np.ndarray, threads: int = 4, batch: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities and embeddings of an export made with ``with_features``."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    if names[:2] != ["proba", "features"]:
        raise ValueError(f"{path} has outputs {names}; export it with features")
    name = sess.get_inputs()[0].name
    parts = [
        sess.run(names[:2], {name: images[i : i + batch]}) for i in range(0, len(images), batch)
    ]
    if not parts:
        return np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
