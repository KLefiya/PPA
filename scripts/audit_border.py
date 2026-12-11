"""Is class 6 still separable from the image edges after the crop? With a control.

``prepare_carinthia.py`` reports the AUC of a "class 6 vs rest" classifier on
edge-strip statistics, before and after the 4 px crop. On the real data it was 0.996
raw and still 0.985 cropped. That alone cannot distinguish a leftover acquisition
artefact from image content: class 6 images show bare substrate next to the defect,
so their brightness differs everywhere, edges included. This script adds:

* the same classifier on strips of the same width taken from the image interior
  (a content-only control);
* per class, the share of near-black pixels in the outermost 3 columns on the right,
  raw and after the crop (the artefact itself);
* how well the right-strip black share alone separates class 6 (AUC folded to
  [0.5, 1]), raw and cropped.

If the cropped edge AUC is no higher than the interior control and no near-black
strip remains, the crop has removed the artefact and what is left is content.

Usage:
    python scripts/audit_border.py --data data/raw/carinthia_s/data --out runs/audit_border
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reliable_adc.sem import carinthia


def interior_features(image: np.ndarray, width: int = 4) -> np.ndarray:
    """Edge-style statistics of four strips at one quarter of the image from each side."""
    h, w = image.shape
    r, c = h // 4, w // 4
    strips = (
        image[:, w - c - width : w - c],
        image[:, c : c + width],
        image[r : r + width, :],
        image[h - r - width : h - r, :],
    )
    feats = []
    for s in strips:
        s = s.astype(float)
        feats += [s.mean(), (s < 10).mean()]
    return np.asarray(feats)


def _one(rec: carinthia.Record) -> tuple[np.ndarray, ...]:
    raw = carinthia.load_image(rec.image_path, crop=0)
    cropped = carinthia.crop_border(raw)
    black_raw = float((raw[:, -3:] < 10).mean())
    black_crop = float((cropped[:, -3:] < 10).mean())
    return (
        carinthia.border_features(raw),
        carinthia.border_features(cropped),
        interior_features(cropped),
        np.array([black_raw, black_crop]),
    )


def separability(y: np.ndarray, score: np.ndarray) -> float:
    """AUC folded to [0.5, 1]: how well one number separates the classes, either way round."""
    if score.std() == 0:
        return 0.5
    auc = float(roc_auc_score(y, score))
    return max(auc, 1 - auc)


def cv_auc(x: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def audit(records: list[carinthia.Record], n_jobs: int = 1) -> dict[str, Any]:
    rows = Parallel(n_jobs=n_jobs)(delayed(_one)(r) for r in records)
    edge_raw, edge_crop, interior, black = (np.stack([r[i] for r in rows]) for i in range(4))
    labels = np.array([r.label for r in records])
    y = (labels == carinthia.NO_DEFECT_LABEL).astype(int)
    return {
        "auc_edges_raw": cv_auc(edge_raw, y),
        "auc_edges_cropped": cv_auc(edge_crop, y),
        "auc_interior_control": cv_auc(interior, y),
        "separability_right_black_share_raw": separability(y, black[:, 0]),
        "separability_right_black_share_cropped": separability(y, black[:, 1]),
        "right_black_share_by_class": {
            str(k): {
                "raw": float(black[labels == k, 0].mean()),
                "cropped": float(black[labels == k, 1].mean()),
            }
            for k in carinthia.LABELS
            if (labels == k).any()
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args(argv)
    result = audit(carinthia.read_index(args.data), args.n_jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
