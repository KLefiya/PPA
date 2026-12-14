"""Post-hoc uncertainty evaluation of every finished CNN run (M2).

For new runs fit temperature on development and calibrate on reserved lots.
Legacy runs reuse validation in halves for exploratory analysis.
Report on the test slice: calibration before and after, the
risk-coverage trade-off at fixed target error rates, conformal coverage (LAC/APS,
marginal/per class) and three-way routing. CPU only.

Usage:
    python scripts/evaluate_uncertainty.py runs/cnn --out runs/uncertainty
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from reliable_adc.metrics import brier, ece, macro_f1, nll
from reliable_adc.reporting import aggregate, markdown_table
from reliable_adc.uncertainty.calibration import fit_temperature, softmax
from reliable_adc.uncertainty.conformal import calibrate, predict_sets, set_metrics
from reliable_adc.uncertainty.labelshift import (
    adjust_proba,
    bbse_prior,
    class_prior,
    em_prior,
    weighted_threshold_for_risk,
    weighted_threshold_per_class,
)
from reliable_adc.uncertainty.routing import route, routing_metrics
from reliable_adc.uncertainty.selective import (
    aurc,
    evaluate_threshold,
    risk_coverage,
    threshold_for_risk,
)
from reliable_adc.uncertainty.shift import detection_rate, few_label_recalibration

log = logging.getLogger("evaluate_uncertainty")

CALIBRATION_COLUMNS = (
    "temperature",
    "ece_raw",
    "ece_ts",
    "nll_raw",
    "nll_ts",
    "aurc",
    "emp_cov_at_1pct",
    "emp_risk_at_1pct",
    "bound_cov_at_1pct",
    "bound_risk_at_1pct",
    "emp_cov_at_5pct",
    "emp_risk_at_5pct",
)
CONFORMAL_COLUMNS = (
    "lac_marg_a01_cov",
    "lac_marg_a01_size",
    "lac_marg_a10_cov",
    "lac_marg_a10_size",
    "lac_cls_a10_cov",
    "lac_cls_a10_min_class_cov",
    "aps_marg_a10_cov",
    "aps_marg_a10_size",
    "auto_share",
    "auto_purity",
    "assist_share",
    "manual_share",
)

LABEL_SHIFT_METHODS = ("em", "bbse", "oracle")
LABEL_SHIFT_COLUMNS = (
    "prior_l1",
    "accuracy",
    "macro_f1",
    "ece",
    "cov_at_1pct",
    "risk_at_1pct",
    "lac_a10_cov",
    "lac_a10_size",
    "auto_share",
    "auto_purity",
    "assist_share",
)

DETECTION_BATCHES = (25, 100, 500)
FEW_LABEL_SIZES = (100, 300, 1000, 3000)
FEW_LABEL_KEYS = (
    "labelled_mean",
    "emp_violation_rate",
    "emp_reject_all_rate",
    "emp_pooled_risk",
    "bound_reject_all_rate",
    "bound_pooled_risk",
    "bound_cov_mean",
    "bound_risk_p90",
    "bound_violation_rate",
    "bound_half_cov_mean",
    "bound_half_violation_rate",
    "lac_a10_cov_mean",
    "auto_share_mean",
    "auto_purity_mean",
    "manual_share_mean",
)
SHIFT_COLUMNS = (
    *(f"detect_n{b}" for b in DETECTION_BATCHES),
    *(f"fl{m}_bound_cov_mean" for m in FEW_LABEL_SIZES),
    *(f"fl{m}_bound_half_cov_mean" for m in FEW_LABEL_SIZES),
    "fl3000_bound_violation_rate",
    "fl3000_bound_half_violation_rate",
    "fl1000_lac_a10_cov_mean",
    "fl1000_auto_share_mean",
    "fl1000_auto_purity_mean",
)
# the same recalibration when whole lots are labelled
# (empirical only: wafer-level bounds do not hold when whole lots are labelled)
LOT_LABEL_COLUMNS = (
    *(f"fll{m}_labelled_mean" for m in (1000, 3000)),
    *(f"fll{m}_emp_violation_rate" for m in (1000, 3000)),
    "fll1000_lac_a10_cov_mean",
    "fll1000_auto_share_mean",
    "fll1000_auto_purity_mean",
)


def _pct(x: float) -> str:
    return f"{x * 100:g}pct".replace(".", "p")


def _curve(conf: np.ndarray, correct: np.ndarray, points: int = 101) -> dict[str, list[float]]:
    """Risk-coverage step curve sampled on a fixed coverage grid (for plots)."""
    cov, risk = risk_coverage(conf, correct)
    grid = np.linspace(0.01, 1.0, points - 1)
    idx = np.clip(np.searchsorted(cov, grid), 0, len(cov) - 1)
    return {"coverage": grid.round(4).tolist(), "risk": risk[idx].round(6).tolist()}


def _label_shift(
    *,
    p_fit: np.ndarray,
    y_fit: np.ndarray,
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    targets: tuple[float, ...],
    alphas: tuple[float, ...],
    route_alpha: float,
    max_assist: int,
) -> dict[str, Any]:
    """Estimate the test class prior without labels, then re-run selective and conformal.

    ``p_*`` are temperature-scaled probabilities. The source prior and BBSE use the
    temperature-fit half; thresholds and conformal sets use the calibration half,
    weighted by ``w_y = π_test / π_source``. ``oracle`` uses the true test prior,
    an upper bound on what prior estimation can give.
    """
    k = p_test.shape[1]
    source = class_prior(y_fit, k)
    priors = {
        "em": em_prior(p_test, source),
        "bbse": bbse_prior(p_fit, y_fit, p_test, source),
        "oracle": class_prior(y_test, k),
    }
    true_prior = class_prior(y_test, k, smoothing=0.0)
    out: dict[str, Any] = {"source_prior": source.tolist(), "true_prior": true_prior.tolist()}
    for name, prior in priors.items():
        w = prior / source
        pt, pc = adjust_proba(p_test, w), adjust_proba(p_cal, w)
        pred = pt.argmax(1)
        correct = pred == y_test
        conf = pt.max(1)
        cal_conf, cal_correct = pc.max(1), pc.argmax(1) == y_cal
        m: dict[str, Any] = {
            "prior": prior.tolist(),
            "prior_l1": float(np.abs(prior - true_prior).sum()),
            "accuracy": float(correct.mean()),
            "macro_f1": macro_f1(y_test, pred, k),
            "ece": ece(y_test, pt),
            "nll": nll(y_test, pt),
            "aurc": aurc(conf, correct),
        }
        for target in targets:
            thr = weighted_threshold_for_risk(cal_conf, cal_correct, w[y_cal], target)
            res = evaluate_threshold(conf, correct, thr)
            m[f"cov_at_{_pct(target)}"] = res["coverage"]
            m[f"risk_at_{_pct(target)}"] = res["risk"]
        for alpha in alphas:
            q = weighted_threshold_per_class(pc, y_cal, w, alpha)
            sets = predict_sets(pt, q)
            sm = set_metrics(sets, y_test)
            tag = f"lac_a{round(alpha * 100):02d}"
            m[f"{tag}_cov"] = sm["coverage"]
            m[f"{tag}_size"] = sm["mean_size"]
            m[f"{tag}_min_class_cov"] = sm["min_class_coverage"]
            if alpha == route_alpha:
                r = routing_metrics(sets, y_test, route(sets, max_assist))
                m.update({key: v for key, v in r.items() if key != "n"})
        out[name] = m
    return out


def _test_lots(logits_path: Path, cfg: dict[str, Any]) -> np.ndarray | None:
    """Lot id of each test wafer, from the run's processed arrays, if available."""
    data = Path(cfg.get("data", {}).get("path", ""))
    with np.load(logits_path) as z:
        if "test_index" not in z or not data.is_file():
            log.info("%s: no lot ids (data %s); random label sampling only", logits_path, data)
            return None
        test_index = z["test_index"]
    with np.load(data, allow_pickle=False) as arrays:
        return np.asarray(arrays["lot"])[test_index]


def evaluate_run(
    logits_path: Path,
    *,
    targets: tuple[float, ...],
    alphas: tuple[float, ...],
    route_alpha: float,
    max_assist: int,
    split_seed: int = 0,
    test_groups: np.ndarray | None = None,
    few_label_repeats: int = 100,
) -> dict[str, Any]:
    """All M2 metrics for one run; ``flat`` holds the scalars used in summaries.

    ``test_groups`` (lot id per test wafer) adds few-label recalibration that
    labels whole lots, reported as ``fll<m>_*`` next to the random ``fl<m>_*``.
    """
    z = np.load(logits_path)
    if "cal_logits" in z:
        fit_logits, fit_y = z["val_logits"], z["val_y"]
        val_logits, val_y = z["cal_logits"], z["cal_y"]
        protocol = "reserved_lots"
    else:
        # Legacy runs used all of val for model selection. Diagnostic only.
        perm = np.random.default_rng(split_seed).permutation(len(z["val_y"]))
        mid = len(perm) // 2
        fit_idx, cal_idx = np.sort(perm[:mid]), np.sort(perm[mid:])
        fit_logits, fit_y = z["val_logits"][fit_idx], z["val_y"][fit_idx]
        val_logits, val_y = z["val_logits"][cal_idx], z["val_y"][cal_idx]
        protocol = "legacy_reused_validation"
    test_logits, test_y = z["test_logits"], z["test_y"]
    k = test_logits.shape[1]

    t = fit_temperature(fit_logits, fit_y)
    p_raw, p_ts = softmax(test_logits), softmax(test_logits, t)
    pv_ts = softmax(val_logits, t)
    pred = p_ts.argmax(1)
    correct = pred == test_y
    conf = p_ts.max(1)
    val_conf, val_correct = pv_ts.max(1), pv_ts.argmax(1) == val_y

    flat: dict[str, float] = {
        "temperature": t,
        "accuracy": float(correct.mean()),
        "macro_f1": macro_f1(test_y, pred, k),
        "ece_raw": ece(test_y, p_raw),
        "ece_ts": ece(test_y, p_ts),
        "nll_raw": nll(test_y, p_raw),
        "nll_ts": nll(test_y, p_ts),
        "brier_ts": brier(test_y, p_ts),
        "aurc": aurc(conf, correct),
        "val_aurc": aurc(val_conf, val_correct),
    }

    selective = []
    pilot_conf = softmax(fit_logits, t).max(1)
    for target in targets:
        for delta in (None, 0.05):
            thr = threshold_for_risk(
                val_conf, val_correct, target, delta=delta, pilot_conf=pilot_conf
            )
            row = {
                "target_risk": target,
                "delta": delta,
                "val": evaluate_threshold(val_conf, val_correct, thr),
                "test": evaluate_threshold(conf, correct, thr),
            }
            selective.append(row)
            method = "emp" if delta is None else "bound"
            for field, label in (("coverage", "cov"), ("risk", "risk")):
                flat[f"{method}_{label}_at_{_pct(target)}"] = row["test"][field]
            if delta is None:
                # Compatibility aliases for older dashboards (empirical only).
                flat[f"cov_at_{_pct(target)}"] = row["test"]["coverage"]
                flat[f"risk_at_{_pct(target)}"] = row["test"]["risk"]
                flat[f"val_cov_at_{_pct(target)}"] = row["val"]["coverage"]

    conformal = []
    routing: dict[str, Any] = {}
    for alpha in alphas:
        for score in ("lac", "aps"):
            for cls in (False, True):
                q = calibrate(pv_ts, val_y, alpha, score=score, class_conditional=cls)
                sets = predict_sets(p_ts, q, score=score)
                m = set_metrics(sets, test_y)
                entry: dict[str, Any] = {
                    "alpha": alpha,
                    "score": score,
                    "class_conditional": cls,
                    "test": m,
                }
                if score == "lac" and not cls:
                    entry["routing"] = routing_metrics(sets, test_y, route(sets, max_assist))
                conformal.append(entry)
                tag = f"{score}_{'cls' if cls else 'marg'}_a{round(alpha * 100):02d}"
                flat[f"{tag}_cov"] = m["coverage"]
                flat[f"{tag}_size"] = m["mean_size"]
                flat[f"{tag}_min_class_cov"] = m["min_class_coverage"]
                if score == "lac" and not cls and alpha == route_alpha:
                    routing = entry["routing"]
    flat.update({key: v for key, v in routing.items() if key != "n"})

    label_shift = _label_shift(
        p_fit=softmax(fit_logits, t),
        y_fit=fit_y,
        p_cal=pv_ts,
        y_cal=val_y,
        p_test=p_ts,
        y_test=test_y,
        targets=targets,
        alphas=alphas,
        route_alpha=route_alpha,
        max_assist=max_assist,
    )
    for name in LABEL_SHIFT_METHODS:
        for key in LABEL_SHIFT_COLUMNS:
            if key in label_shift[name]:
                flat[f"ls_{name}_{key}"] = label_shift[name][key]

    # Would the shift be noticed from outputs alone, and how many reviewed wafers
    # of the new data bring the 1% guarantee back?
    detection = {
        f"n{b}": detection_rate(pv_ts, p_ts, b, n_batches=100, seed=b) for b in DETECTION_BATCHES
    }
    for b in DETECTION_BATCHES:
        flat[f"detect_n{b}"] = detection[f"n{b}"]
    few_label = []
    samplings: list[tuple[str, np.ndarray | None]] = [("fl", None)]
    if test_groups is not None:
        samplings.append(("fll", test_groups))  # whole lots, as a fab reviews them
    for prefix, groups in samplings:
        for m in FEW_LABEL_SIZES:
            if 2 * m > len(test_y):
                continue
            fl = few_label_recalibration(
                p_ts,
                test_y,
                m,
                target_risk=0.01,
                alphas=tuple(sorted({route_alpha, *(a for a in (0.1,) if a in alphas)})),
                route_alpha=route_alpha,
                max_assist=max_assist,
                repeats=few_label_repeats,
                seed=m,
                groups=groups,
            )
            few_label.append(fl)
            for key in FEW_LABEL_KEYS:
                if key in fl:
                    flat[f"{prefix}{m}_{key}"] = fl[key]

    return {
        "calibration_protocol": protocol,
        "n_temperature_fit": len(fit_y),
        "n_calibration": len(val_y),
        "flat": flat,
        "selective": selective,
        "conformal": conformal,
        "routing": {"alpha": route_alpha, "score": "lac", "max_assist": max_assist, **routing},
        "label_shift": label_shift,
        "shift_detection": {"level": 0.05, "n_batches": 100, "rate": detection},
        "few_label": few_label,
        "risk_coverage_test": _curve(conf, correct),
        "risk_coverage_val": _curve(val_conf, val_correct),
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _summary(records: dict[str, list[dict[str, Any]]]) -> str:
    parts = ["# M2 post-hoc uncertainty\n"]
    for key, recs in sorted(records.items()):
        parts.append(f"## {key}\n")
        for title, cols in (
            ("Calibration and selective", CALIBRATION_COLUMNS),
            ("Conformal and routing", CONFORMAL_COLUMNS),
        ):
            present = [c for c in cols if all(c in r["metrics"] for r in recs)]
            parts.append(f"### {title}\n\n{markdown_table(aggregate(recs, present), present)}\n")
        present = [c for c in SHIFT_COLUMNS if all(c in r["metrics"] for r in recs)]
        table = markdown_table(aggregate(recs, present), present)
        parts.append(f"### Shift detection and few-label recalibration\n\n{table}\n")
        present = [c for c in LOT_LABEL_COLUMNS if all(c in r["metrics"] for r in recs)]
        if present:
            table = markdown_table(aggregate(recs, present), present)
            parts.append(f"### Few-label recalibration, whole lots labelled\n\n{table}\n")
        for name in LABEL_SHIFT_METHODS:
            cols = [f"ls_{name}_{c}" for c in LABEL_SHIFT_COLUMNS]
            present = [c for c in cols if all(c in r["metrics"] for r in recs)]
            table = markdown_table(aggregate(recs, present), present)
            parts.append(f"### Label-shift adaptation: {name}\n\n{table}\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="directory of CNN runs (runs/cnn)")
    parser.add_argument("--out", type=Path, default=Path("runs/uncertainty"))
    parser.add_argument("--targets", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    # below the models' error rate (~2%), so sets can hold more than one class
    parser.add_argument("--route-alpha", type=float, default=0.01)
    parser.add_argument("--max-assist", type=int, default=3)
    parser.add_argument("--few-label-repeats", type=int, default=100)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.route_alpha not in args.alphas:
        parser.error("--route-alpha must be one of --alphas")

    args.out.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for logits_path in sorted(args.root.glob("*/logits.npz")):
        run = logits_path.parent
        if not (run / "done.json").exists():
            log.info("skipping unfinished %s", run.name)
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        result = evaluate_run(
            logits_path,
            targets=tuple(args.targets),
            alphas=tuple(args.alphas),
            route_alpha=args.route_alpha,
            max_assist=args.max_assist,
            test_groups=_test_lots(logits_path, cfg),
            few_label_repeats=args.few_label_repeats,
        )
        result["run"] = run.name
        result["scheme"] = cfg["split"]["scheme"]
        (args.out / f"{run.name}.json").write_text(
            json.dumps(json_safe(result), indent=1, allow_nan=False)
        )
        key = f"{cfg['model']['arch']} / {cfg['loss']['name']} / {Path(cfg['data']['path']).stem}"
        if cfg.get("ensemble"):
            key += f" / ensemble of {len(cfg['ensemble']['members'])}"
        key += f" / {result['calibration_protocol']}"
        scheme = cfg["split"]["scheme"]
        if scheme == "official":
            key += (
                " / fixed official split, across seeds"
                if not cfg.get("ensemble")
                else " / fixed official split"
            )
        elif not cfg.get("ensemble"):
            key += f" / seed {cfg.get('seed', 0)}, across folds"
        groups[key].append({"scheme": scheme, "metrics": result["flat"]})
        f = result["flat"]
        log.info(
            "%s: T=%.2f ECE %.4f->%.4f, coverage@1%% %.3f (risk %.4f), LAC a=0.1 coverage %.3f",
            run.name,
            f["temperature"],
            f["ece_raw"],
            f["ece_ts"],
            f.get("cov_at_1pct", float("nan")),
            f.get("risk_at_1pct", float("nan")),
            f.get("lac_marg_a10_cov", float("nan")),
        )
    if not groups:
        raise SystemExit(f"no finished runs with logits under {args.root}")
    (args.out / "summary.md").write_text(_summary(groups))
    log.info("wrote %s", args.out / "summary.md")


if __name__ == "__main__":
    main()
