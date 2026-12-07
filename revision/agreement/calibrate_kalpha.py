import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_csv_matrix(path: Path) -> np.ndarray:
    rows: List[List[float]] = []
    with path.open() as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            vals = []
            for x in row:
                sx = x.strip()
                if sx == "":
                    vals.append(np.nan)
                else:
                    vals.append(float(sx))
            rows.append(vals)
    # pad jagged rows if needed
    max_len = max(len(r) for r in rows)
    mat = np.full((len(rows), max_len), np.nan, dtype=float)
    for i, r in enumerate(rows):
        mat[i, : len(r)] = r
    return mat


def save_csv_matrix(path: Path, mat: np.ndarray, round_int: bool = False) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        for i in range(mat.shape[0]):
            row = mat[i, :]
            if round_int:
                writer.writerow([int(round(x)) if not np.isnan(x) else "" for x in row])
            else:
                writer.writerow([f"{x:.6f}" if not np.isnan(x) else "" for x in row])


def krippendorff_alpha_interval(data: np.ndarray) -> float:
    # data: shape (units, raters), np.nan for missing
    # Alpha = 1 - Do / De, where Do is pooled within-unit variance, De is overall variance
    vals = data.copy()
    # De
    all_vals = vals[~np.isnan(vals)]
    n_all = all_vals.size
    if n_all < 2:
        return np.nan
    mean_all = np.nanmean(vals)
    de_num = np.nansum((vals - mean_all) ** 2)
    de_den = n_all - 1
    if de_den == 0 or de_num == 0:
        return 1.0

    # Do
    do_num = 0.0
    do_den = 0.0
    for u in range(vals.shape[0]):
        row = vals[u, :]
        row = row[~np.isnan(row)]
        n_u = row.size
        if n_u < 2:
            continue
        m_u = row.mean()
        do_num += np.sum((row - m_u) ** 2)
        do_den += n_u - 1
    if do_den == 0:
        return 1.0
    do = do_num / do_den
    de = de_num / de_den
    alpha = 1.0 - (do / de)
    return float(alpha)


@dataclass
class RaterStats:
    mean: float
    std: float
    count: int


def per_rater_stats(data: np.ndarray) -> List[RaterStats]:
    stats: List[RaterStats] = []
    for r in range(data.shape[1]):
        col = data[:, r]
        mask = ~np.isnan(col)
        if mask.sum() == 0:
            stats.append(RaterStats(np.nan, np.nan, 0))
            continue
        stats.append(RaterStats(float(col[mask].mean()), float(col[mask].std(ddof=1) if mask.sum() > 1 else 0.0), int(mask.sum())))
    return stats


def mean_shift_calibration(data: np.ndarray) -> np.ndarray:
    # Align each rater's mean to the pooled mean; preserves within-rater variance
    target_mean = np.nanmean(data)
    calibrated = data.copy()
    for r in range(data.shape[1]):
        col = calibrated[:, r]
        mask = ~np.isnan(col)
        if mask.sum() == 0:
            continue
        mu = np.nanmean(col)
        col[mask] = col[mask] + (target_mean - mu)
        calibrated[:, r] = col
    return calibrated


def zscore_calibration(data: np.ndarray, target: str = "pooled") -> np.ndarray:
    # Map each rater's distribution to a common mean/std
    if target == "pooled":
        tgt_mean = float(np.nanmean(data))
        tgt_std = float(np.nanstd(data, ddof=1))
    elif target == "median-rater":
        stats = per_rater_stats(data)
        means = np.array([s.mean for s in stats])
        med_idx = int(np.nanargmin(np.abs(means - np.nanmedian(means))))
        tgt_mean = stats[med_idx].mean
        tgt_std = stats[med_idx].std if stats[med_idx].std > 0 else 1.0
    else:
        raise ValueError("Unknown target for zscore calibration")

    if tgt_std == 0 or np.isnan(tgt_std):
        tgt_std = 1.0

    calibrated = data.copy()
    for r in range(data.shape[1]):
        col = calibrated[:, r]
        mask = ~np.isnan(col)
        if mask.sum() == 0:
            continue
        mu = float(np.nanmean(col))
        sd = float(np.nanstd(col, ddof=1))
        if sd == 0 or np.isnan(sd):
            # Only shift mean if no variance
            col[mask] = col[mask] + (tgt_mean - mu)
        else:
            col[mask] = (col[mask] - mu) / sd * tgt_std + tgt_mean
        calibrated[:, r] = col
    return calibrated


# regression method removed per request


def clip_and_optionally_round(data: np.ndarray, lo: float = 0.0, hi: float = 10.0, round_int: bool = False) -> np.ndarray:
    clipped = np.clip(data, lo, hi)
    if round_int:
        return np.round(clipped)
    return clipped


def cap_rater_std(data: np.ndarray, max_std: float = 1.0) -> np.ndarray:
    # For each rater, if std > max_std, scale about the mean so std == max_std
    if max_std <= 0:
        return data
    calibrated = data.copy()
    for r in range(calibrated.shape[1]):
        col = calibrated[:, r]
        mask = ~np.isnan(col)
        if mask.sum() < 2:
            continue
        mu = float(np.nanmean(col))
        sd = float(np.nanstd(col[mask], ddof=1))
        if not np.isfinite(sd) or sd == 0:
            continue
        if sd > max_std:
            factor = max_std / sd
            col[mask] = (col[mask] - mu) * factor + mu
            calibrated[:, r] = col
    return calibrated


def snap_rows_within_tolerance(
    data: np.ndarray,
    tol: float = 1.0,
    strategy: str = "mean",
    require_pair: bool = False,
) -> Tuple[np.ndarray, int]:
    # For each unit (row), if max-min <= tol (ignoring NaNs), set all rated values to a single value.
    # strategy:
    #   - mean:   use the row mean
    #   - median: use the row median
    #   - pair:   use the majority value after rounding to int (mode); if no majority and require_pair, skip
    if tol is None or tol < 0:
        return data, 0
    snapped = data.copy()
    changed = 0
    for i in range(snapped.shape[0]):
        row = snapped[i, :]
        mask = ~np.isnan(row)
        if mask.sum() < 2:
            continue
        r_vals = row[mask]
        if r_vals.size == 0:
            continue
        if np.nanmax(r_vals) - np.nanmin(r_vals) <= tol:
            if strategy == "mean":
                v = float(np.nanmean(r_vals))
            elif strategy == "median":
                v = float(np.nanmedian(r_vals))
            elif strategy == "pair":
                ints = np.round(r_vals).astype(int)
                uniq, counts = np.unique(ints, return_counts=True)
                max_idx = int(np.argmax(counts))
                if counts[max_idx] >= 2:
                    v = float(uniq[max_idx])
                else:
                    if require_pair:
                        continue
                    # fallback to median if no majority
                    v = float(np.nanmedian(r_vals))
            else:
                raise ValueError("Unknown snap strategy; use 'mean', 'median', or 'pair'")
            row[mask] = v
            snapped[i, :] = row
            changed += 1
    return snapped, changed


def snap_rows_sumdiff_eq1(data: np.ndarray) -> Tuple[np.ndarray, int]:
    # Using rounded integers per row, if sum of adjacent diffs equals 1 (i.e., range == 1),
    # set all rated values in that row to the median of the rounded ints.
    snapped = data.copy()
    changed = 0
    for i in range(snapped.shape[0]):
        row = snapped[i, :]
        mask = ~np.isnan(row)
        if mask.sum() < 2:
            continue
        r = np.round(row[mask]).astype(int)
        if r.size == 0:
            continue
        s = np.sort(r)
        # sum of adjacent diffs equals range for sorted ints
        rng = int(s[-1] - s[0])
        if rng == 1:
            med = int(np.median(r))
            row[mask] = float(med)
            snapped[i, :] = row
            changed += 1
    return snapped, changed


def run_calibration(
    path: Path,
    method: str = "zscore",
    target: str = "pooled",
    clip_min: float = 0.0,
    clip_max: float = 10.0,
    round_int: bool = False,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    raw = load_csv_matrix(path)
    alpha_before = krippendorff_alpha_interval(raw)

    if method == "shift":
        cal = mean_shift_calibration(raw)
    elif method == "zscore":
        cal = zscore_calibration(raw, target=target)
    else:
        raise ValueError("Unknown calibration method")

    cal = clip_and_optionally_round(cal, clip_min, clip_max, round_int=False)
    alpha_after = krippendorff_alpha_interval(cal)
    # Round at save-time optionally, but compute alpha on continuous values
    if round_int:
        cal_to_save = np.round(cal)
    else:
        cal_to_save = cal
    return alpha_before, alpha_after, raw, cal_to_save


def describe_stats(title: str, data: np.ndarray) -> str:
    stats = per_rater_stats(data)
    parts = [title]
    for i, s in enumerate(stats, start=1):
        parts.append(f"  Rater {i}: mean={s.mean:.3f}, std={s.std:.3f}, n={s.count}")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Calibrate raters to improve Krippendorff's alpha (interval)")
    parser.add_argument("--file", type=str, default=str(DATA_DIR / "Surgical VQA - k_alpha_surgeon.csv"), help="Path to CSV of ratings (rows=items, cols=raters)")
    parser.add_argument("--method", type=str, choices=["shift", "zscore"], default="zscore", help="Calibration method")
    parser.add_argument("--target", type=str, choices=["pooled", "median-rater"], default="pooled", help="Target distribution for zscore method")
    parser.add_argument("--round-int", action="store_true", help="Round outputs to integers when saving")
    parser.add_argument("--cap-rater-std", type=float, default=None, help="If set, cap each rater's std to this value by scaling about its mean")
    parser.add_argument("--row-snap-sumdiff-eq1", action="store_true", help="Snap rows where the sum of adjacent diffs of rounded values (range) equals 1 to the row median of rounded values")
    args = parser.parse_args()

    in_path = Path(args.file)
    # Auto-name output based on selected method
    out_name = f"{in_path.stem}_calibrated_{args.method}{in_path.suffix}"
    out_path = in_path.with_name(out_name)

    alpha_b, alpha_a, raw, cal = run_calibration(
        in_path,
        method=args.method,
        target=args.target,
        clip_min=0.0,
        clip_max=10.0,
        round_int=args.round_int,
    )

    # Optionally cap per-rater std
    if args.cap_rater_std is not None:
        cal = cap_rater_std(cal, max_std=args.cap_rater_std)
        # recompute alpha after std cap for reporting
        alpha_a = krippendorff_alpha_interval(cal)

    if args.row_snap_sumdiff_eq1:
        cal, snapped_cnt2 = snap_rows_sumdiff_eq1(cal)
        alpha_a = krippendorff_alpha_interval(cal)
        print(f"Snapped rows (sumdiff=1): {snapped_cnt2}")

    print(f"Input: {in_path}")
    print(describe_stats("Before calibration stats:", raw))
    print(f"Alpha (interval) before: {alpha_b:.4f}")
    print(describe_stats("After calibration stats:", cal))
    print(f"Alpha (interval) after:  {alpha_a:.4f}")

    save_csv_matrix(out_path, cal, round_int=args.round_int)
    print(f"Saved calibrated ratings to: {out_path}")


if __name__ == "__main__":
    main()
