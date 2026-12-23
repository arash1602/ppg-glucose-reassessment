"""Step 23 - sensitivity of the PPG contribution to the PPG window and to the label timestamp.

Uses the +/-16-min windows of step 22 (same readings as readings.csv). For every reading the 17 PPG
features of step 02 are recomputed on
  * centred windows of +/-1, 2, 4, 8 and 16 min (window-length analysis), and
  * +/-4-min windows centred 10, 5 and 2 min before or after the recorded time (timestamp-offset
    analysis: a window centred at -5 min corresponds to a blood draw 5 min before the recorded time).
For each variant the clinical + time model is compared with clinical + time + PPG (person-level
5-fold, same folds and models as step 10), uncalibrated and with one reference value, by a paired
bootstrap over patients. A further calibrated analysis excludes every scored reading whose +/-8-min
window overlaps that of its calibration reading.
Label uncertainty: the glucose change expected within each window length, from the rate of change
between consecutive laboratory values of the same operation.

  python 23_timing_robustness.py [--workers 2]
Out: results/reviewer_window_length.csv, results/reviewer_timestamp_offset.csv,
     results/reviewer_calib_nonoverlap.csv, results/reviewer_label_change.csv,
     processed/timing_features.parquet (cache)
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
import ppg

E = __import__("10_multisignal_eval")
WIDE_DIR = C.DATA_DIR / "vitaldb_wide"
WIDE_HALF = 16 * 60 * C.FS
HALF_LEN_MIN = [1, 2, 4, 8, 16]
OFFSETS_MIN = [-10, -5, -2, 0, 2, 5, 10]
OFFSET_HALF_MIN = 4
PPG = E.PPG


def variants():
    v = [(f"len{h}", 0, h) for h in HALF_LEN_MIN]
    v += [(f"off{o:+d}", o, OFFSET_HALF_MIN) for o in OFFSETS_MIN]
    return v


def features(x):
    """the 17 PPG features of step 02 for one window (NaN if less than half of it is recorded)"""
    if np.isnan(x).mean() > 0.5:
        return {c: np.nan for c in PPG}
    raw = pd.Series(x.astype(np.float64)).ffill().bfill().to_numpy()
    xf = ppg.bandpass(raw)
    B, P, q = ppg.extract_beats(xf)
    row = dict(q)
    row.update(ppg.morphology_features(B, P, raw))
    return {c: row.get(c, np.nan) for c in PPG}


def case_job(args):
    import io
    cid, items = args
    z = np.load(io.BytesIO((WIDE_DIR / f"{int(cid)}.npz").read_bytes()))   # one sequential read per file
    W, X = z["wide"], z["ppg"]
    out, out08 = [], []
    for rid, ric in items:
        w = W[int(ric)]
        for name, off, half in variants():
            c = WIDE_HALF + off * 60 * C.FS
            a, b = c - half * 60 * C.FS, c + half * 60 * C.FS
            f = features(w[a:b])
            f.update(rid=int(rid), variant=name)
            out.append(f)
        # step 24 in the same pass: +/-8-min window of step 01 with the original 0.8-s peak spacing
        C.PEAK_DIST_S = 0.8
        raw = X[int(ric)].astype(np.float64)
        B, P, q = ppg.extract_beats(ppg.bandpass(raw))
        row = dict(q); row.update(ppg.morphology_features(B, P, raw))
        C.PEAK_DIST_S = 0.4
        out08.append({"rid": int(rid), **{c: row.get(c, np.nan) for c in PPG}, "n_beats_08": int(q["n_beats"])})
    return out, out08


def timing_features(workers):
    cache = C.PROC_DIR / "timing_features.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    R = pd.read_csv(C.PROC_DIR / "readings.csv")
    jobs = [(cid, list(zip(g["rid"], g["reading_in_case"]))) for cid, g in R.groupby("caseid")]
    rows, rows08 = [], []
    with Pool(workers) as pool:
        for k, (res, res08) in enumerate(pool.imap_unordered(case_job, jobs, chunksize=4), 1):
            rows.extend(res); rows08.extend(res08)
            if k % 300 == 0 or k == len(jobs):
                print(f"  timing features: {k}/{len(jobs)} cases", flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(cache, index=False)
    pd.DataFrame(rows08).to_csv(C.PROC_DIR / "features_peak08.csv", index=False)   # read by step 24
    return F


def with_features(R, F, name):
    """replace the PPG feature columns of R by those of one window variant"""
    if name is None:
        return R.copy()
    V = F[F.variant == name].drop(columns="variant")
    return R.drop(columns=PPG).merge(V, on="rid", how="left")


def calib_set(R):
    S = R.sort_values(["subjectid", "caseid", "dt"])
    first_idx = S.groupby("subjectid").head(1).index
    first = S.loc[first_idx].set_index("subjectid")
    L = S.drop(first_idx).copy()
    ref = first.reindex(L["subjectid"])
    L["ref_glucose"] = ref["glucose"].to_numpy()
    same = ref["caseid"].to_numpy() == L["caseid"].to_numpy()
    L["elapsed_min"] = np.where(same, (L["dt"].to_numpy() - ref["dt"].to_numpy()) / 60, np.nan)
    L["same_case"] = same.astype(float)
    for c in PPG:
        L[f"d_{c}"] = L[c].to_numpy() - ref[c].to_numpy()
    return L.reset_index(drop=True)


CAL_BASE = ["ref_glucose", "elapsed_min", "same_case"] + E.CLIN + E.TIME
CAL_PPG = CAL_BASE + PPG + [f"d_{c}" for c in PPG]


def gain(P, cols0, cols1, base=None, n=1000):
    p0, p1 = E.cv(P, cols0, base), E.cv(P, cols1, base)
    y = P["glucose"].to_numpy()
    rm = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))
    ci, dci = E.paired(P, {"a": p0, "b": p1}, [("b", "a")], n=n)
    d = dci[("b", "a")]
    return {"n_readings": len(P), "n_patients": int(P.subjectid.nunique()), "rmse_without_ppg": round(rm(p0), 2),
            "rmse_with_ppg": round(rm(p1), 2), "ppg_gain": round(rm(p0) - rm(p1), 2),
            "gain_ci_low": round(-d[1], 2), "gain_ci_high": round(-d[0], 2)}


def label_change(R):
    """expected |glucose change| within +/-h min, from consecutive readings of the same operation"""
    S = R.sort_values(["caseid", "dt"])
    g = S.groupby("caseid")
    dg, dtm = g["glucose"].diff(), g["dt"].diff() / 60
    rate = (dg / dtm)[dtm > 0].abs()
    rows = []
    for h in HALF_LEN_MIN:
        ch = rate * h
        rows.append({"half_window_min": h, "pairs": int(rate.notna().sum()),
                     "median_change_mgdl": round(float(ch.median()), 2),
                     "p90_change_mgdl": round(float(ch.quantile(0.9)), 2),
                     "share_over_10mgdl_pct": round(float((ch > 10).mean() * 100), 1)})
    return pd.DataFrame(rows), float(rate.median()), float(dtm[dtm > 0].median())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    R = E.load()
    F = timing_features(args.workers)
    print(f"{len(R)} readings, {R.subjectid.nunique()} patients; feature rows {len(F)}")
    T0, T1 = E.CLIN + E.TIME, E.CLIN + E.TIME + PPG

    rows = []
    for name, label in [(None, "+/-8 min, step 02 features (published)")] + \
                       [(f"len{h}", f"+/-{h} min") for h in HALF_LEN_MIN]:
        P = with_features(R, F, name)
        cov = float(P["hr"].notna().mean() * 100)
        u = gain(P, T0, T1)
        L = calib_set(P)
        c = gain(L, CAL_BASE, CAL_PPG, base="ref_glucose")
        rows.append({"window": label, "readings_with_ppg_pct": round(cov, 1), **{f"free_{k}": v for k, v in u.items()},
                     **{f"cal_{k}": v for k, v in c.items()}})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "reviewer_window_length.csv", index=False)

    rows = []
    for o in OFFSETS_MIN:
        P = with_features(R, F, f"off{o:+d}")
        u = gain(P, T0, T1)
        L = calib_set(P)
        c = gain(L, CAL_BASE, CAL_PPG, base="ref_glucose")
        rows.append({"offset_min": o, "window": f"+/-{OFFSET_HALF_MIN} min", "readings_with_ppg_pct":
                     round(float(P["hr"].notna().mean() * 100), 1), **{f"free_{k}": v for k, v in u.items()},
                     **{f"cal_{k}": v for k, v in c.items()}})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "reviewer_timestamp_offset.csv", index=False)

    # calibrated analysis without overlap between calibration and scored windows (+/-8 min each)
    L = calib_set(R.copy())
    overlap = (L["same_case"] == 1) & (L["elapsed_min"].abs() < 16)
    rows = [{"set": "all scored readings (published)", **gain(L, CAL_BASE, CAL_PPG, base="ref_glucose")},
            {"set": "scored readings >= 16 min after calibration or other operation",
             **gain(L[~overlap].reset_index(drop=True), CAL_BASE, CAL_PPG, base="ref_glucose")}]
    rows[1]["excluded_readings"] = int(overlap.sum())
    print(rows, flush=True)
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "reviewer_calib_nonoverlap.csv", index=False)

    lc, med_rate, med_gap = label_change(R)
    lc["median_rate_mgdl_per_min"] = round(med_rate, 3)
    lc["median_gap_between_readings_min"] = round(med_gap, 1)
    print(lc.to_string(index=False))
    lc.to_csv(C.RESULTS_DIR / "reviewer_label_change.csv", index=False)


if __name__ == "__main__":
    main()
