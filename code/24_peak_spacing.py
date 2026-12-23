"""Step 24 - effect of the minimum peak spacing (0.4 s here, 0.8 s in the original study).

For every reading of readings.csv the beats and the 17 PPG features of step 02 are recomputed from
the same +/-8-min window with a minimum peak spacing of 0.8 s, and compared with the 0.4-s features:
accepted beats per reading, readings that would fall below the 10-beat inclusion rule, heart rate,
and the PPG-feature gradient-boosting model of step 04 under the reading-random and person-level
splits (same folds), plus the PPG gain over clinical context and time (step 10 models).
The ResNet34-1D comparison needs a GPU: run_peak08.bat reruns steps 02 and 03 with 0.8 s.

  python 24_peak_spacing.py [--workers 2]
Out: results/reviewer_peak_spacing.csv, results/reviewer_peak_spacing_beats.csv,
     processed/features_peak08.csv (cache)
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
import ppg

E = __import__("10_multisignal_eval")
B04 = __import__("04_baselines")
PPG = E.PPG


def case_job(args):
    cid, items = args
    C.PEAK_DIST_S = 0.8                      # this worker computes the original setting
    z = np.load(C.RAW_DIR / f"{int(cid)}.npz")
    out = []
    for rid, ric in items:
        raw = z["ppg"][int(ric)].astype(np.float64)
        xf = ppg.bandpass(raw)
        B, P, q = ppg.extract_beats(xf)
        row = dict(q)
        row.update(ppg.morphology_features(B, P, raw))
        out.append({"rid": int(rid), **{c: row.get(c, np.nan) for c in PPG}, "n_beats_08": int(q["n_beats"])})
    return out


def features_08(workers):
    cache = C.PROC_DIR / "features_peak08.csv"
    if cache.exists():
        return pd.read_csv(cache)
    R = pd.read_csv(C.PROC_DIR / "readings.csv")
    jobs = [(cid, list(zip(g["rid"], g["reading_in_case"]))) for cid, g in R.groupby("caseid")]
    rows = []
    with Pool(workers) as pool:
        for k, res in enumerate(pool.imap_unordered(case_job, jobs, chunksize=4), 1):
            rows.extend(res)
            if k % 500 == 0 or k == len(jobs):
                print(f"  0.8-s features: {k}/{len(jobs)} cases", flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(cache, index=False)
    return F


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    R = E.load()
    F8 = features_08(args.workers)
    R8 = R.drop(columns=PPG).merge(F8, on="rid", how="left")
    y = R["glucose"].to_numpy()

    beats = pd.DataFrame({
        "spacing_s": [0.4, 0.8],
        "median_beats_per_reading": [float(R["n_beats"].median()), float(R8["n_beats_08"].median())],
        "readings_below_10_beats": [int((R["n_beats"] < 10).sum()), int((R8["n_beats_08"] < 10).sum())],
        "median_hr_bpm": [float(R["hr"].median()), float(R8["hr"].median())],
        "readings_hr_over_75_pct": [float((R["hr"] > 75).mean() * 100), float((R8["hr"] > 75).mean() * 100)],
    })
    print(beats.to_string(index=False))
    beats.to_csv(C.RESULTS_DIR / "reviewer_peak_spacing_beats.csv", index=False)

    rng = np.random.default_rng(C.SEED)
    f_read = rng.integers(0, C.N_FOLDS, len(R))       # step 04 reading-random folds
    f_subj = R["fold"].to_numpy()
    rows = []
    for sp, P in [(0.4, R), (0.8, R8)]:
        for split, folds in [("reading-random", f_read), ("person-level", f_subj)]:
            p = np.full(len(P), np.nan)
            for k in range(C.N_FOLDS):
                tr, te = folds != k, folds == k
                m = B04.gbm().fit(P.loc[tr, PPG], P.loc[tr, "glucose"])
                p[te] = m.predict(P.loc[te, PPG])
            rows.append({"spacing_s": sp, "model": "PPG features (GBM)", "split": split,
                         "rmse": round(float(np.sqrt(np.mean((y - p) ** 2))), 2), "r2": round(r2(y, p), 3)})
        T0, T1 = E.CLIN + E.TIME, E.CLIN + E.TIME + PPG
        p0, p1 = E.cv(P, T0), E.cv(P, T1)
        ci, dci = E.paired(P, {"a": p0, "b": p1}, [("b", "a")])
        d = dci[("b", "a")]
        rows.append({"spacing_s": sp, "model": "clinical + time + PPG", "split": "person-level",
                     "rmse": round(float(np.sqrt(np.mean((y - p1) ** 2))), 2), "r2": round(r2(y, p1), 3),
                     "ppg_gain": round(float(np.sqrt(np.mean((y - p0) ** 2)) - np.sqrt(np.mean((y - p1) ** 2))), 2),
                     "gain_ci": f"{-d[1]:.2f} to {-d[0]:.2f}"})
        print(rows[-3:], flush=True)
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "reviewer_peak_spacing.csv", index=False)


if __name__ == "__main__":
    main()
