"""Step 28 - exact intervals for detection and multiplicity-adjusted primary tests (revision).

1. Clopper-Pearson 95% intervals for hypoglycemia (<70 mg/dL) and hyperglycemia (>180 mg/dL)
   sensitivity, specificity and PPV, from the counts behind results/detection.csv (step 20).
2. Primary tests: PPG gain over clinical context and time, without and with one calibration value
   (person-level 5-fold), with 95% and Bonferroni-adjusted 97.5% patient-bootstrap intervals and
   Holm-adjusted one-sided bootstrap p-values (2,000 resamples).

  python 28_statistics_revision.py [--detection PATH]
Out: results/reviewer_detection_clopper_pearson.csv, results/reviewer_primary_adjusted.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import beta

import config as C

E = __import__("10_multisignal_eval")
T23 = __import__("23_timing_robustness")


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return 100 * lo, 100 * hi


def detection(path):
    D = pd.read_csv(path)
    rows = []
    for _, r in D.iterrows():
        n, nh, nH = int(r.n), int(r.n_hypo), int(r.n_hyper)
        tp_h, fp_h = round(r.hypo_sens / 100 * nh), round((1 - r.hypo_spec / 100) * (n - nh))
        tp_H, fp_H = round(r.hyper_sens / 100 * nH), round((1 - r.hyper_spec / 100) * (n - nH))
        out = {"model": r.model, "n": n}
        for lab, k, m in [("hypo_sens", tp_h, nh), ("hypo_spec", n - nh - fp_h, n - nh), ("hypo_ppv", tp_h, tp_h + fp_h),
                          ("hyper_sens", tp_H, nH), ("hyper_spec", n - nH - fp_H, n - nH), ("hyper_ppv", tp_H, tp_H + fp_H)]:
            if m == 0:
                out[lab] = "--"; continue
            lo, hi = cp(k, m)
            out[lab] = f"{100*k/m:.1f} ({lo:.1f} to {hi:.1f})"
        rows.append(out)
    return pd.DataFrame(rows)


def primary(n=2000, seed=0):
    R = E.load(); L = T23.calib_set(R.copy())
    res = {}
    for name, P, c0, c1, base in [("uncalibrated", R, E.CLIN + E.TIME, E.CLIN + E.TIME + E.PPG, None),
                                  ("calibrated", L, T23.CAL_BASE, T23.CAL_PPG, "ref_glucose")]:
        p0, p1 = E.cv(P, c0, base), E.cv(P, c1, base); y = P.glucose.to_numpy()
        g = P.subjectid.to_numpy(); u = np.unique(g); idx = {s: np.where(g == s)[0] for s in u}
        rng = np.random.default_rng(seed); d = []
        for _ in range(n):
            r = np.concatenate([idx[s] for s in rng.choice(u, len(u))])
            d.append(np.sqrt(np.mean((y[r] - p0[r]) ** 2)) - np.sqrt(np.mean((y[r] - p1[r]) ** 2)))
        d = np.array(d)
        res[name] = {"gain": round(float(np.sqrt(np.mean((y - p0) ** 2)) - np.sqrt(np.mean((y - p1) ** 2))), 2),
                     "ci95": tuple(np.round(np.percentile(d, [2.5, 97.5]), 2)),
                     "ci97.5_bonferroni": tuple(np.round(np.percentile(d, [1.25, 98.75]), 2)),
                     "p_one_sided": (np.sum(d <= 0) + 1) / (n + 1)}
    order = sorted(res, key=lambda k: res[k]["p_one_sided"])
    run = 0.0
    for i, k in enumerate(order):                 # Holm step-down, kept monotone
        run = max(run, min(1.0, res[k]["p_one_sided"] * (len(order) - i)))
        res[k]["p_holm"] = run
    return pd.DataFrame(res).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detection", default=str(C.RESULTS_DIR / "detection.csv"))
    a = ap.parse_args()
    T = detection(a.detection); print(T.to_string(index=False))
    T.to_csv(C.RESULTS_DIR / "reviewer_detection_clopper_pearson.csv", index=False)
    P = primary(); print(P)
    P.to_csv(C.RESULTS_DIR / "reviewer_primary_adjusted.csv")


if __name__ == "__main__":
    main()
