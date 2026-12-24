"""Step 29 - patient-level detection of hypo- and hyperglycaemia (revision).

Readings of one patient are not independent, so in addition to the reading-level table (step 20) the
detection is summarised per patient, with exact Clopper-Pearson 95% intervals over patients:
  sensitivity  = patients with >= 1 reading below 70 (above 180) mg/dL of whom at least one such reading
                 is estimated below 70 (above 180) mg/dL;
  false alarm  = patients with >= 1 reading at or above 70 (at or below 180) mg/dL of whom at least one
                 such reading is estimated below 70 (above 180) mg/dL;
  per-patient fraction detected = mean over those patients of the share of their events detected.
Reads the per-reading predictions in results/preds/ (same files as step 20).

  python 29_patient_level_detection.py
Out: results/reviewer_detection_patient_level.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import beta

import config as C

S20 = __import__("20_subgroups_detection")
HYPO, HYPER = 70, 180
MODELS = ["ResNet34-1D", "Clinical + time + PPG", "All signals, no calibration", "Calibrated, no PPG",
          "Calibrated + PPG", "Calibrated, all signals"]


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return f"{100*k/n:.1f} ({100*lo:.1f} to {100*hi:.1f})" if n else "--"


def main():
    rows = []
    for mname in MODELS:
        f = dict(S20.RUNS)[mname]
        d = pd.read_csv(C.RESULTS_DIR / "preds" / f"{f}.csv")
        row = {"model": mname, "readings": len(d), "patients": d.subjectid.nunique()}
        for nm, ev, hit in [("hypo", d.y < HYPO, d.pred < HYPO), ("hyper", d.y > HYPER, d.pred > HYPER)]:
            g = d.assign(ev=ev, hit=hit)
            pe = g[g.ev].groupby("subjectid").hit.agg(["any", "mean"])
            pn = g[~g.ev].groupby("subjectid").hit.any()
            row[f"{nm}_patients_with_event"] = len(pe)
            row[f"{nm}_patient_sensitivity"] = cp(int(pe["any"].sum()), len(pe))
            row[f"{nm}_mean_share_detected_pct"] = round(float(pe["mean"].mean() * 100), 1) if len(pe) else np.nan
            row[f"{nm}_patient_false_alarm"] = cp(int(pn.sum()), len(pn))
        rows.append(row)
    T = pd.DataFrame(rows)
    print(T.T.to_string())
    T.to_csv(C.RESULTS_DIR / "reviewer_detection_patient_level.csv", index=False)


if __name__ == "__main__":
    main()
