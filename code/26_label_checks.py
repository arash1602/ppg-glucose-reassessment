"""Step 26 - laboratory-value checks and amplitude-feature ablation.

1. Extreme laboratory values: readings below 40 or above 400 mg/dL, with the nearest other glucose
   value of the same operation and the pre-operative glucose, and the PPG gain with these readings
   excluded.
2. PPG gain without the two raw-amplitude features (amp_raw, raw_sd), i.e. from beat-shape, timing and
   quality features only (beats are scaled to [-1, 1] before template matching).

  python 26_label_checks.py
Out: results/reviewer_extreme_labs.csv, results/reviewer_label_sensitivity.csv
"""
import numpy as np
import pandas as pd

import config as C

E = __import__("10_multisignal_eval")
T23 = __import__("23_timing_robustness")
LO, HI = 40, 400


def main():
    R = E.load()
    T0, T1 = E.CLIN + E.TIME, E.CLIN + E.TIME + E.PPG
    S = R.sort_values(["caseid", "dt"]).reset_index(drop=True)
    ext = S[(S.glucose < LO) | (S.glucose > HI)]
    rows = []
    for _, r in ext.iterrows():
        o = S[(S.caseid == r.caseid) & (S.rid != r.rid)]
        if len(o):
            j = (o["dt"] - r["dt"]).abs().idxmin()
            near, gap = float(o.loc[j, "glucose"]), float(abs(o.loc[j, "dt"] - r["dt"]) / 60)
        else:
            near, gap = np.nan, np.nan
        rows.append({"rid": int(r.rid), "glucose": float(r.glucose), "preop_gluc": r.get("preop_gluc", np.nan),
                     "preop_dm": r.preop_dm, "nearest_other_glucose": near, "minutes_to_nearest": gap})
    X = pd.DataFrame(rows)
    X.to_csv(C.RESULTS_DIR / "reviewer_extreme_labs.csv", index=False)
    print(f"readings < {LO}: {(R.glucose < LO).sum()}, > {HI}: {(R.glucose > HI).sum()}")
    print(X.to_string(index=False))

    out = [{"analysis": "all readings (published)", **T23.gain(R, T0, T1)},
           {"analysis": f"excluding readings < {LO} or > {HI} mg/dL",
            **T23.gain(R[(R.glucose >= LO) & (R.glucose <= HI)].reset_index(drop=True), T0, T1)},
           {"analysis": "PPG features without raw amplitude (15 of 17)",
            **T23.gain(R, T0, [c for c in T1 if c not in ("amp_raw", "raw_sd")])}]
    L = T23.calib_set(R.copy())
    out.append({"analysis": "calibrated, all scored readings (published)",
                **T23.gain(L, T23.CAL_BASE, T23.CAL_PPG, base="ref_glucose")})
    keep = [c for c in T23.CAL_PPG if c not in ("amp_raw", "raw_sd", "d_amp_raw", "d_raw_sd")]
    out.append({"analysis": "calibrated, PPG features without raw amplitude",
                **T23.gain(L, T23.CAL_BASE, keep, base="ref_glucose")})
    Lx = L[(L.glucose >= LO) & (L.glucose <= HI) & (L.ref_glucose >= LO) & (L.ref_glucose <= HI)].reset_index(drop=True)
    out.append({"analysis": f"calibrated, excluding values < {LO} or > {HI} mg/dL",
                **T23.gain(Lx, T23.CAL_BASE, T23.CAL_PPG, base="ref_glucose")})
    T = pd.DataFrame(out)
    print(T.to_string(index=False))
    T.to_csv(C.RESULTS_DIR / "reviewer_label_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
