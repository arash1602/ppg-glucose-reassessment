"""Skin-thickness sensitivity of the optical results (revision analysis).

Inputs: the main sweep (results_extended, epidermis 0.1 mm, dermis 1.0 mm) and the thickness variants
written by run_thickness_sensitivity.bat (results_thick_<name>, each with physio_analysis/ from
physio_confounders.py). For every geometry the script reports
  * the best single-channel glucose-equivalent error (RSS of the model confounders),
  * the multi-wavelength error of the four-wavelength set and of the best set found by a multi-start
    exchange search (4 to 8 wavelengths at least 30 nm apart),
and it treats a dermal thickness change as a further confounder: the change in absorbance between the
1.0-mm and 1.2-mm dermis (finite difference, per 0.1 mm), added to the multi-wavelength analysis of the
main geometry, and expressed as a single-channel glucose-equivalent error.

  python src/analysis/thickness_sensitivity.py          (from the simulation folder)
Out: results_extended/thickness_sensitivity.csv, results_extended/thickness_as_confounder.csv
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import robust_nas as RN  # noqa: E402

VARIANTS = [("main (epidermis 0.1 mm, dermis 1.0 mm)", "results_extended", 0.1, 1.0),
            ("dermis 0.6 mm", "results_thick_derm06", 0.1, 0.6),
            ("dermis 1.2 mm", "results_thick_derm12", 0.1, 1.2),
            ("dermis 1.5 mm", "results_thick_derm15", 0.1, 1.5),
            ("epidermis 0.2 mm", "results_thick_epi02", 0.2, 1.0)]
A4 = [1340, 1420, 1580, 1620]


def nas_err(G, Kt, idx, extra=None):
    g = G[idx].ravel(); K = Kt[idx].reshape(-1, Kt.shape[-1])
    if extra is not None:
        K = np.column_stack([K] + [e[idx].ravel() / np.linalg.norm(e[idx].ravel()) for e in extra])
    X = np.column_stack([g, K])
    try:
        v = np.linalg.inv(X.T @ X)[0, 0]
    except np.linalg.LinAlgError:
        return np.inf
    return RN.P["drift_rel"] * np.sqrt(v) * RN.MG if v > 0 else np.inf


def exchange(G, Kt, W, k, extra=None, gap=30, starts=60, seed=0):
    rng = np.random.default_rng(seed); pool = list(range(len(W))); best = (np.inf, None)
    ok = lambda s: all(b - a >= gap for a, b in zip(sorted(W[i] for i in s), sorted(W[i] for i in s)[1:]))
    for _ in range(starts):
        for _t in range(500):
            sel = list(rng.choice(pool, k, replace=False))
            if ok(sel):
                break
        cur, better = nas_err(G, Kt, sel, extra), True
        while better:
            better = False
            for p in range(k):
                for c in pool:
                    if c in sel:
                        continue
                    t = sel.copy(); t[p] = c
                    if ok(t):
                        e = nas_err(G, Kt, t, extra)
                        if e < cur - 1e-9:
                            sel, cur, better = t, e, True
        if cur < best[0]:
            best = (cur, sorted(W[i] for i in sel))
    return best


def absorbance(res):
    p = pd.read_csv(ROOT / res / "mean_metrics" / "Metric_Mean_power_dB.csv", index_col="wavelength_nm")
    return -p / 10 * np.log(10)          # ln-absorbance of detected power


def main():
    rows = []
    for name, res, epi, derm in VARIANTS:
        if not (ROOT / res / "mean_metrics").exists():
            print("missing", res, "- run run_thickness_sensitivity.bat first"); continue
        eq = pd.read_csv(ROOT / res / "physio_analysis" / "dc_glucose_equivalent_errors.csv")
        j = eq.eqerr_RSS_mgdl.idxmin()
        W, G, Kt = RN.jacobians(str(ROOT / res)); W = list(W)
        row = {"geometry": name, "epidermis_mm": epi, "dermis_mm": derm,
               "best_single_channel_mgdl": round(float(eq.eqerr_RSS_mgdl.min()), 1),
               "best_channel": f"{int(eq.wavelength_nm[j])} nm, {eq.SDS[j]}",
               "four_wavelengths_mgdl": round(nas_err(G, Kt, [W.index(w) for w in A4]), 1)}
        for k in (4, 5, 6):
            e, ws = exchange(G, Kt, W, k)
            row[f"best_{k}_mgdl"] = round(e, 1); row[f"best_{k}_wavelengths"] = ",".join(map(str, ws))
        rows.append(row); print(row, flush=True)
    T = pd.DataFrame(rows); T.to_csv(ROOT / "results_extended" / "thickness_sensitivity.csv", index=False)
    print(T.to_string(index=False))

    if (ROOT / "results_thick_derm12" / "mean_metrics").exists():
        dA = (absorbance("results_thick_derm12") - absorbance("results_extended")) / 2     # per +0.1 mm dermis
        S = pd.read_csv(ROOT / "results_extended" / "mean_metrics" / "Metric_Mean_dA_dCg_total.csv", index_col="wavelength_nm")
        se = (dA.abs() / S.abs()) * RN.MG
        W, G, Kt = RN.jacobians(str(ROOT / "results_extended")); W = list(W)
        out = [{"analysis": "single channel, +0.1 mm dermis, at 1090 nm 2.9 mm", "mgdl": round(float(se.loc[1090, "SDS_2.9mm"]), 1)},
               {"analysis": "single channel, +0.1 mm dermis, median 1000-1700 nm", "mgdl": round(float(se[se.index >= 1000].stack().median()), 1)},
               {"analysis": "four wavelengths, thickness as added confounder", "mgdl": round(nas_err(G, Kt, [W.index(w) for w in A4], [dA.to_numpy()]), 1)}]
        for k in (5, 6, 7, 8):
            e, ws = exchange(G, Kt, W, k, [dA.to_numpy()])
            out.append({"analysis": f"best {k} wavelengths, thickness as added confounder", "mgdl": round(e, 1), "wavelengths": ",".join(map(str, ws))})
        O = pd.DataFrame(out); print(O.to_string(index=False))
        O.to_csv(ROOT / "results_extended" / "thickness_as_confounder.csv", index=False)


if __name__ == "__main__":
    main()
