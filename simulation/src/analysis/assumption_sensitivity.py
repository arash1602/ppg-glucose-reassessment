"""Sensitivity of the optical results to the modeling assumptions (revision analyses).

1. Confounder magnitudes x0.5 and x2, alone and together (best single channel, RSS).
2. Further first-order confounders at every channel: tissue temperature (+1 degC), epidermal
   melanosome fraction (+1 % absolute), contact pressure (dermal blood -0.1 % absolute and dermal
   scattering +2 %). The temperature coefficient of water absorption is modeled as a band shift plus
   an amplitude change, fitted to the 30 and 42 degC difference spectra of Jensen et al. (Appl.
   Spectrosc. 57:28-36, 2003, Table II, 6600-7500 cm-1) and applied to the water spectrum of the model.
3. Net-analyte (multi-wavelength) error with temperature and melanin as added confounders (greedy
   additions to the four-wavelength set, >= 30 nm apart) and with correlated channel noise
   (generalized least squares).
4. Exhaustive search of all 4- and 5-wavelength sets for each confounder set (about 12 min).

  python src/analysis/assumption_sensitivity.py      (from the simulation folder)
Out: results_extended/assumption_*.csv
"""
from pathlib import Path
import itertools
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import robust_nas as RN  # noqa: E402

RR = ROOT / "results_extended"
MG = 18.016
EQ_FILE = ROOT.parent / "paper" / "data" / "ext" / "dc_glucose_equivalent_errors.csv"
COLS = {"water": "eqerr_mgdl_water +1%", "blood": "eqerr_mgdl_blood vol +0.1%",
        "scat": "eqerr_mgdl_scattering +1%", "shot": "eqerr_mgdl_shot noise",
        "drift": "eqerr_mgdl_instrument drift 0.05%"}
# Jensen et al. 2003, Table II: wavenumber, absorptivity at 37 degC (L/mol/cm), differences x0.01 at 30 and 42 degC
JENSEN = pd.DataFrame({
    "nu": [6600, 6680, 6760, 6840, 6920, 7000, 7080, 7120, 7160, 7200, 7240, 7320, 7400, 7480, 7500],
    "e37": [0.130, 0.166, 0.207, 0.244, 0.254, 0.249, 0.213, 0.175, 0.127, 0.083, 0.055, 0.032, 0.025, 0.018, 0.016],
    "d30": [0.682, 0.755, 0.716, 0.468, 0.075, -0.608, -1.069, -0.974, -0.714, -0.476, -0.320, -0.160, -0.097, -0.057, -0.050],
    "d42": [-0.589, -0.657, -0.635, -0.460, -0.151, 0.424, 0.844, 0.773, 0.562, 0.374, 0.246, 0.105, 0.052, 0.014, 0.008]})
W_DERM, W_EPI = 0.65, 0.20          # water volume fractions of the main tissue model


def series(csv, col, wl):
    d = pd.read_csv(ROOT / csv, comment="#")
    x, y = d.iloc[:, 0].to_numpy(float), d[col].to_numpy(float)
    o = np.argsort(x)
    return pd.Series(np.interp(wl, x[o], y[o]), index=wl)


def scaling():
    E = pd.read_csv(EQ_FILE).replace([np.inf], np.nan)
    rows = []
    sc = [("as modeled", {})] + [(f"{k} x{f}", {k: f}) for k in ["water", "blood", "scat", "drift"] for f in (0.5, 2)]
    sc += [("all four x0.5", {k: 0.5 for k in ["water", "blood", "scat", "drift"]}),
           ("all four x2", {k: 2 for k in ["water", "blood", "scat", "drift"]})]
    for name, s in sc:
        r = np.sqrt(sum((s.get(k, 1.0) * E[c]) ** 2 for k, c in COLS.items()))
        j = r.idxmin()
        rows.append({"scenario": name, "min_RSS_mgdl": round(float(r.min()), 1),
                     "wavelength_nm": int(E.wavelength_nm[j]), "SDS": E.SDS[j]})
    return pd.DataFrame(rows), E


def temperature_model():
    J = JENSEN.copy()
    J["dedT"] = (J.d42 - J.d30) * 0.01 / 12
    J["slope"] = np.gradient(J.e37.values, J.nu.values)
    X = np.column_stack([-J.slope, J.e37])
    (s, a), *_ = np.linalg.lstsq(X, J.dedT, rcond=None)
    fit = X @ np.array([s, a])
    r2 = 1 - np.sum((J.dedT - fit) ** 2) / np.sum((J.dedT - J.dedT.mean()) ** 2)
    return s, a, r2


def main():
    T1, E = scaling()
    print(T1.to_string(index=False)); T1.to_csv(RR / "assumption_scaling.csv", index=False)

    m = {k: pd.read_csv(RR / "mean_metrics" / f"Metric_Mean_{k}.csv", index_col="wavelength_nm")
         for k in ["mean_path_derm", "mean_path_epi", "derm_dA_dmu_s", "dA_dCg_total"]}
    wl = m["mean_path_derm"].index.to_numpy()
    inp = pd.read_csv(RR / "inputs_per_wavelength.csv", index_col="wavelength_nm").reindex(wl)
    S, Ld, Le = m["dA_dCg_total"], m["mean_path_derm"], m["mean_path_epi"]
    eq = lambda dA: (dA.abs() / S.abs()) * MG

    s, a, r2 = temperature_model()
    print(f"temperature model: shift {s:.2f} cm-1/degC, amplitude {100*a:+.3f} %/degC, R2 {r2:.3f}")
    d = pd.read_csv(ROOT / "Water_Absorption_Data_Public/water_segelstein1981_400_2000nm.csv", comment="#")
    lam, mu = d.iloc[:, 0].to_numpy(float), d["mu_a_water_mm-1"].to_numpy(float)
    o = np.argsort(lam); lam, mu = lam[o], mu[o]
    dmu_dT = -s * np.gradient(mu, 1e7 / lam) + a * mu
    dmuw = pd.Series(np.interp(wl, lam, dmu_dT), index=wl)
    mua_w = series("Water_Absorption_Data_Public/water_segelstein1981_400_2000nm.csv", "mu_a_water_mm-1", wl)
    mua_mel = pd.Series(1.7e12 * wl ** -3.48 / 10, index=wl)          # melanosomes, mm-1 (Table S1)
    bl = 0.60 * series("Blood_Absorption_Data/Bosschaart_blood_absorption_2014.csv", "mu_a_oxy_mm-1", wl) + \
         0.40 * series("Blood_Absorption_Data/Bosschaart_blood_absorption_2014.csv", "mu_a_deoxy_mm-1", wl)
    dA = {"temperature +1 degC": Ld.mul(W_DERM * dmuw, axis=0) + Le.mul(W_EPI * dmuw, axis=0),
          "melanosome +1 % abs": Le.mul(mua_mel * 0.01, axis=0),
          "contact pressure": Ld.mul((bl - mua_w) * (-0.001), axis=0) +
                              m["derm_dA_dmu_s"].mul(inp["derm_mu_s_mm-1"] * 0.02, axis=0)}
    best = (1090, "SDS_2.9mm"); rows = []
    for k, v in dA.items():
        e = eq(v).stack(); vv = e[e.index.get_level_values(0) >= 1000]
        rows.append({"confounder": k, "at_1090nm_2.9mm_mgdl": round(float(e.loc[best]), 1),
                     "median_1000_1700nm_mgdl": round(float(vv.median()), 1),
                     "min_1000_1700nm_mgdl": round(float(vv.min()), 1)})
    T2 = pd.DataFrame(rows); print(T2.to_string(index=False)); T2.to_csv(RR / "assumption_confounders.csv", index=False)

    wl_, G, Kt = RN.jacobians(str(RR))
    wl_list = list(wl_)
    Tcol = dA["temperature +1 degC"].to_numpy(); Mcol = Le.mul(mua_mel, axis=0).to_numpy()

    def err(idx, C=None, extra=None):
        g = G[idx].ravel(); K = Kt[idx].reshape(-1, Kt.shape[-1])
        if extra is not None:
            K = np.column_stack([K] + [e[idx].ravel() / np.linalg.norm(e[idx].ravel()) for e in extra])
        X = np.column_stack([g, K]); Ci = np.eye(len(g)) if C is None else np.linalg.inv(C)
        try:
            v = np.linalg.inv(X.T @ Ci @ X)[0, 0]
        except np.linalg.LinAlgError:
            return np.inf
        return RN.P["drift_rel"] * np.sqrt(v) * RN.MG if v > 0 else np.inf

    def corr(idx, ring=0.0, adj=0.0, allc=0.0):
        ns = G.shape[1]; n = len(idx) * ns; C = np.eye(n)
        for i in range(n):
            for j in range(n):
                if i != j:
                    wi, wj = i // ns, j // ns
                    C[i, j] = max(allc, ring if wi == wj else 0, adj if abs(wi - wj) == 1 else 0)
        return C

    A4 = [1340, 1420, 1580, 1620]; rows = []
    for lab, ex in [("model confounders", None), ("+ temperature", [Tcol]), ("+ temperature + melanin", [Tcol, Mcol])]:
        ch = [wl_list.index(w) for w in A4]
        rows.append({"confounders": lab, "k": 4, "error_mgdl": round(err(ch, extra=ex), 1), "wavelengths": ",".join(map(str, A4))})
        while len(ch) < 9:
            cand = [j for j in range(len(wl_list)) if j not in ch and all(abs(wl_list[j] - wl_list[c]) >= 30 for c in ch)]
            e, j = min((err(ch + [j], extra=ex), j) for j in cand); ch.append(j)
            rows.append({"confounders": lab, "k": len(ch), "error_mgdl": round(e, 1),
                         "wavelengths": ",".join(str(wl_list[i]) for i in sorted(ch))})
        rows.append({"confounders": lab, "k": f"all {len(wl_list)}", "error_mgdl": round(err(list(range(len(wl_list))), extra=ex), 1), "wavelengths": "all"})
    T3 = pd.DataFrame(rows); print(T3.to_string(index=False)); T3.to_csv(RR / "assumption_nas.csv", index=False)

    ch = [wl_list.index(w) for w in A4]; rows = [{"noise": "independent", "error_mgdl": err(ch)}]
    for r in (0.5, 0.9):
        rows += [{"noise": f"detectors of one wavelength, rho={r}", "error_mgdl": err(ch, corr(ch, ring=r))},
                 {"noise": f"neighbouring wavelengths, rho={r}", "error_mgdl": err(ch, corr(ch, adj=r))},
                 {"noise": f"all channels, rho={r}", "error_mgdl": err(ch, corr(ch, allc=r))}]
    T4 = pd.DataFrame(rows).round(1); print(T4.to_string(index=False)); T4.to_csv(RR / "assumption_correlated_noise.csv", index=False)

    # exhaustive search of all 4- and 5-wavelength sets (>= 30 nm apart), separately for each confounder set
    W = np.array(wl_list); rows = []
    for lab, cols in [("model confounders", []), ("+ temperature", [Tcol]), ("+ temperature + melanin", [Tcol, Mcol])]:
        K = Kt if not cols else np.concatenate([Kt] + [(c / np.linalg.norm(c))[..., None] for c in cols], axis=-1)
        KK = np.einsum("wsi,wsj->wij", K, K); Kg = np.einsum("wsi,ws->wi", K, G); gg = (G ** 2).sum(1)
        for rlab, pool in [("660-1700 nm", list(range(len(W)))), ("760-1700 nm", [i for i, w in enumerate(W) if w >= 760])]:
            pw = W[pool]
            for k in (4, 5):
                combos = (c for c in itertools.combinations(range(len(pool)), k) if np.all(np.diff(pw[list(c)]) >= 30))
                best, n = (np.inf, None), 0
                while True:
                    blk = np.array(list(itertools.islice(combos, 300000)))
                    if not len(blk):
                        break
                    n += len(blk); sets = np.array(pool)[blk]
                    A = KK[sets].sum(1); b = Kg[sets].sum(1); q = gg[sets].sum(1)
                    x = np.linalg.solve(A + 1e-14 * np.eye(A.shape[-1]), b[..., None])[..., 0]
                    nas2 = q - (b * x).sum(1)
                    e = np.where(nas2 / q > 1e-10, RN.P["drift_rel"] / np.sqrt(np.clip(nas2, 1e-300, None)) * RN.MG, np.inf)
                    i = int(np.argmin(e))
                    if e[i] < best[0]:
                        best = (float(e[i]), W[sets[i]].tolist())
                rows.append({"confounders": lab, "range": rlab, "k": k, "exhaustive_best_mgdl": round(best[0], 1),
                             "wavelengths": ",".join(map(str, best[1])), "sets_searched": n})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RR / "assumption_nas_exhaustive.csv", index=False)


if __name__ == "__main__":
    main()
