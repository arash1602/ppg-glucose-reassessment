"""Step 27 - cohort description and comparison of included and excluded patients and readings.

Reading flow: all intra-operative glucose labs -> value 20-600 mg/dL -> case has a PLETH waveform ->
complete +/-8-min window with at most 50 % missing samples -> at least 10 accepted beats (readings.csv).
Patients are compared on their first operation with a glucose lab (included = at least one reading in
readings.csv); readings are compared on their glucose value. Standardized mean differences (SMD) are
given for every variable (for categories: per level).

  python 27_cohort.py
Out: results/reviewer_cohort_flow.csv, results/reviewer_cohort_patients.csv,
     results/reviewer_cohort_readings.csv, results/reviewer_cohort_surgery.csv
"""
import numpy as np
import pandas as pd

import config as C

WIDE_DIR = C.DATA_DIR / "vitaldb_wide"


def smd_num(a, b):
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else np.nan


def smd_bin(a, b):
    p1, p2 = a.mean(), b.mean()
    s = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return float((p1 - p2) / s) if s > 0 else np.nan


def stored_readings():
    """(caseid, dt) of every reading with a complete window (all readings processed by step 02)"""
    import io
    rows = []
    for f in sorted((C.PROC_DIR / "cases").glob("*.npz")):
        z = np.load(io.BytesIO(f.read_bytes()))          # whole-file read: faster than member seeks
        r = pd.read_json(io.StringIO(str(z["rows"])))
        rows += [(int(f.stem), float(dt)) for dt in r.get("dt", [])]
    return pd.DataFrame(rows, columns=["caseid", "dt"])


def main():
    cases = pd.read_csv(C.DATA_DIR / "cases.csv")
    labs = pd.read_csv(C.DATA_DIR / "labs.csv")
    trks = pd.read_csv(C.DATA_DIR / "trks.csv") if (C.DATA_DIR / "trks.csv").exists() else \
        pd.read_csv("https://api.vitaldb.net/trks")
    R = pd.read_csv(C.PROC_DIR / "readings.csv")
    G = labs[labs["name"].str.lower() == "gluc"].copy().rename(columns={"result": "glucose"})
    G = G.merge(cases[["caseid", "subjectid"]], on="caseid", how="left")
    G["in_range"] = G.glucose.between(C.GLU_MIN, C.GLU_MAX)
    pleth = set(trks.loc[trks.tname == C.PPG_TRACK, "caseid"])
    def keyed(df):   # one-to-one key: case, time (ms) and the order among labs at the same time
        df = df.copy(); df["t_ms"] = (df["dt"] * 1000).round().astype("int64")
        df["dup"] = df.groupby(["caseid", "t_ms"]).cumcount()
        return df
    G = keyed(G)
    W = stored_readings()
    log = C.DATA_DIR / "download_log.jsonl"          # step 01 log: cases without stored windows there
    if log.exists():
        st = pd.read_json(log, lines=True)
        W = W[W.caseid.isin(st.loc[st.status.astype(str).str.startswith("ok"), "caseid"])]
    W = keyed(W)[["caseid", "t_ms", "dup"]].assign(window_ok=True)
    G = G.merge(W, on=["caseid", "t_ms", "dup"], how="left"); G["window_ok"] = G["window_ok"].fillna(False).astype(bool)
    Rk = keyed(R[["caseid", "dt"]])[["caseid", "t_ms", "dup"]].assign(included=True)
    G = G.merge(Rk, on=["caseid", "t_ms", "dup"], how="left"); G["included"] = G["included"].fillna(False).astype(bool)
    G["has_pleth"] = G.caseid.isin(pleth) | G.window_ok   # a stored window proves the waveform exists
    print("duplicate (case, time) glucose labs:", int((G.dup > 0).sum()))
    G["stage"] = np.select([~G.in_range, ~G.has_pleth, ~G.window_ok, ~G.included],
                           ["value outside 20-600 mg/dL", "no PLETH waveform in the case",
                            "incomplete or >50% missing +/-8-min window", "fewer than 10 accepted beats"],
                           "included")

    # ---- flow
    flow, cur = [], G
    flow.append({"step": "intra-operative glucose labs", "readings": len(cur), "cases": cur.caseid.nunique(),
                 "patients": cur.subjectid.nunique()})
    for cond, name in [("in_range", "value 20-600 mg/dL"), ("has_pleth", "case has PLETH waveform"),
                       ("window_ok", "complete +/-8-min window"), ("included", ">= 10 accepted beats (cohort)")]:
        cur = cur[cur[cond]]
        flow.append({"step": name, "readings": len(cur), "cases": cur.caseid.nunique(), "patients": cur.subjectid.nunique()})
    F = pd.DataFrame(flow)
    print(F.to_string(index=False))
    F.to_csv(C.RESULTS_DIR / "reviewer_cohort_flow.csv", index=False)
    assert flow[-1]["readings"] == len(R), (flow[-1]["readings"], len(R))

    # ---- readings: glucose distribution by stage
    def gdesc(x):
        return {"n": len(x), "mean": round(x.mean(), 1), "sd": round(x.std(), 1), "median": round(x.median(), 1),
                "q1": round(x.quantile(.25), 1), "q3": round(x.quantile(.75), 1), "min": x.min(), "max": x.max(),
                "below70_pct": round((x < 70).mean() * 100, 2), "above180_pct": round((x > 180).mean() * 100, 2)}
    inr = G[G.in_range]
    rows = [{"group": "included readings", **gdesc(inr[inr.included].glucose)},
            {"group": "excluded readings (value in range)", **gdesc(inr[~inr.included].glucose)}]
    for st, g in inr[~inr.included].groupby("stage"):
        rows.append({"group": f"  excluded: {st}", **gdesc(g.glucose)})
    rows.append({"group": "SMD included vs excluded", "mean": round(smd_num(inr[inr.included].glucose, inr[~inr.included].glucose), 3)})
    RD = pd.DataFrame(rows)
    print(RD.to_string(index=False))
    RD.to_csv(C.RESULTS_DIR / "reviewer_cohort_readings.csv", index=False)

    # ---- patients: first operation with a glucose lab
    inc_subj = set(R.subjectid)
    first = G.sort_values(["subjectid", "caseid"]).groupby("subjectid").head(1)[["subjectid", "caseid"]]
    # included patients: describe the first operation that contributed a reading
    first_inc = R.sort_values(["subjectid", "caseid"]).groupby("subjectid").head(1)[["subjectid", "caseid"]]
    first = pd.concat([first_inc, first[~first.subjectid.isin(inc_subj)]])
    Pp = first.merge(cases, on=["caseid", "subjectid"], how="left")
    Pp["included"] = Pp.subjectid.isin(inc_subj)
    Pp["female"] = (Pp.sex == "F").astype(float)
    Pp["duration_h"] = (Pp.caseend - Pp.casestart) / 3600
    Pp["emop"] = Pp.emop.astype(float)
    nlab = G[G.in_range].groupby("subjectid").size().rename("glucose_labs_per_patient")
    Pp = Pp.merge(nlab, left_on="subjectid", right_index=True, how="left")
    a, b = Pp[Pp.included], Pp[~Pp.included]
    rows = [{"variable": "patients", "included": len(a), "excluded": len(b), "smd": None}]
    for v, lab in [("age", "age, years"), ("bmi", "BMI, kg/m2"), ("duration_h", "operation duration, h"),
                   ("preop_gluc", "pre-operative glucose, mg/dL"), ("glucose_labs_per_patient", "glucose labs per patient")]:
        rows.append({"variable": lab + ", mean (SD)", "included": f"{a[v].mean():.1f} ({a[v].std():.1f})",
                     "excluded": f"{b[v].mean():.1f} ({b[v].std():.1f})", "smd": round(smd_num(a[v], b[v]), 3)})
    for v, lab in [("female", "female"), ("preop_dm", "diabetes"), ("preop_htn", "hypertension"), ("emop", "emergency operation")]:
        rows.append({"variable": lab + ", %", "included": round(a[v].mean() * 100, 1), "excluded": round(b[v].mean() * 100, 1),
                     "smd": round(smd_bin(a[v].astype(float), b[v].astype(float)), 3)})
    for v in ["asa", "department", "ane_type", "approach"]:
        for lev in Pp[v].dropna().astype(str).value_counts().index[:8]:
            ia, ib = (a[v].astype(str) == lev).astype(float), (b[v].astype(str) == lev).astype(float)
            rows.append({"variable": f"{v} = {lev}, %", "included": round(ia.mean() * 100, 1),
                         "excluded": round(ib.mean() * 100, 1), "smd": round(smd_bin(ia, ib), 3)})
    PT = pd.DataFrame(rows)
    print(PT.to_string(index=False))
    PT.to_csv(C.RESULTS_DIR / "reviewer_cohort_patients.csv", index=False)

    # ---- surgical categories of the included readings' operations
    Rc = R[["rid", "caseid"]].merge(cases[["caseid", "department", "optype", "approach", "emop", "ane_type"]], on="caseid")
    Rp = R.drop_duplicates("subjectid")
    sc = (Rc.drop_duplicates("caseid").optype.value_counts().rename("operations").to_frame()
          .join(Rc.optype.value_counts().rename("readings")))
    sc["operations_pct"] = (sc.operations / sc.operations.sum() * 100).round(1)
    sc.to_csv(C.RESULTS_DIR / "reviewer_cohort_surgery.csv")
    print(sc.to_string())
    print(f"included: {len(Rp)} patients; readings per patient median {R.groupby('subjectid').size().median():.0f} "
          f"(IQR {R.groupby('subjectid').size().quantile(.25):.0f}-{R.groupby('subjectid').size().quantile(.75):.0f})")


if __name__ == "__main__":
    main()
