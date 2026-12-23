"""Step 22 - download VitalDB PLETH windows for the timing robustness analyses.

Same selection and processing as step 01 for the +/-8-min window (stored as `ppg`, identical
to step 01), plus a wider +/-16-min window around each glucose time (stored as `wide`, 100 Hz,
NaN where the recording does not cover it). The wide window is used only for the window-length
and timestamp-offset analyses (step 23).

Run:  python 22_download_wide.py [--workers 8] [--limit N]
Out:  DATA_DIR/vitaldb_wide/<caseid>.npz, DATA_DIR/download_wide_log.jsonl
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from scipy.signal import decimate

import config as C
from importlib import import_module

dl = import_module("01_download_vitaldb")

WIDE_DIR = C.DATA_DIR / "vitaldb_wide"
WIDE_HALF_S = 16 * 60


def process_case(caseid, case_row, glu_rows):
    import vitaldb
    out_f = WIDE_DIR / f"{caseid}.npz"
    sig = vitaldb.load_case(int(caseid), [C.PPG_TRACK], 1.0 / C.FS_RAW)
    if sig is None or len(sig) == 0:
        return "no_track"
    sig = sig[:, 0].astype(np.float64)
    casestart = float(case_row.get("casestart", 0) or 0)
    hw = C.HALF_WINDOW_S * C.FS_RAW
    hww = WIDE_HALF_S * C.FS_RAW
    dec = C.FS_RAW // C.FS
    wins, wides, meta = [], [], []
    for _, r in glu_rows.iterrows():
        center = int(round((casestart + float(r["dt"])) * C.FS_RAW))
        a, b = center - hw, center + hw
        if a < 0 or b > len(sig):
            continue                      # step 01 rule
        w = sig[a:b]
        nan_frac = float(np.isnan(w).mean())
        if nan_frac > 0.5:
            continue                      # step 01 rule
        w100 = decimate(dl.ffill_nan(w), dec, ftype="fir", zero_phase=True)
        # wide window: decimate the covered part, NaN outside the recording
        wa, wb = max(center - hww, 0), min(center + hww, len(sig))
        seg = sig[wa:wb]
        covered = ~np.isnan(seg)
        seg100 = decimate(dl.ffill_nan(seg), dec, ftype="fir", zero_phase=True).astype(np.float32)
        cov100 = covered[::dec][: len(seg100)]
        seg100[~cov100] = np.nan
        wide = np.full(2 * WIDE_HALF_S * C.FS, np.nan, np.float32)
        off = (wa - (center - hww)) // dec
        wide[off: off + len(seg100)] = seg100[: len(wide) - off]
        wins.append(w100.astype(np.float32))
        wides.append(wide)
        meta.append((float(r["dt"]), float(r["result"]), nan_frac))
    if not wins:
        np.savez_compressed(out_f, ppg=np.zeros((0, 2 * C.HALF_WINDOW_S * C.FS), np.float32),
                            wide=np.zeros((0, 2 * WIDE_HALF_S * C.FS), np.float32),
                            dt=np.zeros(0), glucose=np.zeros(0), nan_frac=np.zeros(0))
        return "no_windows"
    m = np.array(meta)
    np.savez_compressed(out_f, ppg=np.stack(wins), wide=np.stack(wides),
                        dt=m[:, 0], glucose=m[:, 1], nan_frac=m[:, 2])
    return f"ok:{len(wins)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    WIDE_DIR.mkdir(parents=True, exist_ok=True)
    cases, glu = dl.get_tables()
    case_ids = sorted(glu["caseid"].unique())
    if args.limit:
        case_ids = case_ids[: args.limit]
    todo = [c for c in case_ids if not (WIDE_DIR / f"{c}.npz").exists()]
    print(f"{len(case_ids)} cases with glucose labs; {len(todo)} still to download", flush=True)
    cases_idx = cases.set_index("caseid")
    log_f = C.DATA_DIR / "download_wide_log.jsonl"

    def job(cid):
        err = "error"
        for attempt in range(3):
            try:
                return cid, process_case(cid, cases_idx.loc[cid], glu[glu["caseid"] == cid])
            except Exception as e:
                err = f"error:{type(e).__name__}:{e}"
                time.sleep(3 * (attempt + 1))
        return cid, err

    t0, done = time.time(), 0
    with ThreadPoolExecutor(args.workers) as ex, open(log_f, "a") as log:
        futs = [ex.submit(job, c) for c in todo]
        for f in as_completed(futs):
            cid, status = f.result()
            log.write(json.dumps({"caseid": int(cid), "status": status}) + "\n")
            log.flush()
            done += 1
            if done % 100 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"[{done}/{len(todo)}] {el/60:.1f} min, ~{el/done*(len(todo)-done)/60:.0f} min left",
                      flush=True)
    print("done:", WIDE_DIR)


if __name__ == "__main__":
    main()
