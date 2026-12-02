"""Repeat scans of selected patients read at the study cut points: followup_scans.csv."""
import json
import os
import sys
from datetime import datetime
from glob import glob

import pandas as pd

from common import DATA, DERIVED, INTERNAL_KEYS, LABELS, OUT, ROOT, ratios
from regions import load, masks, regional

sys.path.insert(0, os.path.join(ROOT, "preprocessing"))
from convert import convert_series, scan_folder
from register import register

RAW = os.environ["DICOM_DIR"]
# columns: source_id, folder (under DICOM_DIR), kind (e.g. "follow-up"), study_date (YYYYMMDD, optional)
fu = pd.read_csv(f"{DATA}/private/followup.csv", dtype=str)
key = pd.read_csv(f"{DATA}/private/id_key.csv", dtype=str)
key["sid"] = key.source_id.str.lstrip("0")
work = f"{DATA}/followup"
os.makedirs(work, exist_ok=True)
rows = []
for _, r in fu.iterrows():
    k = key[key.sid == str(r.source_id).lstrip("0")]
    if k.empty:
        print(f"{r.source_id}: not in id_key.csv - skipped")
        continue
    pid, base_date = k.pid.iloc[0], k.pet_date.iloc[0]
    series = [x for x in scan_folder(f"{RAW}/{r.folder}") if x["is_ac"] and x["tracer"] != "other"]
    want = str(r.get("study_date", "") or "").replace("-", "").replace("/", "")
    if want and want != "nan":
        series = [x for x in series if str(x["study_date"]) == want]
    if not series:
        print(f"{r.folder}: no attenuation-corrected FDG series - skipped")
        continue
    # prefer the standard reconstruction to HD, then the most slices
    series.sort(key=lambda x: ("HD" in x["series_desc"].upper(), -int(x.get("n_slices", 0) or 0)))
    s = series[0]
    label = f"{pid}_{r.kind.replace(' ', '-')}_{s['study_date']}"
    sub = f"{work}/{label}"
    os.makedirs(sub, exist_ok=True)
    if not os.path.exists(f"{sub}/pet_in_mni.nii.gz"):
        convert_series(s["series_uid"], f"{RAW}/{r.folder}", f"{sub}/native.nii.gz")
        register(f"{sub}/native.nii.gz", f"{sub}/pet_in_mni.nii.gz", f"{sub}/qc.png")
    d0, d1 = datetime.strptime(base_date, "%Y%m%d"), datetime.strptime(str(s["study_date"]), "%Y%m%d")
    years = (d1 - d0).days / 365.25
    rows.append(dict(label=label, pid=pid, kind=r.kind, series=s["series_desc"], interval_years=round(years, 2)))
    print(f"{r.folder}: {s['series_desc']} on {d1:%d/%m/%Y} ({years:+.2f} y from the analysed scan)")
if not rows:
    sys.exit()

imgs = {os.path.basename(os.path.dirname(f)): load(f) for f in sorted(glob(f"{work}/*/pet_in_mni.nii.gz"))}
reg = regional(imgs, *masks())
reg.to_csv(f"{DERIVED}/regional_followup.csv", index=False)
fu_m = ratios(reg).set_index("pid")
base = pd.read_csv(f"{DERIVED}/metrics_patients.csv").set_index("pid")
clin = pd.read_csv(f"{DERIVED}/clinical.csv").set_index("pid")
cuts = json.load(open(f"{OUT}/cut_points.json"))
out = []
for r in rows:
    bv = clin.loc[r["pid"], "group"] != "PPD"
    for k in INTERNAL_KEYS:
        c = cuts[LABELS[k]]
        b, f = base.loc[r["pid"], k], fu_m.loc[r["label"], k]
        first, second = ("bvFTD" if v < c else "PPD" for v in (b, f))
        out.append(dict(pid=r["pid"], group=clin.loc[r["pid"], "group"], scan=r["kind"],
                        interval_years=r["interval_years"], metric=LABELS[k], cut=round(c, 3), first=round(b, 3),
                        second=round(f, 3), change=round(f - b, 3), first_call=first, second_call=second,
                        second_correct=(second == "bvFTD") == bv))
res = pd.DataFrame(out)
res.to_csv(f"{OUT}/followup_scans.csv", index=False)
for (pid, scan), g in res.groupby(["pid", "scan"], sort=False):
    print(f"\n{pid} ({g.group.iloc[0]}), {scan} scan {g.interval_years.iloc[0]:+.2f} y from the analysed scan: "
          f"correct on {int(g.second_correct.sum())}/{len(INTERNAL_KEYS)} internal ratios")
    print(g[["metric", "cut", "first", "second", "change", "first_call", "second_call"]].to_string(index=False))
