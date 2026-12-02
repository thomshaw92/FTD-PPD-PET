"""De-identified clinical table (DATA/derived/clinical.csv) and private ID key (DATA/private/id_key.csv)."""
import os

import numpy as np
import openpyxl
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DATA", os.path.join(ROOT, "data"))
XLSX = os.environ["CLINICAL_XLSX"]  # identifiable; never commit
KEY = f"{DATA}/private/id_key.csv"  # pid, source_id, pet_date (YYYYMMDD, picks the scan)

GENES = ("C9orf72", "GRN", "MAPT")
PSYCH_MAP = {
    "Depressive": "Depressive", "Depression": "Depressive",
    "Bipolar": "Bipolar", "BPAD": "Bipolar",
    "Developmental": "Neurodevelopmental",
    "Trauma-related": "Trauma- and stressor-related", "Trauma": "Trauma- and stressor-related",
    "Anxiety": "Anxiety", "Psychotic": "Psychotic", "OCD": "Obsessive-compulsive",
    "Dissociative": "Dissociative", "FND": "Functional neurological", "Functional": "Functional neurological",
    "AUD": "Alcohol use",
}


def read_sheet(path):
    # openpyxl, because pandas.read_excel reads numeric IDs as floats. data_only=True reads the values Excel
    # cached for formula cells (ages, durations), so save the workbook in Excel after any edit.
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))
    hdr, seen = [], {}
    for i, h in enumerate(rows[0]):
        h = h if h is not None else f"col{i}"
        if h in seen:  # the second "Dx" column becomes "Dx.1"
            seen[h] += 1
            h = f"{h}.{seen[h]}"
        else:
            seen[h] = 0
        hdr.append(h)
    df = pd.DataFrame(rows[1:], columns=hdr)
    return df[df["ID"].notna()].reset_index(drop=True)


def num(s):
    return pd.to_numeric(s, errors="coerce")


def gene_of(dx):
    dx = str(dx)
    for g in GENES:
        if f"({g})" in dx or dx.startswith(f"Def bvFTD ({g}"):
            return g
    return None


def assign_pids(source_ids, old_key):
    # pids in an existing key are kept when rows are added, removed or reordered
    old = dict(zip(old_key.source_id, old_key.pid)) if old_key is not None else {}
    nxt, pids = max((int(p[1:]) for p in old.values()), default=0) + 1, []
    for sid in source_ids:
        if sid in old:
            pids.append(old[sid])
        else:
            pids.append(f"P{nxt:03d}")
            nxt += 1
    return pids


df = read_sheet(XLSX)
old_key = pd.read_csv(KEY, dtype=str) if os.path.exists(KEY) else None
sid = df["ID"].astype(str).str.strip()
pet = pd.to_datetime(df["PET_date"], errors="coerce")
out = pd.DataFrame({"pid": assign_pids(sid.tolist(), old_key)})
key = pd.DataFrame({"pid": out["pid"], "source_id": sid, "pet_date": pet.dt.strftime("%Y%m%d")})

grp = df["Dx.1"].astype(str)
out["bvftd"] = (df["Dx_cat"] == "FTD").astype(int)
out["gene"] = [gene_of(d) if g == "bvFTD_genetic" else None for d, g in zip(df["Dx"], grp)]
if (grp.eq("bvFTD_genetic") & out["gene"].isna()).any():
    raise ValueError("Genetic bvFTD row without a recognised gene in Dx")
out["group"] = np.select(
    [grp.eq("PPD"), grp.eq("bvFTD_sporatic"), out["gene"].eq("C9orf72"), out["gene"].notna()],
    ["PPD", "Sporadic bvFTD", "C9orf72 bvFTD", "Other genetic bvFTD"], default="?")
out["certainty"] = np.where(df["Dx"].astype(str).str.startswith("Def"), "definite",
                            np.where(out["bvftd"] == 1, "probable", "na"))
out["pathology"] = df["Dx"].astype(str).str.extract(r"(TDP|FTLD-UNC)")[0]
out["psych_category"] = df["Psych Dx type"].map(PSYCH_MAP)
out["referrer"] = df["Referrer"]
out["referrer_suspected_bvftd"] = num(df["?FTD"])
out["genetic_test"] = df["Genetic testing"].map({1: "positive", 0: "negative", "X": "untested"})
out["amyloid_negative"] = num(df["AD_marker_neg_subgroup"]).fillna(0).astype(int)
out["longitudinal_imaging"] = num(df["Long_imag"]).fillna(0).astype(int)
out["goldman"] = num(df["Goldman score"])
out["sex_male"] = num(df["Sex (1 = male)"])
out["education_years"] = num(df["Education years"])
out["age_scan"] = num(df["Age_scan"])
out["age_onset"] = num(df["Age_onset"])
out["sx_duration_scan"] = out["age_scan"] - out["age_onset"]
out["ace3"] = num(df["ACE_total"])
out["mmse"] = num(df["MMSE"])
out["cog_to_pet_days"] = (pd.to_datetime(df["Cog_date"], errors="coerce") - pet).dt.days
out["scan_year"] = pet.dt.year
out["ibq_behaviour_count"] = num(df["Rasc_AE_count"])
out["report_available"] = df["FTD Dx"].notna().astype(int)
out["report_concludes_ftd"] = num(df["FTD Dx"])
out["report_focal_ft_hypo"] = num(df["Focal FT hypo"])
out["report_software"] = df["Software"].replace({"Cortex ID": "CortexID", "Neurostat": "NeuroStat",
                                                 "No report": np.nan})
man = df["manufacturer"].astype(str).str.upper()
out["manufacturer"] = pd.Series(np.select([man.str.contains("SIEMENS"), man.str.startswith("GE")],
                                          ["Siemens", "GE"], default="")).replace("", np.nan)
for src, dst in [("model", "scanner_model"), ("recon", "recon"), ("voxel_mm_final", "voxel_mm"),
                 ("slice_mm", "slice_mm"), ("filter_fwhm_mm", "filter_fwhm_mm"), ("dose_mbq", "dose_mbq"),
                 ("uptake_min", "uptake_min"), ("BSL (mmol/L.)", "bsl_mmol")]:
    out[dst] = df[src]
out["registration_review_flag"] = df["review"].notna().astype(int)

if old_key is not None:
    gone = sorted(set(old_key.source_id) - set(key.source_id))
    if gone:
        print(f"{len(gone)} patient(s) no longer in the spreadsheet: "
              f"{', '.join(old_key.set_index('source_id').pid[g] for g in gone)} (their files are ignored)")
os.makedirs(f"{DATA}/derived", exist_ok=True)
os.makedirs(f"{DATA}/private", exist_ok=True)
out.to_csv(f"{DATA}/derived/clinical.csv", index=False)
key.to_csv(KEY, index=False)
print(out["group"].value_counts().to_string())
