"""Scan manifests (DATA/derived) and the chosen scans as NIfTI (DATA/nifti/patients, DATA/nifti/controls)."""
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom

# vendor UIDs that break the DICOM character rules
warnings.filterwarnings("ignore", category=UserWarning, module="pydicom")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DATA", os.path.join(ROOT, "data"))
DERIVED, PRIVATE = f"{DATA}/derived", f"{DATA}/private"
DCM2NIIX = shutil.which("dcm2niix")

NAC_MARKERS = ("NAC", "NOAC", "NO AC", "NON AC", "UNCORR")  # series description of a non-attenuation-corrected scan
FDG_WORDS = ("FDG", "FLUORODEOXYGLUCOSE", "DEOXYGLUCOSE", "DEOXY-GLUCOSE")
OTHER_TRACERS = ("AMYLOID", "FLORBETABEN", "NEURACEQ", "FLUTEMETAMOL", "VIZAMYL", "FLORBETAPIR", "AMYVID",
                 "NAV4694", "FLUTAFURANOL", "PIB", "PITTSBURGH", "FLORTAUCIPIR", "TAUVID", "MK6240", "MK-6240",
                 "PI2620", "PI-2620", "PSMA", "DOTATATE", "FDOPA", "DOPA", "CHOLINE", "FET", "FLT", "FES")
PRIVATE_COLS = ["dicom_dir", "folder_name", "series_root", "study_date"]  # kept out of DATA/derived


def g(ds, name, default=None):
    v = getattr(ds, name, default)
    return default if v is None else v


def series_metadata(ds, n_files):
    rp = None
    try:
        rp = ds.RadiopharmaceuticalInformationSequence[0]
    except Exception:
        pass
    px = g(ds, "PixelSpacing", [None, None])
    weight = g(ds, "PatientWeight")
    dose = float(g(rp, "RadionuclideTotalDose")) / 1e6 if rp is not None and g(rp, "RadionuclideTotalDose") else None
    return dict(
        series_uid=str(g(ds, "SeriesInstanceUID")), series_desc=str(g(ds, "SeriesDescription", "")),
        n_slices=n_files, manufacturer=str(g(ds, "Manufacturer", "")),
        model=str(g(ds, "ManufacturerModelName", "")), software=str(g(ds, "SoftwareVersions", "")),
        recon=str(g(ds, "ReconstructionMethod", "")), corrected=str(g(ds, "CorrectedImage", "")),
        attenuation_method=str(g(ds, "AttenuationCorrectionMethod", "")),
        voxel_mm=float(px[0]) if px[0] else None, slice_mm=float(g(ds, "SliceThickness", 0) or 0) or None,
        matrix=f"{g(ds, 'Rows')}x{g(ds, 'Columns')}", radiopharm=str(g(rp, "Radiopharmaceutical", "")) if rp else "",
        dose_mbq=dose, weight_kg=float(weight) if weight else None,
        frame_dur_s=float(g(ds, "ActualFrameDuration", 0) or 0) / 1000 or None,
        study_date=str(g(ds, "StudyDate", "")), study_year=str(g(ds, "StudyDate", ""))[:4],
    )


def tracer_class(radiopharm, desc):
    r, d = radiopharm.upper(), desc.upper()
    if any(w in r for w in FDG_WORDS):
        return "fdg"
    if any(w in r or w in d for w in OTHER_TRACERS):
        return "other"
    return "fdg" if any(w in d for w in FDG_WORDS) else "unknown"


def scan_folder(folder):
    by_series = defaultdict(list)
    for f in Path(folder).rglob("*"):
        if not f.is_file():
            continue
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
        except Exception:
            continue
        if str(g(ds, "Modality", "")) != "PT" or not hasattr(ds, "SeriesInstanceUID"):
            continue
        by_series[ds.SeriesInstanceUID].append((f, ds))
    rows = []
    for items in by_series.values():
        meta = series_metadata(items[0][1], len(items))
        desc = meta["series_desc"].upper()
        meta["is_ac"] = "ATTN" in meta["corrected"].upper() and not any(m in desc for m in NAC_MARKERS)
        meta["tracer"] = tracer_class(meta["radiopharm"], meta["series_desc"])
        meta["dicom_dir"] = str(items[0][0].parent)
        rows.append(meta)
    return rows


def stack_series(files):  # for series that dcm2niix rejects
    seen_sop, slices = set(), {}
    for f in files:
        ds = pydicom.dcmread(str(f), force=True)
        sop = str(getattr(ds, "SOPInstanceUID", f))
        if sop in seen_sop or not hasattr(ds, "PixelData"):
            continue
        seen_sop.add(sop)
        key = tuple(np.round(np.array(ds.ImagePositionPatient, float), 3))
        if key in slices:
            continue
        slices[key] = ds
    if len(slices) < 3:
        raise ValueError("fewer than 3 usable slices")
    ds0 = next(iter(slices.values()))
    iop = np.array(ds0.ImageOrientationPatient, float)
    r, c = iop[:3], iop[3:]
    n = np.cross(r, c)
    items = sorted(slices.values(), key=lambda d: float(np.dot(n, np.array(d.ImagePositionPatient, float))))
    pos = np.array([np.dot(n, np.array(d.ImagePositionPatient, float)) for d in items])
    dz = float(np.median(np.diff(pos)))
    vols = [d.pixel_array.astype(np.float64) * float(getattr(d, "RescaleSlope", 1) or 1)
            + float(getattr(d, "RescaleIntercept", 0) or 0) for d in items]
    filled, out = 0, [vols[0]]
    for k in range(1, len(vols)):
        gap = int(round((pos[k] - pos[k - 1]) / dz))
        if gap == 2:  # one missing slice: mean of its neighbours
            out.append(0.5 * (vols[k - 1] + vols[k]))
            filled += 1
        elif gap > 2:
            raise ValueError(f"{gap - 1} consecutive slices missing; not interpolating")
        out.append(vols[k])
    arr = np.transpose(np.stack(out, axis=-1), (1, 0, 2))  # (rows, cols, slices) -> (i=cols, j=rows, k)
    dy, dx = (float(v) for v in ds0.PixelSpacing)  # row spacing, column spacing
    aff = np.eye(4)
    aff[:3, 0], aff[:3, 1], aff[:3, 2], aff[:3, 3] = r * dx, c * dy, n * dz, np.array(items[0].ImagePositionPatient, float)
    aff = np.diag([-1, -1, 1, 1]) @ aff  # DICOM LPS -> NIfTI RAS
    note = (f"pydicom fallback: {len(files)} files, {len(items)} unique slices"
            + (f", {filled} missing slice(s) interpolated" if filled else ""))
    return nib.Nifti1Image(arr.astype(np.float32), aff), note


def convert_series(series_uid, root, target):
    with tempfile.TemporaryDirectory() as tmp:
        # copy only this series, once per SOPInstanceUID, so dcm2niix sees a single series
        n, sops = 0, set()
        for i, f in enumerate(p for p in Path(root).rglob("*") if p.is_file()):
            try:
                ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
                sop = str(getattr(ds, "SOPInstanceUID", f))
                if str(getattr(ds, "SeriesInstanceUID", "")) == series_uid and sop not in sops:
                    sops.add(sop)
                    shutil.copy(f, f"{tmp}/{i:06d}.dcm")
                    n += 1
            except Exception:
                pass
        res = subprocess.run([DCM2NIIX, "-z", "y", "-b", "n", "-f", "pet", "-o", tmp, tmp],
                             capture_output=True, text=True)
        outs = sorted(Path(tmp).glob("pet*.nii.gz"), key=lambda q: q.stat().st_size, reverse=True)
        if res.returncode == 0 and outs:
            shutil.move(str(outs[0]), target)
            return None
        try:
            img, note = stack_series(sorted(Path(tmp).glob("*.dcm")))
            nib.save(img, str(target))
            return note
        except Exception as exc:
            msg = (res.stdout + res.stderr).strip().splitlines()[-2:]
            raise RuntimeError(f"{n} files; dcm2niix: {' | '.join(m[:200] for m in msg)}; fallback: {exc}")


def manifest():
    key = pd.read_csv(f"{PRIVATE}/id_key.csv", dtype=str)
    dates = dict(zip(key.source_id, key.pet_date.fillna("")))
    folders = sorted(p for p in Path(os.environ["DICOM_DIR"]).iterdir() if p.is_dir())
    rows = []
    for src, pid in dict(zip(key.source_id, key.pid)).items():
        # patient folders are named by source ID, optionally followed by " ", "_" or "("; leading zeros ignored
        sid, want = src.lstrip("0") or src, dates[src]
        hits = [f for f in folders if (f.name.lstrip("0") or f.name) == sid
                or any((f.name.lstrip("0") or f.name).startswith(sid + c) for c in " _(")]
        if not hits:
            print(f"WARNING {pid}: no scan folder found")
            rows.append(dict(pid=pid, note="no folder found", use=0))
            continue
        by_uid = {}
        for f in hits:
            for s in scan_folder(f):
                s["folder_name"] = f.name
                s["series_root"] = str(f)
                # the same series in two folders: keep the more complete copy
                if s["series_uid"] not in by_uid or s["n_slices"] > by_uid[s["series_uid"]]["n_slices"]:
                    by_uid[s["series_uid"]] = s
        series = list(by_uid.values())
        # attenuation-corrected FDG from the spreadsheet PET date, else the nearest date
        ac = [x for x in series if x["is_ac"] and x["tracer"] != "other"]
        skipped = sorted({x["radiopharm"] or x["series_desc"] for x in series
                          if x["is_ac"] and x["tracer"] == "other"})
        if skipped:
            print(f"NOTE {pid}: non-FDG series ignored ({'; '.join(skipped)})")
        chosen, note = None, ""
        if ac:
            pool = [x for x in ac if x["study_date"] == want] if want else ac
            if not pool:
                gap = lambda x: abs((pd.to_datetime(x["study_date"], errors="coerce")
                                     - pd.to_datetime(want)).days) if x["study_date"] else 1e9
                best = min(gap(x) for x in ac)
                pool = [x for x in ac if gap(x) == best]
                note = f"no scan on spreadsheet PET date; nearest is {best:.0f} days away"
            pick = max(pool, key=lambda x: x["n_slices"])
            chosen = pick["series_uid"]
            if pick["tracer"] == "unknown":
                print(f"WARNING {pid}: tracer not recorded in DICOM for the chosen series; check it is FDG")
        else:
            note = "no attenuation-corrected FDG-PET series" + (" (only non-FDG tracer found)" if skipped else "")
        if note:
            print(f"WARNING {pid}: {note}")
        rows += [dict(pid=pid, **x, use=int(x["series_uid"] == chosen), note=note) for x in series]
    man = pd.DataFrame(rows)
    man.to_csv(f"{PRIVATE}/series_manifest_patients_paths.csv", index=False)
    man.drop(columns=[c for c in PRIVATE_COLS if c in man]).to_csv(
        f"{DERIVED}/series_manifest_patients.csv", index=False)
    print(f"wrote {DERIVED}/series_manifest_patients.csv: {int(man.use.sum())} series chosen "
          f"for {man.pid.nunique()} patients")

    # controls: NIfTI files under NIFD_DIR whose path contains the control ID
    ctl = pd.read_csv(f"{DATA}/controls.csv", dtype={"control_id": str, "subject": str})
    ctl = ctl.rename(columns={"subject": "control_id", "scan_date": "fdg_date"})
    ctl["control_id"] = ctl.control_id.str.strip()
    files = [p for p in Path(os.environ["NIFD_DIR"]).expanduser().rglob("*") if p.is_file()
             and p.name.endswith((".nii", ".nii.gz")) and not p.name.startswith("_")
             and p.name != "pet_in_mni.nii.gz"]  # already in template space
    rows = []
    for _, c in ctl.iterrows():
        hits = [p for p in files if c.control_id in str(p)]
        date = str(c.get("fdg_date", ""))
        for p in hits:
            try:
                shape = nib.load(str(p)).shape
            except Exception:
                shape = None
            rows.append(dict(control_id=c.control_id, path=str(p), size_mb=p.stat().st_size / 1e6,
                             shape="x".join(map(str, shape)) if shape else "unreadable",
                             date_in_path=int(bool(date) and (date in str(p) or date.replace("-", "") in str(p))),
                             use=0))
        if not hits:
            print(f"WARNING {c.control_id}: no NIfTI found")
            rows.append(dict(control_id=c.control_id, path="", size_mb=0, shape="", date_in_path=0, use=0))
    man = pd.DataFrame(rows)
    ok = man[(man.path != "") & (man["shape"] != "unreadable")]
    # prefer a file with the FDG date (YYYY-MM-DD or YYYYMMDD) in its path, then the largest
    best = ok.sort_values(["date_in_path", "size_mb"], ascending=False) \
             .groupby("control_id").head(1).index
    man.loc[best, "use"] = 1
    man.to_csv(f"{DERIVED}/control_nifti_manifest.csv", index=False)
    print(f"wrote {DERIVED}/control_nifti_manifest.csv: {int(man.use.sum())} of {len(ctl)} controls matched; "
          f"{(ok.groupby('control_id').size() > 1).sum()} had several candidate files")


def convert():
    man = pd.read_csv(f"{PRIVATE}/series_manifest_patients_paths.csv")
    man["use"] = pd.read_csv(f"{DERIVED}/series_manifest_patients.csv")["use"].values  # honour manual edits
    out_dir = f"{DATA}/nifti/patients"
    os.makedirs(out_dir, exist_ok=True)
    if DCM2NIIX is None:
        raise SystemExit("dcm2niix not found: pip install dcm2niix (or conda install -c conda-forge dcm2niix)")
    chosen = man[man.use == 1]
    dup = chosen.pid.duplicated()
    if dup.any():
        raise SystemExit(f"more than one series marked use=1 for: {sorted(chosen.pid[dup])}")
    failed, repaired = [], {}
    log_path = f"{DERIVED}/converted_series_patients.csv"
    done_uid = dict(pd.read_csv(log_path, dtype=str).values) if os.path.exists(log_path) else {}
    for _, r in chosen.iterrows():
        target = f"{out_dir}/{r.pid}.nii.gz"
        if os.path.exists(target):
            if done_uid.get(r.pid, r.series_uid) == r.series_uid:
                done_uid.setdefault(r.pid, r.series_uid)
                continue
            print(f"{r.pid}: chosen scan has changed - re-converting and re-registering")
            os.remove(target)
            Path(f"{DATA}/warped/patients/{r.pid}.nii.gz").unlink(missing_ok=True)
        try:
            note = convert_series(r.series_uid, r.series_root, target)
        except RuntimeError as exc:
            print(f"FAILED {r.pid}: {exc}")
            failed.append(r.pid)
            continue
        if note:
            repaired[r.pid] = note
        print(f"{r.pid}: " + (f"dcm2niix failed; {note}" if note else "converted"))
        done_uid[r.pid] = r.series_uid
        pd.Series(done_uid, name="series_uid").rename_axis("pid").to_csv(log_path)
    if repaired:
        pd.Series(repaired, name="conversion_note").rename_axis("pid").to_csv(f"{DERIVED}/conversion_repairs.csv")
        print(f"\n{len(repaired)} scan(s) converted by the fallback; see {DERIVED}/conversion_repairs.csv")
    if failed:
        print(f"\n{len(failed)} scan(s) failed to convert: {', '.join(failed)}")
    chosen.drop(columns=[c for c in PRIVATE_COLS if c in man]).to_csv(
        f"{DERIVED}/scan_metadata_patients.csv", index=False)

    man = pd.read_csv(f"{DERIVED}/control_nifti_manifest.csv")
    out_dir = f"{DATA}/nifti/controls"
    os.makedirs(out_dir, exist_ok=True)
    for _, r in man[man.use == 1].iterrows():
        if str(r.path).endswith(".nii.gz"):
            shutil.copy(r.path, f"{out_dir}/{r.control_id}.nii.gz")
        else:
            nib.save(nib.load(r.path), f"{out_dir}/{r.control_id}.nii.gz")
    print(f"{int(man.use.sum())} control scans in {out_dir}")


if __name__ == "__main__":
    {"manifest": manifest, "convert": convert}[sys.argv[1]]()
