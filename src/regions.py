"""Regional means, reference values and histogram-normalisation factors: DATA/derived/regional_<cohort>.csv.

Histogram normalisation uses a reference image built from the matched controls, so `regions.py patients` needs
the warped control scans (DATA/warped/controls) to exist.
"""
import os
import sys
from glob import glob

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy import ndimage

from common import (BRAIN_MASK, CEREBELLUM_PREFIXES, DATA, DERIVED, FT_REGIONS, HN_ITERATIONS, MIN_PARCEL_VOXELS, OUT,
                    PONSMID_RADIUS_MM, RES)


def to_grid(path, ref, binarise=False):
    img = nib.load(path)
    if binarise:  # before resampling: the FTLD reference cluster has fractional edge values
        img = nib.Nifti1Image((np.asarray(img.dataobj) > 0).astype(np.uint8), img.affine, img.header)
    if img.shape[:3] == ref.shape[:3] and np.allclose(img.affine, ref.affine):
        return np.asanyarray(img.dataobj)
    return np.asanyarray(resample_from_to(img, (ref.shape[:3], ref.affine), order=0).dataobj)


def masks(ref=None):
    ref = nib.load(f"{RES}/template.nii.gz") if ref is None else ref
    atlas = np.rint(to_grid(f"{RES}/AAL3v1_1mm.nii.gz", ref)).astype(int)
    names = {int(p[0]): p[1] for p in (line.split() for line in open(f"{RES}/AAL3v1_1mm.nii.txt"))
             if len(p) >= 2 and p[0].isdigit()}
    brain = to_grid(BRAIN_MASK, ref, binarise=True) > 0 if os.path.isfile(BRAIN_MASK) else atlas > 0
    parcels = {}
    for lab, name in names.items():
        m = (atlas == lab) & brain
        if m.sum() >= MIN_PARCEL_VOXELS:
            parcels[name] = m
    missing = [n for n in FT_REGIONS if n not in parcels]
    if missing:
        raise ValueError(f"Frontotemporal regions not in atlas (or < min voxels): {missing}")
    ft = np.any([parcels[n] for n in FT_REGIONS], axis=0)
    cereb = [n for n in parcels if n.startswith(CEREBELLUM_PREFIXES)]
    if len(cereb) != 26:
        raise ValueError(f"expected the 26 AAL3 cerebellar and vermis parcels, found {len(cereb)}")
    pons = to_grid(f"{RES}/masks/pons_MNI.nii.gz", ref, binarise=True) > 0
    xyz = nib.affines.apply_affine(ref.affine, np.indices(ref.shape[:3]).transpose(1, 2, 3, 0))
    refs = {"whole_brain": brain, "rest_of_brain": brain & ~ft,
            "brainstem": to_grid(f"{RES}/masks/brainstem_MNI.nii.gz", ref, binarise=True) > 0,
            "pons": pons, "midpons": pons & (np.linalg.norm(xyz - xyz[pons].mean(0), axis=-1) <= PONSMID_RADIUS_MM),
            "ftld_ref_cluster": to_grid(f"{RES}/ftld_reference_cluster.nii.gz", ref, binarise=True) > 0}
    for k, m in refs.items():
        if m.sum() < MIN_PARCEL_VOXELS:
            raise ValueError(f"reference mask {k} has {m.sum()} voxels")
    return parcels, ft, cereb, refs


def load(path):
    return np.asanyarray(nib.load(path).dataobj).astype(np.float64)


def regional(imgs, parcels, ft, cereb, refs, hn=None):
    rows = []
    for pid, img in imgs.items():
        r = {"pid": pid}
        for n, m in parcels.items():
            r[f"aal3_{n}"] = float(img[m].mean())
        r["ft_composite"] = float(np.mean([r[f"aal3_{n}"] for n in FT_REGIONS]))
        r["ft_vox_mean"] = float(img[ft].mean())  # numerator of ft/rest of brain
        r["ref_cerebellum"] = float(np.mean([r[f"aal3_{n}"] for n in cereb]))
        for k, m in refs.items():
            r[f"ref_{k}"] = float(img[m].mean())
        if hn is not None:
            r["hn_factor"] = float(hn[pid])
        rows.append(r)
    return pd.DataFrame(rows)


def hist_mode(r, bins=512, sigma_bins=3.0):
    r = r[np.isfinite(r) & (r > 0)]
    lo, hi = np.percentile(r, [0.5, 99.5])
    h, e = np.histogram(r, bins=bins, range=(lo, hi))
    h = ndimage.gaussian_filter1d(h.astype(float), sigma_bins)
    k = int(np.argmax(h))
    return 0.5 * (e[k] + e[k + 1])


def hn_reference(R):
    """Reference image for histogram normalisation, built from the controls only (Lopez-Gonzalez et al. 2020).

    R is controls x brain voxels. Each control is scaled to its whole-brain mean, the reference is their voxelwise
    median, and the controls are then rescaled by the mode of their ratio to the reference and the median rebuilt,
    HN_ITERATIONS times. No patient contributes to the reference, so frontotemporal hypometabolism in bvFTD cannot
    enter it and no scan is part of its own reference.
    """
    f = np.nanmean(R, axis=1)
    for _ in range(HN_ITERATIONS):
        ref = np.median(R / f[:, None], axis=0)
        good = ref > 0
        f = np.array([hist_mode(R[i, good] / ref[good]) for i in range(len(R))])
    return np.median(R / f[:, None], axis=0)


def hn_factors(X, ref):
    """Scaling factor of each patient scan: the mode of its voxelwise ratio to the control reference."""
    good = ref > 0
    return np.array([hist_mode(X[i, good] / ref[good]) for i in range(len(X))])


def control_files():
    """Warped control scans for the matched controls in controls.csv that passed QC."""
    from common import controls
    files = {os.path.basename(f).replace(".nii.gz", ""): f for f in sorted(glob(f"{DATA}/warped/controls/*.nii.gz"))}
    ids = set(controls().control_id)
    qc_fail = f"{DERIVED}/qc_fail.csv"
    failed = set(pd.read_csv(qc_fail).pid.astype(str)) if os.path.exists(qc_fail) else set()
    missing = sorted(ids - set(files))
    if missing:
        raise SystemExit(f"histogram normalisation: no warped scan for controls {', '.join(missing)}")
    return {c: files[c] for c in sorted(ids) if c not in failed}


if __name__ == "__main__":
    cohort = sys.argv[1]
    files = {os.path.basename(f).replace(".nii.gz", ""): f for f in sorted(glob(f"{DATA}/warped/{cohort}/*.nii.gz"))}
    qc_fail = f"{DERIVED}/qc_fail.csv"
    for pid in set(pd.read_csv(qc_fail).pid) if os.path.exists(qc_fail) else ():
        files.pop(pid, None)
    if cohort == "patients":
        keep = set(pd.read_csv(f"{DERIVED}/clinical.csv").pid)
        dropped = [p for p in files if p not in keep]
        if dropped:
            print(f"ignoring {len(dropped)} scan(s) for patients no longer in the spreadsheet: {', '.join(dropped)}")
        files = {p: f for p, f in files.items() if p in keep}
    parcels, ft, cereb, refs = masks()
    imgs = {pid: load(f) for pid, f in files.items()}
    hn = None
    if cohort == "patients":
        ctl = control_files()
        R = np.stack([load(f)[refs["whole_brain"]] for f in ctl.values()]).astype(np.float32)
        ref = hn_reference(R)
        X = np.stack([img[refs["whole_brain"]] for img in imgs.values()]).astype(np.float32)
        hn = dict(zip(imgs, hn_factors(X, ref)))
        print(f"histogram normalisation: reference from {len(ctl)} controls")
    out = regional(imgs, parcels, ft, cereb, refs, hn)
    out.to_csv(f"{DERIVED}/regional_{cohort}.csv", index=False)
    print(f"{len(out)} scans; {len(parcels)} AAL3 parcels retained; {len(FT_REGIONS)} frontotemporal regions")
    # Table S2 voxel counts
    cerebellum = np.any([parcels[n] for n in cereb], axis=0)
    rc = refs["ftld_ref_cluster"]
    s2 = pd.Series({**{k: int(m.sum()) for k, m in refs.items()}, "cerebellum": int(cerebellum.sum()),
                    "ftld_ref_cluster_in_cerebellum_pct": round(100 * (rc & cerebellum).sum() / rc.sum(), 1)}, dtype=object)
    s2.rename_axis("region").rename("voxels").to_csv(f"{OUT}/table_S2_voxels.csv")
    print(s2.to_string())
