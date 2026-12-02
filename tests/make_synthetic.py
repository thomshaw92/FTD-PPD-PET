"""Synthetic dataset in the repository layout, to run ./run.sh end to end without patient data."""
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd

from common import FT_REGIONS


def clinical(rng):
    groups = ["Sporadic bvFTD"] * 28 + ["C9orf72 bvFTD"] * 9 + ["Other genetic bvFTD"] * 3 + ["PPD"] * 81
    n = len(groups)
    d = pd.DataFrame({"pid": [f"P{i + 1:03d}" for i in range(n)], "group": groups})
    d["bvftd"] = (d.group != "PPD").astype(int)
    d["gene"] = d.group.map({"C9orf72 bvFTD": "C9orf72", "Other genetic bvFTD": "GRN"})
    d["certainty"] = np.where(d.gene.notna(), "definite", np.where(d.bvftd == 1, "probable", "na"))
    d["pathology"] = np.nan
    d["psych_category"] = np.where(d.bvftd == 0, rng.choice(["Depressive", "Bipolar", "Psychotic"], n), None)
    d["referrer"] = rng.choice(["Psychiatry", "Neurology", "Geriatrics"], n)
    d["referrer_suspected_bvftd"] = rng.integers(0, 2, n)
    d["genetic_test"] = np.where(d.gene.notna(), "positive", rng.choice(["negative", "untested"], n))
    d["amyloid_negative"] = rng.integers(0, 2, n)
    d["longitudinal_imaging"] = rng.integers(0, 2, n)
    d["goldman"] = rng.integers(1, 6, n)
    d["sex_male"] = rng.integers(0, 2, n)
    d["age_scan"] = rng.normal(60, 7, n).round(1)
    d["age_onset"] = d.age_scan - rng.uniform(0.5, 6, n)
    d["sx_duration_scan"] = d.age_scan - d.age_onset
    d["ace3"] = rng.integers(40, 100, n).astype(float)
    d["mmse"] = np.nan
    d["cog_to_pet_days"] = rng.integers(-300, 300, n)
    d["ibq_behaviour_count"] = rng.integers(3, 7, n).astype(float)
    d["report_available"] = 1
    d["report_concludes_ftd"] = rng.integers(0, 2, n)
    d["report_focal_ft_hypo"] = rng.integers(0, 2, n)
    d["report_software"] = rng.choice(["CortexID", "NeuroStat"], n)
    d["manufacturer"] = rng.choice(["GE", "Siemens"], n)
    d["scanner_model"] = "model"
    d["voxel_mm"] = rng.choice([2.0, 2.7], n)
    return d


o = os.path.abspath(sys.argv[1])
data, res = f"{o}/data", f"{o}/resources"
for p in ["derived", "private", "warped/patients", "warped/controls", "nifti/patients"]:
    os.makedirs(f"{data}/{p}", exist_ok=True)
os.makedirs(f"{res}/masks", exist_ok=True)
rng = np.random.default_rng(1)
shape, aff = (40, 48, 40), np.diag([4.0, 4.0, 4.0, 1.0])
aff[:3, 3] = [-80, -112, -70]
zz, yy, xx = np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij")
brain = (zz ** 2 + yy ** 2 + xx ** 2) < 0.8
cereb = [f"Cerebellum_{c}_{h}" for c in ("Crus1", "Crus2", "3", "4_5", "6", "7b", "8", "9", "10")
         for h in ("L", "R")] + [f"Vermis_{v}" for v in ("1_2", "3", "4_5", "6", "7", "8", "9", "10")]
names = FT_REGIONS + ["Occipital_Sup_L", "Occipital_Sup_R"] + cereb
atlas = np.zeros(shape, np.int16)
idx = np.argwhere(brain)
atlas[tuple(idx.T)] = 1 + (np.arange(len(idx)) * len(names) // len(idx))
ft_mask = np.isin(atlas, np.arange(1, len(FT_REGIONS) + 1))
pons = (np.abs(zz) < 0.15) & (np.abs(yy) < 0.15) & (xx < -0.3) & brain
stem = (np.abs(zz) < 0.2) & (np.abs(yy) < 0.2) & (xx < -0.2) & brain
refc = atlas == len(names) - 4
tmpl = brain * 1.0 + ft_mask * 0.1


def save(arr, path):
    nib.save(nib.Nifti1Image(arr.astype(np.float32), aff), path)


save(tmpl, f"{res}/template.nii.gz")
save(brain, f"{res}/brain_mask.nii.gz")
nib.save(nib.Nifti1Image(atlas, aff), f"{res}/AAL3v1_1mm.nii.gz")
with open(f"{res}/AAL3v1_1mm.nii.txt", "w") as f:
    f.write("\n".join(f"{i + 1} {n} {i + 1}" for i, n in enumerate(names)))
save(stem, f"{res}/masks/brainstem_MNI.nii.gz")
save(pons, f"{res}/masks/pons_MNI.nii.gz")
save(refc, f"{res}/ftld_reference_cluster.nii.gz")

clin = clinical(rng)
clin.to_csv(f"{data}/derived/clinical.csv", index=False)
effect = {"Sporadic bvFTD": 0.08, "C9orf72 bvFTD": 0.02, "Other genetic bvFTD": 0.05, "PPD": 0.0}
for _, r in clin.iterrows():
    img = tmpl * rng.normal(1, 0.03) - ft_mask * rng.normal(effect[r.group], 0.02) + rng.normal(0, 0.02, shape) * brain
    save(img, f"{data}/warped/patients/{r.pid}.nii.gz")
ctl = pd.DataFrame({"control_id": [f"C{i:03d}" for i in range(36)], "age_scan": rng.normal(63, 6, 36).round(1),
                    "sex_male": rng.integers(0, 2, 36), "manufacturer": ["Siemens"] * 33 + ["GE"] * 3})
for cid in ctl.control_id:
    save(tmpl * rng.normal(1, 0.03) + rng.normal(0, 0.02, shape) * brain, f"{data}/warped/controls/{cid}.nii.gz")
ctl.to_csv(f"{data}/controls.csv", index=False)
for pid in clin.pid[:2]:  # two raw-space images to exercise the registration
    save(np.roll(nib.load(f"{data}/warped/patients/{pid}.nii.gz").get_fdata(), 2, axis=0),
         f"{data}/nifti/patients/{pid}.nii.gz")
print(f"synthetic data in {o}; to run on it:\nexport DATA={data} RESOURCES={res} OUT={o}/output")
