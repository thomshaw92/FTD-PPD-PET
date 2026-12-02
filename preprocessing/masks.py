"""Brainstem and pons reference masks (Table S2) from the FSL Harvard-Oxford subcortical atlas."""
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.environ.get("RESOURCES", os.path.join(ROOT, "resources")), "masks")
HO = f"{os.environ['FSLDIR']}/data/atlases/HarvardOxford/HarvardOxford-sub-prob-2mm.nii.gz"
PONS_Z = (-42, -18)  # MNI z limits of the pons, mm

img = nib.load(HO)
xyz = nib.affines.apply_affine(img.affine, np.indices(img.shape[:3]).transpose(1, 2, 3, 0))
label, _ = ndimage.label(img.dataobj[..., 7] >= 50)  # Brain-Stem, 50 % threshold
stem = label == np.argmax(np.bincount(label.ravel())[1:]) + 1  # largest connected component


def erode(m):  # one 2 mm voxel, face neighbours
    return ndimage.binary_erosion(m, ndimage.generate_binary_structure(3, 1))


os.makedirs(OUT, exist_ok=True)
masks = {"brainstem_MNI": erode(stem),
         "pons_MNI": erode(stem & (xyz[..., 2] >= PONS_Z[0]) & (xyz[..., 2] <= PONS_Z[1]))}
for name, m in masks.items():
    nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine), f"{OUT}/{name}.nii.gz")
    print(f"{name}: {int(m.sum())} voxels")
