# External resources (not redistributed)

| File | Source |
|---|---|
| `template.nii.gz` | study-specific FDG-PET template in MNI space, the average of the patients' spatially normalised scans; patients and NIFD controls are both registered to it |
| `brain_mask.nii.gz` | optional brain mask for the template; without it, whole brain is the union of the AAL3v1 parcels |
| `AAL3v1_1mm.nii.gz`, `AAL3v1_1mm.nii.txt` | Rolls et al., NeuroImage 206:116189 (2020), https://www.gin.cnrs.fr/en/tools/aal/ |
| `masks/brainstem_MNI.nii.gz`, `masks/pons_MNI.nii.gz` | `preprocessing/masks.py`, from the FSL Harvard-Oxford subcortical atlas |
| `ftld_reference_cluster.nii.gz` | Dukart et al., PLoS One 8:e55415 (2013), from the authors |

The mid-pons is built from the pons mask by `src/regions.py`.
