# Data

No participant data are included in this repository.

* **Patients**: clinical FDG-PET scans from the Mater Memory and Cognitive Disorders Clinic, Brisbane. The clinical data are not publicly available because they contain sensitive patient information. De-identified data can be shared with researchers holding appropriate ethical approval, on request to research.ethics@mater.uq.edu.au.
* **Controls**: NIFD/FTLDNI, available to qualified investigators at <https://ida.loni.usc.edu>.

The pipeline expects `controls.csv` here (control_id, age_scan, sex_male, manufacturer) and writes everything else: `derived/clinical.csv` (described in `data_dictionary.csv`), the manifests, `nifti/`, `warped/`, `qc/` and the regional values and metrics in `derived/`. Identifiable linkage files go to `private/`. Everything here except this file and the data dictionary is git-ignored.
