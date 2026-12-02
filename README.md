# FTD-PPD-PET

Analysis code for internally versus externally referenced FDG-PET quantification in behavioural
variant frontotemporal dementia (bvFTD) and primary psychiatric disorders (PPD): clinical FDG-PET
DICOMs to frontotemporal metrics, their diagnostic performance, and comparison with the clinical
radiology reports.

## Layout

```
preprocessing/  clinical table, DICOM to NIfTI, ANTs registration, brainstem and pons masks
src/            regional values, metrics, statistics, tables and figures
tests/          unit tests for the statistics and a synthetic dataset
resources/      template, atlas and masks (see resources/README.md)
data/           inputs (see data/README.md)
output/         written by run.sh
```

## Running

Python 3.13 with `pip install -r requirements.txt`, dcm2niix, and FSL for the masks.

```
python3 preprocessing/masks.py     # once: brainstem and pons masks from FSL's Harvard-Oxford atlas
cd preprocessing
CLINICAL_XLSX=sheet.xlsx DICOM_DIR=/path/to/dicom NIFD_DIR=/path/to/nifd ./run.sh manifest
./run.sh register                  # after checking the `use` columns of the manifests
cd .. && ./run.sh                  # after checking the registration QC images
python3 -m pytest
```

`PYTHONPATH=src python3 tests/make_synthetic.py DIR` writes a toy dataset that runs `./run.sh` without
patient data.

| Output in `output/` | Article |
|---|---|
| `table1.csv`, `table1_dunn_pairwise.csv` | Table 1 |
| `table2.csv`, `table2_delong_omnibus.csv`, `table2_delong_pairwise.csv` | Table 2 |
| `table3.csv`, `table3_cochran_q.csv`, `controls_specificity.csv` | Table 3 and specificity in controls |
| `table_S1.csv`, `clinical_summary.json` | Table S1 and the cohort description |
| `table_S3.csv`, `table_S4.csv`, `table_S5.csv` | Tables S3, S4 and S5 |
| `table_S4_cochran_q.csv`, `table_S4_mcnemar.csv` | accuracy comparisons in mild disease |
| `Fig1`, `Fig2`, `Fig3` | Figures 1 to 3 |
| `radiology_report_performance.csv` | radiology report accuracy |
| `correlations.csv`, `adjusted_models.csv`, `scanner.csv`, `scanner_vendor_by_group.csv` | associations, age- and sex-adjusted AUCs, scanner analyses |
| `followup_scans.csv` | repeat imaging of misclassified PPD patients |
| `misclassified_cases.csv` | patients misclassified by the internal ratios (Results) |
| `table_S2_voxels.csv` | voxel counts and cerebellar share of the FTLD cluster in Table S2 |

`src/mmse_to_ace3.csv` converts MMSE to ACE-III with the midpoints of the equipercentile ranges in Table 2 of
Matías-Guiu et al., Int Psychogeriatr 30:1227-33 (2018).

## Licence

MIT
