#!/usr/bin/env bash
# Preprocessing in two stages; check the files each stage names before running the next.
#   CLINICAL_XLSX=sheet.xlsx DICOM_DIR=/raw/dicom NIFD_DIR=/nifd/nifti ./run.sh manifest
#   ./run.sh register
set -euo pipefail
cd "$(dirname "$0")"
DATA="${DATA:-$(dirname "$PWD")/data}"
case "${1:-}" in
  manifest)
    : "${CLINICAL_XLSX:?set CLINICAL_XLSX}" "${DICOM_DIR:?set DICOM_DIR}" "${NIFD_DIR:?set NIFD_DIR}"
    python3 clinical_table.py
    python3 convert.py manifest
    echo "check the use columns of $DATA/derived/series_manifest_patients.csv and control_nifti_manifest.csv" \
         "(exactly one 1 per participant), then ./run.sh register" ;;
  register)
    python3 convert.py convert
    python3 register.py patients
    python3 register.py controls
    echo "check $DATA/qc/*/*.png and list failures in $DATA/derived/qc_fail.csv (columns pid, reason)" ;;
  *) echo "usage: ./run.sh manifest|register"; exit 1 ;;
esac
