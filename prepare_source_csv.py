"""Reconstruct the 21-column analysis-ready CSV from the public PLOS S1 Data PDF.

Run: python prepare_source_csv.py journal.pone.0244869.s002.pdf
Requires pandas and Poppler pdftotext. Downloads no data.
"""
import argparse
import hashlib
import subprocess
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("pdf")
p.add_argument("--output", default="gastric_cancer_709_analysis_ready.csv")
a = p.parse_args()
expected_pdf = "db947b9f619427dafe80b45a081a1009632327f4d23d65cec53fc54244dfe202"
expected_csv = "6be8ed5fd07f148a071f1350b7b2e14f7ee217b22bd57c23b8239c50b4fe2e18"
if hashlib.sha256(Path(a.pdf).read_bytes()).hexdigest() != expected_pdf:
    print("PDF byte hash differs from verified copy; table structure and CSV hash must still match.")
text = subprocess.check_output(["pdftotext", "-layout", a.pdf, "-"], text=True)
pages = [s for s in text.split("\f") if s.strip()]
assert len(pages) == 28, "Unexpected page count"
left, right = [], []
for i, page in enumerate(pages):
    rows = [s.split() for s in page.splitlines() if s.strip()]
    if i in (0, 14):
        rows = rows[1:]
    assert all(len(r) == 12 for r in rows), f"Unexpected row layout on page {i+1}"
    (left if i < 14 else right).extend(rows)
assert len(left) == len(right) == 709
cols = ["GastricCancer", "Gender", "AgeCode", "Neutrophils", "Lymphocytes",
        "UnlabelledBinary", "NLR", "Hb", "HCT", "RDW", "Platelets", "Albumin",
        "ALT", "TotalBilirubin", "Creatinine", "Triglycerides", "TotalCholesterol",
        "HDL_C", "LDL_C", "Lpa", "CEA", "CA125", "CA199", "CA724"]
df = pd.DataFrame([l+r for l,r in zip(left,right)], columns=cols).astype(float)
df = df.drop(columns=["UnlabelledBinary", "HCT", "TotalCholesterol"])
ints = ["GastricCancer", "Gender", "AgeCode"]
df[ints] = df[ints].astype(int)
assert df.shape == (709, 21)
assert df.GastricCancer.value_counts().to_dict() == {1:398,0:311}
data = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
assert hashlib.sha256(data).hexdigest() == expected_csv, "Reconstructed CSV hash differs; investigate before proceeding."
Path(a.output).write_bytes(data)
print("Verified and saved the exact original analysis-ready CSV:", a.output)
print("SHA-256:", expected_csv)
