"""Verify the PLOS S1 Data against the analysis-ready CSV and test an expanded
routine predictor panel on the ORIGINAL DEVELOPMENT SET ONLY.

Requires poppler-utils (pdftotext), numpy, pandas, scikit-learn.
Usage:
python verify_source_and_expanded_panel.py S1_Data.pdf analysis_ready.csv original_analysis.zip --output results
Writes aggregate verification and repeated-CV summaries only, not patient records.
"""
import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("pdf")
parser.add_argument("csv")
parser.add_argument("archive")
parser.add_argument("--output", default="results")
args = parser.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

text = subprocess.check_output(["pdftotext", "-layout", args.pdf, "-"], text=True)
pages = [p for p in text.split("\f") if p.strip()]
assert len(pages) == 28
left, right = [], []
for i, page in enumerate(pages):
    rows = [r.split() for r in page.splitlines() if r.strip()]
    if i in (0, 14):
        rows = rows[1:]
    assert all(len(r) == 12 for r in rows), f"Unexpected PDF layout on page {i+1}"
    (left if i < 14 else right).extend(rows)
assert len(left) == len(right) == 709
cols = [
    "GastricCancer", "Gender", "AgeCode", "Neutrophils", "Lymphocytes",
    "UnlabelledBinary", "NLR", "Hb", "HCT", "RDW", "Platelets", "Albumin",
    "ALT", "TotalBilirubin", "Creatinine", "Triglycerides",
    "TotalCholesterol", "HDL_C", "LDL_C", "Lpa", "CEA", "CA125", "CA199", "CA724",
]
source = pd.DataFrame([a+b for a,b in zip(left,right)], columns=cols).astype(float)
raw = pd.read_csv(args.csv)
assert raw.shape == (709, 21)
assert np.array_equal(source[raw.columns].to_numpy(), raw.to_numpy())
extras = ["UnlabelledBinary", "HCT", "TotalCholesterol"]
assert sorted(set(source.columns) - set(raw.columns)) == sorted(extras)
dup = raw.duplicated()
duplicate_pairs = []
for i in np.flatnonzero(dup):
    j = np.flatnonzero((raw.to_numpy() == raw.iloc[i].to_numpy()).all(axis=1))[0]
    unequal = [c for c in source.columns if source.iloc[i][c] != source.iloc[j][c]]
    duplicate_pairs.append({"retained_original_row_1_based": int(j+1),
                            "removed_original_row_1_based": int(i+1),
                            "differing_source_columns": unequal})
assert len(duplicate_pairs) == 5
assert source.duplicated().sum() == 4
assert np.array_equal(source.UnlabelledBinary.to_numpy(), (source.Lymphocytes >= 2).astype(int).to_numpy())

# Reproduce original processing, on selected/modeling columns only.
clean = raw.copy()
anomalies = {248: ("Hb", 1222.0), 652: ("RDW", 118.0), 699: ("Albumin", 397.0)}
for i, (c, v) in anomalies.items():
    assert clean.loc[i, c] == v
    clean.loc[i, c] = np.nan
keep = ~clean.duplicated()
assert np.array_equal(keep.to_numpy(), (~dup).to_numpy())
clean = clean.loc[keep].reset_index(drop=True)
with ZipFile(args.archive) as z:
    analytic = pd.read_csv(z.open("01_ANALYSIS_DATASET_N704.csv"))
    split = pd.read_csv(z.open("02_TRAIN_TEST_SPLIT_ASSIGNMENTS.csv"))
    cfg = json.loads(z.read("16_ANALYSIS_CONFIGURATION.json"))
pd.testing.assert_frame_equal(clean, analytic, check_exact=True)
assert len(clean) == 704
assert len(split) == 704
ids = split.loc[split.Dataset_Split == "Training", "Analysis_Row_Index"].to_numpy()
assert len(ids) == len(set(ids)) == 492

verification = {
    "source_pdf_sha256": sha256(args.pdf),
    "analysis_ready_csv_sha256": sha256(args.csv),
    "source_pdf_pages": len(pages),
    "source_rows": len(source),
    "source_columns_including_outcome": len(source.columns),
    "csv_columns_including_outcome": len(raw.columns),
    "exactly_matching_retained_values": int(raw.size),
    "exactly_matching_retained_rows": len(raw),
    "mismatching_values": 0,
    "source_columns_not_used": extras,
    "unlabelled_binary_matches_lymphocytes_ge_2": int((source.UnlabelledBinary == (source.Lymphocytes >= 2)).sum()),
    "complete_source_exact_duplicate_rows": int(source.duplicated().sum()),
    "selected_column_exact_duplicate_rows": int(dup.sum()),
    "duplicates": duplicate_pairs,
    "source_anomalies_confirmed": [{"original_row_1_based": i+1, "field": c, "value": v}
                                  for i,(c,v) in anomalies.items()],
    "cleaned_dataset_exact_match_to_archived_dataset": True,
    "cleaned_rows": len(clean),
    "cleaned_class_counts": {str(k): int(v) for k,v in clean.GastricCancer.value_counts().items()},
    "development_n": len(ids),
    "holdout_re_evaluated": False,
}
(out/"source_verification.json").write_text(json.dumps(verification, indent=2))

# Align extras with clean rows then restrict to the archived development set.
# Do not score or fit any new model on the original held-out set.
d = clean.join(source.loc[keep, ["HCT", "TotalCholesterol"]].reset_index(drop=True))
X = d.loc[ids].reset_index(drop=True)
y = X.GastricCancer
r = cfg["routine_features"]
t = cfg["tumor_marker_features"]
r_expanded = r + ["HCT", "TotalCholesterol"]
panels = {"Routine (16 variables)": r, "Combined (20 variables)": r+t,
          "Expanded routine (18 variables)": r_expanded,
          "Expanded combined (22 variables)": r_expanded+t}
# The unlabelled binary column is excluded: it duplicates a dichotomization of
# lymphocytes exactly in all 709 published rows; its intended meaning is undocumented.
# Same CV seed as the previous development-only sensitivity check.
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=20261229)
records = []
for j,(fit,val) in enumerate(cv.split(X,y)):
    for name, features in panels.items():
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("model", LogisticRegression(C=1, solver="liblinear", max_iter=5000, random_state=42)),
        ])
        model.fit(X.iloc[fit][features], y.iloc[fit])
        p = model.predict_proba(X.iloc[val][features])[:,1]
        records.append({"Repeat": j//5+1, "Fold": j%5+1, "Panel": name,
                        "ROC_AUC": roc_auc_score(y.iloc[val],p),
                        "AP": average_precision_score(y.iloc[val],p),
                        "Brier": brier_score_loss(y.iloc[val],p)})
fold = pd.DataFrame(records)
fold.to_csv(out/"expanded_panel_fold_results.csv", index=False)
rep = fold.groupby(["Repeat","Panel"],as_index=False)[["ROC_AUC","AP","Brier"]].mean()
rep.to_csv(out/"expanded_panel_repeat_means.csv", index=False)
summary = rep.groupby("Panel").agg(
    Mean_ROC_AUC=("ROC_AUC","mean"), SD_between_repeat_means=("ROC_AUC","std"),
    Mean_AP=("AP","mean"), Mean_Brier=("Brier","mean")).reset_index()
summary.to_csv(out/"expanded_panel_summary.csv", index=False)
wide = fold.pivot(index=["Repeat","Fold"], columns="Panel",values="ROC_AUC")
pairs = [("Combined (20 variables)","Routine (16 variables)"),
         ("Expanded combined (22 variables)","Expanded routine (18 variables)"),
         ("Expanded routine (18 variables)","Routine (16 variables)"),
         ("Expanded combined (22 variables)","Combined (20 variables)")]
paired = []
for a,b in pairs:
    delta = wide[a] - wide[b]
    repeat_delta = delta.groupby(level="Repeat").mean()
    paired.append({
        "Comparison": f"{a} minus {b}", "Mean_delta_AUC": delta.mean(),
        "SD_between_repeat_mean_deltas": repeat_delta.std(),
        "Min_repeat_mean_delta": repeat_delta.min(),
        "Max_repeat_mean_delta": repeat_delta.max(),
        "Positive_folds_of_50": int((delta>0).sum()),
        "Positive_repeat_means_of_10": int((repeat_delta>0).sum()),
    })
paired = pd.DataFrame(paired)
paired.to_csv(out/"expanded_panel_paired_summary.csv", index=False)
correlations = X[["Hb","HCT","TotalCholesterol","HDL_C","LDL_C"]].corr()
correlations.to_csv(out/"development_correlations.csv")
print(json.dumps(verification,indent=2))
print("\nDEVELOPMENT-ONLY SENSITIVITY (DESCRIPTIVE, EXPLORATORY)")
print(summary.round(5).to_string(index=False))
print(paired.round(5).to_string(index=False))
print("\nPearson correlations in original development subset (pairwise complete):")
print(correlations.round(4).to_string())
