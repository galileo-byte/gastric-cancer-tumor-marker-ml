"""Generate presentation plots from actual held-out aggregate metrics, not manually
transcribed numbers. Legacy PR_AUC column denotes average precision (AP)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", default="aggregate_results/10_FINAL_TEST_RESULTS_9_CONFIGURATIONS.csv")
parser.add_argument("--output", default="presentation_figures")
args = parser.parse_args()
dest = Path(args.output)
dest.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(args.input).set_index(["Panel","Model"])
keys = [("Routine","XGBoost"), ("Combined","XGBoost"), ("Combined","Logistic Regression")]
df = d.loc[keys]
labels = ["Routine XGBoost","Combined XGBoost","Combined logistic regression"]
metrics = ["ROC_AUC","PR_AUC","F1","Sensitivity","Specificity","Balanced_Accuracy"]
names = ["ROC-AUC","AP","F1","Sensitivity","Specificity","Balanced accuracy"]
fig, ax = plt.subplots(figsize=(11,5.8))
x = np.arange(len(metrics))
for i, (_, row) in enumerate(df.iterrows()):
    values = row[metrics].astype(float).to_numpy()
    bars = ax.bar(x+(i-1)*.24, values, .24, label=labels[i])
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=2, fontsize=8, rotation=90)
ax.set_xticks(x, names)
ax.set_ylabel("Performance")
ax.set_ylim(0,1.02)
ax.legend(loc="upper center", bbox_to_anchor=(.5,-.12), ncol=3)
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(dest/"HeldOut_Performance_Metrics.png", dpi=600, bbox_inches="tight")
fig.savefig(dest/"HeldOut_Performance_Metrics.pdf", bbox_inches="tight")
plt.close(fig)
fig, ax = plt.subplots(figsize=(7,4))
bars = ax.bar(labels, df.Brier_Score.to_numpy())
ax.bar_label(bars, fmt="%.4f", padding=3)
ax.set_ylabel("Brier score")
ax.set_ylim(0,max(df.Brier_Score)*1.25)
ax.tick_params(axis="x", labelrotation=10)
fig.tight_layout()
fig.savefig(dest/"HeldOut_Brier_Score.png", dpi=600, bbox_inches="tight")
fig.savefig(dest/"HeldOut_Brier_Score.pdf", bbox_inches="tight")
plt.close(fig)
