"""Benchmark, SpaRx: per drug, predicted sensitivity of malignant against normal spots, tumour as the unit."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
B = Path(__file__).resolve().parent.parent / "05_results/benchmark_v1"; R = pd.read_csv(B / "sparx/sparx_runs.csv")
rows = []
for drug, d in R.groupby("drug", sort=False):
    ds = d.share_sensitive_malignant - d.share_sensitive_normal; dp = d.mean_p_malignant - d.mean_p_normal; n = len(d)
    rows.append(dict(drug=drug, tumours=n, cell_lines=int(d.cell_lines.iloc[0]), heldout_accuracy_mean=round(d.source_accuracy_heldout.mean(), 3), heldout_accuracy_range=f"{d.source_accuracy_heldout.min():.2f}-{d.source_accuracy_heldout.max():.2f}",
                     share_sensitive_malignant_median=round(d.share_sensitive_malignant.median(), 3), share_sensitive_normal_median=round(d.share_sensitive_normal.median(), 3),
                     tumours_malignant_more_sensitive=int((dp > 0).sum()), mean_p_difference=round(dp.mean(), 4), t=round(stats.ttest_1samp(dp, 0)[0], 2) if n > 2 else np.nan, p=round(stats.ttest_1samp(dp, 0)[1], 4) if n > 2 else np.nan,
                     tumours_all_spots_one_class=int(((d.share_sensitive_malignant.isin([0, 1])) & (d.share_sensitive_normal.isin([0, 1]))).sum())))
T = pd.DataFrame(rows); T.to_csv(B / "benchmark_sparx.csv", index=False); pd.set_option("display.width", 250); print(T.to_string(index=False))
