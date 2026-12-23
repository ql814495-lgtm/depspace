"""Benchmark, scTherapy: which drugs and mechanisms the tool predicts for the malignant spots of each tumour, and how often."""
import pandas as pd, glob, os
from pathlib import Path
B = Path(__file__).resolve().parent.parent / "05_results/benchmark_v1"
P = pd.concat([pd.read_csv(f).assign(tumour=os.path.basename(f)[5:-4]) for f in glob.glob(str(B / "sctherapy/pred_*.csv"))], ignore_index=True)
P.to_csv(B / "benchmark_sctherapy_predictions.csv", index=False); print("rows", len(P), "| response levels", P.Response.value_counts().to_dict())
T = P[P.tumour != "pooled"]; n = T.tumour.nunique(); conf = T[~T.Response.str.contains("low_confidence", case=False)]
d = conf.groupby(["Drug_Name", "MoA"]).tumour.nunique().sort_values(ascending=False).reset_index(name="tumours_predicted"); d["in_pooled"] = d.Drug_Name.isin(P[P.tumour == "pooled"].Drug_Name)
d.to_csv(B / "benchmark_sctherapy_by_drug.csv", index=False)
m = conf.groupby("MoA").agg(tumours=("tumour", "nunique"), drugs=("Drug_Name", "nunique")).sort_values(["tumours", "drugs"], ascending=False); m.to_csv(B / "benchmark_sctherapy_by_mechanism.csv")
print("tumours", n, "| distinct drugs (confident)", d.Drug_Name.nunique(), "| drugs per tumour", conf.groupby("tumour").Drug_Name.nunique().to_dict())
print(d.head(25).to_string(index=False)); print(m.head(25).to_string())
k = "CDK|NAMPT|ACLY|ATP_citrate|nicotinamide"; print("mechanisms matching our target classes:"); print(P[P.MoA.str.contains(k, case=False, na=False) | P.Drug_Name.str.contains("palbociclib|ribociclib|abemaciclib|daporinad|FK-866|dinaciclib", case=False)].groupby(["Drug_Name", "MoA", "Response"]).tumour.apply(lambda s: ",".join(sorted(set(s)))).to_string())
