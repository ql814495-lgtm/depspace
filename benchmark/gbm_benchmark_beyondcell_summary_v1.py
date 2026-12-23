"""Benchmark, Beyondcell: per-signature difference in Beyondcell score between malignant and normal spots, tumour as the unit
(sections averaged within tumour, one-sample t-test over tumours, BH over drug signatures), then set against DepSpace's genes through drug targets."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from statsmodels.stats.multitest import multipletests
ROOT = Path(__file__).resolve().parent.parent; B = ROOT / "05_results/benchmark_v1"; RUN = ROOT / "05_results/depspace_clitest"
sec = pd.read_csv(B / "sections.csv").set_index("section").tumour
D = {s: pd.read_csv(B / f"beyondcell/{s}_mean_bcs.csv", index_col=0) for s in sec.index if (B / f"beyondcell/{s}_mean_bcs.csv").exists()}
print("sections scored", len(D), "of", len(sec))
diff = pd.DataFrame({s: d.malignant - d.normal for s, d in D.items()}); T = diff.T.groupby(sec.reindex(diff.columns).values).mean().T      # signatures by tumours
info = pd.read_csv(B / "tools/beyondcell_SSc_info.csv").drop_duplicates("IDs").set_index("IDs"); tg = pd.read_csv(B / "tools/beyondcell_SSc_targets.csv").dropna()
T = T.loc[T.index.intersection(info.index)].dropna(); n = T.shape[1]
t, p = stats.ttest_1samp(T.values, 0, axis=1); q = multipletests(p, method="fdr_bh")[1]
R = pd.DataFrame(dict(drug=info.preferred_drug_names.reindex(T.index) if "preferred_drug_names" in info else info["preferred.drug.names"].reindex(T.index), study=info.studies.reindex(T.index),
                      moa=info.MoAs.reindex(T.index), mean_diff=T.mean(1), tumours_higher=(T > 0).sum(1), n_tumours=n, t=t, p=p, q=q), index=T.index)
ec = pd.read_csv(RUN / "enrichment_candidates.csv", index_col=0); cand = set(ec.index); enr = set(ec.index[(ec.t_q_strict < 0.05) & (ec.log2fc_strict > 0)]); dep = set(ec.index[(ec.t_q_strict < 0.05) & (ec.log2fc_strict < 0)])
core = set(pd.read_csv(ROOT / "05_results/figures_v4/core_set_80_v1.csv").iloc[:, 0]); assert len(enr) == 182 and len(core) == 80, (len(enr), len(core))
by = tg.groupby("IDs").targets.apply(set).reindex(R.index).apply(lambda s: s if isinstance(s, set) else set())
R["targets"] = by.apply(lambda s: ";".join(sorted(s))); R["n_targets"] = by.apply(len)
for nm, S in (("candidate", cand), ("enriched", enr), ("core80", core), ("depleted", dep)): R[f"targets_{nm}"] = by.apply(lambda s: ";".join(sorted(s & S)))
R["call"] = np.where(R.q >= 0.05, "no difference", np.where(R.mean_diff > 0, "higher in malignant", "higher in normal"))
R.sort_values("t", ascending=False).to_csv(B / "benchmark_beyondcell_signatures.csv")
print("drug signatures", len(R), "tumours", n, "| calls:", R.call.value_counts().to_dict())
alltg = set(tg.targets); print("distinct targets in the collection", len(alltg), "| candidates among them", len(alltg & cand), "| enriched", len(alltg & enr), sorted(alltg & enr), "| core", sorted(alltg & core), "| depleted", sorted(alltg & dep))
rows = []
for nm, m in (("all drug signatures", R.n_targets >= 0), ("no candidate among targets", (R.n_targets > 0) & (R.targets_candidate == "")), ("a candidate dependency among targets", R.targets_candidate != ""),
              ("a DepSpace-enriched gene among targets", R.targets_enriched != ""), ("a core-set gene among targets", R.targets_core80 != "")):
    r = R[m]; rows.append(dict(signature_group=nm, signatures=len(r), higher_in_malignant=int((r.call == "higher in malignant").sum()), higher_in_normal=int((r.call == "higher in normal").sum()),
                                median_t=round(r.t.median(), 2), tumours_higher_median=float(r.tumours_higher.median()) if len(r) else np.nan))
G = pd.DataFrame(rows); G.to_csv(B / "benchmark_beyondcell_by_target_group.csv", index=False); print(G.to_string(index=False))
a = R[R.targets_enriched != ""]; b = R[(R.targets_enriched == "") & (R.n_targets > 0)]
if len(a) and len(b):
    print("enriched-target signatures against the rest: Mann-Whitney on t, p =", stats.mannwhitneyu(a.t, b.t).pvalue,
          "| Fisher on 'higher in malignant', p =", stats.fisher_exact([[(a.call == "higher in malignant").sum(), (a.call != "higher in malignant").sum()], [(b.call == "higher in malignant").sum(), (b.call != "higher in malignant").sum()]])[1])
pd.set_option("display.width", 250); cols = ["drug", "study", "mean_diff", "tumours_higher", "t", "q", "call", "targets_enriched"]
print(R[R.targets.str.contains(r"\bCDK4\b|\bCDK6\b|\bCDK2\b|\bNAMPT\b|\bACLY\b")].sort_values("t", ascending=False)[cols + ["targets"]].to_string())
print("top 15 higher in malignant"); print(R.sort_values("t", ascending=False).head(15)[cols + ["moa"]].to_string())
