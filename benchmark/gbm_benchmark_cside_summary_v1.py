"""Benchmark, C-SIDE: calls, agreement with the replication cohort and the tumour-label-swap null, in the layout of benchmark_statistical_unit.csv."""
import itertools, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import norm
from gbm_benchmark_cside_pop_fast_v1 import pop
ROOT = Path(__file__).resolve().parent.parent; B = ROOT / "05_results/benchmark_v1"; RUN = ROOT / "05_results/depspace_clitest"
M = pd.read_csv(B / "cside/cside_section_logfc.csv", index_col=0); S = pd.read_csv(B / "cside/cside_section_se.csv", index_col=0)
tum = pd.read_csv(B / "sections.csv").set_index("section").tumour.reindex(M.columns); assert tum.notna().all()
g = pd.read_csv(RUN / "greenwald_core_vs_infiltrating.csv", index_col=0); g = g[~g.index.duplicated()]; PAT = [c for c in g.columns if c != "mean"]
ec = pd.read_csv(RUN / "enrichment_candidates.csv", index_col=0); NFAM = pd.read_parquet(B / "pseudobulk_malignant.parquet").shape[0]
ref = pd.read_csv(B / "cside/cside_population_sections.csv", index_col=0); ref = ref[ref.tau >= 0]
z, t = pop(M.values, S.values, None); chk = float(np.abs(ref.Z_est - pd.Series(z, M.index[t]).reindex(ref.index)).max())
print("genes fitted", M.shape[0], "of", len(ec), "| package tested", len(ref), "mine", int(t.sum()), "max |dz|", chk); assert len(ref) == t.sum() and chk < 1e-8

def bh(p, n):
    o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, len(p) + 1))[::-1])[::-1]; return np.minimum(q, 1)
def score(idx, d):
    r = g.reindex(idx); m = r["mean"].notna(); return int(((np.sign(r["mean"]) == d) & m).sum()), int(m.sum()), int(((np.sign(r[PAT]) == d).all(axis=1) & m).sum())
ut = list(pd.unique(tum)); flips = np.array(list(itertools.product([1, -1], repeat=len(ut)))); rows, calls = [], {}
for nm, grp in (("C-SIDE, sections as replicates (n = 32)", None), (f"C-SIDE, sections grouped by tumour ({tum.map(tum.value_counts()).ge(2).pipe(lambda x: tum[x].nunique())} tumours)", tum.values)):
    for fam_nm, fam in (("candidates tested", None), ("every gene measured", NFAM)):
        def run(sgn):
            sg = pd.Series(sgn, ut).reindex(tum.values).values; z, t = pop(M.values * sg, S.values, grp); p = 2 * norm.sf(np.abs(z)); q = bh(p, fam or len(p)); return z, t, q
        z, t, q = run(flips[0]); idx = M.index[t]; u, d = idx[(q < 0.05) & (z > 0)], idx[(q < 0.05) & (z < 0)]
        null = np.array([(run(s)[2] < 0.05).sum() for s in flips[1:-1]]); su, sd = score(u, 1), score(d, -1)
        k = f"{nm}, BH across {fam_nm}"; calls[k] = pd.DataFrame(dict(up=M.index.isin(u), down=M.index.isin(d)), index=M.index)
        ds_up = ec.index[(ec.t_q_strict < 0.05) & (ec.log2fc_strict > 0)]
        rows.append(dict(method=k, genes_tested=int(t.sum()), called_enriched=len(u), called_depleted=len(d), enriched_higher_in_core=su[0], enriched_measured=su[1], enriched_share=round(su[0] / max(su[1], 1), 3),
                         enriched_all_three=su[2], depleted_lower_in_core=sd[0], depleted_measured=sd[1], depleted_share=round(sd[0] / max(sd[1], 1), 3), depspace_enriched_recovered=int(ds_up.isin(u).sum()),
                         null_swaps=len(null), null_median_calls=float(np.median(null)), null_mean_calls=round(null.mean(), 1), null_95th_calls=float(np.percentile(null, 95)),
                         null_share_swaps_with_any_call=round((null > 0).mean(), 3), null_share_swaps_reaching_observed=round((null >= len(u) + len(d)).mean(), 4)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(B / "benchmark_cside.csv", index=False); pd.concat(calls, axis=1).to_csv(B / "benchmark_cside_calls.csv")
# extra enriched calls beyond DepSpace's 182, and how they replicate
k0 = list(calls)[0]; ds_up = ec.index[(ec.t_q_strict < 0.05) & (ec.log2fc_strict > 0)]
for k in calls:
    ex = calls[k].index[calls[k].up & ~calls[k].index.isin(ds_up)]; s = score(ex, 1); print(k, "| extra enriched", len(ex), "higher in core", s[0], "of", s[1])
