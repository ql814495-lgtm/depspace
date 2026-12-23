"""Benchmark, step 2. Two comparisons, both scored on the independent replication cohort.
(1) Selection strategy at equal set size: screen then tissue (DepSpace), tissue only, screen only.
(2) Statistical unit on the same 1,098 candidates: tumour-level paired test (DepSpace), section as the unit,
    unpaired pseudobulk, and a spot-level rank-sum test. False calls are counted under the exact null made by
    swapping the malignant and normal labels of whole tumours (all 2^10 swaps)."""
import itertools, numpy as np, pandas as pd, scipy.sparse as sp
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent; RES = ROOT / "05_results"; RUN = RES / "depspace_clitest"; B = RES / "benchmark_v1"
PAT = ["zh1019", "zh881", "zh916"]

def bh(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.clip(q, 0, 1)

ec = pd.read_csv(RUN / "enrichment_candidates.csv").set_index("gene")
e = pd.read_csv(RUN / "enrichment_all_genes.csv").drop_duplicates("gene").set_index("gene")
gt = pd.read_csv(RUN / "gene_table.csv").set_index("gene"); c = pd.read_csv(RUN / "candidates.csv").set_index("gene")
g = pd.read_csv(RUN / "greenwald_core_vs_infiltrating.csv", index_col=0); g = g[~g.index.duplicated()]

def score(S, direction=1):
    r = g.reindex(pd.Index(S)); m = r["mean"].notna()
    agree = ((np.sign(r["mean"]) == direction) & m).sum(); all3 = ((np.sign(r[PAT]) == direction).all(axis=1) & m).sum()
    return dict(measured_in_replication=int(m.sum()), same_direction=int(agree), same_direction_share=round(agree / max(m.sum(), 1), 3),
                all_three_patients=int(all3), median_replication_log2fc=round(r["mean"].median(), 3))

# ---------- (1) selection strategy ----------
N = 182; up = e[e.log2fc_strict > 0]
sets = {"DepSpace, screen then tissue": ec[(ec.t_q_strict < 0.05) & (ec.log2fc_strict > 0)].index,
        "Tissue only, smallest P": up.sort_values("t_p_strict").index[:N],
        "Tissue only, largest effect": up[up.t_q_strict < 0.05].sort_values("log2fc_strict", ascending=False).index[:N],
        "Screen only, dependent fraction": c.reindex(ec.index).sort_values(["dependent_fraction", "median_effect"], ascending=[False, True]).index[:N],
        "Screen only, selectivity": c.reindex(ec.index).sort_values("selectivity", ascending=False).index[:N],
        "All candidates measured": ec.index}
rows = []
for k, S in sets.items():
    d = gt.reindex(S); x = e.reindex(S)
    rows.append(dict(strategy=k, n=len(S), scored_in_screen=int(d.dependent_fraction.notna().sum()), dependency_candidates=int(pd.Index(S).isin(c.index).sum()),
                     median_dependent_fraction=round(d.dependent_fraction.median(), 3),
                     enriched_in_malignant=int(((x.t_q_strict < 0.05) & (x.log2fc_strict > 0)).sum()), median_discovery_log2fc=round(x.log2fc_strict.median(), 3), **score(S)))
T1 = pd.DataFrame(rows); T1["both_properties"] = [int((pd.Index(S).isin(c.index) & ((e.reindex(S).t_q_strict < 0.05) & (e.reindex(S).log2fc_strict > 0)).values).sum()) for S in sets.values()]
T1.to_csv(B / "benchmark_selection_strategy.csv", index=False)

# ---------- (2) statistical unit ----------
sec = pd.read_csv(B / "sections.csv"); M = pd.read_parquet(B / "pseudobulk_malignant.parquet"); Nn = pd.read_parquet(B / "pseudobulk_normal.parquet")
G = ec.index; assert G.isin(M.index).all(); ALL = M.index; ci = ALL.get_indexer(G); NFAM = len(ALL)     # the package corrects across every gene measured
LRa = np.log2((M + 1) / (Nn + 1)); LR = LRa.loc[G]; tum = sec.set_index("section").tumour.reindex(LRa.columns); T = sorted(tum.unique()); nT = len(T)
byTa = LRa.T.groupby(tum.values).mean().T[T]; byT = byTa.loc[G]
chk = np.abs(byT.mean(axis=1) - ec.log2fc_strict).max(); print("max difference from the package log2fc:", chk); assert chk < 1e-6
flips = np.array(list(itertools.product([1, -1], repeat=nT)))            # 1024 label swaps of whole tumours, the first is the data
tcol = np.array([T.index(t) for t in tum.values])
lm, ln_ = np.log2(M + 1).values, np.log2(Nn + 1).values

def call(stat_p, eff):            # BH across every gene measured, calls reported for the candidates
    q = bh(stat_p)[ci]; eff = eff[ci]; return (q < 0.05) & (eff > 0), (q < 0.05) & (eff < 0)
def m_tumour(s):
    x = byTa.values * s; return stats.ttest_1samp(x, 0, axis=1).pvalue, x.mean(axis=1)
def m_section(s):
    x = LRa.values * s[tcol]; return stats.ttest_1samp(x, 0, axis=1).pvalue, x.mean(axis=1)
def m_unpaired(s):
    f = s[tcol] > 0; a = np.where(f, lm, ln_); b = np.where(f, ln_, lm)
    return stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue, a.mean(axis=1) - b.mean(axis=1)
# spot level: rank once per gene, keep rank sums and sums per (tumour, class); any swap is then a sum over groups
X = sp.load_npz(B / "spots_candidates_lognorm.npz").tocsc(); lab = pd.read_parquet(B / "spots_labels.parquet"); sg = pd.read_csv(B / "spots_candidates_genes.csv").gene
assert X.shape == (len(lab), len(sg)); col = {x: i for i, x in enumerate(sg)}
grp = np.array([T.index(t) for t in lab.tumour.values]) * 2 + lab.malignant.values.astype(int); n_grp = np.bincount(grp, minlength=2 * nT).astype(float)
Ntot = len(lab); RS = np.zeros((len(G), 2 * nT)); SM = np.zeros((len(G), 2 * nT)); TIE = np.zeros(len(G))
for i, gname in enumerate(G):
    x = np.asarray(X[:, col[gname]].todense()).ravel(); r = stats.rankdata(x)
    RS[i] = np.bincount(grp, weights=r, minlength=2 * nT); SM[i] = np.bincount(grp, weights=x, minlength=2 * nT)
    _, cnt = np.unique(x, return_counts=True); TIE[i] = (cnt.astype(float) ** 3 - cnt).sum()
def m_spot(s):
    sel = np.zeros(2 * nT, bool)
    for t in range(nT): sel[2 * t + (1 if s[t] > 0 else 0)] = True       # groups called malignant under this swap
    n1 = n_grp[sel].sum(); n2 = Ntot - n1; U = RS[:, sel].sum(axis=1) - n1 * (n1 + 1) / 2
    sd = np.sqrt(n1 * n2 / 12 * ((Ntot + 1) - TIE / (Ntot * (Ntot - 1)))); z = (U - n1 * n2 / 2) / sd
    eff = (SM[:, sel].sum(axis=1) / n1 - SM[:, ~sel].sum(axis=1) / n2) / np.log(2)
    return 2 * stats.norm.sf(np.abs(z)), eff
def call_spot(p, eff):            # only the candidates were kept at spot level: family size of the genome, rank among the candidates, which is conservative
    p = np.nan_to_num(p, nan=1.0); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum.accumulate((p[o] * NFAM / np.arange(1, len(p) + 1))[::-1])[::-1]
    return (q < 0.05) & (eff > 0), (q < 0.05) & (eff < 0)
METHODS = {"DepSpace, tumour as unit (paired, n = 10)": m_tumour, f"Section as unit (paired, n = {LR.shape[1]})": m_section,
           f"Unpaired pseudobulk ({LR.shape[1]} against {LR.shape[1]} profiles)": m_unpaired, f"Spot-level rank-sum ({Ntot:,} spots)": m_spot}
rows, calls = [], {}
for k, f in METHODS.items():
    cl = call_spot if f is m_spot else call
    u, dn = cl(*f(flips[0])); calls[k] = pd.DataFrame(dict(up=u, down=dn), index=G)
    null = np.array([sum(x.sum() for x in cl(*f(s))) for s in flips[1:-1]])     # the last swap is the mirror image of the data
    su, sd_ = score(G[u], 1), score(G[dn], -1)
    if f is m_tumour: assert (int(u.sum()), int(dn.sum())) == (182, 27), (u.sum(), dn.sum())
    rows.append(dict(method=k, called_enriched=int(u.sum()), called_depleted=int(dn.sum()),
                     enriched_higher_in_core=su["same_direction"], enriched_measured=su["measured_in_replication"], enriched_share=su["same_direction_share"], enriched_all_three=su["all_three_patients"],
                     depleted_lower_in_core=sd_["same_direction"], depleted_measured=sd_["measured_in_replication"], depleted_share=sd_["same_direction_share"],
                     null_swaps=len(null), null_median_calls=float(np.median(null)), null_mean_calls=round(null.mean(), 1), null_95th_calls=float(np.percentile(null, 95)),
                     null_share_swaps_with_any_call=round((null > 0).mean(), 3), null_share_swaps_reaching_observed=round((null >= u.sum() + dn.sum()).mean(), 4)))
    print(k, "done", flush=True)
T2 = pd.DataFrame(rows); T2.to_csv(B / "benchmark_statistical_unit.csv", index=False)
pd.concat(calls, axis=1).to_csv(B / "benchmark_calls_by_method.csv")
# genes called by a baseline and not by DepSpace: do they replicate?
ref = calls[list(METHODS)[0]]; extra = []
for k in list(METHODS)[1:]:
    eu, ed = G[calls[k].up & ~ref.up], G[calls[k].down & ~ref.down]
    extra.append(dict(method=k, extra_enriched=len(eu), **{f"extra_enriched_{a}": b for a, b in score(eu, 1).items()}, extra_depleted=len(ed), **{f"extra_depleted_{a}": b for a, b in score(ed, -1).items()},
                      missed_enriched=int((ref.up & ~calls[k].up).sum()), missed_depleted=int((ref.down & ~calls[k].down).sum())))
T3 = pd.DataFrame(extra); T3.to_csv(B / "benchmark_extra_calls.csv", index=False)
base = score(G, 1); print("all candidates:", base)
pd.set_option("display.width", 280, "display.max_columns", 40, "display.max_colwidth", 60)
print(T1.to_string()); print(T2.T.to_string()); print(T3.T.to_string())
