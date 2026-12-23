"""Benchmark, DeepDEP (Chiu et al., Sci Adv 2021), expression-only model (model_exp_paper.h5 from Code Ocean capsule 7914207).
The model was saved with Keras 1.2.2, which current TensorFlow does not load, so the weights are read with h5py and the forward pass
(dense layers and concatenation only) is run in numpy. Input: malignant and normal pseudobulk profiles of each tumour as log2(CPM + 1),
the 6,016 genes the model expects, missing genes filled with the cell-line mean as Prep4DeepDEP does. Predictions for every candidate
that has a functional fingerprint. Reference: median CRISPR effect in the glioblastoma lines.
NOT YET RUN: the model file has to be downloaded by hand (the site refuses scripted downloads)."""
import sys, json, numpy as np, pandas as pd, h5py
from pathlib import Path
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent; B = ROOT / "05_results/benchmark_v1"; D = B / "deepdep"; RUN = ROOT / "05_results/depspace_clitest"
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else D / "model_exp_paper.h5"
if not MODEL.exists(): sys.exit(f"model file not found: {MODEL}")
ACT = dict(relu=lambda x: np.maximum(x, 0), linear=lambda x: x, sigmoid=lambda x: 1 / (1 + np.exp(-x)), tanh=np.tanh)
def load_model(path):
    f = h5py.File(path, "r"); cfg = json.loads(f.attrs["model_config"] if isinstance(f.attrs["model_config"], str) else f.attrs["model_config"].decode()); W = {}
    g = f["model_weights"] if "model_weights" in f else f
    for name in g:
        ws = [np.array(g[name][w if isinstance(w, str) else w.decode()]) for w in g[name].attrs.get("weight_names", [])]
        if ws: W[name] = ws
    return cfg, W
def run(cfg, W, inputs):
    """inputs: dict input-layer name -> array. Walks the functional graph in the saved order."""
    out = {}
    for L in cfg["config"]["layers"]:
        nm, cls, c = L["name"], L["class_name"], L["config"]; src = [n[0] for n in L["inbound_nodes"][0]] if L["inbound_nodes"] else []
        if cls == "InputLayer": out[nm] = inputs[nm]
        elif cls == "Dense": out[nm] = ACT[c["activation"]](out[src[0]] @ W[nm][0] + W[nm][1])
        elif cls in ("Merge", "Concatenate"): out[nm] = np.concatenate([out[s] for s in src], axis=1)
        elif cls in ("Dropout", "Activation") and cls == "Dropout": out[nm] = out[src[0]]
        else: raise NotImplementedError(f"layer type {cls} ({nm})")
    return out[cfg["config"]["output_layers"][0][0]], [l[0] for l in cfg["config"]["input_layers"]]
cfg, W = load_model(MODEL); print("layers:", [(l["name"], l["class_name"]) for l in cfg["config"]["layers"]]); print("inputs:", cfg["config"]["input_layers"], {k: [w.shape for w in v] for k, v in W.items()})
ex = pd.read_csv(D / "ccle_exp_for_missing_value_6016__exp.index.csv", index_col=0); sec = pd.read_csv(B / "sections.csv").set_index("section").tumour
prof = {}
for cl in ("malignant", "normal"):
    p = pd.read_parquet(B / f"pseudobulk_{cl}.parquet"); p = p.T.groupby(sec.reindex(p.columns).values).mean().T           # CP10k, sections averaged within tumour
    x = np.log2(p * 100 + 1).reindex(ex.Gene.values); print(cl, "genes of the 6,016 missing from the sections:", int(x.isna().all(1).sum()))
    prof[cl] = x.apply(lambda col: col.fillna(pd.Series(ex.Mean.values, ex.Gene.values)))
fp = pd.read_csv(D / "gene_fingerprints_CGP__fingerprint.csv", index_col=0, low_memory=False); fp.columns = fp.iloc[0].values; fp = fp.iloc[1:].set_index("GeneSet").astype(np.float32)
cand = pd.read_csv(RUN / "candidates.csv").gene; dep = [g for g in pd.unique(cand) if g in fp.columns]; F = fp[dep].T.values; print("candidates with a fingerprint:", len(dep), "of", cand.nunique(), "| fingerprint features", F.shape[1])
first = cfg["config"]["input_layers"]; names = [l[0] for l in first]; dims = {n: next(l for l in cfg["config"]["layers"] if l["name"] == n)["config"]["batch_input_shape"][1] for n in names}
n_exp = next(n for n in names if dims[n] == 6016); n_fp = next(n for n in names if dims[n] == F.shape[1])
P = {}
for cl, x in prof.items():
    for tm in x.columns: P[(cl, tm)] = run(cfg, W, {n_exp: np.repeat(x[tm].values[None, :].astype(np.float32), len(dep), 0), n_fp: F})[0].ravel()
P = pd.DataFrame(P, index=dep); P.to_csv(D / "deepdep_predicted_effect.csv")
gt = pd.read_csv(RUN / "gene_table.csv").drop_duplicates("gene").set_index("gene"); obs = gt.median_effect.reindex(dep); m = P["malignant"].mean(1); nrm = P["normal"].mean(1); ok = obs.notna()
print("candidates with observed effect:", int(ok.sum())); print("predicted (malignant) against observed median effect: Pearson r = %.3f, Spearman = %.3f" % (stats.pearsonr(m[ok], obs[ok])[0], stats.spearmanr(m[ok], obs[ok])[0]))
print("malignant against normal profile, same genes: Pearson r = %.3f; mean absolute difference = %.4f; range of predictions across genes = %.3f" % (stats.pearsonr(m, nrm)[0], float((m - nrm).abs().mean()), float(m.max() - m.min())))
ec = pd.read_csv(RUN / "enrichment_candidates.csv", index_col=0); enr = ec.index[(ec.t_q_strict < 0.05) & (ec.log2fc_strict > 0)]; d = (P["malignant"] - P["normal"]); t, p = stats.ttest_1samp(d.values, 0, axis=1)
print("genes predicted more essential in malignant than normal profiles (paired over tumours, p < 0.05, uncorrected):", int(((p < 0.05) & (t < 0)).sum()), "| among DepSpace's 182 enriched:", int(((p < 0.05) & (t < 0) & d.index.isin(enr)).sum()), "of", int(d.index.isin(enr).sum()))
pd.DataFrame(dict(observed_median_effect=obs, predicted_malignant=m, predicted_normal=nrm, t_malignant_minus_normal=t, p=p, depspace_enriched=d.index.isin(enr)), index=dep).to_csv(B / "benchmark_deepdep.csv")
