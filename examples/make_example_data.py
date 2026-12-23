"""Write a small simulated data set that runs every stage of depspace in under a minute.

The data are simulated, so they carry no patient information and can be shared freely.
The simulation plants a known answer: 150 genes are lineage dependencies, 50 of them are
higher in malignant spots and 15 are lower. A correct run recovers these (see the README).

    python make_example_data.py          # writes example_data/ beside this file
"""
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad
from scipy.sparse import csr_matrix

rng = np.random.default_rng(0)
OUT = Path(__file__).resolve().parent / "example_data"; OUT.mkdir(exist_ok=True)

# ---- screen: 60 models by 600 genes -------------------------------------------------
N_GENE, N_IN, N_OTHER = 600, 20, 40
genes = [f"GENE{i:04d}" for i in range(1, N_GENE + 1)]
cols = [f"{g} ({i})" for i, g in enumerate(genes, 1)]          # the DepMap column format
kind = np.array(["pan"] * 60 + ["candidate"] * 150 + ["none"] * 390)
models = [f"ACH-{i:06d}" for i in range(1, N_IN + N_OTHER + 1)]
lineage = ["Example Tumour"] * N_IN + ["Other Tumour"] * N_OTHER
share_in = np.where(kind == "pan", 0.97, np.where(kind == "candidate", 0.45, 0.02))
share_out = np.where(kind == "pan", 0.97, np.where(kind == "candidate", 0.25, 0.02))
share = np.vstack([np.tile(share_in, (N_IN, 1)), np.tile(share_out, (N_OTHER, 1))])
dep = rng.random(share.shape) < share
effect = np.where(dep, rng.normal(-1.0, 0.2, share.shape), rng.normal(0.0, 0.15, share.shape))
prob = np.clip(np.where(dep, rng.normal(0.9, 0.05, share.shape), rng.normal(0.08, 0.05, share.shape)), 0, 1)
pd.DataFrame(effect.round(4), index=models, columns=cols).to_csv(OUT / "gene_effect.csv")
pd.DataFrame(prob.round(4), index=models, columns=cols).to_csv(OUT / "gene_dependency.csv")
pd.DataFrame({"ModelID": models, "OncotreeSubtype": lineage}).to_csv(OUT / "model.csv", index=False)
pd.DataFrame({"Essentials": np.array(cols)[kind == "pan"]}).to_csv(OUT / "common_essential.csv", index=False)

# ---- spatial: 8 tumours, one section each, 500 spots by 600 genes ---------------------
states = {"Tumour state A": "malignant", "Tumour state B": "malignant", "Neuron": "normal",
          "Oligodendrocyte": "normal", "Macrophage": "immune", "Endothelial": "vascular"}
pd.DataFrame({"state": list(states), "class": list(states.values())}).to_csv(OUT / "state_map.csv", index=False)
cand = np.where(kind == "candidate")[0]
up, down = cand[:50], cand[50:65]
fold = np.ones(N_GENE); fold[up] = 1.7; fold[down] = 0.6
base = rng.gamma(2.0, 1.0, N_GENE)
# 120 genes outside the candidate set move the other way, so that the total count of a spot does not
# change with tumour content and the genes planted as flat stay flat after depth scaling
comp = np.where(kind == "none")[0][:120]
fold[comp] = 1 - (base[up] * 0.7).sum() / base[comp].sum() + (base[down] * 0.4).sum() / base[comp].sum()
truth = pd.DataFrame({"gene": genes, "screen_class": kind, "spatial_truth": "flat"})
truth.loc[up, "spatial_truth"] = "higher in malignant"; truth.loc[down, "spatial_truth"] = "lower in malignant"
truth.to_csv(OUT / "planted_truth.csv", index=False)

rows = []
for t in range(1, 9):
    name = f"T{t}-section1"
    gx, gy = np.meshgrid(np.arange(25), np.arange(20)); gx, gy = gx.ravel(), gy.ravel()
    n = gx.size
    purity = np.clip((gx - 4) / 16 + rng.normal(0, 0.05, n), 0, 1)       # brain at the left, tumour at the right
    ab = np.column_stack([purity * 6, purity * 4, (1 - purity) * 6, (1 - purity) * 4,
                          np.full(n, 0.5), np.full(n, 0.3)]) * rng.lognormal(0, 0.15, (n, 6))
    tumour_effect = rng.lognormal(0, 0.2, N_GENE)
    mean = base * tumour_effect * (1 + purity[:, None] * (fold - 1)[None, :])
    counts = rng.poisson(mean).astype(np.float32)
    spots = [f"{name}_{i:04d}" for i in range(n)]
    a = ad.AnnData(X=csr_matrix(counts), obs=pd.DataFrame(index=spots), var=pd.DataFrame(index=genes))
    a.obsm["spatial"] = np.column_stack([gx, gy]).astype(float)
    a.write_h5ad(OUT / f"{name}.h5ad")
    rows.append(pd.DataFrame(ab.round(3), index=spots, columns=list(states)))
pd.concat(rows).to_csv(OUT / "state_abundance.csv", index_label="spot")
print("wrote", OUT, "|", sum(f.stat().st_size for f in OUT.iterdir()) // 1024, "KB")
