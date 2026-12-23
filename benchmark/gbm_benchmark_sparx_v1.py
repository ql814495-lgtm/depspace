"""Benchmark, SpaRx (code from github.com/QSong-github/SpaRx, model.py unchanged). The authors' example data are no longer online, so the
source domain is rebuilt from public data: DepMap 24Q2 expression of the cell lines screened in GDSC2, labelled sensitive (AUC below the
drug's median) or resistant. Target domain: all malignant and normal spots of one tumour, spatial 10-nearest-neighbour graph within section.
One model per drug and tumour, trained with the repository's default settings; the checkpoint with the lowest training loss is used
because the spots have no response labels."""
import sys, time, numpy as np, pandas as pd, scipy.io as sio, scipy.sparse as sp, torch
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
ROOT = Path(__file__).resolve().parent.parent; B = ROOT / "05_results/benchmark_v1"; DL = ROOT / "01_depmap/benchmark_downloads"; OUT = B / "sparx"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(B / "tools/sparx_src/SpaRx")); from model import TLModel
DRUGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Palbociclib", "Ribociclib", "Dinaciclib", "Daporinad", "Temozolomide"]
TUM = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] not in ("", "all") else None; EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 100; NG = 2000; SEED = 42
CFG = dict(Name="gbm", MODEL=dict(Conv="TransformerConv", num_classes=2, INPUT_DIM=NG, NUM_HIDDENS=[512, 64]), Use_CUDA=False,
           TRAIN=dict(lr=1e-3, Momentum=0.9, Weight_decay=5e-5, grad_clip=5, Save_path=str(OUT / "checkpoint")))
sec = pd.read_csv(B / "sections.csv"); sgenes = pd.read_csv(B / "beyondcell_input/genes.csv").gene.values
cache = OUT / "celllines.parquet"
if cache.exists(): E = pd.read_parquet(cache)
else:
    E = pd.read_csv(DL / "OmicsExpressionProteinCodingGenesTPMLogp1_24Q2.csv", index_col=0); E.columns = [c.split(" (")[0] for c in E.columns]; E = E.loc[:, ~E.columns.duplicated()]
    mdl = pd.read_csv(DL / "Model_24Q2.csv").dropna(subset=["SangerModelID"]).drop_duplicates("SangerModelID").set_index("ModelID").SangerModelID
    E = E.loc[E.index.intersection(mdl.index)]; E.index = mdl.reindex(E.index).values; E.to_parquet(cache)
G = pd.read_parquet(DL / "GDSC2_fitted_dose_response.parquet")
pb = pd.read_parquet(B / "pseudobulk_malignant.parquet"); expressed = set(pb.index[pb.mean(1) > 0.05])
cand = [g for g in E.columns if g in expressed and g in set(sgenes)]; genes = list(E[cand].var().sort_values(ascending=False).index[:NG]); gi = pd.Index(sgenes).get_indexer(genes)
print("cell lines with expression and a Sanger id", E.shape[0], "| genes shared and expressed", len(cand), "| used", len(genes), flush=True)
z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6)
def knn_edges(X, k):
    idx = NearestNeighbors(n_neighbors=min(k, len(X))).fit(X).kneighbors(X, return_distance=False); return np.repeat(np.arange(len(X)), idx.shape[1]), idx.ravel()
def target(tm):
    Xs, ms, e0, e1, off = [], [], [], [], 0
    for s in sec.section[sec.tumour == tm]:
        m = sp.csr_matrix(sio.mmread(str(B / f"beyondcell_input/{s}.mtx"))); meta = pd.read_csv(B / f"beyondcell_input/{s}_spots.csv")
        tot = np.asarray(m.sum(0)).ravel(); x = np.log1p(m[gi].T.toarray() / np.maximum(tot, 1)[:, None] * 1e4); a, b = knn_edges(meta[["x", "y"]].values, 10)
        Xs.append(x); ms.append(meta.assign(section=s)); e0.append(a + off); e1.append(b + off); off += len(meta)
    return z(np.vstack(Xs)).astype(np.float32), pd.concat(ms, ignore_index=True), np.vstack([np.concatenate(e0), np.concatenate(e1)])
runs_file = OUT / f"sparx_runs{'_' + '_'.join(TUM) if TUM else ''}.csv"; rows = pd.read_csv(runs_file).to_dict('records') if runs_file.exists() else []; done = {(r['tumour'], r['drug']) for r in rows}
for tm in (TUM or list(pd.unique(sec.tumour))):
    tx, meta, tedge = target(tm); tar = Data(x=torch.tensor(tx), edge_index=torch.tensor(tedge, dtype=torch.long), y=torch.zeros(len(tx), dtype=torch.long))
    for drug in DRUGS:
        if (tm, drug) in done: continue
        t0 = time.time(); torch.manual_seed(SEED); np.random.seed(SEED)
        d = G[G.DRUG_NAME == drug].groupby("SANGER_MODEL_ID").AUC.mean(); d = d[d.index.isin(E.index)]; y = (d < d.median()).astype(int).values      # 1 = sensitive
        sx = z(E.loc[d.index, genes].values).astype(np.float32); a, b = knn_edges(PCA(30, random_state=SEED).fit_transform(sx), 10)
        tr, te = train_test_split(range(len(y)), test_size=0.2, random_state=SEED)
        src = Data(x=torch.tensor(sx), edge_index=torch.tensor(np.vstack([a, b]), dtype=torch.long), y=torch.tensor(y, dtype=torch.long)); src.train_mask = tr
        model = TLModel(CFG); best, state = 1e9, None
        for ep in range(EPOCHS):
            model.set_input(src, tar); model.update_parameters(); loss = model.get_current_loss()["overall_loss"].item()
            if loss < best: best, state = loss, {k: v.clone() for k, v in model.model.state_dict().items()}
        model.model.load_state_dict(state); model.model.eval()
        with torch.no_grad():
            ps = torch.softmax(model.model(src.x, src.edge_index, src.x, src.edge_index)[0], 1)[:, 1].numpy(); pt = torch.softmax(model.model(tar.x, tar.edge_index, tar.x, tar.edge_index)[0], 1)[:, 1].numpy()
        acc_tr, acc_te = ((ps[tr] > 0.5) == y[tr]).mean(), ((ps[te] > 0.5) == y[te]).mean(); mal = meta.malignant.values == 1
        meta.assign(p_sensitive=pt)[["section", "spot", "malignant", "p_sensitive"]].to_parquet(OUT / f"spots_{tm}_{drug}.parquet")
        rows.append(dict(tumour=tm, drug=drug, cell_lines=len(y), source_accuracy_train=round(acc_tr, 3), source_accuracy_heldout=round(acc_te, 3), spots=len(pt),
                         share_sensitive_malignant=round((pt[mal] > 0.5).mean(), 4), share_sensitive_normal=round((pt[~mal] > 0.5).mean(), 4),
                         mean_p_malignant=round(float(pt[mal].mean()), 4), mean_p_normal=round(float(pt[~mal].mean()), 4), minutes=round((time.time() - t0) / 60, 1)))
        print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(runs_file, index=False)
