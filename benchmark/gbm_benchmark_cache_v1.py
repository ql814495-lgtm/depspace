"""Benchmark, step 1: rebuild the stage 3 inputs once and keep what the package throws away.
Same sections, cuts and floor as the depspace run in depspace_clitest. Saved per section: the malignant and
normal pseudobulk profiles, spot counts, and the spot-level log-normalised expression of the candidates."""
import sys, numpy as np, pandas as pd, scipy.sparse as sp
from pathlib import Path
from depspace import enrich, genes, readers, spatial
from depspace.config import load_config
from depspace.cli import _sections

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "05_results/benchmark_v1"
cfg = load_config(ROOT / "depspace/examples/gbm_config_clitest.yaml"); cfg.root = str(ROOT)   # the file names the root of another machine
cand = set(pd.read_csv(ROOT / "05_results/depspace_clitest/enrichment_candidates.csv").gene)
sm = spatial.read_state_map(cfg.path(cfg.spatial.state_map))
want = cfg.spatial.gene_space
use = [p for p in _sections(cfg) if readers.gene_space(p, cfg.spatial.reader) == want]
print(len(use), "sections of gene space", want, flush=True)
gi, mal_p, nor_p, meta, blocks, labels = None, {}, {}, [], [], []
for i, path in enumerate(use, 1):
    obs, ab, _ = readers.read_section(path, cfg.spatial.reader, cfg.path(cfg.spatial.abundance_table))
    spots, _ = spatial.classify_spots(obs, ab, sm, cfg.spatial.malignant_cut, cfg.spatial.normal_cut)
    names, M = readers.read_expression(path, cfg.spatial.reader, cfg.spatial.identifier)
    names = pd.Index(genes.normalise(names, cfg.spatial.identifier)); dup = names.duplicated(keep="first")
    mal = spots["spot_class"].values == "malignant"; nor = spots["spot_class"].values == "normal"
    if mal.sum() < cfg.spatial.min_spots_per_class or nor.sum() < cfg.spatial.min_spots_per_class: continue
    a, b = enrich.pseudobulk(M, mal), enrich.pseudobulk(M, nor)
    if gi is None: gi = names[~dup]; ci = np.flatnonzero((~dup) & names.isin(cand)); cnames = names[ci]
    assert names[~dup].equals(gi)
    mal_p[path.stem], nor_p[path.stem] = a[~dup], b[~dup]
    tum = readers.tumour_of(path.stem, cfg.spatial.tumour_pattern)
    meta.append(dict(section=path.stem, tumour=tum, n_malignant=int(mal.sum()), n_normal=int(nor.sum())))
    M = sp.csr_matrix(M); keep = mal | nor; tot = np.asarray(M.sum(axis=1)).ravel()[keep]
    X = sp.csr_matrix(M[keep][:, ci], dtype=np.float32); X = sp.diags(1e4 / np.maximum(tot, 1)).dot(X); X.data = np.log1p(X.data)
    blocks.append(X.astype(np.float32)); labels.append(pd.DataFrame(dict(section=path.stem, tumour=tum, malignant=mal[keep])))
    print(i, path.stem, int(mal.sum()), int(nor.sum()), flush=True)
pd.DataFrame(meta).to_csv(OUT / "sections.csv", index=False)
pd.DataFrame(mal_p, index=gi).to_parquet(OUT / "pseudobulk_malignant.parquet"); pd.DataFrame(nor_p, index=gi).to_parquet(OUT / "pseudobulk_normal.parquet")
sp.save_npz(OUT / "spots_candidates_lognorm.npz", sp.vstack(blocks).tocsc()); pd.concat(labels).to_parquet(OUT / "spots_labels.parquet")
pd.Series(cnames).to_csv(OUT / "spots_candidates_genes.csv", index=False, header=["gene"])
print("done", len(meta), "sections", flush=True)
