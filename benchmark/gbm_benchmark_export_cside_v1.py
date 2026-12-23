"""Benchmark, C-SIDE input. For each of the 32 paired sections writes the raw counts of the candidates,
the total count of every spot, the spot coordinates and the spot class (malignant or normal spots only)."""
import numpy as np, pandas as pd, scipy.sparse as sp, scipy.io as sio
from pathlib import Path
from depspace import genes, readers, spatial
from depspace.config import load_config
from depspace.cli import _sections

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "05_results/benchmark_v1/cside_input"; OUT.mkdir(exist_ok=True)
cfg = load_config(ROOT / "depspace/examples/gbm_config_clitest.yaml"); cfg.root = str(ROOT)
cand = set(pd.read_csv(ROOT / "05_results/depspace_clitest/enrichment_candidates.csv").gene)
keep_sections = set(pd.read_csv(ROOT / "05_results/benchmark_v1/sections.csv").section)
sm = spatial.read_state_map(cfg.path(cfg.spatial.state_map))
for path in _sections(cfg):
    if path.stem not in keep_sections: continue
    obs, ab, _ = readers.read_section(path, cfg.spatial.reader, cfg.path(cfg.spatial.abundance_table))
    spots, _ = spatial.classify_spots(obs, ab, sm, cfg.spatial.malignant_cut, cfg.spatial.normal_cut)
    names, M = readers.read_expression(path, cfg.spatial.reader, cfg.spatial.identifier)
    names = pd.Index(genes.normalise(names, cfg.spatial.identifier)); dup = names.duplicated(keep="first")
    ci = np.flatnonzero((~dup) & names.isin(cand)); M = sp.csr_matrix(M)
    cls = spots["spot_class"].values; keep = np.isin(cls, ["malignant", "normal"])
    xy = [c for c in (("x", "y"), ("array_col", "array_row")) if set(c) <= set(obs.columns)][0]
    meta = pd.DataFrame(dict(spot=[f"s{i}" for i in range(int(keep.sum()))], x=np.asarray(obs[xy[0]])[keep], y=np.asarray(obs[xy[1]])[keep],
                             nUMI=np.asarray(M.sum(axis=1)).ravel()[keep], malignant=(cls[keep] == "malignant").astype(int)))
    sio.mmwrite(str(OUT / f"{path.stem}.mtx"), sp.coo_matrix(M[keep][:, ci].T).astype(np.int32))      # genes by spots
    meta.to_csv(OUT / f"{path.stem}_spots.csv", index=False)
    print(path.stem, meta.shape[0], int(meta.malignant.sum()), flush=True)
pd.Series(names[ci]).to_csv(OUT / "genes.csv", index=False, header=["gene"])
