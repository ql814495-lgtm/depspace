"""Readers for the spatial side of the input contract.

Two readers are provided. ``dejong_h5ad`` reads an AnnData file that carries
cell-state abundances as extra variables beside gene expression, which is how
the GBM-Space atlas deposits them. ``generic`` reads an expression object and a
separate spot-by-state abundance table, which is what a user gets from running
a deconvolution tool themselves. Both return the same two frames, so the rest
of the pipeline does not know which was used.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


def _h5_strings(dset):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in dset[:]])


def _h5_categorical(group, n):
    cats = _h5_strings(group["categories"])
    codes = group["codes"][:]
    return cats[codes] if len(codes) == n else np.repeat(cats[codes[0]], n)


def read_dejong_h5ad(path):
    """Return (obs, abundance, extra) for one section of a GBM-Space-style file.

    ``extra`` holds the other non-expression feature blocks, such as niche
    abundances and histopathology overlap, each column prefixed by its block.
    """
    import h5py
    from scipy.sparse import csr_matrix

    path = Path(path)
    with h5py.File(path, "r") as f:
        var_names = _h5_strings(f["var"]["_index"])
        ft = f["var"]["feature_types"]
        cats = _h5_strings(ft["categories"])
        kind = cats[ft["codes"][:]]

        obs_names = _h5_strings(f["obs"]["_index"])
        n_obs = obs_names.shape[0]
        obs = pd.DataFrame({"spot": obs_names})
        for c in ("array_row", "array_col", "in_tissue"):
            if c in f["obs"]:
                obs[c] = f["obs"][c][:]
        if "sample_name" in f["obs"]:
            obs["section"] = _h5_categorical(f["obs"]["sample_name"], n_obs)
        else:
            obs["section"] = path.stem
        if "spatial" in f.get("obsm", {}):
            xy = f["obsm"]["spatial"][:]
            obs["x"], obs["y"] = xy[:, 0], xy[:, 1]

        want = np.where(kind != "Gene Expression")[0]
        X = f["X"]
        n_var = int(X.attrs["shape"][1])
        m = csr_matrix((X["data"][:], X["indices"][:], X["indptr"][:]),
                       shape=(n_obs, n_var))
        block = np.asarray(m[:, want].todense())

    cols, kinds = var_names[want], kind[want]
    abundance = pd.DataFrame(block[:, kinds == "Cell state abundances"],
                             columns=cols[kinds == "Cell state abundances"])
    extra = {}
    for label in sorted(set(kinds) - {"Cell state abundances"}):
        sel = kinds == label
        prefix = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        extra[prefix] = pd.DataFrame(block[:, sel], columns=cols[sel])
    return obs, abundance, extra


def read_generic(expression_path, abundance_path):
    """Return (obs, abundance, extra) from an expression object and an abundance table.

    The abundance table is spots by states, its first column holding the spot
    identifier. Coordinates are taken from the expression object when it has
    them, so that the spatial statistics can run.
    """
    import anndata as ad

    ab = pd.read_csv(abundance_path, index_col=0)
    adata = ad.read_h5ad(expression_path)
    obs = pd.DataFrame({"spot": adata.obs_names.astype(str)})
    obs["section"] = Path(expression_path).stem
    if "spatial" in adata.obsm:
        xy = np.asarray(adata.obsm["spatial"])
        obs["x"], obs["y"] = xy[:, 0], xy[:, 1]
    ab = ab.reindex(obs["spot"].values)
    missing = int(ab.isna().all(axis=1).sum())
    if missing:
        raise ValueError(f"{missing} spots of {expression_path} have no row in "
                         f"{abundance_path}; the two files must cover the same spots")
    return obs, ab.reset_index(drop=True), {}


def read_tenx_h5(path):
    """Return (obs, abundance, extra) for one 10x Visium section.

    A filtered feature-barcode matrix carries no deconvolution, so the
    abundance frame comes back empty and spot classification cannot run on it.
    What such a section supports is the section-level contrast, where the
    region label belongs to the whole section rather than to each spot.
    """
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        g = f["matrix"]
        n_gene, n_spot = (int(v) for v in g["shape"][:])
        barcodes = _h5_strings(g["barcodes"])
    obs = pd.DataFrame({"spot": barcodes, "section": path.stem})
    return obs, pd.DataFrame(index=range(n_spot)), {}


def read_expression(path, reader: str = "dejong_h5ad", identifier: str = "symbol"):
    """Return (gene_names, matrix) for one section, the matrix spots by genes.

    Stage 2 needs the inferred abundances and stage 3 needs the counts, and a
    reader that returned only the first would send stage 3 back to the file to
    open it a second way. Both come from the same reader name so that a cohort
    is described once in the configuration.
    """
    import h5py
    from scipy.sparse import csr_matrix

    path = Path(path)
    if reader == "dejong_h5ad":
        with h5py.File(path, "r") as f:
            var_names = _h5_strings(f["var"]["_index"])
            ft = f["var"]["feature_types"]
            cats = _h5_strings(ft["categories"])
            kind = cats[ft["codes"][:]]
            X = f["X"]
            n_obs = int(f["obs"]["_index"].shape[0])
            n_var = int(X.attrs["shape"][1]) if "shape" in X.attrs else len(var_names)
            m = csr_matrix((X["data"][:], X["indices"][:], X["indptr"][:]),
                           shape=(n_obs, n_var))
        keep = np.where(kind == "Gene Expression")[0]
        return var_names[keep], m[:, keep].tocsr()

    if reader == "tenx_h5":
        with h5py.File(path, "r") as f:
            g = f["matrix"]
            n_gene, n_spot = (int(v) for v in g["shape"][:])
            m = csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]),
                           shape=(n_spot, n_gene))
            feat = g["features"]
            sym = _h5_strings(feat["name"])
            eid = _h5_strings(feat["id"])
            ftype = _h5_strings(feat["feature_type"])
        keep = np.where(ftype == "Gene Expression")[0]
        names = eid[keep] if identifier == "ensembl" else sym[keep]
        return names, m[:, keep].tocsr()

    if reader == "generic":
        import anndata as ad
        adata = ad.read_h5ad(path)
        from scipy.sparse import issparse
        X = adata.X if issparse(adata.X) else csr_matrix(adata.X)
        return np.asarray(adata.var_names, dtype=object), X.tocsr()

    raise ValueError(f"unknown reader {reader!r}; "
                     "it is one of dejong_h5ad, tenx_h5, generic")


READERS = {"dejong_h5ad": read_dejong_h5ad,
           "tenx_h5": read_tenx_h5,
           "generic": read_generic}


def gene_space(path, reader: str = "dejong_h5ad") -> int:
    """How many gene-expression features a section carries, read without the matrix.

    Cohorts can mix platforms, and a whole-transcriptome section and a
    probe-based one are not comparable, so the caller needs this before
    deciding which sections belong in one contrast.
    """
    import h5py
    path = Path(path)
    if reader == "dejong_h5ad":
        with h5py.File(path, "r") as f:
            ft = f["var"]["feature_types"]
            kind = _h5_strings(ft["categories"])[ft["codes"][:]]
        return int((kind == "Gene Expression").sum())
    if reader == "tenx_h5":
        with h5py.File(path, "r") as f:
            ftype = _h5_strings(f["matrix"]["features"]["feature_type"])
        return int((ftype == "Gene Expression").sum())
    if reader == "generic":
        import anndata as ad
        return int(ad.read_h5ad(path, backed="r").n_vars)
    raise ValueError(f"unknown reader {reader!r}")


def read_section(path, reader: str = "dejong_h5ad", abundance_path=None):
    """Dispatch to the configured reader and return (obs, abundance, extra)."""
    if reader not in READERS:
        raise ValueError(f"unknown reader {reader!r}; "
                         f"it is one of {', '.join(sorted(READERS))}")
    if reader == "generic":
        if abundance_path is None:
            raise ValueError("the generic reader needs spatial.abundance_table")
        return read_generic(path, abundance_path)
    return READERS[reader](path)


def tumour_of(section_name: str, pattern: str) -> str:
    """Pull the tumour identifier out of a section name with a named group."""
    m = re.match(pattern, str(section_name))
    if not m or "tumour" not in (m.groupdict() or {}):
        return str(section_name)
    return m.group("tumour")
