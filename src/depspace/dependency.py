"""Stage 1, the dependency prior.

A gene enters the candidate set when a stated share of the cell lines of one
lineage depend on it and the gene sits outside the pan-essential set.

Two choices are worth stating because they decide what the stage returns. A
median gene effect would require most lines of the lineage to depend on the
gene, which holds for housekeeping-adjacent genes and excludes the subset
dependencies that make the better targets, so the median is reported as a
column and left out of the filter. Requiring the lineage to depend on a gene
more than other lineages do is left out for the same reason, since established
targets are subset dependencies elsewhere as well. Pan-essential genes are
removed instead by the share of other-lineage lines that depend on the gene,
which separates housekeeping genes from targets without penalising a gene for
being useful elsewhere. Tissue selectivity is established later, against a
normal reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from depspace.genes import normalise, drop_duplicate_genes, display_names


@dataclass
class DependencyResult:
    gene_table: pd.DataFrame
    candidates: pd.DataFrame
    models: pd.DataFrame
    sweep: pd.DataFrame
    log: list


_MATRIX_CACHE: dict = {}


def clear_cache() -> None:
    """Forget the loaded screen matrices. Call it to free memory between runs."""
    _MATRIX_CACHE.clear()


def _read_matrix(path: Path, identifier: str, log) -> pd.DataFrame:
    """Read a genes-by-models matrix, keeping it for later calls.

    A threshold sweep calls this stage once per setting, and the screen
    matrices run to hundreds of megabytes each, so re-reading them would
    dominate the running time and report a cost the method does not have. The
    cache is keyed on the file and its modification time, so an edited file is
    read again.
    """
    key = (str(path), path.stat().st_mtime_ns, identifier)
    if key in _MATRIX_CACHE:
        df = _MATRIX_CACHE[key]
        log.append(f"{path.name} already in memory, {df.shape[0]} models x {df.shape[1]} genes")
        return df
    size = path.stat().st_size / 1e6
    log.append(f"reading {path.name} ({size:.0f} MB)")
    df = pd.read_csv(path, index_col=0, low_memory=False)
    df.index = pd.Index([str(i).strip() for i in df.index], name="model_id")
    df.columns = normalise(df.columns, identifier)
    df, dropped = drop_duplicate_genes(df, axis=1)
    if dropped:
        log.append(f"  dropped {dropped} repeated gene names, kept the first of each")
    log.append(f"  {df.shape[0]} models x {df.shape[1]} genes")
    _MATRIX_CACHE[key] = df
    return df


def _read_gene_list(path: Path, identifier: str) -> set:
    raw = pd.read_csv(path)
    genes = set(normalise(raw.iloc[:, 0].dropna().astype(str), identifier))
    header = str(raw.columns[0])
    if header.upper().split(" (")[0] not in {"GENE", "ESSENTIALS", "UNNAMED: 0"}:
        genes |= set(normalise([header], identifier))
    return genes


def build_candidates(cfg) -> DependencyResult:
    """Run stage 1 and return the gene table, the candidate set and a sweep."""
    d = cfg.dependency
    log = []

    model = pd.read_csv(cfg.path(d.model_annotation), low_memory=False)
    for col in (d.model_id_column, d.lineage_column):
        if col not in model.columns:
            raise ValueError(f"{d.model_annotation} has no column {col!r}; "
                             f"it has {list(model.columns)[:12]} ...")
    sel = model[d.lineage_column].astype(str).str.strip() == d.lineage_value
    sub = model.loc[sel].copy()
    log.append(f"model annotation: {len(model)} models, "
               f"{len(sub)} with {d.lineage_column} == {d.lineage_value!r}")
    if not len(sub):
        raise ValueError(f"no model carries {d.lineage_value!r} in {d.lineage_column}; "
                         "check the spelling against the annotation file")

    raw_cols = pd.read_csv(cfg.path(d.gene_effect), index_col=0, nrows=0).columns
    display = display_names(raw_cols, d.identifier)
    effect = _read_matrix(cfg.path(d.gene_effect), d.identifier, log)
    in_lineage = [m for m in sub[d.model_id_column] if m in effect.index]
    other = [m for m in effect.index if m not in set(in_lineage)]
    log.append(f"lineage models with screen data: {len(in_lineage)}")
    log.append(f"other-lineage models with screen data: {len(other)}")
    if len(in_lineage) < 10:
        raise ValueError(f"only {len(in_lineage)} lineage models carry screen data, "
                         "too few for a stable dependent share")

    # No published convention imposes a per-gene coverage filter on a screen
    # matrix. Analyses define dependency per model by a gene-effect threshold
    # and report the share of models that meet it, or select genes by the
    # variance of their dependency score. A coverage filter of our own would
    # drop genes whose dependent share is estimated from fewer models but is
    # not biased, so the default imposes none and n_scored is reported instead,
    # which lets a reader judge the precision of each estimate.
    if d.min_scored is not None:
        min_scored = int(d.min_scored)
    elif d.min_scored_fraction:
        min_scored = int(round(d.min_scored_fraction * len(in_lineage)))
    else:
        min_scored = 1
    if min_scored > 1:
        log.append(f"coverage filter on: a gene must be scored in at least "
                   f"{min_scored} of {len(in_lineage)} lineage models")
    else:
        log.append("no coverage filter; n_scored is reported for every gene")

    eff_in, eff_out = effect.loc[in_lineage], effect.loc[other]

    prob_path = cfg.path(d.gene_dependency)
    if prob_path is not None and prob_path.is_file():
        prob = _read_matrix(prob_path, d.identifier, log)
        ids = [m for m in in_lineage if m in prob.index]
        oth = [m for m in other if m in prob.index]
        p_in = prob.loc[ids].reindex(columns=effect.columns)
        p_out = prob.loc[oth].reindex(columns=effect.columns)
        frac = (p_in > d.dependency_probability_cut).sum(axis=0) / p_in.notna().sum(axis=0)
        frac_other = (p_out > d.dependency_probability_cut).sum(axis=0) / p_out.notna().sum(axis=0)
        log.append(f"dependent share from dependency probability above "
                   f"{d.dependency_probability_cut}, {len(ids)} lineage and "
                   f"{len(oth)} other-lineage models")
        del prob, p_in, p_out
    else:
        frac = (eff_in < d.effect_cut).sum(axis=0) / eff_in.notna().sum(axis=0)
        frac_other = (eff_out < d.effect_cut).sum(axis=0) / eff_out.notna().sum(axis=0)
        log.append(f"dependent share from gene effect below {d.effect_cut}, "
                   "no dependency-probability file given")

    table = pd.DataFrame({
        "gene": effect.columns,
        "dependent_fraction": frac.reindex(effect.columns).values,
        "n_dependent": np.round(frac.reindex(effect.columns).values
                                * eff_in.notna().sum(axis=0).values),
        "n_scored": eff_in.notna().sum(axis=0).values,
        "median_effect": eff_in.median(axis=0).values,
        "min_effect": eff_in.min(axis=0).values,
        "other_dependent_fraction": frac_other.reindex(effect.columns).values,
        "other_median_effect": eff_out.median(axis=0).values,
    })
    table["selectivity"] = table["other_median_effect"] - table["median_effect"]
    table.insert(1, "symbol", [display.get(g, g) for g in table["gene"]])

    core = _read_gene_list(cfg.path(d.common_essential), d.identifier)
    table["core_essential"] = table["gene"].isin(core)
    log.append(f"common-essential controls: {len(core)} genes, "
               f"{int(table['core_essential'].sum())} of them carry a score")

    inferred_path = cfg.path(d.inferred_common_essential)
    if inferred_path is not None and inferred_path.is_file():
        inferred = _read_gene_list(inferred_path, d.identifier)
        table["inferred_common_essential"] = table["gene"].isin(inferred)
        log.append(f"inferred common essentials, reported only: {len(inferred)} genes")

    if d.restrict_to_genes:
        keep_to = {l.strip().upper() for l in
                   cfg.path(d.restrict_to_genes).read_text(encoding="utf-8").splitlines()
                   if l.strip()}
        table["in_restriction"] = table["gene"].isin(keep_to)
        log.append(f"restriction list: {len(keep_to)} genes, "
                   f"{int(table['in_restriction'].sum())} of them carry a score")
    else:
        table["in_restriction"] = True

    table = table.sort_values("dependent_fraction", ascending=False)

    scored = table.loc[table["in_restriction"]
                       & ~table["core_essential"]
                       & (table["n_scored"] >= min_scored)]
    log.append(f"outside the common-essential set and carrying a score: {len(scored)}"
               if min_scored <= 1 else
               f"outside the common-essential set and scored in at least "
               f"{min_scored} models: {len(scored)}")
    pool = scored.loc[scored["other_dependent_fraction"] <= d.max_other_dependent_fraction]
    log.append(f"after removing genes that more than "
               f"{d.max_other_dependent_fraction:.0%} of other-lineage models depend on: "
               f"{len(pool)}")

    grid = (0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
    sweep = pd.DataFrame({
        "min_dependent_fraction": grid,
        "n_models": [round(g * len(in_lineage)) for g in grid],
        "n_candidates": [int((pool["dependent_fraction"] >= g).sum()) for g in grid],
    })

    candidates = pool.loc[pool["dependent_fraction"] >= d.min_dependent_fraction].copy()
    log.append(f"threshold {d.min_dependent_fraction:.0%} "
               f"({round(d.min_dependent_fraction * len(in_lineage))} of "
               f"{len(in_lineage)} models): {len(candidates)} candidates")

    return DependencyResult(gene_table=table, candidates=candidates,
                            models=sub.loc[sub[d.model_id_column].isin(in_lineage)],
                            sweep=sweep, log=log)
