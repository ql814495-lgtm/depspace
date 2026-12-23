"""Threshold sensitivity.

Every stage carries a cut that was chosen rather than derived, and a result
that holds only at one setting is a result about the setting. This module
varies each cut and reports whether the finding stands, so a reader sees the
range over which it holds.

One pass over the sections builds a pseudobulk profile for every spot-level
setting, so the grid costs one read of each file. The cuts that act on gene
statistics or on section counts are then applied to those stored profiles.

The headline has two parts, which the grid scores separately. In the discovery
cohort the candidates are enriched in the malignant compartment, tested over
patients. In the replication cohort the enriched set sits higher in
tumour-rich regions than in infiltrated ones, against a background matched on
expression level.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from depspace.enrich import (benjamini_hochberg, matched_background_shift,
                              pseudobulk, log_ratio)


@dataclass
class Grid:
    """The settings the grid varies. Each is a cut chosen rather than derived."""

    spot_cuts: Sequence[float] = (0.30, 0.40, 0.50, 0.60)
    references: Sequence[str] = ("strict", "lenient")
    min_spots: Sequence[int] = (10, 20, 50)
    min_dependent_fraction: Sequence[float] = (0.10, 0.15, 0.20)
    max_other_dependent_fraction: Sequence[float] = (0.35, 0.90)

    def settings(self):
        return list(itertools.product(self.spot_cuts, self.references, self.min_spots,
                                      self.min_dependent_fraction,
                                      self.max_other_dependent_fraction))

    def __len__(self):
        return len(self.settings())


def score_setting(profiles: dict, counts: pd.DataFrame, gene_index,
                  gene_table: pd.DataFrame, replication: pd.DataFrame,
                  spot_cut: float, reference: str, min_spots: int,
                  min_frac: float, max_other: float,
                  q_cut: float = 0.05, n_draws: int = 500, seed: int = 0) -> dict:
    """Score one combination of cuts.

    Returns the number of candidates enriched in the malignant compartment and
    the matched-background replication statistics for that enriched set.
    """
    usable = [f for f in counts["file"]
              if (f, spot_cut, reference) in profiles
              and counts.loc[counts["file"] == f, f"n_malignant_{spot_cut}"].iloc[0] >= min_spots
              and counts.loc[counts["file"] == f, f"n_{reference}_{spot_cut}"].iloc[0] >= min_spots]
    base = {"spot_cut": spot_cut, "reference": reference, "min_spots": min_spots,
            "min_dependent_fraction": min_frac, "max_other_dependent_fraction": max_other,
            "n_sections": len(usable)}
    if len(usable) < 4:
        return {**base, "n_tumours": 0, "n_pool": 0, "n_enriched": np.nan,
                "replication_observed": np.nan, "replication_null": np.nan,
                "replication_p": np.nan}

    who = counts.set_index("file").loc[usable, "tumour"]
    mat = pd.DataFrame({f: profiles[(f, spot_cut, reference)] for f in usable},
                       index=gene_index)
    by_t = mat.T.groupby(who.values).mean().T
    n_t = by_t.shape[1]

    pool = gene_table[(~gene_table["core_essential"])
                      & (gene_table["other_dependent_fraction"] <= max_other)
                      & (gene_table["dependent_fraction"] >= min_frac)]["symbol"]
    pool = set(pool) & set(by_t.index)
    if n_t < 3 or len(pool) < 20:
        return {**base, "n_tumours": n_t, "n_pool": len(pool), "n_enriched": np.nan,
                "replication_observed": np.nan, "replication_null": np.nan,
                "replication_p": np.nan}

    _, p = stats.ttest_1samp(by_t.values, 0.0, axis=1, nan_policy="omit")
    q = benjamini_hochberg(p)
    res = pd.DataFrame({"gene": by_t.index, "lfc": by_t.mean(axis=1).values, "q": q})
    res = res[res["gene"].isin(pool)]
    enriched = set(res.loc[(res["q"] < q_cut) & (res["lfc"] > 0), "gene"])

    rep = matched_background_shift(replication["greenwald_log2fc"].values,
                                   replication["gene"].isin(enriched).values,
                                   replication["mean_expr"].values,
                                   n_draws=n_draws, seed=seed)
    return {**base, "n_tumours": n_t, "n_pool": len(pool), "n_enriched": len(enriched),
            "replication_observed": rep["observed"], "replication_null": rep["null_mean"],
            "replication_p": rep["p"]}
