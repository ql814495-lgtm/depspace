"""Stage 3, confounder-controlled enrichment in the malignant compartment.

Each section gives a malignant and a normal pseudobulk profile, built from the
spots stage 2 classified, and their log ratio measures how much more of a gene
the malignant compartment holds. The sections of one tumour are averaged and
**the patient is the unit of replication**. Spots within a section are not
independent, sections of one tumour share its genotype, and section spot counts
differ more than thirty-fold across a cohort, so a test over spots or sections
would report sample size rather than evidence.

Two normal references run side by side, because which tissue counts as normal
is a judgement and a reader should see that the ranking survives it. The strict
reference takes spots whose normal share reaches the cut. The lenient reference
adds spots a pathologist annotated as infiltrated, which hold tumour cells among
surviving tissue and describe what a drug would have to spare.

A gene that is simply expressed more highly is easier to call enriched, so the
candidate set is also compared against a background matched on expression
level, drawn in bins of the expression rank. The permutation p value that
returns is the share of matched draws whose median shift reaches the observed
one, which is what separates a real compartment preference from an expression
artefact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class EnrichmentResult:
    by_gene: pd.DataFrame
    by_tumour: dict
    sections: pd.DataFrame
    log: list


def benjamini_hochberg(p) -> np.ndarray:
    """Return BH-adjusted p values, with missing values treated as 1.

    For p values sorted ascending, the adjusted value of the i-th is the
    smallest of ``p * n / i`` over that position and every larger one, with i
    counted from one. Dividing by the descending rank instead is a quiet and
    costly error, since it makes the correction far too permissive and leaves
    no false-discovery control at all.
    """
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n, float)
    ranked = p[order] * n / np.arange(1, n + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.clip(q, 0.0, 1.0)


def signed_rank_p(values: np.ndarray, chunk: int = 200) -> np.ndarray:
    """Two-sided Wilcoxon signed-rank p values, row by row, in chunks.

    SciPy computes the exact null distribution for the small patient counts this
    pipeline works with, and vectorising that over a whole transcriptome at once
    exhausts memory, so the rows are passed in blocks. The approximation is
    cheaper but at ten patients its p values differ from the exact ones by up to
    about 0.05, which is too much for a statistic that is reported.

    With *n* patients the smallest attainable two-sided p value is 2 / 2**n, so
    at ten patients nothing survives multiple-testing correction across a
    transcriptome on this test alone. It is reported as a distribution-free
    check beside the t test, which is the primary test, rather than as a
    selection criterion.
    """
    out = np.full(values.shape[0], np.nan)
    for start in range(0, values.shape[0], chunk):
        block = values[start:start + chunk]
        keep = ~np.isnan(block).any(axis=1) & (np.abs(block).sum(axis=1) > 0)
        if keep.any():
            _, pv = stats.wilcoxon(block[keep], axis=1, zero_method="zsplit")
            out[start:start + chunk][keep] = pv
    return out


def smallest_attainable_signed_rank_p(n: int) -> float:
    """The floor on the two-sided signed-rank p value at *n* patients."""
    return 2.0 / (2.0 ** n)


def pseudobulk(matrix, mask, scale: float = 1e4) -> Optional[np.ndarray]:
    """Sum counts over the masked spots and scale to counts per *scale*."""
    if mask.sum() == 0:
        return None
    s = np.asarray(matrix[mask].sum(axis=0)).ravel()
    total = s.sum()
    return s / total * scale if total > 0 else None


def log_ratio(malignant: np.ndarray, normal: np.ndarray, pseudocount: float = 1.0):
    """Log2 ratio of two pseudobulk profiles, with a pseudocount on each."""
    return np.log2((malignant + pseudocount) / (normal + pseudocount))


def test_over_patients(by_tumour: pd.DataFrame, label: str = "",
                       signed_rank_on=None) -> pd.DataFrame:
    """One-sample tests of the per-tumour log ratios against no change.

    The t test is the primary, since it uses the size of each tumour's shift.
    The signed-rank test runs beside it from six tumours upward, where its
    minimum attainable p value is small enough to be informative.
    """
    n = by_tumour.shape[1]
    suffix = f"_{label}" if label else ""
    _, t_p = stats.ttest_1samp(by_tumour.values, 0.0, axis=1, nan_policy="omit")
    # The t test runs on every gene, because the false-discovery correction has
    # to see every test that was made. The signed-rank test is reported only for
    # the candidate genes, so by default it is computed only where it is asked
    # for: at these patient counts it cannot pass correction across a
    # transcriptome anyway, and computing it everywhere costs far more than the
    # t test it accompanies.
    w_p = np.full(len(by_tumour), np.nan)
    if n >= 6:
        if signed_rank_on is None:
            where = np.ones(len(by_tumour), bool)
        else:
            where = by_tumour.index.isin(list(signed_rank_on))
        if where.any():
            w_p[where] = signed_rank_p(by_tumour.values[where])
    return pd.DataFrame({
        "gene": by_tumour.index,
        f"log2fc{suffix}": by_tumour.mean(axis=1).values,
        f"n_tumours{suffix}": n,
        f"frac_tumours_up{suffix}": (by_tumour > 0).sum(axis=1).values / n,
        f"t_p{suffix}": t_p,
        f"t_q{suffix}": benjamini_hochberg(t_p),
        f"wilcoxon_p{suffix}": w_p,
    })


def matched_background_shift(values, in_set, expression, n_draws: int = 1000,
                             n_bins: int = 20, seed: int = 0):
    """Median shift of a gene set against an expression-matched background.

    Returns the observed median, the mean of the matched null, and a one-sided
    permutation p value. Genes are binned by expression rank and each draw takes
    the same number of background genes from each bin the set occupies, so the
    null carries the set's expression profile and the comparison is not a
    comparison of expression level.
    """
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"v": np.asarray(values, float),
                      "s": np.asarray(in_set, bool),
                      "e": np.asarray(expression, float)}).dropna()
    if d["s"].sum() < 10:
        return {"observed": np.nan, "null_mean": np.nan, "p": np.nan,
                "n_in_set": int(d["s"].sum()), "n_draws": 0}
    d["bin"] = pd.qcut(d["e"].rank(method="first"), n_bins,
                       labels=False, duplicates="drop")
    ins, bg = d[d["s"]], d[~d["s"]]
    observed = float(ins["v"].median())
    wanted = ins["bin"].value_counts()
    null = []
    for _ in range(n_draws):
        picks = []
        for b, k in wanted.items():
            pool = bg.loc[bg["bin"] == b, "v"]
            if not len(pool):
                continue
            picks.append(pool.sample(min(k, len(pool)), replace=len(pool) < k,
                                     random_state=int(rng.integers(1_000_000_000))))
        if picks:
            null.append(float(pd.concat(picks).median()))
    if not null:
        return {"observed": observed, "null_mean": np.nan, "p": np.nan,
                "n_in_set": int(ins.shape[0]), "n_draws": 0}
    null = np.asarray(null)
    return {"observed": observed, "null_mean": float(null.mean()),
            "p": float((np.sum(null >= observed) + 1) / (len(null) + 1)),
            "n_in_set": int(ins.shape[0]), "n_draws": len(null)}


def aggregate_to_patients(section_ratios: dict, section_tumour: dict,
                          genes: Sequence[str]) -> pd.DataFrame:
    """Average the log ratios of each tumour's sections into one column per tumour."""
    if not section_ratios:
        return pd.DataFrame(index=pd.Index(genes, name="gene"))
    mat = pd.DataFrame(section_ratios, index=pd.Index(genes, name="gene"))
    who = pd.Series({s: section_tumour[s] for s in mat.columns})
    return mat.T.groupby(who.values).mean().T
