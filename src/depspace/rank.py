"""Stage 4, multi-axis rank aggregation.

A target has to satisfy several requirements at once, and they are measured in
units that cannot be added together. Each requirement therefore becomes an
axis, every gene is given its normalised rank on that axis, and the axes are
combined by their geometric mean, which lets a gene that fails badly on one
axis be pulled down by it rather than compensating with a large value
elsewhere, as a sum would allow.

An axis may rest on more than one measurement, and then the measurements enter
as the mean of their own normalised ranks, so that two cohorts of the same
quantity count once between them rather than twice.

Nothing is excluded by a significance cut before ranking. A hard gate at a
conventional threshold makes two genes on either side of it incomparable, when
the evidence separating them is slight; the strength and the reproducibility of
the effect enter as axes instead, and the aggregate decides the order.

Leaving each axis out in turn gives the rank the gene would hold without it,
and the worst of those says how much of a gene's standing rests on a single
axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

NEUTRAL = 0.5


@dataclass
class Axis:
    """One requirement, measured by one or more columns.

    ``columns`` pairs a column name with the direction that counts as better,
    ``"high"`` or ``"low"``. ``neutral_when_missing`` gives a gene the middle
    value instead of a rank where the axis cannot be measured, so that missing
    evidence neither rewards nor punishes it.
    """

    name: str
    columns: Sequence[tuple]
    neutral_when_missing: bool = True

    def score(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for col, direction in self.columns:
            if col not in df.columns:
                raise KeyError(f"axis {self.name!r} needs column {col!r}")
            parts.append(normalised_rank(df[col].values, direction,
                                         self.neutral_when_missing))
        return np.mean(parts, axis=0)


def normalised_rank(values, direction: str = "high",
                    neutral_when_missing: bool = True) -> np.ndarray:
    """Rank *values* into (0, 1], best first, ties averaged.

    Missing values are ranked at the median of the observed ones so that they
    do not distort the ranks around them, then given the neutral 0.5.
    """
    if direction not in ("high", "low"):
        raise ValueError(f"direction must be 'high' or 'low', got {direction!r}")
    x = np.asarray(values, float)
    missing = np.isnan(x)
    if missing.all():
        return np.full(len(x), NEUTRAL)
    filled = np.where(missing, np.nanmedian(x), x)
    r = rankdata(filled if direction == "low" else -filled, method="average") / len(x)
    if neutral_when_missing:
        r[missing] = NEUTRAL
    return r


def aggregate(df: pd.DataFrame, axes: Sequence[Axis],
              gene_column: str = "gene") -> pd.DataFrame:
    """Score every axis, combine them, and report the leave-one-out ranks."""
    if len(axes) < 2:
        raise ValueError("rank aggregation needs at least two axes")
    scores = {a.name: a.score(df) for a in axes}
    out = pd.DataFrame({gene_column: df[gene_column].values})
    for name, s in scores.items():
        out["r_" + name] = s

    stacked = np.vstack([scores[a.name] for a in axes])
    out["rank_product"] = np.prod(stacked, axis=0) ** (1.0 / len(axes))
    out["rank"] = rankdata(out["rank_product"], method="average")

    loo = []
    for a in axes:
        rest = np.vstack([s for n, s in scores.items() if n != a.name])
        combined = np.prod(rest, axis=0) ** (1.0 / rest.shape[0])
        col = f"rank_wo_{a.name}"
        out[col] = rankdata(combined, method="average")
        loo.append(out[col].values)
    # How far the gene can fall when any single axis is taken away. The full
    # rank is left out of this maximum, so the column answers "which axis is
    # this gene leaning on" rather than "did leaving one out help".
    out["worst_rank_leave_one_out"] = np.max(np.vstack(loo), axis=0)
    out["rank_range_leave_one_out"] = (np.max(np.vstack(loo), axis=0)
                                       - np.min(np.vstack(loo), axis=0))
    return out.sort_values("rank").reset_index(drop=True)


TIER_ORDER = ["No evidence yet", "Predicted tractable", "Ligand known",
              "Clinical compound", "Approved drug"]
TIER_SCORE = {t: i for i, t in enumerate(TIER_ORDER)}


def tractability_score(tier) -> pd.Series:
    """Turn the tractability ladder into 0 to 4, highest for an approved drug."""
    return pd.Series(tier).map(TIER_SCORE)


def consistency(fraction_up, replication_up, replication_n) -> np.ndarray:
    """Combine the share of discovery units up with the share of replication units up.

    Both terms run from 0 to 1 and are added, so the quantity runs from 0 to 2
    and a gene reaches the top only by rising in every unit of both cohorts.
    """
    a = np.asarray(fraction_up, float)
    b = np.asarray(replication_up, float) / float(replication_n)
    return a + b


GBM_AXES = [
    # Lineage selectivity alone. The share of lines that depend on a gene is
    # already the entry gate of stage 1, and using it again here would count the
    # same evidence twice and, worse, reward the broadly essential genes that
    # the pan-essential filter exists to remove. What a target needs from a
    # screen is that the dependency belongs to this lineage.
    Axis("dependency", [("dep_selectivity", "high")]),
    Axis("spatial",    [("log2fc_strict", "high"), ("greenwald_log2fc", "high")]),
    Axis("consistency", [("consistency", "high")]),
    Axis("brain",      [("brain_tpm", "low")]),
    Axis("drug",       [("drug_score", "high")]),
]
