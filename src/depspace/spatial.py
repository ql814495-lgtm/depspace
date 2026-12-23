"""Stage 2, composition-aware spot classification.

A spatial spot is a measurement unit, not a cell, so several cell types
contribute to it. This stage turns a per-spot cell-state abundance table into a
class for each spot, from the share of its inferred abundance that each group
of states holds.

The mapping from state names to groups is the one thing the user writes, since
every atlas names its states differently. It is a two-column table, ``state``
and ``class``. ``malignant`` and ``normal`` must each appear at least once;
``immune``, ``vascular``, ``reactive`` and ``excluded`` are optional. A state
that the table does not list is counted as ``unassigned`` and reported, never
dropped in silence, so a mis-typed state name shows up as a share rather than
disappearing into the denominator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("malignant", "normal", "immune", "vascular", "reactive",
          "excluded", "unassigned")
REQUIRED = ("malignant", "normal")


@dataclass
class SpatialResult:
    spots: pd.DataFrame
    unlisted_states: list
    cut_sweep: pd.DataFrame
    log: list


def read_state_map(path) -> pd.Series:
    """Read the user's state-to-class table and check it covers the two required classes."""
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "state" not in cols or "class" not in cols:
        raise ValueError(f"{path} needs columns 'state' and 'class', it has {list(df.columns)}")
    s = pd.Series(df[cols["class"]].astype(str).str.strip().str.lower().values,
                  index=df[cols["state"]].astype(str).str.strip())
    bad = sorted(set(s) - set(GROUPS))
    if bad:
        raise ValueError(f"{path} uses class name(s) {bad}, expected one of {list(GROUPS)}")
    missing = [g for g in REQUIRED if g not in set(s)]
    if missing:
        raise ValueError(f"{path} assigns no state to {missing}; "
                         "both malignant and normal are required")
    if s.index.duplicated().any():
        dup = sorted(s.index[s.index.duplicated()].unique())
        raise ValueError(f"{path} lists these states more than once: {dup}")
    return s


def classify_spots(obs: pd.DataFrame, abundance: pd.DataFrame, state_map: pd.Series,
                   malignant_cut: float, normal_cut: float):
    """Add per-group shares and a spot class to *obs*, from *abundance*.

    Shares are taken over the total inferred abundance of the spot, so they sum
    to one across the groups and a spot with no inferred abundance is left as
    missing rather than as zero.
    """
    obs = obs.copy()
    groups = pd.Series({c: state_map.get(c, "unassigned") for c in abundance.columns})
    unlisted = sorted(groups.index[groups == "unassigned"])
    total = abundance.sum(axis=1).replace(0, np.nan)
    for g in GROUPS:
        cols = groups.index[groups == g]
        obs[f"f_{g}"] = (abundance[cols].sum(axis=1) / total).values if len(cols) else 0.0
    obs["total_abundance"] = total.values

    obs["spot_class"] = "mixed"
    obs.loc[obs["f_normal"] >= normal_cut, "spot_class"] = "normal"
    obs.loc[obs["f_malignant"] >= malignant_cut, "spot_class"] = "malignant"
    obs.loc[obs["total_abundance"].isna(), "spot_class"] = "undetermined"
    return obs, unlisted


def cut_sweep(spots: pd.DataFrame, cuts=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8)) -> pd.DataFrame:
    """How many spots each class would hold over a range of cut-offs."""
    rows = []
    for c in cuts:
        m = spots["f_malignant"] >= c
        n = spots["f_normal"] >= c
        rows.append({"cut": c, "n_malignant": int(m.sum()), "n_normal": int(n.sum()),
                     "n_both": int((m & n).sum()), "n_neither": int((~m & ~n).sum())})
    return pd.DataFrame(rows)
