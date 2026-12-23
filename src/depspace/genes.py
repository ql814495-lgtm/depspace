"""Gene identifiers.

Each input writes gene names its own way. DepMap writes ``SYMBOL (ENTREZID)``,
spatial objects usually write a plain symbol, and expression references from
GTEx write a versioned Ensembl identifier. A pipeline that matches these by
string equality loses genes without saying so, which is the most common silent
error in this kind of analysis. Every identifier therefore passes through
``normalise`` on the way in, and every intersection is reported through
``align``, which returns the genes that failed to match rather than dropping
them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

SCHEMES = ("depmap_symbol_entrez", "symbol", "ensembl")


def normalise(values, scheme: str) -> pd.Index:
    """Return *values* as a plain index under one naming scheme.

    ``depmap_symbol_entrez`` keeps the symbol out of ``SYMBOL (ENTREZID)``.
    ``symbol`` strips surrounding whitespace and upper-cases.
    ``ensembl`` drops the version suffix of ``ENSG00000141510.16``.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown identifier scheme {scheme!r}, expected one of {SCHEMES}")
    out = []
    for v in values:
        s = str(v).strip()
        if scheme == "depmap_symbol_entrez":
            s = s.split(" (")[0].strip().upper()
        elif scheme == "symbol":
            s = s.upper()
        else:
            s = s.split(".")[0].upper()
        out.append(s)
    return pd.Index(out)


@dataclass
class Alignment:
    """The result of matching two gene spaces against each other."""

    shared: pd.Index
    only_left: pd.Index
    only_right: pd.Index
    left_name: str = "left"
    right_name: str = "right"

    def summary(self) -> str:
        return (f"{len(self.shared)} genes shared, "
                f"{len(self.only_left)} only in {self.left_name}, "
                f"{len(self.only_right)} only in {self.right_name}")

    def to_frame(self) -> pd.DataFrame:
        rows = ([(g, "shared") for g in self.shared]
                + [(g, f"only_{self.left_name}") for g in self.only_left]
                + [(g, f"only_{self.right_name}") for g in self.only_right])
        return pd.DataFrame(rows, columns=["gene", "status"])


def align(left, right, left_name: str = "left", right_name: str = "right") -> Alignment:
    """Intersect two normalised gene indexes and keep what fell out of each."""
    left, right = pd.Index(left).unique(), pd.Index(right).unique()
    shared = left.intersection(right)
    return Alignment(shared=shared,
                     only_left=left.difference(right),
                     only_right=right.difference(left),
                     left_name=left_name, right_name=right_name)


def drop_duplicate_genes(df: pd.DataFrame, axis: int = 1):
    """Keep the first of each repeated gene name, and report how many went."""
    index = df.columns if axis == 1 else df.index
    dup = index.duplicated(keep="first")
    if not dup.any():
        return df, 0
    df = df.loc[:, ~dup] if axis == 1 else df.loc[~dup]
    return df, int(dup.sum())


def display_names(values, scheme: str) -> dict:
    """Map each normalised name back to the spelling it was first seen under.

    Matching across sources needs one canonical form, but a results table must
    show the symbol as its authority writes it, so ``C17orf58`` is not reported
    as ``C17ORF58``. The first spelling encountered wins.
    """
    out = {}
    for raw, norm in zip(values, normalise(values, scheme)):
        out.setdefault(norm, str(raw).split(" (")[0].strip())
    return out
