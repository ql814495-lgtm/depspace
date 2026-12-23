"""Command line for depspace.

The package is a set of stages, and this module is the one place that runs
them in order, writes their outputs to the configured folder and records what
each stage cost. A run therefore leaves behind both its results and the
settings and timings that produced them, which is what lets someone else
repeat it and say where their answer differs.

    depspace check    config.yaml     read the settings and the inputs, run nothing
    depspace candidates config.yaml   stage 1, the dependency candidate set
    depspace spatial  config.yaml     stage 2, the class of every spot
    depspace enrich   config.yaml     stage 3, malignant against normal within sections
    depspace run      config.yaml     the three stages in order
    depspace rank     config.yaml     stage 4, the ranking, from the outputs of a run
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from depspace import __version__
from depspace.config import load_config
from depspace import dependency, enrich, genes, rank, readers, spatial


def _peak_memory_mb() -> float:
    """Peak resident memory of this process, or nan where it cannot be read."""
    try:
        import resource
    except ImportError:
        return float("nan")
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes and macOS reports bytes.
    return kb / 1024 if sys.platform != "darwin" else kb / 1024 / 1024


class Stage:
    """Time one stage and keep what it cost for the run manifest."""

    def __init__(self, name: str, record: list, quiet: bool = False):
        self.name, self.record, self.quiet = name, record, quiet

    def __enter__(self):
        self.t0 = time.time()
        if not self.quiet:
            print(f"[{self.name}] start", flush=True)
        return self

    def __exit__(self, *exc):
        took = time.time() - self.t0
        mem = _peak_memory_mb()
        self.record.append({"stage": self.name, "seconds": round(took, 1),
                            "peak_memory_mb": round(mem, 1)})
        if not self.quiet:
            print(f"[{self.name}] {took:.1f} s, peak memory {mem:.0f} MB", flush=True)
        return False


def _sections(cfg):
    """Every section file the configuration points at, in a stable order."""
    pattern = cfg.path(cfg.spatial.sections)
    hits = sorted(Path(pattern).parent.glob(Path(pattern).name)) \
        if any(c in str(pattern) for c in "*?[") else sorted(Path(pattern).iterdir())
    if not hits:
        raise SystemExit(f"no section file matches {pattern}")
    return hits


def _write(df: pd.DataFrame, out: Path, name: str, quiet: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / name, index=False)
    if not quiet:
        print(f"    wrote {name}  {len(df)} rows", flush=True)


# --------------------------------------------------------------------------
# check


def cmd_check(cfg, args) -> int:
    print(f"depspace {__version__} on python {platform.python_version()}")
    print(f"configuration: {args.config}")
    print(f"  name {cfg.name}\n  out  {cfg.out_dir}")
    missing = []
    print("\ninputs")
    for label, value in [("gene effect", cfg.dependency.gene_effect),
                         ("model annotation", cfg.dependency.model_annotation),
                         ("common essentials", cfg.dependency.common_essential),
                         ("gene dependency", cfg.dependency.gene_dependency),
                         ("state map", cfg.spatial.state_map),
                         ("normal tissue", cfg.optional.normal_tissue),
                         ("tractability", cfg.optional.tractability)]:
        if value is None:
            print(f"  {label:<20} not configured")
            continue
        p = cfg.path(value)
        ok = p.exists()
        size = f"{p.stat().st_size / 1e6:.1f} MB" if ok else "missing"
        print(f"  {label:<20} {'ok ' if ok else 'MISSING'} {size:>10}  {p}")
        if not ok:
            missing.append(str(p))

    try:
        sec = _sections(cfg)
        print(f"\nsections: {len(sec)} files matching {cfg.spatial.sections}")
    except SystemExit as e:
        print(f"\nsections: {e}")
        return 1

    spaces = {}
    for path in sec:
        spaces.setdefault(readers.gene_space(path, cfg.spatial.reader), []).append(path)
    print("gene spaces across the sections")
    for n in sorted(spaces, reverse=True):
        print(f"  {n:6d} genes  {len(spaces[n]):3d} sections"
              + ("  <- spatial.gene_space" if n == cfg.spatial.gene_space else ""))
    if len(spaces) > 1 and cfg.spatial.gene_space is None:
        print("  more than one gene space and spatial.gene_space is unset; "
              "stage 3 will stop until it is set")

    print(f"\nreading one section with the {cfg.spatial.reader!r} reader")
    obs, ab, extra = readers.read_section(
        sec[0], cfg.spatial.reader, cfg.path(cfg.spatial.abundance_table))
    names, M = readers.read_expression(sec[0], cfg.spatial.reader,
                                       cfg.spatial.identifier)
    print(f"  {sec[0].name}")
    print(f"  spots {len(obs)}   genes {len(names)}   abundance columns {ab.shape[1]}")
    if ab.shape[1]:
        sm = spatial.read_state_map(cfg.path(cfg.spatial.state_map))
        unlisted = sorted(set(ab.columns) - set(sm.index))
        print(f"  states listed in the state map: {ab.shape[1] - len(unlisted)}"
              f" of {ab.shape[1]}")
        if unlisted:
            print(f"  states absent from the state map: {', '.join(unlisted[:6])}"
                  + (" ..." if len(unlisted) > 6 else ""))
    else:
        print("  this reader returns no abundance, so stage 2 and the paired "
              "contrast of stage 3 do not apply to this cohort")
    if missing:
        print(f"\n{len(missing)} input file(s) missing")
        return 1
    print("\nthe configuration and its inputs are readable")
    return 0


# --------------------------------------------------------------------------
# stage 1


def cmd_candidates(cfg, args, record=None) -> int:
    record = record if record is not None else []
    out = cfg.out_dir
    with Stage("candidates", record, args.quiet):
        res = dependency.build_candidates(cfg)
    for line in res.log:
        print("    " + line)
    _write(res.gene_table, out, "gene_table.csv", args.quiet)
    _write(res.candidates, out, "candidates.csv", args.quiet)
    _write(res.sweep, out, "dependency_threshold_sweep.csv", args.quiet)
    print(f"  candidates: {len(res.candidates)} of {len(res.gene_table)} genes scored")
    dependency.clear_cache()
    return 0


# --------------------------------------------------------------------------
# stage 2


def cmd_spatial(cfg, args, record=None) -> int:
    record = record if record is not None else []
    out = cfg.out_dir
    sm = spatial.read_state_map(cfg.path(cfg.spatial.state_map))
    rows, unlisted_all = [], set()
    with Stage("spatial", record, args.quiet):
        for i, path in enumerate(_sections(cfg), 1):
            obs, ab, _ = readers.read_section(
                path, cfg.spatial.reader, cfg.path(cfg.spatial.abundance_table))
            if not ab.shape[1]:
                raise SystemExit(
                    f"the {cfg.spatial.reader!r} reader returns no abundance, so "
                    "spots cannot be classified; this cohort supports the "
                    "section-level contrast instead")
            spots, unlisted = spatial.classify_spots(
                obs, ab, sm, cfg.spatial.malignant_cut, cfg.spatial.normal_cut)
            spots["tumour"] = readers.tumour_of(path.stem, cfg.spatial.tumour_pattern)
            unlisted_all.update(unlisted)
            rows.append(spots)
            if not args.quiet and i % 20 == 0:
                print(f"    {i} sections", flush=True)
    spots = pd.concat(rows, ignore_index=True)
    _write(spots, out, "spots.csv", args.quiet)
    _write(spatial.cut_sweep(spots), out, "spot_cut_sweep.csv", args.quiet)
    counts = spots.groupby(["tumour", "spot_class"]).size().unstack(fill_value=0)
    _write(counts.reset_index(), out, "spot_counts_by_tumour.csv", args.quiet)
    print(f"  {len(spots)} spots in {spots.section.nunique()} sections from "
          f"{spots.tumour.nunique()} tumours")
    print("  " + ", ".join(f"{k} {v}" for k, v in
                           spots.spot_class.value_counts().items()))
    if unlisted_all:
        print(f"  states absent from the state map: {len(unlisted_all)}")
    return 0


# --------------------------------------------------------------------------
# stage 3


def cmd_enrich(cfg, args, record=None) -> int:
    record = record if record is not None else []
    out = cfg.out_dir
    cand_path = out / "candidates.csv"
    if not cand_path.exists():
        raise SystemExit(f"{cand_path} is missing; run `depspace candidates` first")
    cand = pd.read_csv(cand_path)
    cand_genes = set(genes.normalise(cand["gene"], cfg.dependency.identifier))
    sm = spatial.read_state_map(cfg.path(cfg.spatial.state_map))

    # A cohort can mix platforms, and a whole-transcriptome section and a
    # probe-based one do not share a gene space, so averaging them would
    # compare different measurements. Sections are chosen by gene space, and
    # a cohort that holds more than one must say which to use.
    spaces = {}
    for path in _sections(cfg):
        spaces.setdefault(readers.gene_space(path, cfg.spatial.reader), []).append(path)
    for n in sorted(spaces, reverse=True):
        print(f"    gene space {n}: {len(spaces[n])} sections")
    want = cfg.spatial.gene_space
    if want is None:
        if len(spaces) > 1:
            raise SystemExit(
                "the sections span " + str(len(spaces)) + " gene spaces ("
                + ", ".join(f"{n}: {len(v)} sections" for n, v in sorted(spaces.items()))
                + "); set spatial.gene_space to the one this contrast should use")
        want = next(iter(spaces))
    if want not in spaces:
        raise SystemExit(f"no section carries {want} genes; "
                         f"available: {sorted(spaces)}")
    use = spaces[want]
    print(f"    using the {len(use)} sections whose gene space is {want}")

    ratios, section_tumour, gene_index, kept, coverage = {}, {}, None, [], []
    with Stage("enrich", record, args.quiet):
        for i, path in enumerate(use, 1):
            obs, ab, _ = readers.read_section(
                path, cfg.spatial.reader, cfg.path(cfg.spatial.abundance_table))
            if not ab.shape[1]:
                raise SystemExit(
                    f"the {cfg.spatial.reader!r} reader returns no abundance, so the "
                    "paired contrast does not apply to this cohort")
            spots, _ = spatial.classify_spots(
                obs, ab, sm, cfg.spatial.malignant_cut, cfg.spatial.normal_cut)
            names, M = readers.read_expression(path, cfg.spatial.reader,
                                               cfg.spatial.identifier)
            names = pd.Index(genes.normalise(names, cfg.spatial.identifier))
            dup = names.duplicated(keep="first")
            if dup.any() and gene_index is None:
                print(f"    gene names repeated in the index: {int(dup.sum())}, "
                      "first occurrence kept")
            mal = spots["spot_class"].values == "malignant"
            nor = spots["spot_class"].values == "normal"
            # A handful of spots of a class gives a pseudobulk profile driven by
            # a few cells, so a section needs a floor of each class to count.
            floor = cfg.spatial.min_spots_per_class
            if mal.sum() < floor or nor.sum() < floor:
                if not args.quiet:
                    print(f"    {path.stem}: {int(mal.sum())} malignant and "
                          f"{int(nor.sum())} normal spots, fewer than {floor}, set aside")
                continue
            # The profile is scaled by the section's whole count total, so a gene
            # left out here would change every other gene's value. Repeated
            # names are therefore dropped after the profile is built, not
            # before: the pseudocount in the ratio stops a rescaling from
            # cancelling, and dropping first shifts every gene slightly.
            a, b = enrich.pseudobulk(M, mal), enrich.pseudobulk(M, nor)
            if a is None or b is None:
                continue
            lr = pd.Series(enrich.log_ratio(a, b), index=names)[~dup]
            names = names[~dup]
            if gene_index is None:
                gene_index = names
            elif not names.equals(gene_index):
                shared = len(gene_index.intersection(names))
                coverage.append((path.stem, len(names), shared))
            # a gene the section does not carry is unmeasured there, not unexpressed
            ratios[path.stem] = lr.reindex(gene_index).values
            section_tumour[path.stem] = readers.tumour_of(
                path.stem, cfg.spatial.tumour_pattern)
            kept.append(path.stem)
            if not args.quiet and i % 20 == 0:
                print(f"    {i} sections", flush=True)

        by_tumour = enrich.aggregate_to_patients(ratios, section_tumour, gene_index)
        table = enrich.test_over_patients(by_tumour, "strict",
                                          signed_rank_on=cand_genes)
    _write(table, out, "enrichment_all_genes.csv", args.quiet)
    sub = table[table["gene"].isin(cand_genes)]
    _write(sub, out, "enrichment_candidates.csv", args.quiet)
    up = int(((sub["t_q_strict"] < 0.05) & (sub["log2fc_strict"] > 0)).sum())
    down = int(((sub["t_q_strict"] < 0.05) & (sub["log2fc_strict"] < 0)).sum())
    if coverage:
        worst = min(c[2] for c in coverage)
        print(f"  {len(coverage)} sections carry a different gene set; "
              f"smallest overlap with the reference index {worst} genes")
    print(f"  {len(kept)} sections paired, {by_tumour.shape[1]} tumours")
    print(f"  candidates measured {len(sub)}, enriched {up}, depleted {down}")
    return 0


# --------------------------------------------------------------------------


def _optional_table(cfg, value, what):
    """Read an optional gene table; its first column names the gene."""
    path = cfg.path(value)
    if path is None:
        return None
    if not path.is_file():
        raise SystemExit(f"optional.{what} points at {path}, which does not exist")
    t = pd.read_csv(path)
    t = t.rename(columns={t.columns[0]: "gene"})
    t["gene"] = t["gene"].astype(str).str.strip()
    return t.drop_duplicates("gene")


def cmd_rank(cfg, args, record=None) -> int:
    """Stage 4. Rank the measured candidates on every axis the inputs allow.

    The dependency and spatial axes come from the outputs of stages 1 and 3.
    A replication table adds a second measurement to the spatial axis and a
    second term to the consistency axis. Normal-tissue expression and
    tractability are axes only when the user supplies them, and the axes used
    are printed, so a ranking never claims an axis it did not have.
    """
    record = record if record is not None else []
    out = cfg.out_dir
    for need in ("candidates.csv", "enrichment_candidates.csv"):
        if not (out / need).is_file():
            raise SystemExit(f"{out / need} is missing; run stages 1 to 3 first")
    with Stage("rank", record, args.quiet):
        cand = pd.read_csv(out / "candidates.csv")
        df = pd.read_csv(out / "enrichment_candidates.csv").merge(
            cand[["gene", "dependent_fraction", "other_dependent_fraction", "selectivity"]],
            on="gene", how="left")
        # median gene effect in other lineages minus that in this lineage
        df["dep_selectivity"] = df["selectivity"]
        spatial_cols = [("log2fc_strict", "high")]
        df["consistency"] = df["frac_tumours_up_strict"]

        rep = _optional_table(cfg, cfg.optional.replication, "replication")
        if rep is not None:
            for col in ("log2fc", "units_up", "units_n"):
                if col not in rep.columns:
                    raise SystemExit("optional.replication needs the columns "
                                     "gene, log2fc, units_up, units_n")
            rep = rep.rename(columns={"log2fc": "replication_log2fc"})
            df = df.merge(rep[["gene", "replication_log2fc", "units_up", "units_n"]],
                          on="gene", how="left")
            spatial_cols.append(("replication_log2fc", "high"))
            df["consistency"] = df["frac_tumours_up_strict"] + df["units_up"] / df["units_n"]

        axes = [rank.Axis("dependency", [("dep_selectivity", "high")]),
                rank.Axis("spatial", spatial_cols),
                rank.Axis("consistency", [("consistency", "high")])]

        nt = _optional_table(cfg, cfg.optional.normal_tissue, "normal_tissue")
        if nt is not None:
            value = [c for c in nt.columns if c != "gene"][0]
            df = df.merge(nt[["gene", value]].rename(columns={value: "normal_tissue"}),
                          on="gene", how="left")
            axes.append(rank.Axis("normal_tissue", [("normal_tissue", "low")]))

        tr = _optional_table(cfg, cfg.optional.tractability, "tractability")
        if tr is not None:
            if "drug_score" not in tr.columns:
                if "tier" not in tr.columns:
                    raise SystemExit("optional.tractability needs a column tier or drug_score")
                tr["drug_score"] = rank.tractability_score(tr["tier"]).values
            df = df.merge(tr[["gene", "drug_score"]], on="gene", how="left")
            axes.append(rank.Axis("drug", [("drug_score", "high")]))

        table = rank.aggregate(df, axes)
        table = table.merge(df, on="gene", how="left")
    _write(table, out, "ranking.csv", args.quiet)
    print(f"  axes used: {', '.join(a.name for a in axes)}")
    print(f"  {len(table)} candidates ranked; first five: "
          + ", ".join(table["gene"].head(5).astype(str)))
    return 0


def cmd_run(cfg, args) -> int:
    record: list = []
    for fn in (cmd_candidates, cmd_spatial, cmd_enrich):
        code = fn(cfg, args, record)
        if code:
            return code
    manifest = {"depspace": __version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "config": cfg.to_dict(),
                "stages": record,
                "total_seconds": round(sum(s["seconds"] for s in record), 1)}
    out = cfg.out_dir
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2),
                                           encoding="utf-8")
    print(f"\nwrote run_manifest.json, {manifest['total_seconds']} s in all")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="depspace", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version",
                    version=f"depspace {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)
    for name, fn, helptext in [
            ("check", cmd_check, "read the settings and the inputs, run nothing"),
            ("candidates", cmd_candidates, "stage 1, the dependency candidate set"),
            ("spatial", cmd_spatial, "stage 2, the class of every spot"),
            ("enrich", cmd_enrich, "stage 3, malignant against normal in sections"),
            ("run", cmd_run, "the three stages in order"),
            ("rank", cmd_rank, "stage 4, rank the candidates on the axes available")]:
        p = sub.add_parser(name, help=helptext)
        p.add_argument("config", help="path to the YAML configuration")
        p.add_argument("--quiet", action="store_true", help="print less")
        p.set_defaults(func=fn)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    return args.func(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
