# depspace

depspace joins a cell-line dependency screen with a spatial transcriptomics cohort.
It finds genes that a tumour lineage depends on in culture and that are enriched in the
malignant part of the tissue, and it ranks them as candidate targets.

Every threshold is read from one YAML file. A run writes its results together with the
settings, the package version and the time and memory each stage used.

## Install

```
pip install -e .            # from this folder, Python 3.9 or later
pip install -e .[figures]   # also installs matplotlib
```

## Try it on the example data

The folder `examples` holds a simulated data set generator and its configuration. The data are
simulated, so they hold no patient information.

```
cd examples
python make_example_data.py            # writes example_data/, about 18 MB
depspace check example_config.yaml
depspace run   example_config.yaml     # about two seconds
```

The simulation plants 150 lineage dependencies, of which 50 are higher in malignant spots and 15
are lower (`example_data/planted_truth.csv`). A correct run reports 155 candidates, and among them
53 enriched and 16 depleted, which include all 65 planted genes.

## What it does

| Stage | Command | Input | Output |
|---|---|---|---|
| 1. Dependency candidates | `depspace candidates` | gene-effect and dependency matrices, model annotation, essential-gene lists | `gene_table.csv`, `candidates.csv`, `dependency_threshold_sweep.csv` |
| 2. Spot classes | `depspace spatial` | sections with deconvolved state abundance, a state-to-class table | `spots.csv`, `spot_counts_by_tumour.csv`, `spot_cut_sweep.csv` |
| 3. Paired enrichment | `depspace enrich` | the two outputs above and the expression of each section | `enrichment_all_genes.csv`, `enrichment_candidates.csv` |
| 4. Ranking | `depspace.rank.aggregate` (Python) | the enrichment table joined with any further axes | rank product, rank, leave-one-axis-out ranks |

`depspace check config.yaml` reads the settings and the inputs and runs nothing.
`depspace run config.yaml` runs stages 1 to 3 in order.
`depspace rank config.yaml` runs stage 4 on the outputs of a run and writes `ranking.csv`.
It always uses the dependency, spatial and consistency axes. Three optional tables add axes, each
with the gene in its first column: `optional.replication` (columns `log2fc`, `units_up`,
`units_n`), `optional.normal_tissue` (one value column, lower is better) and
`optional.tractability` (a column `tier` or `drug_score`). The axes used are printed.

Stage 1 keeps a gene when the share of lines of the chosen lineage that depend on it is at
least `min_dependent_fraction`, the share of other lineages is at most
`max_other_dependent_fraction`, and it is not in the core essential control set.

Stage 2 sums the inferred abundance of the states the user marks as malignant and as
normal. A spot is malignant or normal when that share reaches the cut-off, mixed when
neither does, and undetermined when no abundance was inferred.

Stage 3 compares malignant and normal spots inside the same section, averages the
sections of a tumour, and tests the per-tumour log ratios against zero (one-sample t test,
Benjamini-Hochberg over every gene tested). The patient is the unit, not the spot.

Stage 4 turns each axis into a normalised rank and combines the axes by their geometric
mean. For each gene it also reports the rank with every single axis left out, which shows
which axis a gene leans on.

## Configuration

A full example is `examples/gbm_config_clitest.yaml`. The keys are:

```yaml
name: gbm
root: /path/to/project          # other paths are read relative to this
out: results/run1
dependency:
  gene_effect: CRISPRGeneEffect.csv
  gene_dependency: CRISPRGeneDependency.csv
  model_annotation: Model.csv
  common_essential: AchillesCommonEssentialControls.csv
  lineage_column: OncotreeSubtype
  lineage_value: "Glioblastoma, IDH-Wildtype"
  min_dependent_fraction: 0.15
  max_other_dependent_fraction: 0.90
spatial:
  sections: sections/*.h5ad
  reader: dejong_h5ad           # or generic, or tenx_h5
  state_map: state_map.csv      # columns: state, class
  malignant_cut: 0.50
  normal_cut: 0.50
  min_spots_per_class: 20
  gene_space: 36601             # keep only sections with this many genes
  tumour_pattern: '^(?P<tumour>[^-]+)-'
```

A misspelt key stops the run with an error, so a typing mistake never leaves a default in
place unnoticed.

### Using another cohort

Three things change:

1. `lineage_column` and `lineage_value` select the cell lines of the new tumour type.
2. `state_map.csv` lists each deconvolved state with one of the classes `malignant`, `normal`,
   `immune`, `vascular`, `reactive`, `excluded` or `unassigned`. Both `malignant` and `normal`
   must appear.
3. `reader`. `generic` takes any AnnData file plus a spots-by-states abundance table
   (`abundance_table`), so the output of any deconvolution method can be used.

## Python use

```python
from depspace import load_config
from depspace import dependency, rank

cfg = load_config("config.yaml")
candidates = dependency.build_candidates(cfg)

axes = [rank.Axis("dependency", [("selectivity", "high")]),
        rank.Axis("spatial", [("log2fc_strict", "high")])]
ranking = rank.aggregate(table, axes)        # table has a "gene" column and the axis columns
```

## Tests

```
pip install pytest
pytest tests
```

The 16 tests cover the false-discovery correction, the paired tests, the matched
background, rank aggregation, identifier handling, spot classification and the
configuration checks. They need no study data.

## Reproducing the glioblastoma study

The inputs are DepMap Public 26Q3 and the spatial cohort E-MTAB-17164 (97 sections,
12 tumours). With `examples/gbm_config_clitest.yaml` the three stages take about nine
minutes and give 1,142 candidates, 343,799 classified spots, and 182 enriched and
27 depleted genes among the 1,098 candidates measured in the paired sections.

## Limits

- Stage 4 uses axes that the package does not compute: tractability tier and expression in
  normal tissue come from outside tables and are joined by the user.
- The spot classes depend on a deconvolution that is run before depspace.
- The study behind the package is one tumour type. The readers and the configuration are
  general, but no second cohort has been run yet.

## Licence

MIT, see `LICENSE`.
