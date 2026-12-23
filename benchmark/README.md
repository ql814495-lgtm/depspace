# Benchmark scripts

These scripts produced the benchmark of the glioblastoma case study (order of selection, unit of inference,
tumour-swap null, C-SIDE, Beyondcell, scTherapy and SpaRx). They are the scripts as run, kept for transparency.

- `gbm_benchmark_v1.py`: selection orders, units of inference and the tumour-swap null.
- `gbm_benchmark_cside_*`, `gbm_benchmark_export_cside_v1.py`: C-SIDE (spacexr 2.2.1) and the numpy re-implementation of its population step.
- `gbm_benchmark_beyondcell_*`, `gbm_benchmark_export_beyondcell_v1.py`: Beyondcell 2.2.2.
- `gbm_benchmark_sctherapy_*`: scTherapy.
- `gbm_benchmark_sparx_*`: SpaRx with the source domain rebuilt from DepMap expression and GDSC2.
- `gbm_benchmark_deepdep_v1.py`: preparation for DeepDEP, which was not run to completion and is not reported.

The scripts read a depspace run (`depspace run examples/gbm_config_clitest.yaml`) and write to a results folder.
The project root is written as `F:/LUAD_DepMap` near the top of each script; change it to your own folder before running.
