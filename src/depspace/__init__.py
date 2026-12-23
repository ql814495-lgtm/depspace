"""depspace, joining cell-line dependency screens with spatial transcriptomics.

The package takes a dependency screen measured in cell lines and a spatial
transcriptomics cohort measured in tissue, and ranks genes that a tumour
depends on in culture and that are enriched in the malignant compartment of
the tissue. Every threshold is read from a configuration file, so a run can be
repeated and audited.
"""

__version__ = "0.1.0"

from depspace.config import Config, load_config

__all__ = ["Config", "load_config", "__version__"]
