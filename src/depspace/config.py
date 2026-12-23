"""Configuration.

Every threshold the pipeline uses is read from one YAML file, so a published
result carries the settings that produced it and a reader can change one
number without reading the code. Unknown keys raise rather than being ignored,
because a misspelt key that is silently dropped leaves the default in place and
the run looks as though it honoured the setting.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class DependencyConfig:
    gene_effect: str
    model_annotation: str
    common_essential: str
    gene_dependency: Optional[str] = None
    inferred_common_essential: Optional[str] = None
    model_id_column: str = "ModelID"
    lineage_column: str = "OncotreeSubtype"
    lineage_value: str = ""
    identifier: str = "depmap_symbol_entrez"
    min_dependent_fraction: float = 0.15
    max_other_dependent_fraction: float = 0.90
    min_scored_fraction: float = 0.0
    min_scored: Optional[int] = None
    dependency_probability_cut: float = 0.5
    effect_cut: float = -0.5
    restrict_to_genes: Optional[str] = None


@dataclass
class SpatialConfig:
    sections: str
    state_map: str
    reader: str = "dejong_h5ad"
    identifier: str = "symbol"
    malignant_cut: float = 0.50
    normal_cut: float = 0.50
    abundance_table: Optional[str] = None
    gene_space: Optional[int] = None
    min_spots_per_class: int = 20
    tumour_pattern: str = r"^(?P<tumour>[^-]+)-"


@dataclass
class OptionalInputs:
    normal_tissue: Optional[str] = None
    tractability: Optional[str] = None
    interactions: Optional[str] = None
    replication: Optional[str] = None


@dataclass
class Config:
    name: str
    out: str
    dependency: DependencyConfig
    spatial: SpatialConfig
    optional: OptionalInputs = field(default_factory=OptionalInputs)
    root: str = "."
    seed: int = 0

    def path(self, value: Optional[str]) -> Optional[Path]:
        """Resolve a configured path against the configuration's root."""
        if value is None:
            return None
        p = Path(value).expanduser()
        return p if p.is_absolute() else (Path(self.root).expanduser() / p)

    @property
    def out_dir(self) -> Path:
        return self.path(self.out)

    def to_dict(self) -> dict:
        return asdict(self)


def _build(cls, data: dict, where: str):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown key(s) in {where}: {', '.join(sorted(unknown))}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ValueError(f"{where}: {exc}") from None


def load_config(path) -> Config:
    """Read a YAML configuration file and validate its keys."""
    path = Path(path).expanduser()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    known = {"name", "out", "root", "seed", "dependency", "spatial", "optional"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown top-level key(s): {', '.join(sorted(unknown))}")
    for req in ("name", "out", "dependency", "spatial"):
        if req not in raw:
            raise ValueError(f"missing required key {req!r}")
    cfg = Config(
        name=raw["name"],
        out=raw["out"],
        dependency=_build(DependencyConfig, raw["dependency"], "dependency"),
        spatial=_build(SpatialConfig, raw["spatial"], "spatial"),
        optional=_build(OptionalInputs, raw.get("optional", {}) or {}, "optional"),
        root=raw.get("root", str(path.parent)),
        seed=int(raw.get("seed", 0)),
    )
    return cfg
