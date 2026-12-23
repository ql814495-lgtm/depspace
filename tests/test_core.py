"""Unit tests for the parts of depspace that do not need the study data."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from depspace import enrich, genes, rank, spatial
from depspace.config import load_config


# ---------------------------------------------------------------- enrich
def test_bh_matches_reference_and_is_monotone():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    q = enrich.benjamini_hochberg(p)
    assert np.allclose(q, stats.false_discovery_control(p))
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12) and np.all(q >= p)


def test_bh_treats_missing_as_one_and_keeps_order():
    q = enrich.benjamini_hochberg([0.5, np.nan, 0.01])
    assert q[1] == 1.0 and q[2] == pytest.approx(0.03) and len(q) == 3


def test_signed_rank_floor():
    assert enrich.smallest_attainable_signed_rank_p(10) == pytest.approx(2 / 1024)
    values = np.abs(np.random.default_rng(0).normal(1, 0.2, (3, 10)))      # every patient up
    assert np.allclose(enrich.signed_rank_p(values), 2 / 1024)


def test_pseudobulk_and_log_ratio():
    m = np.array([[1, 3], [1, 1], [10, 0]])
    mask = np.array([True, True, False])
    pb = enrich.pseudobulk(m, mask, scale=100)
    assert np.allclose(pb, [100 / 3, 200 / 3]) and enrich.pseudobulk(m, ~np.ones(3, bool)) is None
    assert np.allclose(enrich.log_ratio(np.array([3.0]), np.array([1.0])), 1.0)


def test_over_patients_direction_and_columns():
    rng = np.random.default_rng(1)
    by = pd.DataFrame(np.vstack([rng.normal(1, 0.1, 10), rng.normal(-1, 0.1, 10), rng.normal(0, 1, 10)]),
                      index=["UP", "DOWN", "FLAT"])
    out = enrich.test_over_patients(by, "strict").set_index("gene")
    assert out.loc["UP", "frac_tumours_up_strict"] == 1 and out.loc["DOWN", "frac_tumours_up_strict"] == 0
    assert out.loc["UP", "t_q_strict"] < 0.05 and out.loc["DOWN", "log2fc_strict"] < 0
    assert (out["n_tumours_strict"] == 10).all() and out["wilcoxon_p_strict"].notna().all()


def test_aggregate_to_patients_averages_sections():
    r = {"A-1": np.array([1.0, 0.0]), "A-2": np.array([3.0, 0.0]), "B-1": np.array([5.0, 2.0])}
    out = enrich.aggregate_to_patients(r, {"A-1": "A", "A-2": "A", "B-1": "B"}, ["g1", "g2"])
    assert out.loc["g1", "A"] == 2.0 and out.loc["g2", "B"] == 2.0 and list(out.columns) == ["A", "B"]


def test_matched_background_shift_detects_a_shifted_set():
    rng = np.random.default_rng(2)
    n = 2000
    expr = rng.lognormal(size=n); in_set = np.zeros(n, bool); in_set[:100] = True
    v = rng.normal(size=n); v[:100] += 1.0
    res = enrich.matched_background_shift(v, in_set, expr, n_draws=200, seed=0)
    assert res["p"] < 0.01 and res["observed"] > res["null_mean"] and res["n_in_set"] == 100


# ---------------------------------------------------------------- rank
def test_normalised_rank_direction_and_missing():
    r = rank.normalised_rank([3.0, 1.0, 2.0, np.nan], "high")
    assert r[0] < r[2] < r[1] and r[3] == rank.NEUTRAL
    assert rank.normalised_rank([3.0, 1.0], "low")[1] < rank.normalised_rank([3.0, 1.0], "low")[0]
    with pytest.raises(ValueError):
        rank.normalised_rank([1.0], "sideways")


def test_aggregate_ranks_and_leave_one_out():
    df = pd.DataFrame({"gene": list("abcd"), "x": [4, 3, 2, 1], "y": [4, 3, 1, 2], "z": [4, 1, 3, 2]})
    axes = [rank.Axis("x", [("x", "high")]), rank.Axis("y", [("y", "high")]), rank.Axis("z", [("z", "high")])]
    out = rank.aggregate(df, axes)
    assert out.gene.iloc[0] == "a" and out["rank"].iloc[0] == 1
    assert {"rank_wo_x", "rank_wo_y", "rank_wo_z", "worst_rank_leave_one_out"} <= set(out.columns)
    assert (out["worst_rank_leave_one_out"] >= out[["rank_wo_x", "rank_wo_y", "rank_wo_z"]].min(axis=1)).all()
    with pytest.raises(ValueError):
        rank.aggregate(df, axes[:1])
    with pytest.raises(KeyError):
        rank.aggregate(df, [axes[0], rank.Axis("w", [("missing", "high")])])


def test_tractability_and_consistency():
    assert list(rank.tractability_score(["Approved drug", "No evidence yet"])) == [4, 0]
    assert np.allclose(rank.consistency([1.0, 0.5], [3, 0], 3), [2.0, 0.5])


# ---------------------------------------------------------------- genes
def test_normalise_schemes_and_align():
    assert list(genes.normalise(["TP53 (7157)", " cdk6 (1021)"], "depmap_symbol_entrez")) == ["TP53", "CDK6"]
    assert list(genes.normalise(["ENSG00000141510.16"], "ensembl")) == ["ENSG00000141510"]
    with pytest.raises(ValueError):
        genes.normalise(["x"], "nonsense")
    a = genes.align(["A", "B", "C"], ["B", "C", "D"], "screen", "tissue")
    assert list(a.shared) == ["B", "C"] and list(a.only_left) == ["A"] and "2 genes shared" in a.summary()
    assert genes.display_names(["C17orf58 (284018)"], "depmap_symbol_entrez") == {"C17ORF58": "C17orf58"}


def test_drop_duplicate_genes():
    df = pd.DataFrame([[1, 2, 3]], columns=["A", "A", "B"])
    out, n = genes.drop_duplicate_genes(df)
    assert n == 1 and list(out.columns) == ["A", "B"] and out["A"].iloc[0] == 1


# ---------------------------------------------------------------- spatial
def _state_map(tmp_path, rows):
    p = tmp_path / "map.csv"; pd.DataFrame(rows, columns=["state", "class"]).to_csv(p, index=False); return p


def test_classify_spots(tmp_path):
    sm = spatial.read_state_map(_state_map(tmp_path, [("T1", "malignant"), ("N1", "normal")]))
    ab = pd.DataFrame({"T1": [8, 1, 4, 0], "N1": [2, 9, 4, 0], "Other": [0, 0, 2, 0]})
    obs, unlisted = spatial.classify_spots(pd.DataFrame({"spot": list("abcd")}), ab, sm, 0.5, 0.5)
    assert list(obs.spot_class) == ["malignant", "normal", "mixed", "undetermined"]
    assert unlisted == ["Other"] and obs.f_malignant.iloc[0] == pytest.approx(0.8)
    sweep = spatial.cut_sweep(obs, cuts=(0.3, 0.9))
    assert sweep.n_malignant.tolist() == [2, 0]


def test_state_map_must_name_both_classes(tmp_path):
    with pytest.raises(ValueError):
        spatial.read_state_map(_state_map(tmp_path, [("T1", "malignant")]))
    with pytest.raises(ValueError):
        spatial.read_state_map(_state_map(tmp_path, [("T1", "malignant"), ("N1", "healthy")]))


# ---------------------------------------------------------------- config
CFG = """name: toy
out: results
dependency:
  gene_effect: a.csv
  model_annotation: b.csv
  common_essential: c.csv
spatial:
  sections: "s/*.h5ad"
  state_map: map.csv
"""


def test_config_defaults_and_paths(tmp_path):
    p = tmp_path / "c.yaml"; p.write_text(CFG, encoding="utf-8")
    cfg = load_config(p)
    assert cfg.dependency.min_dependent_fraction == 0.15 and cfg.spatial.min_spots_per_class == 20
    assert cfg.out_dir == tmp_path / "results" and cfg.to_dict()["name"] == "toy"


def test_config_rejects_unknown_and_missing_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(CFG.replace("  state_map: map.csv", "  state_map: map.csv\n  malignant_cutt: 0.4"), encoding="utf-8")
    with pytest.raises(ValueError, match="malignant_cutt"):
        load_config(p)
    p.write_text(CFG.replace("name: toy\n", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="name"):
        load_config(p)
