"""Tests for pyrocast.paper and the paper configs in configs/paper."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from pyrocast import paper
from pyrocast.config import CNNExperimentConfig, ICPExperimentConfig, RFExperimentConfig
from pyrocast.icp.icp import ICP_VARIABLES
from pyrocast.utils.experiment import expand_grid

CONFIGS = Path(__file__).parents[1] / "configs" / "paper"


def test_grid_matches_tables():
    grid = paper.experiment_grid()
    assert len(grid) == 2 * (3 * 5 + 2 * 3 * 3)
    for table in paper.PYROCAST_TABLES.values():
        for (_, model), values in table.items():
            assert len(values) == len(paper.MODELS[model])


def _runs(name, config_cls, data_root, tmp_path):
    raw = yaml.safe_load((CONFIGS / name).read_text())
    raw["data"]["root"] = str(data_root)
    if "elevation_path" in raw["data"]:
        raw["data"]["elevation_path"] = str(tmp_path / "elev.nc")
        (tmp_path / "elev.nc").touch()
    return [config_cls.model_validate(r) for r in expand_grid(raw)]


@pytest.mark.parametrize(
    "name, config_cls, family",
    [("rf.yaml", RFExperimentConfig, "rf"), ("cnn.yaml", CNNExperimentConfig, "cnn")],
)
def test_paper_configs_cover_tables(name, config_cls, family, data_root, tmp_path):
    runs = _runs(name, config_cls, data_root, tmp_path)
    run_dirs = {cfg.run_dir for cfg in runs}
    assert len(run_dirs) == len(runs)
    results = Path("results/paper")
    cells = [
        e for e in paper.experiment_grid() if (e["model"] == "rf") == (family == "rf")
    ]
    # every table cell has a run; oracle cells on gs share the forecast run
    assert {paper.run_dir(results, e) for e in cells} == run_dirs
    for cfg in runs:
        assert cfg.data.countries == ["Australia", "US", "Canada"]
        assert cfg.split.n_folds == 5


def test_paper_cnn_config_values(data_root, tmp_path):
    runs = _runs("cnn.yaml", CNNExperimentConfig, data_root, tmp_path)
    by_dir = {cfg.run_dir.name: cfg for cfg in runs}
    cfg = by_dir["spatial_aecnn_forecast_gs+w3"]
    assert cfg.model.pretrain_epochs == 40 and cfg.split.scheme == "spatial_cv"
    assert (cfg.inputs, cfg.era5_variables) == ("both", ["cape", "blh", "r650"])
    assert by_dir["event_cnn_detection_gs"].model.pretrain_epochs == 0


def test_paper_icp_config(data_root, tmp_path):
    [cfg] = _runs("icp.yaml", ICPExperimentConfig, data_root, tmp_path)
    assert cfg.run_dir == Path("results/paper/icp")
    m = cfg.model
    assert m.variables == list(ICP_VARIABLES)  # the paper's 28 candidates
    assert m.n_type_codes == {"typeH": 4, "typeL": 6}
    assert m.stages == ["greedy", "exhaustive", "clusters", "validation"]
    assert (m.n_exhaustive, m.min_subset_size, m.alpha) == (11, 8, 0.05)
    assert cfg.data.countries == ["Australia", "US", "Canada"]


def test_report(tmp_path):
    run = tmp_path / "rf" / "event_forecast_gs+w19"
    run.mkdir(parents=True)
    by_state = {"none": {"auc": 0.9, "auc_std": 0.01}}
    (run / "metrics.json").write_text(
        json.dumps({"auc": 0.912, "auc_std": 0.034, "auc_by_state": by_state})
    )
    gs = tmp_path / "cnn" / "event_cnn_forecast_gs"
    gs.mkdir(parents=True)
    (gs / "metrics.json").write_text(json.dumps({"auc": 0.5, "auc_std": 0.1}))
    results = paper.collect_pyrocast(tmp_path)
    row = results[
        (results.scheme == "event")
        & (results.model == "rf")
        & (results["mode"] == "forecast")
        & (results.input_set == "gs+w19")
    ].iloc[0]
    assert (row.auc, row.paper_auc, row.paper_auc_std) == (0.912, 0.90, 0.04)
    cnn_gs = results[
        (results.model == "cnn")
        & (results.input_set == "gs")
        & (results.scheme == "event")
    ].set_index("mode")
    assert np.isnan(cnn_gs.auc["detection"])
    assert cnn_gs.auc["forecast_oracle"] == cnn_gs.auc["forecast"] == 0.5
    assert results.auc.notna().sum() == 3
    report = paper.write_report(tmp_path).read_text()
    assert "0.91±0.03 (0.90±0.04)" in report
    assert "ICP has not run yet" in report
    assert (tmp_path / "report" / "fig1_auc_by_state_event.png").exists()
