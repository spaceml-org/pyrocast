"""Tests for pyrocast.icp.icp."""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from sklearn.metrics import roc_auc_score

from pyrocast.icp import icp
from pyrocast.paper import ICP_REFERENCE

VARS11 = ["ch1", "ch6", "u10", "blh", "cape", "z", "sshf", "v", "r850", "uv10", "alt"]


def _delong_reference(y, p0, p1):
    """Textbook O(n^2) DeLong statistic with ties counted as 1/2."""

    def components(p):
        pos, neg = p[y == 1], p[y == 0]
        psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        return psi.mean(), psi.mean(axis=1), psi.mean(axis=0)

    a0, v01_0, v10_0 = components(p0)
    a1, v01_1, v10_1 = components(p1)
    s01 = np.cov(np.stack([v01_0, v01_1]))
    s10 = np.cov(np.stack([v10_0, v10_1]))
    s = s01 / len(v01_0) + s10 / len(v10_0)
    return (a1 - a0) / np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])


class TestDeLong:
    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 300)
        p0 = np.round(y * 0.3 + rng.random(300), 1)  # rounded: many ties
        p1 = np.round(y * 0.6 + rng.random(300), 1)
        return y, p0, p1

    def test_matches_reference(self, data):
        y, p0, p1 = data
        result = icp.delong_test(y, p0, p1)
        assert result["auc_noE"] == pytest.approx(roc_auc_score(y, p0))
        assert result["auc_E"] == pytest.approx(roc_auc_score(y, p1))
        assert result["stat"] == pytest.approx(_delong_reference(y, p0, p1))

    def test_better_model_with_environment(self, data):
        y, p0, p1 = data
        result = icp.delong_test(y, p0, p1)
        assert result["pval_1tail"] < 0.01
        assert result["pval_2tail"] == pytest.approx(2 * result["pval_1tail"])
        swapped = icp.delong_test(y, p1, p0)
        assert swapped["stat"] == pytest.approx(-result["stat"])
        assert swapped["pval_1tail"] > 0.99

    def test_identical_predictions(self, data):
        y, p0, _ = data
        result = icp.delong_test(y, p0, p0)
        assert result["stat"] == 0 and result["pval_1tail"] == 0.5


class FakeTest:
    """Conditional independence test with p = product of per-variable weights."""

    def __init__(self, weights):
        self.weights = weights
        self.calls = []

    def __call__(self, subsets):
        self.calls.append(subsets)
        return [
            {
                "subset": list(s),
                "pval_1tail": float(np.prod([self.weights[v] for v in s])),
                "stat": 0.0,
                "pval_2tail": 1.0,
                "auc_E": 0.5,
                "auc_noE": 0.5,
            }
            for s in subsets
        ]


class TestGreedy:
    def test_order_and_causal_set(self):
        # removing a variable with a small weight raises p the most
        weights = {"a": 0.01, "b": 0.5, "c": 0.9, "d": 0.99}
        steps = icp.greedy_icp(FakeTest(weights), list(weights))
        assert [s["excluded"] for s in steps] == ["a", "b", "c", "d"]
        assert steps[0]["remaining"] == ["b", "c", "d"]
        assert steps[0]["pval_1tail"] == pytest.approx(0.5 * 0.9 * 0.99)
        assert np.isnan(steps[-1]["pval_1tail"])
        # the first test already rejects: nothing is excluded
        assert icp.greedy_causal_set(steps, alpha=0.5) == ["a", "b", "c", "d"]
        # no test rejects: only the last variable is left
        assert icp.greedy_causal_set(steps, alpha=0.05) == ["d"]

    def test_causal_set_from_paper_pvalues(self):
        ref = ICP_REFERENCE
        steps = [
            {"excluded": v, "pval_1tail": np.nan if p is None else p}
            for v, p in zip(ref["greedy_order"], ref["greedy_pvalues"])
        ]
        assert icp.greedy_causal_set(steps, 0.05) == ref["greedy_causal_set"]


def test_subsets_of_size():
    subsets = icp.subsets_of_size(VARS11, 8)
    assert len(subsets) == 232  # as in the paper
    assert all(len(s) >= 8 for s in subsets)


def test_defining_sets():
    accepted = [["a", "b"], ["b", "c"]]
    assert icp.defining_sets(accepted, ["a", "b", "c"]) == [["b"], ["a", "c"]]
    assert icp.defining_sets([], ["a"]) == []


def test_intersection():
    assert icp.intersection([["a", "b", "c"], ["c", "a"]]) == ["a", "c"]
    assert icp.intersection([]) == []


def test_cluster_subsets():
    clusters = [["a", "b"], ["b"], ["c"], ["d", "a"]]
    subsets = icp.cluster_subsets(clusters, ["a", "b", "c", "d"], 3)
    # {a,b}+{b}+{c} and {a,b}+{c}+{d,a} etc.: 5 combinations, 3 distinct unions
    assert subsets == [["a", "b", "c"], ["a", "b", "d"], ["a", "b", "c", "d"]]


def test_hsic_clusters():
    matrix = np.array([[np.nan, 0.3, 0.1], [0.3, np.nan, 0.25], [0.1, 0.25, np.nan]])
    clusters = icp.hsic_clusters(matrix, ["a", "b", "c"], 0.25)
    assert clusters == [["a", "b"], ["b", "a", "c"], ["c", "b"]]


def test_normalised_hsic():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    dependent = icp.normalised_hsic(x, x[:, :1])
    independent = icp.normalised_hsic(x, rng.normal(size=(200, 2)))
    assert dependent > 0.2 > independent > 0
    assert icp.normalised_hsic(x, x) == pytest.approx(1.0)


def test_environment():
    index = pd.DataFrame(
        {
            "longitude": [150.0],
            "latitude": [-30.0],
            "datetime": [pd.Timestamp("2020-07-02 05:00")],
        }
    )
    env = icp.environment(index, ["latitude", "date"])
    np.testing.assert_allclose(env, [[-30.0, 2020 + 183 / 366]])


def test_oof_predictions_do_not_use_own_fold():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 2))
    y = np.tile([0, 1], 30)
    folds = np.repeat([0, 1, 2], 20)
    cfg = icp.ICPConfig(n_estimators=5)
    p = icp.oof_predictions(x, y, folds, 5, cfg)
    assert p.shape == (60,) and np.all((0 <= p) & (p <= 1))
    # a sample's prediction does not change when its own label changes
    y2 = y.copy()
    y2[folds == 0] = 1 - y2[folds == 0]
    np.testing.assert_array_equal(
        p[folds == 0], icp.oof_predictions(x, y2, folds, 5, cfg)[folds == 0]
    )


def _ci_data(seed=0):
    rng = np.random.default_rng(seed)
    blocks = {v: rng.normal(size=(60, 2)) for v in ("a", "b", "c")}
    env = rng.normal(size=(60, 1))
    y = np.tile([0, 1], 30)
    folds = np.repeat([0, 1, 2], 20)
    return blocks, env, y, folds


class TestTestCache:
    def test_reused_only_with_same_data_and_settings(self, tmp_path):
        cache = tmp_path / "icp_tests.jsonl"
        blocks, env, y, folds = _ci_data()
        cfg = icp.ICPConfig(n_estimators=3, n_jobs=1)
        first = icp.ConditionalIndependenceTest(blocks, env, y, folds, cfg, cache)
        first([["a", "b"], ["c"]])
        # same inputs, other variable order: every test is reused
        again = icp.ConditionalIndependenceTest(
            dict(reversed(blocks.items())), env, y, folds, cfg, cache
        )
        assert set(again.results) == {("b", "a"), ("c",)}
        # other forest settings: nothing is reused
        other = icp.ICPConfig(n_estimators=4, n_jobs=1)
        assert not icp.ConditionalIndependenceTest(
            blocks, env, y, folds, other, cache
        ).results
        # other data for one variable: only the tests without it are reused
        changed = dict(blocks, a=blocks["a"] + 1)
        test = icp.ConditionalIndependenceTest(changed, env, y, folds, cfg, cache)
        assert set(test.results) == {("c",)}
        # other environment or folds: nothing is reused
        assert not icp.ConditionalIndependenceTest(
            blocks, env + 1, y, folds, cfg, cache
        ).results
        assert not icp.ConditionalIndependenceTest(
            blocks, env, y, folds[::-1], cfg, cache
        ).results

    def test_cut_off_last_line_is_dropped(self, tmp_path):
        cache = tmp_path / "icp_tests.jsonl"
        blocks, env, y, folds = _ci_data()
        cfg = icp.ICPConfig(n_estimators=3, n_jobs=1)
        icp.ConditionalIndependenceTest(blocks, env, y, folds, cfg, cache)(
            [["a"], ["b"]]
        )
        text = cache.read_text()
        cache.write_text(text[: len(text) - 20])  # killed while writing
        test = icp.ConditionalIndependenceTest(blocks, env, y, folds, cfg, cache)
        assert set(test.results) == {("a",)}
        test([["b"], ["c"]])
        records = [json.loads(line) for line in cache.read_text().splitlines()]
        assert [r["subset"] for r in records] == [["a"], ["b"], ["c"]]

    def test_corrupt_middle_line_is_refused(self, tmp_path):
        cache = tmp_path / "icp_tests.jsonl"
        cache.write_text('{"subset": ["a"]}\n{"subs\n{"subset": ["b"]}\n')
        blocks, env, y, folds = _ci_data()
        cfg = icp.ICPConfig(n_estimators=3, n_jobs=1)
        with pytest.raises(ValueError, match="line 2"):
            icp.ConditionalIndependenceTest(blocks, env, y, folds, cfg, cache)


def test_stage_checks_fingerprint(tmp_path):
    path = tmp_path / "greedy.json"
    assert icp._stage(path, lambda: [1, 2], "abc") == [1, 2]
    assert (tmp_path / "greedy.fingerprint").read_text().strip() == "abc"
    assert icp._stage(path, lambda: pytest.fail("recomputed"), "abc") == [1, 2]
    with pytest.raises(ValueError, match="greedy.json was computed"):
        icp._stage(path, lambda: [3], "other")
    # a stage saved before fingerprints existed is refused too
    (tmp_path / "greedy.fingerprint").unlink()
    with pytest.raises(ValueError, match="no fingerprint"):
        icp._stage(path, lambda: [3], "abc")
    assert not list(tmp_path.glob("*.tmp*"))


def test_fingerprint():
    a = np.arange(6.0)
    assert icp.fingerprint(a, {"x": 1}) == icp.fingerprint(a.copy(), {"x": 1})
    assert icp.fingerprint(a) != icp.fingerprint(a.reshape(2, 3))
    assert icp.fingerprint(a) != icp.fingerprint(a.astype(np.float32))
    assert icp.fingerprint([1, 2]) != icp.fingerprint([12])
    ids = np.array(["w1", "w2"], dtype=object)
    assert icp.fingerprint(ids) == icp.fingerprint(ids.copy())


def test_config_stages_and_variables():
    cfg = icp.ICPConfig(stages=["validation", "greedy"])
    assert cfg.stages == ["greedy", "validation"]
    with pytest.raises(ValueError, match="greedy"):
        icp.ICPConfig(stages=["exhaustive"])
    with pytest.raises(ValueError, match="greedy"):
        icp.ICPConfig(stages=["validation"], exhaustive_variables=["ch1", "ch2"])
    # exhaustive ICP alone, on given variables
    icp.ICPConfig(stages=["exhaustive"], exhaustive_variables=["ch1", "ch2"])
    with pytest.raises(ValueError, match="Unknown ICP variables"):
        icp.ICPConfig(variables=["ch1", "nope"])
    with pytest.raises(ValueError, match="not in variables"):
        icp.ICPConfig(variables=["ch1", "ch2"], exhaustive_variables=["ch1", "cape"])


def _write_config(path, data_root, out, model, elevation=None):
    data = {"root": str(data_root), "n_jobs": 1}
    if elevation is not None:
        data["elevation_path"] = str(elevation)
    path.write_text(
        yaml.safe_dump(
            {
                "experiment_name": "icp",
                "output_dir": str(out),
                "data": data,
                "split": {"scheme": "event_cv", "n_folds": 3},
                "model": {"n_estimators": 3, "n_jobs": 1, **model},
            }
        )
    )
    return path


def test_icp_main_variables_and_stages(tmp_path, data_root):
    # no altitude, so no elevation grid; only the stages asked for
    model = {
        "variables": ["ch1", "cape", "blh", "typeL"],
        "stages": ["greedy", "exhaustive"],
        "n_exhaustive": 3,
        "min_subset_size": 2,
    }
    path = _write_config(tmp_path / "icp.yaml", data_root, tmp_path / "out", model)
    icp.main(["--config", str(path)])
    run_dir = tmp_path / "out" / "icp"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["variables"] == model["variables"]
    assert sorted(metrics["greedy_order"]) == sorted(model["variables"])
    assert metrics["n_features"] == 3 * 11 + 21  # every typeL code kept
    assert metrics["exhaustive"]["n_tested"] == 4  # 3 pairs and the triple
    assert "clusters" not in metrics and "validation" not in metrics
    assert not (run_dir / "clusters.json").exists()
    tests = (run_dir / "icp_tests.jsonl").read_text()
    # a saved stage of other settings or variables is refused before any test
    model["min_subset_size"] = 3
    _write_config(path, data_root, tmp_path / "out", model)
    with pytest.raises(ValueError, match="exhaustive.json was computed"):
        icp.main(["--config", str(path)])
    model["min_subset_size"] = 2
    model["variables"] = ["ch1", "cape", "blh"]
    _write_config(path, data_root, tmp_path / "out", model)
    with pytest.raises(ValueError, match="greedy.json was computed"):
        icp.main(["--config", str(path)])
    # other forests: no cached test is valid, and none is run before refusing
    model["variables"] = ["ch1", "cape", "blh", "typeL"]
    model["n_estimators"] = 4
    _write_config(path, data_root, tmp_path / "out", model)
    with pytest.raises(ValueError, match="greedy.json was computed"):
        icp.main(["--config", str(path)])
    assert (run_dir / "icp_tests.jsonl").read_text() == tests


@pytest.mark.slow
def test_icp_main_paper_study(tmp_path, data_root):
    lat, lon = np.arange(89.75, -90, -0.5), np.arange(0.25, 360, 0.5)
    elevation = tmp_path / "elev.nc"
    xr.Dataset(
        {"data": (("lat", "lon"), np.add.outer(lat, lon))},
        coords={"lat": lat, "lon": lon},
    ).to_netcdf(elevation)
    model = {
        "n_type_codes": {"typeH": 4, "typeL": 6},
        "stages": ["greedy", "exhaustive", "clusters", "validation"],
        "validation_n_estimators": 3,
        "n_exhaustive": 4,
        "min_subset_size": 3,
        "hsic_samples": 20,
    }
    path = _write_config(
        tmp_path / "icp.yaml", data_root, tmp_path / "out", model, elevation
    )
    icp.main(["--config", str(path)])
    run_dir = tmp_path / "out" / "icp"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert sorted(metrics["greedy_order"]) == sorted(icp.ICP_VARIABLES)
    assert len(icp.ICP_VARIABLES) == 28
    assert metrics["n_features"] == 26 * 11 + 4 + 6  # 296, as in the paper
    assert metrics["exhaustive"]["variables"] == [
        v for v in icp.ICP_VARIABLES if v in metrics["greedy_order"][-4:]
    ]
    assert metrics["exhaustive"]["n_tested"] == 5
    validation = json.loads((run_dir / "validation.json").read_text())
    assert len(validation) == 2 * 28
    n_tests = len((run_dir / "icp_tests.jsonl").read_text().splitlines())
    # a second run reloads every stage and repeats no test
    icp.main(["--config", str(path)])
    assert len((run_dir / "icp_tests.jsonl").read_text().splitlines()) == n_tests
