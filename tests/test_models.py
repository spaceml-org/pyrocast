"""Tests for pyrocast.models — import and basic instantiation."""

import numpy as np
import pytest
import torch


class TestCNN:
    def test_forward_shape(self):
        from pyrocast.models.cnn import CNN

        model = CNN(n_channels=6)
        x = torch.randn(2, 6, 200, 200)
        y = model(x)
        assert y.shape == (2, 2)

    def test_hidden_layer(self):
        from pyrocast.models.cnn import CNN

        model = CNN(n_channels=6)
        hidden, indices, sizes = model.encoder(torch.randn(1, 6, 200, 200))
        assert hidden.shape == (1, 16)
        assert len(indices) == len(sizes) == 5


class TestRandomForest:
    def test_init_and_fit(self):
        from pyrocast.models.random_forest import RandomForest

        rf = RandomForest(n_estimators=10)
        rng = np.random.RandomState(0)
        X = rng.rand(50, 5)
        y = rng.randint(0, 2, size=50)
        rf.fit(X, y)
        preds = rf.predict(X)
        assert len(preds) == 50

    def test_inherits_sklearn(self):
        from sklearn.ensemble import RandomForestClassifier
        from pyrocast.models.random_forest import RandomForest

        rf = RandomForest()
        assert isinstance(rf, RandomForestClassifier)


class TestDataprep:
    def test_flatten(self):
        from pyrocast.utils.data.dataprep import flatten

        assert flatten([[1, 2], [3, [4, 5]]]) == [1, 2, 3, 4, 5]
        assert flatten([]) == []
        assert flatten([1, 2, 3]) == [1, 2, 3]
