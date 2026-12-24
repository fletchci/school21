import numpy as np
import unittest

from ml4.models import CustomKNN, CustomLogisticRegression, CustomNaiveBayes
from ml5.models import (
    CustomDecisionTreeClassifier, CustomDecisionTreeRegressor,
    CustomRandomForestClassifier, CustomGBDT,
)
from ml7.models import CustomKMeans, CustomDBSCAN
from ml8.models import MLP


rng = np.random.default_rng(21)
y = np.arange(120) % 2
X = rng.normal(0, 0.1, (120, 2)) + (2 * y[:, None] - 1)


class Models(unittest.TestCase):
    def test_binary(self):
        models = [
            CustomKNN(), CustomNaiveBayes(),
            CustomLogisticRegression(epoch=60, batch=16, speed=0.1, random_state=21),
            CustomDecisionTreeClassifier(max_depth=3),
            CustomRandomForestClassifier(n_estimators=5, min_samples_split=4),
            CustomGBDT(number_of_trees=10), MLP(n_hidden=8),
        ]
        for model in models:
            with self.subTest(model=type(model).__name__):
                model.fit(X[:100], y[:100])
                predictions = np.asarray(model.predict(X[100:])).ravel()
                assert predictions.shape == (20,)
                assert np.mean(predictions == y[100:]) >= 0.9


    def test_regression(self):
        model = CustomDecisionTreeRegressor(max_depth=3)
        model.fit(X[:100], y[:100].astype(float))
        assert np.mean((model.predict(X[100:]) - y[100:]) ** 2) < 0.1


    def test_clusters(self):
        for model in [CustomKMeans(2), CustomDBSCAN(0.6, 3)]:
            labels = model.fit_predict(X)
            assert len(set(labels)) == 2
            assert np.array_equal(labels == labels[0], y == y[0])
