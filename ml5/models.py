import pandas as pd
import numpy as np
from collections import Counter


class Node:
    def __init__(self, X=None, y=None, depth=0, task="classification"):
        self.X = X
        self.y = y
        self.depth = depth
        self.task = task
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.proba = None

    def is_leaf(self):
        return self.value is not None

    def gini(self, y=None):
        if y is None:
            y = self.y
        if len(y) == 0:
            return 0
        counts = Counter(y)
        gini = 1
        for cls in counts:
            p = counts[cls] / len(y)
            gini -= p ** 2
        return gini

    def mse(self, y=None):
        if y is None:
            y = self.y
        if len(y) == 0:
            return 0
        mean_value = np.mean(y)
        return np.mean((y - mean_value) ** 2)

    def std(self, y=None):
        if y is None:
            y = self.y
        if len(y) == 0:
            return 0
        return np.std(y)

    def impurity(self, y=None, criterion="gini"):
        if criterion == "gini":
            return self.gini(y)
        if criterion == "mse":
            return self.mse(y)
        if criterion == "std":
            return self.std(y)

    def split(self, feature_index, threshold):
        left_mask = self.X[:, feature_index] <= threshold
        right_mask = self.X[:, feature_index] > threshold
        X_left = self.X[left_mask]
        y_left = self.y[left_mask]
        X_right = self.X[right_mask]
        y_right = self.y[right_mask]
        return X_left, y_left, X_right, y_right

    def calculate_gain(self, y_left, y_right, criterion):
        if len(y_left) == 0 or len(y_right) == 0:
            return 0
        parent_impurity = self.impurity(self.y, criterion)
        left_impurity = self.impurity(y_left, criterion)
        right_impurity = self.impurity(y_right, criterion)
        children_impurity = (
            len(y_left) / len(self.y) * left_impurity
            + len(y_right) / len(self.y) * right_impurity
        )
        gain = parent_impurity - children_impurity
        return gain

    def get_thresholds(self, feature_values):
        percentiles = np.linspace(0, 100, 50)
        thresholds = np.percentile(feature_values, percentiles)
        thresholds = np.unique(thresholds)
        return thresholds

    def find_best_split(self, criterion="gini"):
        best_feature = None
        best_threshold = None
        best_gain = 0

        n_samples, n_features = self.X.shape

        parent_impurity = self.impurity(self.y, criterion)

        for feature_index in range(n_features):
            feature_values = self.X[:, feature_index]
            thresholds = self.get_thresholds(feature_values)

            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask

                y_left = self.y[left_mask]
                y_right = self.y[right_mask]

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                left_impurity = self.impurity(y_left, criterion)
                right_impurity = self.impurity(y_right, criterion)

                children_impurity = (
                    len(y_left) / len(self.y) * left_impurity
                    + len(y_right) / len(self.y) * right_impurity
                )

                gain = parent_impurity - children_impurity

                if gain > best_gain:
                    best_feature = feature_index
                    best_threshold = threshold
                    best_gain = gain

        return best_feature, best_threshold, best_gain

    def find_random_split(self, criterion="gini", max_features=None, rng=None):
        if rng is None:
            rng = np.random.default_rng()

        best_feature = None
        best_threshold = None
        best_gain = 0

        n_samples, n_features = self.X.shape

        if max_features is None:
            n_try = max(1, int(np.sqrt(n_features)))
        elif max_features == "sqrt":
            n_try = max(1, int(np.sqrt(n_features)))
        elif max_features == "log2":
            n_try = max(1, int(np.log2(n_features)))
        elif isinstance(max_features, int):
            n_try = max_features
        elif isinstance(max_features, float):
            n_try = max(1, int(max_features * n_features))
        else:
            n_try = n_features

        n_try = min(n_try, n_features)

        features = rng.choice(n_features, size=n_try, replace=False)

        parent_impurity = self.impurity(self.y, criterion)

        for feature_index in features:
            feature_values = self.X[:, feature_index]
            thresholds = self.get_thresholds(feature_values)

            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask

                y_left = self.y[left_mask]
                y_right = self.y[right_mask]

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                left_impurity = self.impurity(y_left, criterion)
                right_impurity = self.impurity(y_right, criterion)

                children_impurity = (
                    len(y_left) / len(self.y) * left_impurity
                    + len(y_right) / len(self.y) * right_impurity
                )

                gain = parent_impurity - children_impurity

                if gain > best_gain:
                    best_feature = feature_index
                    best_threshold = threshold
                    best_gain = gain

        return best_feature, best_threshold, best_gain


class BaseDecisionTree:
    def __init__(
        self,max_depth=None,min_samples_split=2,random=False,max_features=None,n_thresholds=20,random_state=None, task="classification", criterion="gini"
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

        self.random = random
        self.max_features = max_features

        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

        self.task = task
        self.criterion = criterion

        self.root = None
        self.classes_ = None
        self.n_features_ = None

    def make_leaf(self, node):
        if self.task == "regression":
            node.value = float(np.mean(node.y))
            return node

        classes, counts = np.unique(node.y, return_counts=True)

        most_common_class = classes[np.argmax(counts)]
        node.value = most_common_class

        total = len(node.y)
        node.proba = {}

        for cls, cnt in zip(classes, counts):
            node.proba[cls] = cnt / total

        return node

    def stop_check(self, node):
        if self.max_depth is not None and node.depth >= self.max_depth:
            return True

        if len(node.y) < self.min_samples_split:
            return True

        if self.task == "classification":
            if len(np.unique(node.y)) == 1:
                return True

        if self.task == "regression":
            if node.mse() == 0:
                return True

        return False

    def build_tree(self, node):
        if self.stop_check(node):
            return self.make_leaf(node)

        if self.random:
            feature_index, threshold, gain = node.find_random_split(criterion=self.criterion, max_features=self.max_features, rng=self.rng)
        else:
            feature_index, threshold, gain = node.find_best_split(criterion=self.criterion)

        if feature_index is None or gain <= 0:
            return self.make_leaf(node)

        X_left, y_left, X_right, y_right = node.split(feature_index,threshold)

        if len(y_left) == 0 or len(y_right) == 0:
            return self.make_leaf(node)

        node.feature_index = feature_index
        node.threshold = threshold

        node.left = Node(X=X_left, y=y_left, depth=node.depth + 1, task=self.task)

        node.right = Node(X=X_right, y=y_right, depth=node.depth + 1, task=self.task)

        self.build_tree(node.left)
        self.build_tree(node.right)

        return node

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        self.n_features_ = X.shape[1]

        if self.task == "classification":
            self.classes_ = np.unique(y)

        self.root = Node(
            X=X,
            y=y,
            depth=0,
            task=self.task
        )

        self.build_tree(self.root)

        return self

    def traverse_tree(self, row):
        node = self.root

        while not node.is_leaf():
            if row[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right

        return node

    def predict(self, X):
        X = np.array(X)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        predictions = []

        for row in X:
            leaf = self.traverse_tree(row)
            predictions.append(leaf.value)

        return np.array(predictions)


class CustomDecisionTreeClassifier(BaseDecisionTree):
    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        random=False,
        max_features=None,
        n_thresholds=20,
        random_state=None
    ):
        super().__init__(max_depth=max_depth, min_samples_split=min_samples_split, random=random,
                         max_features=max_features,n_thresholds=n_thresholds,
                         random_state=random_state, task="classification", criterion="gini")

    def predict_proba(self, X):
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        result = np.zeros((len(X), len(self.classes_)))

        for i, row in enumerate(X):
            leaf = self.traverse_tree(row)

            for cls, p in leaf.proba.items():
                class_index = np.where(self.classes_ == cls)[0][0]
                result[i, class_index] = p

        return result


class CustomDecisionTreeRegressor(BaseDecisionTree):
    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        random=False,
        max_features=None,
        n_thresholds=20,
        random_state=None,
        criterion="mse"
    ):
        super().__init__(
            max_depth=max_depth,min_samples_split=min_samples_split,random=random,max_features=max_features,
            n_thresholds=n_thresholds,random_state=random_state,task="regression",
            criterion=criterion)


class CustomRandomForestClassifier:
    def __init__(
        self, n_estimators=50, max_depth=4,min_samples_split=100,max_features="sqrt",
        n_thresholds=20, random_state=None
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.n_thresholds = n_thresholds
        self.random_state = random_state

        self.trees = []
        self.classes_ = None
        self.rng = np.random.default_rng(random_state)

    def fit(self, X, y):
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X = X.values

        if isinstance(y, pd.Series):
            y = y.values

        X = np.array(X)
        y = np.array(y)

        self.classes_ = np.unique(y)
        self.trees = []

        n_samples = X.shape[0]

        for i in range(self.n_estimators):
            sample_indices = self.rng.choice(
                n_samples,
                size=n_samples,
                replace=True
            )

            X_sample = X[sample_indices]
            y_sample = y[sample_indices]


            tree = CustomDecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                random=True,
                max_features=self.max_features,
                n_thresholds=self.n_thresholds,
                random_state= self.random_state
            )

            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

        return self

    def predict_proba(self, X):
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X = X.values

        X = np.array(X)

        proba_sum = np.zeros((len(X), len(self.classes_)))

        for tree in self.trees:
            tree_proba = tree.predict_proba(X)

            for j, cls in enumerate(tree.classes_):
                forest_class_index = np.where(self.classes_ == cls)[0][0]
                proba_sum[:, forest_class_index] += tree_proba[:, j]

        return proba_sum / self.n_estimators

    def predict(self, X):
        proba = self.predict_proba(X)
        class_indices = np.argmax(proba, axis=1)

        return self.classes_[class_indices]


class CustomGBDT:
    def __init__(self, max_depth=3, number_of_trees=50, max_features=None, lr=0.1,threshold=0.5):
        self.max_depth = max_depth
        self.number_of_trees = number_of_trees
        self.max_features = max_features
        self.lr = lr
        self.threshold = threshold
        self.trees = []
        self.F0 = 0

    def sigmoid(self, X):
        X = np.clip(X, -500, 500)
        return 1 / (1 + np.exp(-X))

    def fit(self, X, y):
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X = X.values

        if isinstance(y, pd.Series):
            y = y.values

        X = np.array(X)
        y = np.array(y)

        self.trees = []

        p0 = np.mean(y)
        self.F0 = np.log(p0 / (1 - p0))

        F = np.full(len(y), self.F0)

        for i in range(self.number_of_trees):
            p = self.sigmoid(F)

            negative_gradient = y - p

            tree = CustomDecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=2,
                random=True,
                max_features=self.max_features
            )

            tree.fit(X, negative_gradient)

            update = tree.predict(X)

            F += self.lr * update

            self.trees.append(tree)

        return self

    def predict_proba(self, X):
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X = X.values

        X = np.array(X)

        F = np.full(X.shape[0], self.F0)

        for tree in self.trees:
            F += self.lr * tree.predict(X)

        proba_class_1 = self.sigmoid(F)

        return proba_class_1

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba >= self.threshold).astype(int)
