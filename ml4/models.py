import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class CustomLogisticRegression(BaseEstimator, ClassifierMixin):
    def __init__(self, penalty = 'l2', reg_lambda = 0.001, random_state = None, epoch = 600, batch = 128, w0 = 0, threshold = 0.3, speed = 0.001):
        self.penalty = penalty
        self.random_state = random_state
        self.epoch = epoch
        self.batch = batch
        self.w0 = w0
        self.threshold = threshold
        self.speed = speed
        self.reg_lambda = reg_lambda
    def board(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values

        X = np.array(X)
        y = np.array(y)

        np.random.seed(self.random_state)
        self.weights = np.random.randn(X.shape[1]) * 0.01
        self.w0 = 0.0

        n_samples = len(X)

        for epoch in range(self.epoch):
            for start in range(0, n_samples, self.batch):
                end = start + self.batch
                X_batch = X[start:end]
                y_batch = y[start:end]

                z = X_batch @ self.weights + self.w0
                p = self.board(z)

                error = p - y_batch
                grad_w = X_batch.T @ error / len(X_batch)
                grad_w0 = np.mean(error)

                if self.penalty == 'l2':
                    grad_w += self.reg_lambda * self.weights

                self.weights -= self.speed * grad_w
                self.w0 -= self.speed * grad_w0

        return self

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        X_arr = X
        z = X_arr @ self.weights + self.w0
        p = self.board(z)
        return (p >= self.threshold).astype(int)

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        X_arr = X
        z = X_arr @ self.weights + self.w0
        p = self.board(z)
        return np.vstack([1 - p, p]).T


class CustomNaiveBayes(BaseEstimator, ClassifierMixin):
    def __init__(self):
        self.means = {}
        self.disp = {}
        self.apriors = {}
        self.classes = None

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values

        X = np.array(X)
        y = np.array(y)

        self.classes = np.unique(y)

        for c in self.classes:
            index = (y == c)
            X_c = X[index]
            self.means[c] = np.mean(X_c, axis=0)
            self.disp[c] = np.var(X_c, axis=0)
            self.apriors[c] = len(X_c) / len(X)

    def log_likelihood(self, X, c):
        X = np.array(X)
        mean = self.means[c]
        disp = self.disp[c] + 1e-12
        return -0.5 * np.sum(
            np.log(2 * np.pi * disp) + ((X - mean) ** 2) / disp,
            axis=1
        )

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        log_class = []

        for c in self.classes:
            prior = np.log(self.apriors[c])
            ll = self.log_likelihood(X, c)
            log_class.append(ll + prior)

        indx_max = np.argmax(log_class, axis = 0)
        return self.classes[indx_max]


    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values

        log_post = []
        for c in self.classes:
            prior = np.log(self.apriors[c])
            ll = self.log_likelihood(X, c)
            log_post.append(ll + prior)

        log_post = np.vstack(log_post).T
        return log_post


class CustomKNN():
    def __init__(self, k = 3):
        self.k = k

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            X = X.values
        self.X = X
        self.y = np.array(y)


    def distance(self, x):
        return np.sqrt(np.sum((self.X - x)**2, axis=1))

    def predict(self, X):
        preds = []
        for x in X:
            distances = self.distance(x)
            idx = np.argsort(distances)[:self.k]
            classes = self.y[idx]
            vals, counts = np.unique(classes, return_counts=True)
            preds.append(vals[np.argmax(counts)])
        return np.array(preds)

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        X = np.array(X)

        classes_all = np.unique(self.y)
        probs = []

        for x in X:
            dists = self.distance(x)
            idx = np.argsort(dists)[:self.k]
            classes = self.y[idx]

            p = [(np.sum(classes == c) / self.k) for c in classes_all]
            probs.append(p)

        return np.array(probs)
