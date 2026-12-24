import numpy as np


def relu(z):
    return np.maximum(0, z)


def sigmoid_hidden(z):
    return np.exp(-np.logaddexp(0, -z))


class MLP:
    def __init__(self, n_hidden = 100, activation = np.arctan, random_state = 21):
        self.n_hidden = n_hidden
        self.activation = activation
        self.random_state = random_state
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
    def initialize(self, n_features):
        rng = np.random.default_rng(self.random_state)
        self.W1 = rng.normal(0, np.sqrt(1 / n_features), size=(n_features, self.n_hidden))
        self.b1 = np.zeros((1, self.n_hidden))
        self.W2 = rng.normal(0, np.sqrt(1 / self.n_hidden),size=(self.n_hidden, 1))
        self.b2 = np.zeros((1, 1))

    def sigmoid(self, z):
        return np.exp(-np.logaddexp(0, -z))

    def forward(self, X):
        Z1 = X @ self.W1 + self.b1
        H = self.activation(Z1)
        Z2 = H @ self.W2 + self.b2
        P = self.sigmoid(Z2)
        return Z1, H, Z2, P
    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        _, _, _, P = self.forward(X)
        return np.column_stack([1 - P.ravel(), P.ravel()])
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def loss(self, Z2, y):
        y = np.asarray(y).reshape(-1, 1)
        return np.mean(np.logaddexp(0, Z2) - y * Z2) ## L(y,z)=ln(1+e^z)-yz
    def backward(self, X, y, Z1, H, P):
        y = np.asarray(y).reshape(-1, 1)
        m = X.shape[0]

        # производная по выходному слою
        dZ2 = (P - y) / m

        dW2 = H.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dZ1 = (dZ2 @ self.W2.T) * self.activation_derivative(Z1)

        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return dW1, db1, dW2, db2
    def update(self, dW1, db1, dW2, db2, learning_rate):
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
    def fit(self, X, y, epochs=100, batch_size=64, learning_rate=0.01):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).reshape(-1, 1)

        m, n_features = X.shape
        self.initialize(n_features)

        rng = np.random.default_rng(self.random_state)
        self.loss_history = []

        for epoch in range(epochs):
            indices = rng.permutation(m)

            for start in range(0, m, batch_size):
                batch_indices = indices[start:start + batch_size]

                X_batch = X[batch_indices]
                y_batch = y[batch_indices]

                Z1, H, Z2, P = self.forward(X_batch)

                dW1, db1, dW2, db2 = self.backward(
                    X_batch, y_batch, Z1, H, P
                )

                self.update(dW1, db1, dW2, db2, learning_rate)

            _, _, Z2, _ = self.forward(X)
            loss_value = self.loss(Z2, y)

            self.loss_history.append(loss_value)

            if (epoch + 1) % 10 == 0:
                print(f"epoch {epoch + 1}: loss = {loss_value:.4f}")

        return self
    def activation_derivative(self, z):
        if self.activation is np.arctan:
            return 1 / (1 + z**2)

        elif self.activation is sigmoid_hidden:
            s = sigmoid_hidden(z)
            return s * (1 - s)

        elif self.activation is relu:
            return (z > 0).astype(float)

        elif self.activation is np.cos:
            return -np.sin(z)

        elif self.activation is np.tanh:
            return 1 - np.tanh(z)**2
