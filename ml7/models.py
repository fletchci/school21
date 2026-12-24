import numpy as np


class CustomKMeans:
    def __init__(self, n_clusters, max_iter=100, tol=1e-4, random_state=21):
        self.rng = np.random.default_rng(random_state)
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol

    def initialize_centroids(self, data):
        centroid_indexes = [self.rng.integers(len(data))]
        min_distances = np.sum((data - data[centroid_indexes[0]]) ** 2, axis=1)

        for _ in range(1, self.n_clusters):
            centroid_index = np.argmax(min_distances)
            centroid_indexes.append(centroid_index)
            distances = np.sum((data - data[centroid_index]) ** 2, axis=1)
            min_distances = np.minimum(min_distances, distances)

        return data[centroid_indexes].copy()

    def assign_clusters(self, data, centroids):
        distances = np.sum((data[:, None] - centroids[None]) ** 2, axis=2)
        return np.argmin(distances, axis=1)

    def update_centroids(self, data, labels, centroids):
        new_centroids = []
        for cluster in range(self.n_clusters):
            cluster_points = data[labels == cluster]
            if len(cluster_points) == 0:
                new_centroids.append(centroids[cluster])
            else:
                new_centroids.append(cluster_points.mean(axis=0))
        return np.array(new_centroids)

    def fit(self, X):
        X = np.asarray(X)
        centroids = self.initialize_centroids(X)

        for _ in range(self.max_iter):
            labels = self.assign_clusters(X, centroids)
            new_centroids = self.update_centroids(X, labels, centroids)
            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            if shift <= self.tol:
                break

        self.centroids = centroids
        self.labels = self.assign_clusters(X, centroids)
        return self

    def predict(self, X):
        return self.assign_clusters(np.asarray(X), self.centroids)

    def fit_predict(self, X):
        return self.fit(X).labels


class CustomDBSCAN:
    def __init__(self, eps, min_samples):
        self.eps = eps
        self.min_samples = min_samples

    def region_query(self, X, point_index):
        squared_distances = np.sum((X - X[point_index]) ** 2, axis=1)
        return np.where(squared_distances <= self.eps ** 2)[0]

    def expand_cluster(self, X, point_index, neighbor_indexes, cluster_id):
        self.labels[point_index] = cluster_id
        neighbor_indexes = list(neighbor_indexes)
        neighbor_set = set(neighbor_indexes)
        neighbor_position = 0

        while neighbor_position < len(neighbor_indexes):
            current_index = neighbor_indexes[neighbor_position]

            if not self.visited[current_index]:
                self.visited[current_index] = True
                current_neighbors = self.region_query(X, current_index)

                if len(current_neighbors) >= self.min_samples:
                    self.core_mask[current_index] = True
                    for new_neighbor_index in current_neighbors:
                        if new_neighbor_index not in neighbor_set:
                            neighbor_indexes.append(new_neighbor_index)
                            neighbor_set.add(new_neighbor_index)

            if self.labels[current_index] == -1:
                self.labels[current_index] = cluster_id

            neighbor_position += 1

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.X_train = X
        self.labels = np.full(len(X), -1, dtype=int)
        self.visited = np.zeros(len(X), dtype=bool)
        self.core_mask = np.zeros(len(X), dtype=bool)
        cluster_id = 0

        for point_index in range(len(X)):
            if self.visited[point_index]:
                continue

            self.visited[point_index] = True
            neighbor_indexes = self.region_query(X, point_index)

            if len(neighbor_indexes) < self.min_samples:
                continue

            self.core_mask[point_index] = True
            self.expand_cluster(X, point_index, neighbor_indexes, cluster_id)
            cluster_id += 1

        return self

    def fit_predict(self, X):
        return self.fit(X).labels

    def predict(self, X, batch_size=2000):
        X = np.asarray(X, dtype=float)
        core_indexes = np.where(self.core_mask)[0]
        predicted_labels = np.full(len(X), -1, dtype=int)

        if len(core_indexes) == 0:
            return predicted_labels

        core_points = self.X_train[core_indexes]
        core_labels = self.labels[core_indexes]

        for start in range(0, len(X), batch_size):
            end = min(start + batch_size, len(X))
            squared_distances = np.sum((X[start:end, None] - core_points[None]) ** 2, axis=2)
            nearest_core_indexes = np.argmin(squared_distances, axis=1)
            nearest_distances = squared_distances[np.arange(end - start), nearest_core_indexes]
            inside_eps = nearest_distances <= self.eps ** 2
            batch_labels = np.full(end - start, -1, dtype=int)
            batch_labels[inside_eps] = core_labels[nearest_core_indexes[inside_eps]]
            predicted_labels[start:end] = batch_labels

        return predicted_labels
