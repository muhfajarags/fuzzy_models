import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import KMeans

class EM_iFCM(BaseEstimator, ClusterMixin):
    """
    Edge-Modified iFCM (EM-iFCM) Clustering Algorithm
    
    EM-iFCM extends Improved FCM by incorporating edge modification to handle imbalanced data,
    mitigating the "siphon effect" through dynamic edge sample weighting.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    m : float, default=2.0
        Fuzziness parameter (fuzzifier). Higher values make the clustering fuzzier.
        Must be > 1.0.
    
    delta_prime : float, default=0.5
        Hyperparameter controlling the update of edge modification factor δ_i.
        Must be between 0 and 1.
    
    max_iter : int, default=100
        Maximum number of iterations.
    
    tol : float, default=1e-4
        Convergence tolerance. Algorithm stops when the change in cluster centers
        is less than this value.
    
    init : str or array-like, default='kmeans'
        Initialization method:
        - 'random': Random initialization of cluster centers
        - 'kmeans': K-means initialization (default for EM-iFCM)
        - 'kmeans++': K-means++ initialization
        - array-like: Initial cluster centers of shape (n_clusters, n_features)
    
    random_state : int, optional
        Random state for reproducible results.
    
    Attributes
    ----------
    cluster_centers_ : array, shape (n_clusters, n_features)
        Coordinates of cluster centers.
    
    labels_ : array, shape (n_samples,)
        Labels of each point (hard clustering based on maximum membership).
    
    membership_ : array, shape (n_samples, n_clusters)
        Fuzzy membership matrix.
    
    edge_factors_ : array, shape (n_samples,)
        Edge modification factors δ_i for each data point.
    
    n_iter_ : int
        Number of iterations run.
    
    inertia_ : float
        Sum of squared distances to cluster centers with edge and uncertainty terms.
    """
    
    def __init__(self, n_clusters=3, m=2.0, delta_prime=0.5, max_iter=100, 
                 tol=1e-4, init='kmeans', random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.delta_prime = delta_prime
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state
        
        if self.m <= 1.0:
            raise ValueError("Fuzziness parameter m must be > 1.0")
        if not 0 <= self.delta_prime <= 1:
            raise ValueError("Hyperparameter delta_prime must be between 0 and 1")
    
    def _initialize_centers(self, X):
        """Initialize cluster centers using improved methods"""
        n_samples, n_features = X.shape
        
        if isinstance(self.init, np.ndarray):
            if self.init.shape != (self.n_clusters, n_features):
                raise ValueError(f"Initial centers must have shape ({self.n_clusters}, {n_features})")
            return self.init.copy()
        
        elif self.init == 'kmeans':
            np.random.seed(self.random_state)
            kmeans = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
            kmeans.fit(X)
            return kmeans.cluster_centers_
        
        elif self.init == 'random':
            np.random.seed(self.random_state)
            min_vals = np.min(X, axis=0)
            max_vals = np.max(X, axis=0)
            return np.random.uniform(min_vals, max_vals, size=(self.n_clusters, n_features))
        
        elif self.init == 'kmeans++':
            return self._kmeans_plus_plus_init(X)
        
        else:
            raise ValueError("Invalid initialization method")
    
    def _kmeans_plus_plus_init(self, X):
        """Initialize centers using k-means++"""
        np.random.seed(self.random_state)
        centers = [X[np.random.randint(0, X.shape[0])]]
        for _ in range(self.n_clusters - 1):
            distances = np.array([min([np.sum((x - c) ** 2) for c in centers]) for x in X])
            probs = distances / distances.sum()
            cumprobs = probs.cumsum()
            r = np.random.random()
            for j, p in enumerate(cumprobs):
                if r < p:
                    centers.append(X[j])
                    break
        return np.array(centers)
    
    def _compute_fuzzy_weights(self, membership):
        """Compute fuzzy cluster size weights f_j"""
        n_samples = membership.shape[0]
        fuzzy_sizes = np.sum(membership ** self.m, axis=0)
        f_j = 1 - (fuzzy_sizes / np.max(fuzzy_sizes))
        return f_j / np.sum(f_j)  # Normalize weights
    
    def _compute_edge_factors(self, X, membership):
        """Compute edge modification factors δ_i"""
        n_samples = X.shape[0]
        edge_factors = np.zeros(n_samples)
        
        for i in range(n_samples):
            uncertainty = membership[i] * (1 - membership[i] ** (self.m - 1))
            edge_factors[i] = self.delta_prime * np.mean(uncertainty) + (1 - self.delta_prime) * edge_factors[i]
        
        return edge_factors
    
    def _compute_distances(self, X, centers):
        """Compute normalized Euclidean distances"""
        distances = euclidean_distances(X, centers)
        max_dist = np.max(distances)
        return distances / (max_dist + 1e-10) if max_dist > 0 else distances
    
    def _update_membership(self, distances, f_j):
        """Update fuzzy membership matrix with edge factors"""
        n_samples, n_clusters = distances.shape
        membership = np.zeros((n_samples, n_clusters))
        
        for i in range(n_samples):
            denominator = 0
            for j in range(n_clusters):
                sum_term = 0
                for k in range(n_clusters):
                    modified_dist = distances[i, k] * (1 + self.edge_factors_[i])
                    sum_term += (distances[i, j] / modified_dist) ** (2 / (self.m - 1))
                denominator += f_j[j] / sum_term
            for j in range(n_clusters):
                sum_term = 0
                for k in range(n_clusters):
                    modified_dist = distances[i, k] * (1 + self.edge_factors_[i])
                    sum_term += (distances[i, j] / modified_dist) ** (2 / (self.m - 1))
                membership[i, j] = (f_j[j] / sum_term) / denominator
        
        return membership
    
    def _update_centers(self, X, membership):
        """Update cluster centers"""
        membership_power = membership ** self.m
        centers = np.zeros((self.n_clusters, X.shape[1]))
        
        for j in range(self.n_clusters):
            numerator = np.sum(membership_power[:, j][:, np.newaxis] * X, axis=0)
            denominator = np.sum(membership_power[:, j])
            centers[j] = numerator / denominator if denominator > 0 else self.cluster_centers_[j]
        
        return centers
    
    def _compute_inertia(self, X, centers, membership):
        """Compute inertia with edge and uncertainty terms"""
        distances = self._compute_distances(X, centers)
        membership_power = membership ** self.m
        base_inertia = np.sum(membership_power * distances)
        
        uncertainty_term = np.sum(membership * (1 - membership ** (self.m - 1)) * self.edge_factors_)
        return base_inertia + uncertainty_term
    
    def fit(self, X, y=None):
        """
        Fit the EM-iFCM model to the data.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        self : EM_iFCM
            Returns self.
        """
        X = np.asarray(X, dtype=np.float64)
        
        # Initialize cluster centers
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Main iteration loop
        for iteration in range(self.max_iter):
            distances = self._compute_distances(X, self.cluster_centers_)
            membership = self._update_membership(distances, self._compute_fuzzy_weights(membership) if iteration > 0 else np.ones(self.n_clusters) / self.n_clusters)
            self.edge_factors_ = self._compute_edge_factors(X, membership)
            new_centers = self._update_centers(X, membership)
            
            center_change = np.max(np.abs(new_centers - self.cluster_centers_))
            self.cluster_centers_ = new_centers
            
            if center_change < self.tol:
                break
        
        self.membership_ = membership
        self.labels_ = np.argmax(membership, axis=1)
        self.n_iter_ = iteration + 1
        self.inertia_ = self._compute_inertia(X, self.cluster_centers_, membership)
        
        return self
    
    def predict(self, X):
        """
        Predict cluster membership for new data points.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data to predict.
        
        Returns
        -------
        labels : array, shape (n_samples,)
            Predicted cluster labels.
        """
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before prediction")
        
        X = np.asarray(X, dtype=np.float64)
        distances = self._compute_distances(X, self.cluster_centers_)
        membership = self._update_membership(distances, self._compute_fuzzy_weights(membership))
        return np.argmax(membership, axis=1)
    
    def membership(self, X):
        """
        Compute fuzzy membership matrix for new data points.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data points.
        
        Returns
        -------
        membership : array, shape (n_samples, n_clusters)
            Fuzzy membership matrix.
        """
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before computing membership")
        
        X = np.asarray(X, dtype=np.float64)
        distances = self._compute_distances(X, self.cluster_centers_)
        return self._update_membership(distances, self._compute_fuzzy_weights(membership))