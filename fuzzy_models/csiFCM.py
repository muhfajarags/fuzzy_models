import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances

class csiFCM(BaseEstimator, ClusterMixin):
    """
    Cluster-Size-Insensitive Fuzzy C-Means (csiFCM) Algorithm
    
    csiFCM modifies the standard FCM to make it insensitive to cluster sizes,
    using Conditional FCM as described in the paper.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    m : float, default=2.0
        Fuzziness parameter. Must be > 1.0.
    
    max_iter : int, default=100
        Maximum number of iterations.
    
    tol : float, default=1e-4
        Convergence tolerance.
    
    init : str or array-like, default='random'
        Initialization method: 'random', 'kmeans++', or array of centers.
    
    random_state : int, optional
        For reproducible results.
    
    Attributes
    ----------
    cluster_centers_ : array, shape (n_clusters, n_features)
        Cluster centers.
    
    labels_ : array, shape (n_samples,)
        Hard labels.
    
    membership_ : array, shape (n_samples, n_clusters)
        Fuzzy membership matrix.
    
    cluster_sizes_ : array, shape (n_clusters,)
        Sum of memberships per cluster.
    
    n_iter_ : int
        Number of iterations run.
    
    inertia_ : float
        Objective function value.
    """
    
    def __init__(self, n_clusters=3, m=2.0, max_iter=100, tol=1e-4,
                 init='random', random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state
        
        if self.m <= 1.0:
            raise ValueError("Fuzziness parameter m must be > 1.0")
    
    def _initialize_centers(self, X):
        """Initialize cluster centers"""
        n_samples, n_features = X.shape
        
        if isinstance(self.init, np.ndarray):
            if self.init.shape != (self.n_clusters, n_features):
                raise ValueError(f"Initial centers must have shape ({self.n_clusters}, {n_features})")
            return self.init.copy()
        
        elif self.init == 'random':
            np.random.seed(self.random_state)
            min_vals = np.min(X, axis=0)
            max_vals = np.max(X, axis=0)
            centers = np.random.uniform(min_vals, max_vals, 
                                      size=(self.n_clusters, n_features))
            return centers
        
        elif self.init == 'kmeans++':
            return self._kmeans_plus_plus_init(X)
        
        else:
            raise ValueError("Invalid initialization method")
    
    def _kmeans_plus_plus_init(self, X):
        """K-means++ initialization"""
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        centers = np.zeros((self.n_clusters, n_features))
        
        # Choose first center randomly
        centers[0] = X[np.random.randint(n_samples)]
        
        for i in range(1, self.n_clusters):
            distances = np.min(euclidean_distances(X, centers[:i])**2, axis=1)
            probabilities = distances / np.sum(distances)
            centers[i] = X[np.random.choice(n_samples, p=probabilities)]
        
        return centers
    
    def _compute_distances(self, X, centers):
        """Compute squared Euclidean distances"""
        return euclidean_distances(X, centers)**2
    
    def _update_membership_fcm(self, distances):
        """Update membership using standard FCM"""
        exponent = 2.0 / (self.m - 1.0)
        n_samples, n_clusters = distances.shape
        membership = np.zeros((n_samples, n_clusters))
        
        for i in range(n_samples):
            zero_dist = distances[i] == 0
            if np.any(zero_dist):
                membership[i, zero_dist] = 1.0 / np.sum(zero_dist)
            else:
                inv_dist = 1.0 / distances[i]
                membership[i] = inv_dist ** (exponent / 2.0)  # Temporary
        membership /= np.sum(membership, axis=1, keepdims=True)
        return membership
    
    def _update_membership_conditional(self, distances, conditions):
        """Update membership using conditional FCM"""
        exponent = 2.0 / (self.m - 1.0)
        n_samples, n_clusters = distances.shape
        membership = np.zeros((n_samples, n_clusters))
        
        for i in range(n_samples):
            zero_dist = distances[i] == 0
            if np.any(zero_dist):
                membership[i, zero_dist] = conditions[i] / np.sum(zero_dist)
            else:
                ratios = (1.0 / distances[i]) ** exponent
                denom = np.sum(ratios)
                membership[i] = conditions[i] * ratios / denom
        return membership
    
    def _update_centers(self, X, membership):
        """Update cluster centers"""
        membership_power = membership ** self.m
        denominators = np.sum(membership_power, axis=0)
        centers = np.dot(membership_power.T, X) / denominators[:, np.newaxis]
        # Handle empty clusters by keeping previous centers (if any)
        empty_clusters = denominators == 0
        if np.any(empty_clusters):
            centers[empty_clusters] = self.cluster_centers_[empty_clusters]
        return centers
    
    def _compute_conditions(self, membership, n_samples):
        """Compute conditions based on cluster probabilities"""
        labels = np.argmax(membership, axis=1)
        cluster_sizes = np.bincount(labels, minlength=self.n_clusters)
        p_i = cluster_sizes / n_samples
        p_i_nonzero = p_i[p_i > 0]
        if len(p_i_nonzero) == 0:
            return np.ones(n_samples)
        p_imin = np.min(p_i_nonzero)
        if p_imin >= 1.0:
            return np.ones(n_samples)
        scale_factor = 1.0 / (1.0 - p_imin)
        conditions = np.zeros(n_samples)
        for c in range(self.n_clusters):
            mask = labels == c
            conditions[mask] = scale_factor * (1.0 - p_i[c])
        return conditions
    
    def _compute_inertia(self, distances, membership):
        """Compute standard FCM objective function"""
        return np.sum((membership ** self.m) * distances)
    
    def fit(self, X, y=None):
        """
        Fit the csiFCM model.
        """
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Phase 1: Run standard FCM to initialize
        membership = np.ones((n_samples, self.n_clusters)) / self.n_clusters
        prev_centers = np.zeros_like(self.cluster_centers_)
        self.n_iter_ = 0
        for _ in range(self.max_iter):
            self.n_iter_ += 1
            prev_centers = self.cluster_centers_.copy()
            distances = self._compute_distances(X, self.cluster_centers_)
            membership = self._update_membership_fcm(distances)
            self.cluster_centers_ = self._update_centers(X, membership)
            center_change = np.max(np.abs(self.cluster_centers_ - prev_centers))
            if center_change < self.tol:
                break
        
        # Phase 2: csiFCM with conditional updates
        conditions = np.ones(n_samples)  # Start unconditioned
        prev_membership = np.zeros_like(membership)
        for _ in range(self.max_iter):
            self.n_iter_ += 1
            prev_membership = membership.copy()
            distances = self._compute_distances(X, self.cluster_centers_)
            membership = self._update_membership_conditional(distances, conditions)
            prev_centers = self.cluster_centers_.copy()
            self.cluster_centers_ = self._update_centers(X, membership)
            
            # Check membership change for condition update
            e_t = np.linalg.norm(membership - prev_membership)
            if e_t < self.tol:
                conditions = self._compute_conditions(membership, n_samples)
            
            # Check center change for convergence
            center_change = np.max(np.abs(self.cluster_centers_ - prev_centers))
            if center_change < self.tol:
                break
        
        # Store results
        self.membership_ = membership
        self.labels_ = np.argmax(membership, axis=1)
        self.cluster_sizes_ = np.sum(membership, axis=0)
        self.inertia_ = self._compute_inertia(distances, membership)
        
        return self
    
    def predict(self, X):
        """
        Predict cluster labels for new data.
        """
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before prediction")
        
        X = np.asarray(X, dtype=np.float64)
        distances = self._compute_distances(X, self.cluster_centers_)
        membership = self._update_membership_fcm(distances)  # Standard FCM for prediction
        return np.argmax(membership, axis=1)
    
    def fit_predict(self, X, y=None):
        self.fit(X, y)
        return self.labels_
    
    def transform(self, X):
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before transformation")
        
        X = np.asarray(X, dtype=np.float64)
        return np.sqrt(self._compute_distances(X, self.cluster_centers_))
    
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
    
    def membership(self, X):
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before computing membership")
        
        X = np.asarray(X, dtype=np.float64)
        distances = self._compute_distances(X, self.cluster_centers_)
        return self._update_membership_fcm(distances)  # Standard for new data