import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances

class MEFC(BaseEstimator, ClusterMixin):
    """
    Maximum-Entropy Fuzzy Clustering (MEFC) Algorithm
    
    MEFC maximizes the entropy of the membership distribution while minimizing
    the clustering objective function. This approach provides a principled way
    to handle uncertainty in clustering.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    beta : float, default=1.0
        Entropy parameter. Higher values increase the entropy of membership
        distribution, making clustering more fuzzy.
    
    max_iter : int, default=100
        Maximum number of iterations.
    
    tol : float, default=1e-4
        Convergence tolerance. Algorithm stops when the change in cluster centers
        is less than this value.
    
    init : str or array-like, default='random'
        Initialization method:
        - 'random': Random initialization of cluster centers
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
    
    n_iter_ : int
        Number of iterations run.
    
    inertia_ : float
        Sum of squared distances to cluster centers weighted by membership.
    
    entropy_ : float
        Entropy of the membership distribution.
    """
    
    def __init__(self, n_clusters=3, beta=1.0, max_iter=100, tol=1e-4,
                 init='random', random_state=None):
        self.n_clusters = n_clusters
        self.beta = beta
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state
    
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
            # Calculate distances to existing centers
            distances = np.min(euclidean_distances(X, centers[:i])**2, axis=1)
            
            # Choose next center with probability proportional to distance squared
            probabilities = distances / np.sum(distances)
            centers[i] = X[np.random.choice(n_samples, p=probabilities)]
        
        return centers
    
    def _compute_distances(self, X, centers):
        """Compute distances from data points to cluster centers"""
        return euclidean_distances(X, centers)**2
    
    def _update_membership(self, distances):
        """Update fuzzy membership matrix using maximum entropy principle"""
        n_samples, n_clusters = distances.shape
        membership = np.zeros((n_samples, n_clusters))
        
        for i in range(n_samples):
            # Compute exponential terms
            exp_terms = np.exp(-self.beta * distances[i])
            
            # Compute partition function (normalization constant)
            Z = np.sum(exp_terms)
            
            if Z > 0:
                membership[i] = exp_terms / Z
            else:
                # Fallback: equal membership
                membership[i] = np.ones(n_clusters) / n_clusters
        
        return membership
    
    def _update_centers(self, X, membership):
        """Update cluster centers"""
        centers = np.zeros((self.n_clusters, X.shape[1]))
        
        for j in range(self.n_clusters):
            numerator = np.sum(membership[:, j:j+1] * X, axis=0)
            denominator = np.sum(membership[:, j])
            if denominator > 0:
                centers[j] = numerator / denominator
            else:
                # If no membership, keep previous center
                centers[j] = self.cluster_centers_[j]
        
        return centers
    
    def _compute_entropy(self, membership):
        """Compute entropy of membership distribution"""
        # Avoid log(0) by adding small epsilon
        membership_safe = np.maximum(membership, 1e-10)
        entropy_per_point = -np.sum(membership_safe * np.log(membership_safe), axis=1)
        return np.mean(entropy_per_point)
    
    def _compute_inertia(self, X, centers, membership):
        """Compute inertia (objective function)"""
        distances = self._compute_distances(X, centers)
        return np.sum(membership * distances)
    
    def fit(self, X, y=None):
        """
        Fit the MEFC model to the data.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        self : MEFC
            Returns self.
        """
        X = np.asarray(X, dtype=np.float64)
        
        # Initialize cluster centers
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Main iteration loop
        for iteration in range(self.max_iter):
            # Compute distances
            distances = self._compute_distances(X, self.cluster_centers_)
            
            # Update membership matrix
            membership = self._update_membership(distances)
            
            # Update cluster centers
            new_centers = self._update_centers(X, membership)
            
            # Check for convergence
            center_change = np.max(np.abs(new_centers - self.cluster_centers_))
            self.cluster_centers_ = new_centers
            
            if center_change < self.tol:
                break
        
        # Store final results
        self.membership_ = membership
        self.labels_ = np.argmax(membership, axis=1)
        self.n_iter_ = iteration + 1
        self.inertia_ = self._compute_inertia(X, self.cluster_centers_, membership)
        self.entropy_ = self._compute_entropy(membership)
        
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
        membership = self._update_membership(distances)
        return np.argmax(membership, axis=1)
    
    def fit_predict(self, X, y=None):
        """
        Fit the model and return cluster labels.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        labels : array, shape (n_samples,)
            Cluster labels.
        """
        self.fit(X, y)
        return self.labels_
    
    def transform(self, X):
        """
        Transform data to cluster-distance space.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data to transform.
        
        Returns
        -------
        distances : array, shape (n_samples, n_clusters)
            Distances to cluster centers.
        """
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before transformation")
        
        X = np.asarray(X, dtype=np.float64)
        return np.sqrt(self._compute_distances(X, self.cluster_centers_))
    
    def fit_transform(self, X, y=None):
        """
        Fit the model and transform the data.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        distances : array, shape (n_samples, n_clusters)
            Distances to cluster centers.
        """
        self.fit(X, y)
        return self.transform(X)
    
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
        return self._update_membership(distances)
