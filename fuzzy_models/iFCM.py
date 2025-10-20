import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances

class iFCM(BaseEstimator, ClusterMixin):
    """
    Improved Fuzzy C-Means (iFCM) for Unbalanced Datasets
    
    This implementation follows the method described in the paper:
    "Improving fuzzy c-means method for unbalanced dataset" by Yun Liu, Tao Hou, and Fu Liu.
    It incorporates cluster sizes into the membership update to handle unbalanced clusters.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    m : float, default=2.0
        Fuzziness parameter (fuzzifier). Higher values make the clustering fuzzier.
        Must be > 1.0.
    
    max_iter : int, default=100
        Maximum number of iterations.
    
    tol : float, default=1e-5
        Convergence tolerance for the objective function.
    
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
    
    cluster_sizes_ : array, shape (n_clusters,)
        Sizes of clusters based on sum of memberships.
    
    n_iter_ : int
        Number of iterations run.
    
    inertia_ : float
        Final value of the objective function.
    """
    
    def __init__(self, n_clusters=3, m=2.0, max_iter=100, tol=1e-5, random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        if self.m <= 1:
            raise ValueError("m must be greater than 1")
    
    def _initialize_membership(self, n_samples):
        """Initialize membership matrix with random values normalized per row."""
        rng = np.random.default_rng(self.random_state)
        membership = rng.random((n_samples, self.n_clusters))
        membership /= np.sum(membership, axis=1)[:, np.newaxis]
        return membership
    
    def fit(self, X, y=None):
        """
        Fit the iFCM model to the data.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        self : iFCM
            Returns self.
        """
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        
        if n_samples < self.n_clusters:
            raise ValueError("n_samples must be >= n_clusters")
        
        membership = self._initialize_membership(n_samples)
        
        prev_J = np.inf
        for iteration in range(self.max_iter):
            # Compute cluster sizes (formula 4)
            cluster_sizes = np.sum(membership, axis=0)
            cluster_sizes = np.maximum(cluster_sizes, 1e-10)  # Avoid division by zero
            
            # Update centers (formula 3)
            mem_pow = membership ** self.m
            centers = np.dot(mem_pow.T, X) / np.sum(mem_pow, axis=0)[:, np.newaxis]
            
            # Compute squared distances
            dist_sq = euclidean_distances(X, centers, squared=True)
            dist_sq = np.maximum(dist_sq, 1e-10)
            
            # Update membership (formula 5)
            exponent = 1.0 / (self.m - 1.0)
            temp = (cluster_sizes[np.newaxis, :] / dist_sq) ** exponent
            new_membership = temp / np.sum(temp, axis=1)[:, np.newaxis]
            
            # Compute objective J (formula 6)
            mem_pow = new_membership ** self.m
            J = np.sum((mem_pow * dist_sq) / cluster_sizes[np.newaxis, :])
            
            if abs(prev_J - J) < self.tol:
                break
            
            membership = new_membership
            prev_J = J
        
        self.cluster_centers_ = centers
        self.membership_ = membership
        self.cluster_sizes_ = cluster_sizes
        self.labels_ = np.argmax(membership, axis=1)
        self.n_iter_ = iteration + 1
        self.inertia_ = J
        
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
        dist_sq = euclidean_distances(X, self.cluster_centers_, squared=True)
        dist_sq = np.maximum(dist_sq, 1e-10)
        exponent = 1.0 / (self.m - 1.0)
        temp = (self.cluster_sizes_[np.newaxis, :] / dist_sq) ** exponent
        membership = temp / np.sum(temp, axis=1)[:, np.newaxis]
        return np.argmax(membership, axis=1)
    
    def predict_proba(self, X):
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
        dist_sq = euclidean_distances(X, self.cluster_centers_, squared=True)
        dist_sq = np.maximum(dist_sq, 1e-10)
        exponent = 1.0 / (self.m - 1.0)
        temp = (self.cluster_sizes_[np.newaxis, :] / dist_sq) ** exponent
        return temp / np.sum(temp, axis=1)[:, np.newaxis]