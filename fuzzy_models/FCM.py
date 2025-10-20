import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances

class FCM(BaseEstimator, ClusterMixin):
    """
    Fuzzy C-Means (FCM) Clustering Algorithm
    
    FCM is a soft clustering method that assigns membership degrees to data points
    for each cluster, allowing points to belong to multiple clusters simultaneously.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    m : float, default=2.0
        Fuzziness parameter (fuzzifier). Higher values make the clustering fuzzier.
        Must be > 1.0.
    
    max_iter : int, default=100
        Maximum number of iterations.
    
    tol : float, default=1e-4
        Convergence tolerance. Algorithm stops when the change in objective
        function is less than this value.
    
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
            # Calculate distances to existing centers
            distances = np.min(euclidean_distances(X, centers[:i])**2, axis=1)
            # Choose next center with probability proportional to distance squared
            probabilities = distances / np.sum(distances)
            centers[i] = X[np.random.choice(n_samples, p=probabilities)]
        
        return centers
    
    def _compute_distances(self, X, centers):
        """Compute squared Euclidean distances from data points to cluster centers"""
        return euclidean_distances(X, centers)**2
    
    def _update_membership(self, distances_sq):
        """Update fuzzy membership matrix using FCM formula (Equation 2 from paper)"""
        # Avoid division by zero
        distances_sq = np.maximum(distances_sq, 1e-10)
        
        # Compute membership matrix with power 2/(m-1) as per paper
        power = 2.0 / (self.m - 1.0)
        membership = np.zeros((distances_sq.shape[0], distances_sq.shape[1]))
        
        for i in range(distances_sq.shape[0]):
            denominator = np.sum([(distances_sq[i, j] / distances_sq[i, k]) ** power 
                                for k in range(distances_sq.shape[1])])
            for j in range(distances_sq.shape[1]):
                if denominator > 0:
                    membership[i, j] = 1.0 / denominator
                else:
                    membership[i, j] = 1.0 / self.n_clusters  # Fallback for degenerate case
        
        # Ensure rows sum to 1
        row_sums = np.sum(membership, axis=1)
        membership = membership / row_sums[:, np.newaxis]
        
        return membership
    
    def _update_centers(self, X, membership):
        """Update cluster centers using FCM formula (Equation 3 from paper)"""
        membership_power = membership ** self.m
        centers = np.zeros((self.n_clusters, X.shape[1]))
        
        for j in range(self.n_clusters):
            numerator = np.sum(membership_power[:, j:j+1] * X, axis=0)
            denominator = np.sum(membership_power[:, j])
            if denominator > 0:
                centers[j] = numerator / denominator
            else:
                centers[j] = self.cluster_centers_[j]  # Keep previous if no membership
        
        return centers
    
    def _compute_inertia(self, X, centers, membership):
        """Compute inertia (objective function J from Equation 1 in paper)"""
        distances_sq = self._compute_distances(X, centers)
        membership_power = membership ** self.m
        return np.sum(membership_power * distances_sq)
    
    def fit(self, X, y=None):
        """
        Fit the FCM model to the data.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        self : FCM
            Returns self.
        """
        X = np.asarray(X, dtype=np.float64)
        
        # Initialize cluster centers
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Main iteration loop
        J_old = np.inf
        for iteration in range(self.max_iter):
            # Compute distances
            distances_sq = self._compute_distances(X, self.cluster_centers_)
            
            # Update membership matrix
            membership = self._update_membership(distances_sq)
            
            # Update cluster centers
            new_centers = self._update_centers(X, membership)
            
            # Compute new objective function
            J_new = self._compute_inertia(X, new_centers, membership)
            
            # Check for convergence
            if np.abs(J_old - J_new) < self.tol:
                break
            
            self.cluster_centers_ = new_centers
            J_old = J_new
        
        # Store final results
        self.membership_ = membership
        self.labels_ = np.argmax(membership, axis=1)
        self.n_iter_ = iteration + 1
        self.inertia_ = J_new
        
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
        distances_sq = self._compute_distances(X, self.cluster_centers_)
        membership = self._update_membership(distances_sq)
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
            Data to predict.
        
        Returns
        -------
        distances : array, shape (n_samples, n_clusters)
            Squared distances to cluster centers.
        """
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before transformation")
        
        X = np.asarray(X, dtype=np.float64)
        return self._compute_distances(X, self.cluster_centers_)
    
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
            Squared distances to cluster centers.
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
        distances_sq = self._compute_distances(X, self.cluster_centers_)
        return self._update_membership(distances_sq)
