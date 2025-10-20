import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances

class PCM(BaseEstimator, ClusterMixin):
    """
    Possibilistic C-Means (PCM) Clustering Algorithm
    
    PCM is a soft clustering method that allows data points to have low membership
    in all clusters, making it more robust to noise and outliers compared to FCM.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    m : float, default=2.0
        Fuzziness parameter (fuzzifier). Higher values make the clustering fuzzier.
        Must be > 1.0.
    
    eta : array-like or float, default=None
        Possibilistic parameters (typicality values). If None, will be estimated
        automatically. If float, same value used for all clusters.
    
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
        Possibilistic membership matrix.
    
    eta_ : array, shape (n_clusters,)
        Possibilistic parameters (typicality values).
    
    n_iter_ : int
        Number of iterations run.
    
    inertia_ : float
        Sum of squared distances to cluster centers weighted by membership.
    """
    
    def __init__(self, n_clusters=3, m=2.0, eta=None, max_iter=100, tol=1e-4,
                 init='random', random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.eta = eta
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
        """Compute distances from data points to cluster centers"""
        return euclidean_distances(X, centers)**2
    
    def _estimate_eta(self, X, centers, membership):
        """Estimate possibilistic parameters eta"""
        distances = self._compute_distances(X, centers)
        membership_power = membership ** self.m
        
        eta = np.zeros(self.n_clusters)
        for j in range(self.n_clusters):
            numerator = np.sum(membership_power[:, j] * distances[:, j])
            denominator = np.sum(membership_power[:, j])
            if denominator > 0:
                eta[j] = numerator / denominator
            else:
                eta[j] = np.mean(distances[:, j])
        
        return eta
    
    def _update_membership(self, distances, eta):
        """Update possibilistic membership matrix"""
        membership = np.zeros((distances.shape[0], distances.shape[1]))
        
        for i in range(distances.shape[0]):
            for j in range(distances.shape[1]):
                if distances[i, j] > 0:
                    membership[i, j] = 1.0 / (1.0 + (distances[i, j] / eta[j]) ** (1.0 / (self.m - 1.0)))
                else:
                    membership[i, j] = 1.0
        
        return membership
    
    def _update_centers(self, X, membership):
        """Update cluster centers"""
        membership_power = membership ** self.m
        centers = np.zeros((self.n_clusters, X.shape[1]))
        
        for j in range(self.n_clusters):
            numerator = np.sum(membership_power[:, j:j+1] * X, axis=0)
            denominator = np.sum(membership_power[:, j])
            if denominator > 0:
                centers[j] = numerator / denominator
            else:
                # If no membership, keep previous center
                centers[j] = self.cluster_centers_[j]
        
        return centers
    
    def _compute_inertia(self, X, centers, membership, eta):
        """Compute inertia (objective function)"""
        distances = self._compute_distances(X, centers)
        membership_power = membership ** self.m
        
        # PCM objective function
        term1 = np.sum(membership_power * distances)
        term2 = np.sum(eta * np.sum((1 - membership) ** self.m, axis=0))
        
        return term1 + term2
    
    def fit(self, X, y=None):
        """
        Fit the PCM model to the data.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        self : PCM
            Returns self.
        """
        X = np.asarray(X, dtype=np.float64)
        
        # Initialize cluster centers
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Initialize eta if not provided
        if self.eta is None:
            # Start with FCM-like initialization
            distances = self._compute_distances(X, self.cluster_centers_)
            # Simple initialization: equal membership
            initial_membership = np.ones((X.shape[0], self.n_clusters)) / self.n_clusters
            self.eta_ = self._estimate_eta(X, self.cluster_centers_, initial_membership)
        elif isinstance(self.eta, (int, float)):
            self.eta_ = np.full(self.n_clusters, float(self.eta))
        else:
            self.eta_ = np.asarray(self.eta, dtype=np.float64)
            if len(self.eta_) != self.n_clusters:
                raise ValueError(f"eta must have length {self.n_clusters}")
        
        # Main iteration loop
        for iteration in range(self.max_iter):
            # Compute distances
            distances = self._compute_distances(X, self.cluster_centers_)
            
            # Update membership matrix
            membership = self._update_membership(distances, self.eta_)
            
            # Update cluster centers
            new_centers = self._update_centers(X, membership)
            
            # Update eta parameters
            new_eta = self._estimate_eta(X, new_centers, membership)
            
            # Check for convergence
            center_change = np.max(np.abs(new_centers - self.cluster_centers_))
            eta_change = np.max(np.abs(new_eta - self.eta_))
            
            self.cluster_centers_ = new_centers
            self.eta_ = new_eta
            
            if max(center_change, eta_change) < self.tol:
                break
        
        # Store final results
        self.membership_ = membership
        self.labels_ = np.argmax(membership, axis=1)
        self.n_iter_ = iteration + 1
        self.inertia_ = self._compute_inertia(X, self.cluster_centers_, membership, self.eta_)
        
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
        membership = self._update_membership(distances, self.eta_)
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
        Compute possibilistic membership matrix for new data points.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data points.
        
        Returns
        -------
        membership : array, shape (n_samples, n_clusters)
            Possibilistic membership matrix.
        """
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before computing membership")
        
        X = np.asarray(X, dtype=np.float64)
        distances = self._compute_distances(X, self.cluster_centers_)
        return self._update_membership(distances, self.eta_)
