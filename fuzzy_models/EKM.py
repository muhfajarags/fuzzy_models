#this source code is a copy of the original code from https://github.com/ydcnanhe/Imbalanced-Data-Clustering-using-Equilibrium-K-Means/

import numpy as np
import logging
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances, manhattan_distances

try:  # sklearn k-means++ initializer
    from sklearn.cluster import kmeans_plusplus as _sk_kmeans_plusplus
    _SKLEARN_KPP_AVAILABLE = True
except Exception:  # pragma: no cover
    _SKLEARN_KPP_AVAILABLE = False

logger = logging.getLogger(__name__)
# ---------------- helper functions ---------------- #
def _pairwise_distance(X, Y=None, metric="euclidean"):
    if metric == "euclidean":
        return euclidean_distances(X, Y, squared=False)
    elif metric == "manhattan":
        return manhattan_distances(X, Y)
    else:
        raise ValueError(f"Unsupported distance: {metric}")
def _kmeans_plus_init(X, K, metric="euclidean", random_state=None):
    """Initialize centers using sklearn's `kmeans_plusplus` when metric is Euclidean.

    Falls back to internal implementation for non-Euclidean metrics or when
    sklearn's routine is unavailable.
    """
    if metric == "euclidean" and _SKLEARN_KPP_AVAILABLE:
        centers, _ = _sk_kmeans_plusplus(X, n_clusters=K, random_state=random_state)
        return centers.astype(float, copy=False)
    # Fallback: original manual k-means++ (works for both metrics, but uses chosen metric)
    N, P = X.shape
    C = np.empty((K, P), dtype=float)
    rng = np.random.RandomState(random_state)
    idx = rng.randint(N)
    C[0] = X[idx]
    for k in range(1, K):
        D2 = np.min(_pairwise_distance(X, C[:k], metric)**2, axis=1)
        total = np.sum(D2)
        if not np.isfinite(total) or total <= 0:
            # degenerate fallback: random choice without weighting
            idx = rng.randint(N)
        else:
            probs = D2 / total
            idx = rng.choice(N, p=probs)
        C[k] = X[idx]
    return C

def calc_weight(D2, alpha):
    N, K = D2.shape
    E = np.exp(-alpha * D2)
    U = E / np.sum(E, axis=1, keepdims=True)
    W = U * (1 - alpha * (D2 - np.sum(D2 * U, axis=1, keepdims=True)))
    zero_idx = np.where(np.sum(W, axis=1) == 0)[0]
    for i in zero_idx:
        pos = np.argmin(D2[i])
        W[i] = np.eye(1, K, pos)
    return W

class EKM(BaseEstimator, ClusterMixin):
    """
    Equilibrium K-Means (EKM) Clustering Algorithm
    
    EKM is a robust variant of K-means for imbalanced data clustering. It uses
    equilibrium-based weight computation to handle datasets with varying cluster sizes
    more effectively than traditional K-means.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    metric : str, default='euclidean'
        Distance metric: 'euclidean' or 'manhattan'.
    
    alpha : float or str, default=0.5
        Smoothing parameter or 'dvariance' for automatic scaling.
    
    scale : float, default=2.0
        Scaling factor for alpha when alpha='dvariance'.
    
    max_iter : int, default=100
        Maximum number of iterations.
    
    tol : float, default=1e-4
        Convergence tolerance. Algorithm stops when the change in cluster centers
        is less than this value.
    
    n_init : int, default=1
        Number of replicates/runs with different centroid seeds.
    
    init : str or array-like, default='plus'
        Initialization method:
        - 'plus': K-means++ initialization
        - array-like: Initial cluster centers of shape (n_clusters, n_features)
    
    random_state : int, optional
        Random state for reproducible results.
    
    Attributes
    ----------
    cluster_centers_ : array, shape (n_clusters, n_features)
        Coordinates of cluster centers.
    
    labels_ : array, shape (n_samples,)
        Labels of each point.
    
    n_iter_ : int
        Number of iterations run.
    
    objective_ : float
        Final objective function value.
    
    W_ : array, shape (n_samples, n_clusters)
        Final weight matrix.
    
    U_ : array, shape (n_samples, n_clusters)
        Final membership matrix.
    
    References
    ----------
    He, Y. (2025). An Equilibrium Approach to Clustering: Surpassing Fuzzy C-Means on 
    Imbalanced Data. IEEE Transactions on Fuzzy Systems.
    
    He, Y. (2024). Imbalanced Data Clustering Using Equilibrium K-Means. arXiv preprint.
    """
    def __init__(self, n_clusters=3, metric='euclidean', alpha=0.5, scale=2.0,
                 max_iter=100, tol=1e-4, n_init=1, init='plus', random_state=None):
        self.n_clusters = n_clusters
        self.metric = metric
        self.alpha = alpha
        self.scale = scale
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.init = init
        self.random_state = random_state
        
        if self.n_clusters <= 0:
            raise ValueError("n_clusters must be > 0")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be > 0")
        if self.tol <= 0:
            raise ValueError("tol must be > 0")
        if self.n_init <= 0:
            raise ValueError("n_init must be > 0")

    def _calc_weight_batch(self, D2, alpha):
        return calc_weight(D2, alpha)
    def fit(self, X, y=None):
        np.random.seed(self.random_state)
        N, P = X.shape
        K = self.n_clusters
        alpha = self.alpha
        if isinstance(alpha, str):
            if alpha == 'dvariance':
                alpha = self.scale / np.mean(_pairwise_distance(X, np.mean(X, axis=0).reshape(1, -1), self.metric)**2)
            else:
                raise ValueError("Unsupported alpha option.")
        best_obj = np.inf
        best_centers = None
        best_labels = None
        best_niter = None
        for r in range(self.n_init):
            # initialization
            if isinstance(self.init, np.ndarray):
                C = self.init.copy()
            elif self.init == 'plus':
                C = _kmeans_plus_init(X, K, self.metric)
            else:
                raise ValueError("Unsupported init method.")
            C_old = C.copy()
            it = 1
            while True:
                D2 = _pairwise_distance(X, C, self.metric)**2
                # underflow-safe via row-wise shift; safe because W depends on exp(D2)
                D2_shift = D2 - D2.min(axis=1, keepdims=True)
                W = self._calc_weight_batch(D2_shift, alpha)
                for k in range(K):
                    sum_wk = np.maximum(np.sum(W[:, k]), np.finfo(float).eps)
                    C[k, :] = np.dot(W[:, k], X) / sum_wk
                if np.linalg.norm(C - C_old, 'fro') / (np.linalg.norm(C, 'fro') + 1e-12) < self.tol:
                    break
                if it >= self.max_iter:
                    logger.warning(f"Replicate {r+1}: Failed to converge in {self.max_iter} iterations.")
                    break
                else:
                    C_old = C.copy()
                    it += 1
            D2 = _pairwise_distance(X, C, self.metric)**2
            # approximate objective (numerically stable): shift per-row for exp, but use original D2 in numerator
            D2_shift_eval = D2 - D2.min(axis=1, keepdims=True)
            E = np.exp(-alpha * D2_shift_eval)
            U = E / np.sum(E, axis=1, keepdims=True)
            obj = np.sum(U * D2)
            if obj < best_obj:
                best_obj = obj
                best_centers = C
                best_labels = np.argmin(D2, axis=1)
                best_niter = it
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.n_iter_ = best_niter
        self.objective_ = best_obj
        # store extra info:
        self.D_ = _pairwise_distance(X, self.cluster_centers_, self.metric)
        D2_full = self.D_**2
        D2_shift_full = D2_full - D2_full.min(axis=1, keepdims=True)
        self.W_ = self._calc_weight_batch(D2_shift_full, alpha)
        E_full = np.exp(-alpha * D2_shift_full)
        self.U_ = E_full / np.sum(E_full, axis=1, keepdims=True)
        self.alpha_= alpha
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
        if not hasattr(self, "cluster_centers_"):
            raise ValueError("Model has not been fitted yet.")
        D = _pairwise_distance(X, self.cluster_centers_, self.metric)
        return np.argmin(D, axis=1)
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
        if not hasattr(self, "cluster_centers_"):
            raise ValueError("Model has not been fitted yet.")
        return _pairwise_distance(X, self.cluster_centers_, self.metric)
    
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
        return self.D_
    
    def membership(self, X):
        """
        Compute membership matrix for new data points.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data points.
        
        Returns
        -------
        membership : array, shape (n_samples, n_clusters)
            Membership matrix.
        """
        if not hasattr(self, "cluster_centers_"):
            raise ValueError("Model has not been fitted yet.")
        else:
            alpha = self.alpha_
            D2 = self.transform(X)**2
            D2_shift = D2 - D2.min(axis=1, keepdims=True)
            E = np.exp(-alpha * D2_shift)
            U = E / np.sum(E, axis=1, keepdims=True)
            return U
    
    def fit_membership(self, X, y=None):
        """
        Fit the model and return membership matrix.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        membership : array, shape (n_samples, n_clusters)
            Membership matrix.
        """
        self.fit(X, y)
        return self.U_


class MiniBatchEKM(EKM):
    """
    Mini-Batch Equilibrium K-Means (MiniBatchEKM) Clustering Algorithm
    
    MiniBatchEKM is a variant of EKM that uses mini-batch updates for faster
    convergence on large datasets. It processes data in smaller batches
    rather than using the entire dataset at once.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    metric : str, default='euclidean'
        Distance metric: 'euclidean' or 'manhattan'.
    
    alpha : float or str, default=0.5
        Smoothing parameter or 'dvariance' for automatic scaling.
    
    scale : float, default=2.0
        Scaling factor for alpha when alpha='dvariance'.
    
    max_iter : int, default=100
        Maximum number of iterations.
    
    tol : float, default=1e-4
        Convergence tolerance.
    
    batch_size : int, default=100
        Size of mini-batches for processing.
    
    init : str or array-like, default='plus'
        Initialization method:
        - 'plus': K-means++ initialization
        - array-like: Initial cluster centers of shape (n_clusters, n_features)
    
    random_state : int, optional
        Random state for reproducible results.
    
    Attributes
    ----------
    cluster_centers_ : array, shape (n_clusters, n_features)
        Coordinates of cluster centers.
    
    labels_ : array, shape (n_samples,)
        Labels of each point.
    
    n_iter_ : int
        Number of iterations run.
    
    objective_ : float
        Final objective function value.
    """
    
    def __init__(self, n_clusters=3, metric='euclidean', alpha=0.5, scale=2.0,
                 max_iter=100, tol=1e-4, batch_size=100, init='plus', random_state=None):
        super().__init__(n_clusters, metric, alpha, scale, max_iter, tol, 1, init, random_state)
        self.batch_size = batch_size
        
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
    
    def fit(self, X, y=None):
        """
        Fit the MiniBatchEKM model to the data.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        self : MiniBatchEKM
            Returns self.
        """
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        
        # Initialize cluster centers
        if isinstance(self.init, np.ndarray):
            C = self.init.copy()
        elif self.init == 'plus':
            C = _kmeans_plus_init(X, self.n_clusters, self.metric, self.random_state)
        else:
            raise ValueError("Unsupported init method.")
        
        # Process data in mini-batches
        n_batches = max(1, n_samples // self.batch_size)
        
        for iteration in range(self.max_iter):
            C_old = C.copy()
            
            # Process mini-batches
            for batch_idx in range(n_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min((batch_idx + 1) * self.batch_size, n_samples)
                X_batch = X[start_idx:end_idx]
                
                # Compute distances for batch
                D2 = _pairwise_distance(X_batch, C, self.metric)**2
                
                # Compute weights for batch
                D2_shift = D2 - D2.min(axis=1, keepdims=True)
                W = self._calc_weight_batch(D2_shift, self.alpha)
                
                # Update centers using batch
                for k in range(self.n_clusters):
                    sum_wk = np.maximum(np.sum(W[:, k]), np.finfo(float).eps)
                    C[k, :] = np.dot(W[:, k], X_batch) / sum_wk
            
            # Check for convergence
            if np.linalg.norm(C - C_old, 'fro') / (np.linalg.norm(C, 'fro') + 1e-12) < self.tol:
                break
        
        # Store results
        self.cluster_centers_ = C
        D2_full = _pairwise_distance(X, C, self.metric)**2
        self.labels_ = np.argmin(D2_full, axis=1)
        self.n_iter_ = iteration + 1
        
        # Compute final objective
        D2_shift_full = D2_full - D2_full.min(axis=1, keepdims=True)
        E_full = np.exp(-self.alpha * D2_shift_full)
        U_full = E_full / np.sum(E_full, axis=1, keepdims=True)
        self.objective_ = np.sum(U_full * D2_full)
        
        return self
