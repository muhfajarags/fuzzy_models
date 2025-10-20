import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances
from .PCM import PCM  # Assuming PCM.py is in the same directory

class C_PCM(PCM):
    """
    Cutset-Type Possibilistic C-Means (C-PCM) Clustering Algorithm
    
    This implementation follows the description in the paper "Cutset-type Possibilistic C-Means Clustering Algorithm"
    by Haiyan Yu and Jiulun Fan. It extends PCM by introducing between-class relationships using a beta-cutset
    to form cluster cores and modifying typicalities accordingly to avoid coincident clusters.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    m : float, default=2.0
        Fuzziness parameter. Must be > 1.0.
    
    eta : array-like or float, default=None
        Scale parameters for each cluster. If None, estimated initially and fixed.
        If float, same value for all clusters. Unlike standard PCM, eta is not updated in iterations.
    
    beta : array-like, float, or None, default=None
        Cutset parameter(s). If None, adaptive per cluster using the method in the paper.
        If float, fixed same for all clusters. If array, per cluster fixed values.
    
    k : float, default=0.85
        Parameter for adaptive beta to enlarge cluster core range (used when beta=None).
    
    max_iter : int, default=100
        Maximum number of iterations.
    
    tol : float, default=1e-4
        Convergence tolerance based on cluster center changes.
    
    init : str or array-like, default='random'
        Initialization method for centers.
    
    random_state : int, optional
        For reproducible results.
    
    Attributes
    ----------
    cluster_centers_ : array, shape (n_clusters, n_features)
        Cluster centers.
    
    labels_ : array, shape (n_samples,)
        Hard labels based on max typicality.
    
    membership_ : array, shape (n_samples, n_clusters)
        Typicality matrix.
    
    eta_ : array, shape (n_clusters,)
        Scale parameters.
    
    beta_ : array, shape (n_clusters,) or float
        Cutset parameters (adaptive or fixed).
    
    n_iter_ : int
        Iterations run.
    
    inertia_ : float
        Final objective function value.
    """
    
    def __init__(self, n_clusters=3, m=2.0, eta=None, beta=None, k=0.85, max_iter=100, 
                 tol=1e-4, init='random', random_state=None):
        super().__init__(n_clusters, m, eta, max_iter, tol, init, random_state)
        self.beta = beta
        self.k = k
        
        if self.k < 0 or self.k > 1:
            raise ValueError("k for adaptive beta must be in [0,1]")
    
    def _compute_adaptive_beta(self, distances, membership, eta):
        """Compute adaptive beta per cluster using Eq. (22) from the paper"""
        beta = np.zeros(self.n_clusters)
        membership_power = membership ** self.m
        
        for j in range(self.n_clusters):
            sum_power = np.sum(membership_power[:, j])
            if sum_power > 0:
                d_hat = np.sum(membership_power[:, j] * distances[:, j]) / sum_power
            else:
                d_hat = np.mean(distances[:, j])
            
            if eta[j] > 0:
                ratio = d_hat / eta[j]
                term = ratio ** (1 / (self.m - 1))
                beta[j] = self.k * (1 / (1 + term))
            else:
                beta[j] = 0.5  # Fallback if eta=0
        
        return beta
    
    def _modify_membership(self, membership, beta):
        """Modify typicalities based on cluster cores (Eqs. 17-18)"""
        if isinstance(beta, (int, float)):
            beta = np.full(self.n_clusters, float(beta))
        
        modified_membership = membership.copy()
        for i in range(membership.shape[0]):
            q = np.argmax(membership[i, :])
            if membership[i, q] > beta[q]:
                modified_membership[i, :] = 0
                modified_membership[i, q] = membership[i, q]
        
        return modified_membership
    
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        
        # Initialize cluster centers
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Initialize eta if not provided
        if self.eta is None:
            # Use uniform initial membership for estimation
            initial_membership = np.ones((X.shape[0], self.n_clusters)) / self.n_clusters
            distances = self._compute_distances(X, self.cluster_centers_)
            self.eta_ = self._estimate_eta(X, self.cluster_centers_, initial_membership)
        elif isinstance(self.eta, (int, float)):
            self.eta_ = np.full(self.n_clusters, float(self.eta))
        else:
            self.eta_ = np.asarray(self.eta, dtype=np.float64)
            if len(self.eta_) != self.n_clusters:
                raise ValueError(f"eta must have length {self.n_clusters}")
        
        # Initialize beta if fixed
        if self.beta is not None:
            if isinstance(self.beta, (int, float)):
                self.beta_ = np.full(self.n_clusters, float(self.beta))
            else:
                self.beta_ = np.asarray(self.beta, dtype=np.float64)
                if len(self.beta_) != self.n_clusters:
                    raise ValueError(f"beta must have length {self.n_clusters}")
        else:
            self.beta_ = None  # Will be computed adaptively
        
        # Initial iteration without modification (as in paper's adaptive procedure)
        distances = self._compute_distances(X, self.cluster_centers_)
        membership = self._update_membership(distances, self.eta_)
        new_centers = self._update_centers(X, membership)
        self.cluster_centers_ = new_centers
        
        # Main loop
        for iteration in range(1, self.max_iter):
            distances = self._compute_distances(X, self.cluster_centers_)
            membership = self._update_membership(distances, self.eta_)
            
            # Compute adaptive beta if needed
            if self.beta is None:
                self.beta_ = self._compute_adaptive_beta(distances, membership, self.eta_)
            else:
                self.beta_ = self.beta
            
            # Modify membership
            modified_membership = self._modify_membership(membership, self.beta_)
            
            # Update centers
            new_centers = self._update_centers(X, modified_membership)
            
            # Check convergence
            center_change = np.max(np.abs(new_centers - self.cluster_centers_))
            self.cluster_centers_ = new_centers
            
            if center_change < self.tol:
                break
        
        # Final results
        self.membership_ = modified_membership
        self.labels_ = np.argmax(self.membership_, axis=1)
        self.n_iter_ = iteration + 1  # +1 for initial iteration
        self.inertia_ = self._compute_inertia(X, self.cluster_centers_, self.membership_, self.eta_)
        
        return self
    
    def membership(self, X):
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before computing membership")
        
        X = np.asarray(X, dtype=np.float64)
        distances = self._compute_distances(X, self.cluster_centers_)
        membership = self._update_membership(distances, self.eta_)
        return self._modify_membership(membership, self.beta_ if hasattr(self, 'beta_') else self.beta)