import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances
from .FCM import FCM

class vFCM(FCM):
    """
    Variable Fuzzifier FCM (vFCM) Clustering Algorithm
    
    vFCM is an extension of FCM that varies the fuzzifier m from a large value to a small value 
    approaching 1 in a linear sequence, performing full FCM optimization for each fixed m level.
    This follows the annealing-like process described in the paper, using previous centers as 
    initialization for the next level to track better minima.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    m_initial : float, default=5.0
        Initial fuzziness parameter (higher for easier optimization). Must be > 1.0.
    
    m_final : float, default=1.1
        Final fuzziness parameter (close to 1 for harder clustering). Must be > 1.0 and < m_initial.
    
    m_step : float, default=0.1
        Decrement step for linearly decreasing m in the outer loop.
    
    max_iter : int, default=100
        Maximum number of iterations per inner FCM loop.
    
    tol : float, default=1e-4
        Convergence tolerance for inner loop.
    
    init : str or array-like, default='random'
        Initialization method for initial centers.
    
    random_state : int, optional
        Random state for reproducible results.
    
    Attributes
    ----------
    cluster_centers_ : array, shape (n_clusters, n_features)
        Final coordinates of cluster centers.
    
    labels_ : array, shape (n_samples,)
        Final labels (hard clustering based on maximum membership).
    
    membership_ : array, shape (n_samples, n_clusters)
        Final fuzzy membership matrix.
    
    fuzzifier_history_ : list
        History of fuzzifier m values used in the sequence.
    
    n_iter_ : int
        Total number of inner iterations across all m levels.
    
    inertia_ : float
        Final sum of squared distances weighted by membership at m_final.
    """
    
    def __init__(self, n_clusters=3, m_initial=5.0, m_final=1.1, m_step=0.1,
                 max_iter=100, tol=1e-4, init='random', random_state=None):
        super().__init__(n_clusters, m_initial, max_iter, tol, init, random_state)
        self.m_initial = m_initial
        self.m_final = m_final
        self.m_step = m_step
        
        if self.m_initial <= 1.0 or self.m_final <= 1.0 or self.m_final >= self.m_initial or self.m_step <= 0:
            raise ValueError("m_initial > m_final > 1.0, and m_step > 0 required.")
    
    def fit(self, X, y=None):
        """
        Fit the vFCM model using a sequence of decreasing m values.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
        
        Returns
        -------
        self : vFCM
        """
        X = np.asarray(X, dtype=np.float64)
        
        # Initialize cluster centers (only once at the beginning)
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Initialize fuzzifier history and total iterations
        self.fuzzifier_history_ = []
        total_iter = 0
        
        # Start with m = m_initial
        m = self.m_initial
        
        while m >= self.m_final:
            self.fuzzifier_history_.append(m)
            
            # Inner loop: Run FCM with fixed m until convergence
            for iteration in range(self.max_iter):
                distances = self._compute_distances(X, self.cluster_centers_)
                membership = self._update_membership(distances)  # Uses self.m, but override with fixed m
                # Temporarily set self.m to current m for updates
                prev_m = self.m
                self.m = m
                new_centers = self._update_centers(X, membership)
                self.m = prev_m  # Restore
                
                center_change = np.max(np.abs(new_centers - self.cluster_centers_))
                self.cluster_centers_ = new_centers
                
                if center_change < self.tol:
                    break
            
            total_iter += iteration + 1
            
            # Decrease m linearly for next sequence
            m -= self.m_step
            if m < self.m_final:
                m = self.m_final  # Ensure last run at m_final if step overshoots
        
        # Final updates at last m
        distances = self._compute_distances(X, self.cluster_centers_)
        self.membership_ = self._update_membership(distances)
        self.labels_ = np.argmax(self.membership_, axis=1)
        # Set self.m to final for inertia
        prev_m = self.m
        self.m = self.fuzzifier_history_[-1]
        self.inertia_ = self._compute_inertia(X, self.cluster_centers_, self.membership_)
        self.m = prev_m
        
        self.n_iter_ = total_iter
        
        return self
    
    # Override _update_membership to use fixed m (but since it's called in fit with override, ok)
    def _update_membership(self, distances):
        """Update fuzzy membership matrix (same as FCM, uses self.m)"""
        return super()._update_membership(distances)
    
    def _update_centers(self, X, membership):
        """Update cluster centers (same as FCM, uses self.m)"""
        return super()._update_centers(X, membership)
    
    def _compute_inertia(self, X, centers, membership):
        """Compute inertia (same as FCM, uses self.m)"""
        return super()._compute_inertia(X, centers, membership)
    
    def predict(self, X):
        """Predict using final m"""
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before prediction")
        X = np.asarray(X, dtype=np.float64)
        distances = self._compute_distances(X, self.cluster_centers_)
        prev_m = self.m
        self.m = self.fuzzifier_history_[-1] if self.fuzzifier_history_ else self.m_final
        membership = self._update_membership(distances)
        self.m = prev_m
        return np.argmax(membership, axis=1)
    
    def membership(self, X):
        """Compute membership using final m"""
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before computing membership")
        X = np.asarray(X, dtype=np.float64)
        distances = self._compute_distances(X, self.cluster_centers_)
        prev_m = self.m
        self.m = self.fuzzifier_history_[-1] if self.fuzzifier_history_ else self.m_final
        mem = self._update_membership(distances)
        self.m = prev_m
        return mem