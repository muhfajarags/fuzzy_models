import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances

from .FCM import FCM  # Assuming FCM is fixed or we override

class siibFCM(FCM):
    """
    Size-Insensitive Integrity-Based FCM (siibFCM) Clustering Algorithm
    
    This is a revised implementation to match the paper "A size-insensitive integrity-based fuzzy c-means method for data clustering" by Phen-Lan Lin et al.
    
    Parameters and attributes are similar to FCM, but without beta and gamma.
    """

    def __init__(self, n_clusters=3, m=2.0, max_iter=100, tol=1e-4, 
                 init='random', random_state=None):
        super().__init__(n_clusters, m, max_iter, tol, init, random_state)

    def _update_membership_standard(self, distances_sq):
        """Update fuzzy membership matrix using standard FCM formula"""
        # Fix for correct power with squared distances
        power = 1.0 / (self.m - 1.0)
        distances_sq = np.maximum(distances_sq, 1e-10)
        membership = np.zeros(distances_sq.shape)
        
        for i in range(distances_sq.shape[0]):
            for j in range(distances_sq.shape[1]):
                sum_term = 0.0
                for k in range(distances_sq.shape[1]):
                    sum_term += (distances_sq[i, j] / distances_sq[i, k]) ** power
                membership[i, j] = 1.0 / sum_term
        
        return membership

    def _update_membership_conditional(self, real_dists, W):
        """Update fuzzy membership matrix with condition values W_ij"""
        power = 2.0 / (self.m - 1.0)
        real_dists = np.maximum(real_dists, 1e-10)
        membership = np.zeros(real_dists.shape)
        
        for i in range(real_dists.shape[0]):
            for j in range(self.n_clusters):
                sum_term = 0.0
                for k in range(self.n_clusters):
                    ratio = real_dists[i, j] / real_dists[i, k]
                    sum_term += ratio ** power
                if sum_term > 0:
                    membership[i, j] = W[i, j] / sum_term
                else:
                    membership[i, j] = 0.0  # Handle degenerate case
        
        return membership

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        
        # Initialize cluster centers
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Initial standard membership
        distances_sq = self._compute_distances(X, self.cluster_centers_)  # returns **2
        self.membership_ = self._update_membership_standard(distances_sq)
        
        # Main loop
        J_old = np.inf
        for iteration in range(self.max_iter):
            # Defuzzify
            labels = np.argmax(self.membership_, axis=1)
            cluster_sizes = np.bincount(labels, minlength=self.n_clusters)
            
            # Update centers standard
            self.cluster_centers_ = self._update_centers(X, self.membership_)
            
            # Compute distances
            distances_sq = self._compute_distances(X, self.cluster_centers_)
            real_dists = np.sqrt(np.maximum(distances_sq, 0))
            
            # Compute nearest clusters and center distances
            nearest = np.full(self.n_clusters, -1, dtype=int)
            center_dists = np.full(self.n_clusters, np.inf)
            for i in range(self.n_clusters):
                for l in range(self.n_clusters):
                    if i != l:
                        c_dist = np.linalg.norm(self.cluster_centers_[i] - self.cluster_centers_[l])
                        if c_dist < center_dists[i]:
                            center_dists[i] = c_dist
                            nearest[i] = l
            
            # Compute compactness C, purity P, integrity I
            I = np.zeros(self.n_clusters)
            for i in range(self.n_clusters):
                mask = (labels == i)
                size_i = cluster_sizes[i]
                if size_i == 0:
                    I[i] = 0.0
                    continue
                
                d_i = real_dists[mask, i]
                mu_i = np.mean(d_i) if size_i > 0 else 0
                var = np.mean((d_i - mu_i)**2) if size_i > 0 else 0
                std_i = np.sqrt(var)
                C_i = 1 - std_i  # May be negative, as per paper
                
                k = nearest[i]
                if k == -1:
                    P_i = 0.0
                else:
                    p_ass = np.abs(d_i - real_dists[mask, k]) / center_dists[i]
                    P_i = np.mean(p_ass) if size_i > 0 else 0
                
                I[i] = 0.5 * (C_i + P_i)
            
            # Normalized relative integrity In
            min_I = np.min(I)
            max_I = np.max(I)
            if max_I - min_I > 1e-10:
                In = (I - min_I) / (max_I - min_I)
            else:
                In = np.full(self.n_clusters, 0.5)
            
            # Compute F_i
            S = cluster_sizes.astype(float) / X.shape[0]
            one_minus_S = 1 - S
            max_one_minus = np.max(one_minus_S)
            F = one_minus_S / max_one_minus if max_one_minus > 0 else np.ones(self.n_clusters)
            
            # Compute p_ij for all points
            p = np.zeros_like(real_dists)
            for i in range(self.n_clusters):
                k = nearest[i]
                if k != -1:
                    p[:, i] = np.abs(real_dists[:, i] - real_dists[:, k]) / center_dists[i]
                else:
                    p[:, i] = 0.0  # Arbitrary, rare case
            
            # Compute boosted p^n_ij
            p_n = np.zeros_like(p)
            for i in range(self.n_clusters):
                exp_factor = (1 - In[i]) * p[:, i]
                p_n[:, i] = np.exp(exp_factor)
            
            # Compute W_ij
            W = np.zeros_like(p)
            for i in range(self.n_clusters):
                W[:, i] = F[i] * p_n[:, i]
            
            # Update membership conditional
            membership_new = self._update_membership_conditional(real_dists, W)
            
            # Compute new J
            J_new = self._compute_inertia(X, self.cluster_centers_, membership_new)
            
            self.membership_ = membership_new
            
            if np.abs(J_old - J_new) < self.tol:
                break
            
            J_old = J_new
        
        # Final results
        self.labels_ = np.argmax(self.membership_, axis=1)
        self.n_iter_ = iteration + 1
        self.inertia_ = J_new
        
        return self
