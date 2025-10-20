import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.utils.validation import check_is_fitted

# Assuming PCM class is defined as in the original, I'll define a placeholder if needed
class PCM(BaseEstimator, ClusterMixin):
    def __init__(self, n_clusters=3, m=2.0, eta=None, max_iter=100, tol=1e-4, init='random', random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.eta = eta
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state

    def _initialize_centers(self, X):
        # Placeholder for center initialization
        rng = np.random.RandomState(self.random_state)
        return X[rng.choice(X.shape[0], self.n_clusters, replace=False)]

    def _update_membership(self, distances, eta):
        membership = np.zeros_like(distances)
        for k in range(self.n_clusters):
            membership[:, k] = 1 / (1 + (distances[:, k] / eta[k]) ** (1 / (self.m - 1)))
        return membership

    def _estimate_eta(self, X, centers, membership):
        eta = np.zeros(self.n_clusters)
        membership_pow = membership ** self.m
        for k in range(self.n_clusters):
            dist_sum = np.sum(membership_pow[:, k] * np.sum((X - centers[k])**2, axis=1))
            denom = np.sum(membership_pow[:, k])
            eta[k] = dist_sum / denom if denom > 0 else 1.0
        return eta

    def fit(self, X, y=None):
        # Placeholder fit
        pass

class FWRPCM(PCM):
    """
    Feature-Weighted Reduction Possibilistic c-Means (FW-R-PCM) Clustering Algorithm
    
    This class implements the FW-R-PCM algorithm as described in the paper.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters.
    m : float, default=2.0
        Fuzziness parameter, m > 1.
    max_iter : int, default=100
        Maximum iterations for inner loop.
    tol : float, default=1e-4
        Convergence tolerance.
    init : str or array-like, default='random'
        Initialization method for centers.
    random_state : int, optional
        Random seed.
    """
    
    def __init__(self, n_clusters=3, m=2.0, max_iter=100, tol=1e-4, init='random', random_state=None):
        super().__init__(n_clusters, m, None, max_iter, tol, init, random_state)
    
    def _compute_beta(self, X):
        mean_x = np.mean(X, axis=0)
        beta = np.mean(np.sum((X - mean_x)**2, axis=1))
        return beta
    
    def _compute_lambda(self, X):
        beta = self._compute_beta(X)
        lambda_ = beta / (self.m ** 2 * self.n_clusters)
        return lambda_
    
    def _compute_distances(self, X, centers, weights):
        # D_ki = sum_j w_j * (x_ij - v_kj)^2  (note: lambda=1 in distance, but not powered)
        # In paper, it's w_j without power in first term, no power mentioned.
        distances = np.zeros((X.shape[0], self.n_clusters))
        for k in range(self.n_clusters):
            diff = X - centers[k]
            distances[:, k] = np.sum(weights * (diff ** 2), axis=1)
        return distances
    
    def _update_membership(self, distances, lambda_):
        # u_ki = 1 / (1 + (D_ki / lambda)^ (1/(m-1)) )
        membership = 1 / (1 + (distances / lambda_) ** (1 / (self.m - 1)))
        return membership
    
    def _update_centers(self, X, membership, weights):
        # v_kj = sum_i u_ki^m x_ij / sum_i u_ki^m   (independent of weights?)
        # Yes, per paper eq (3)
        membership_pow = membership ** self.m
        centers = np.zeros((self.n_clusters, X.shape[1]))
        for k in range(self.n_clusters):
            denom = np.sum(membership_pow[:, k])
            if denom > 0:
                centers[k] = np.sum(membership_pow[:, k, np.newaxis] * X, axis=0) / denom
        return centers
    
    def _update_weights(self, X, centers, membership, lambda_, n_over_c):
        # From paper eq (4), but adjusted for no sum_j in second term.
        # J = sum sum sum w_j u^m (x-v)^2 + lambda sum sum (1-u)^m + (n/c) sum w log w
        # Update w_j = exp( - (sum sum u^m (x-v)^2 ) / (n/c) ) / sum_l exp( ... )
        # Wait, paper has + lambda sum sum sum w_j (1-u)^m, but in initial J it's without sum_j w_j in second term.
        # Looking back, in FW-PCM J (1): + lambda sum_k sum_i sum_j w_j (1 - mu_ki)^m
        # Yes, in page 1096, it's + lambda sum_k sum_i sum_j w_j (1 - mu_ki)^m
        # So second term has sum_j w_j
        
        # For update w_j:
        # From theorem 1, w_j = exp( -c ( sum_k sum_i u^m (x_ij-v_kj)^2 + lambda sum_k sum_i (1-u)^m ) / n  ) / sum_l exp( ... )
        membership_pow = membership ** self.m
        one_minus_m = (1 - membership) ** self.m
        n = X.shape[0]
        d = X.shape[1]
        exp_terms = np.zeros(d)
        for j in range(d):
            sum_u_diff = np.sum(np.sum(membership_pow * (X[:, j] - centers[:, j])**2, axis=0))
            sum_one_u = lambda_ * np.sum(np.sum(one_minus_m))
            exp_terms[j] = np.exp( - (sum_u_diff + sum_one_u) * self.n_clusters / n )
        weights = exp_terms / np.sum(exp_terms)
        return weights
    
    def _compute_delta(self, X):
        # delta_j = mean_j / var_j   (mean-to-variance ratio per feature)
        mean = np.mean(X, axis=0)
        var = np.var(X, axis=0) + 1e-10  # avoid division by zero
        delta = mean / var
        return delta
    
    def _compute_objective(self, X, centers, membership, weights, lambda_, n_over_c):
        distances = self._compute_distances(X, centers, weights)
        term1 = np.sum(membership ** self.m * distances)
        term2 = lambda_ * np.sum((1 - membership) ** self.m)
        term3 = n_over_c * np.sum(weights * np.log(weights + 1e-10))
        return term1 + term2 + term3
    
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        self.lambda_ = self._compute_lambda(X)
        n_over_c = n / self.n_clusters
        threshold = 1 / np.sqrt(n * self.n_clusters * d)
        
        # Initial centers
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Initial weights uniform
        self.feature_weights_ = np.ones(d) / d
        
        # Feature mask, initial all True
        feature_mask = np.ones(d, dtype=bool)
        
        # Outer loop for reduction
        reduction_iter = 0
        while True:
            reduction_iter += 1
            # Current data with selected features
            X_current = X[:, feature_mask]
            d_current = X_current.shape[1]
            
            # Recompute lambda if dimensions change? Paper doesn't, but beta is overall variance
            # Keep original lambda
            
            # Compute delta for current features
            delta = self._compute_delta(X_current)
            
            # Adjust weights to current d
            weights_current = self.feature_weights_[feature_mask]
            weights_current /= np.sum(weights_current)
            
            centers_current = self.cluster_centers_[:, feature_mask]
            
            prev_objective = np.inf
            
            for iter_ in range(self.max_iter):
                # Compute distances with delta * weights
                # In FW-R-PCM, D_ki = sum_j delta_j w_j (x-v)^2
                weighted_weights = delta * weights_current  # since sum w=1, but not normalized
                
                distances = self._compute_distances(X_current, centers_current, weighted_weights)
                
                # Update membership
                membership = self._update_membership(distances, self.lambda_)
                
                # Update centers
                new_centers = self._update_centers(X_current, membership, weighted_weights)  # but update v doesn't use weights
                
                # Update weights
                new_weights = self._update_weights(X_current, new_centers, membership, self.lambda_, n_over_c)
                
                # Objective
                new_objective = self._compute_objective(X_current, new_centers, membership, new_weights, self.lambda_, n_over_c)
                
                if np.abs(new_objective - prev_objective) < self.tol:
                    break
                
                centers_current = new_centers
                weights_current = new_weights
                prev_objective = new_objective
            
            # After inner convergence, discard features
            discard_mask = weights_current <= threshold
            if not np.any(discard_mask):
                break  # no more reduction
            
            # Update global weights and mask
            global_weights = np.zeros(d)
            global_weights[feature_mask] = weights_current
            global_weights[feature_mask][discard_mask] = 0
            
            # Normalize remaining weights
            remaining_sum = np.sum(global_weights)
            if remaining_sum > 0:
                global_weights /= remaining_sum
            
            self.feature_weights_ = global_weights
            feature_mask = global_weights > 0
            self.cluster_centers_[:, ~feature_mask] = 0  # or something, but not used
            
            # Update centers to current
            self.cluster_centers_[:, feature_mask] = centers_current
        
        # Final attributes
        self.membership_ = membership
        self.labels_ = np.argmax(membership, axis=1)
        self.selected_features_ = feature_mask
        self.n_iter_ = iter_ + 1
        self.n_reduction_iters_ = reduction_iter
        
        return self
    
    def predict(self, X):
        check_is_fitted(self)
        X = np.asarray(X)[:, self.selected_features_]
        distances = self._compute_distances(X, self.cluster_centers_[:, self.selected_features_], self.feature_weights_[self.selected_features_])
        membership = self._update_membership(distances, self.lambda_)
        return np.argmax(membership, axis=1)