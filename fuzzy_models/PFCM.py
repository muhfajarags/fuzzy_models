import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from .FCM import FCM
from .PCM import PCM

class PFCM(FCM, PCM):
    """
    Possibilistic Fuzzy C-Means (PFCM) Clustering Algorithm
    
    PFCM combines fuzzy and possibilistic clustering approaches to provide
    robust clustering that is less sensitive to noise and outliers compared
    to traditional FCM.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    
    m : float, default=2.0
        Fuzziness parameter (fuzzifier). Higher values make the clustering fuzzier.
        Must be > 1.0.
    
    a : float, default=1.0
        Weight for fuzzy membership term in objective function.
    
    b : float, default=4.0
        Weight for possibilistic membership term in objective function.
    
    nc : float, default=3.0
        Possibilistic exponent controlling the typicality of possibilistic membership.
        Higher values lead to more crisp possibilistic memberships.
    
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
    
    typicality_ : array, shape (n_samples, n_clusters)
        Possibilistic typicality matrix.
    
    n_iter_ : int
        Number of iterations run.
    
    inertia_ : float
        Sum of squared distances to cluster centers weighted by membership.
    """
    
    def __init__(self, n_clusters=3, m=2.0, a=1.0, b=4.0, nc=3.0, 
                 max_iter=100, tol=1e-4, init='random', random_state=None):
        super().__init__(n_clusters=n_clusters, m=m, max_iter=max_iter, 
                        tol=tol, init=init, random_state=random_state)
        self.a = a
        self.b = b
        self.nc = nc
        
        if self.a <= 0:
            raise ValueError("Fuzzy weight parameter a must be > 0")
        if self.b <= 0:
            raise ValueError("Possibilistic weight parameter b must be > 0")
        if self.nc <= 1.0:
            raise ValueError("Possibilistic exponent nc must be > 1.0")
    
    def _init_membership_matrices(self, n_samples):
        """Initialize fuzzy and possibilistic membership matrices"""
        # Initialize fuzzy membership matrix (U)
        U = np.random.random(size=(n_samples, self.n_clusters))
        U = U / np.sum(U, axis=1, keepdims=True)
        
        # Initialize typicality matrix (T)
        T = np.random.random(size=(n_samples, self.n_clusters))
        
        return U, T
    
    def _update_membership_matrices(self, distances, U, T):
        """Update fuzzy membership and possibilistic typicality matrices"""
        # Update fuzzy membership matrix using FCM's method
        U_new = super()._update_membership(distances)
        
        # Update possibilistic typicality matrix
        T_new = np.zeros_like(T)
        ni = np.zeros(self.n_clusters)
        
        # Compute ni values (eta-like parameters for each cluster)
        for j in range(self.n_clusters):
            numerator = np.sum((U[:, j] ** self.m) * distances[:, j])
            denominator = np.sum(U[:, j] ** self.m)
            ni[j] = numerator / denominator if denominator > 0 else np.mean(distances[:, j])
        
        # Update typicality
        for i in range(distances.shape[0]):
            for j in range(self.n_clusters):
                if distances[i, j] > 0:
                    T_new[i, j] = 1.0 / (1.0 + (self.b / ni[j]) * distances[i, j] ** (1.0 / (self.nc - 1.0)))
                else:
                    T_new[i, j] = 1.0
        
        return U_new, T_new, ni
    
    def _update_centers(self, X, U, T):
        """Update cluster centers using combined fuzzy and possibilistic weights"""
        centers = np.zeros((self.n_clusters, X.shape[1]))
        
        for j in range(self.n_clusters):
            weights = self.a * (U[:, j] ** self.m) + self.b * (T[:, j] ** self.nc)
            numerator = np.sum(weights[:, np.newaxis] * X, axis=0)
            denominator = np.sum(weights)
            centers[j] = numerator / denominator if denominator > 0 else self.cluster_centers_[j]
        
        return centers
    
    def _compute_inertia(self, X, centers, U, T, ni):
        """Compute PFCM objective function"""
        distances = self._compute_distances(X, centers)
        term1 = np.sum((self.a * (U ** self.m) + self.b * (T ** self.nc)) * distances)
        term2 = np.sum(ni * np.sum((1 - T) ** self.nc, axis=0))
        return term1 + term2
    
    def fit(self, X, y=None):
        """
        Fit the PFCM model to the data.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        
        y : Ignored
            Not used, present for API consistency.
        
        Returns
        -------
        self : PFCM
            Returns self.
        """
        X = np.asarray(X, dtype=np.float64)
        
        # Initialize cluster centers using FCM's method
        self.cluster_centers_ = self._initialize_centers(X)
        
        # Initialize membership matrices
        U, T = self._init_membership_matrices(X.shape[0])
        
        # Main iteration loop
        for iteration in range(self.max_iter):
            # Compute distances using inherited method
            distances = self._compute_distances(X, self.cluster_centers_)
            
            # Update membership and typicality matrices
            U, T, ni = self._update_membership_matrices(distances, U, T)
            
            # Update cluster centers
            new_centers = self._update_centers(X, U, T)
            
            # Check for convergence
            center_change = np.max(np.abs(new_centers - self.cluster_centers_))
            self.cluster_centers_ = new_centers
            
            if center_change < self.tol:
                break
        
        # Store final results
        self.membership_ = U
        self.typicality_ = T
        self.labels_ = np.argmax(U, axis=1)
        self.n_iter_ = iteration + 1
        self.inertia_ = self._compute_inertia(X, self.cluster_centers_, U, T, ni)
        
        return self
    
    def typicality(self, X):
        """
        Compute possibilistic typicality matrix for new data points.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data points.
        
        Returns
        -------
        typicality : array, shape (n_samples, n_clusters)
            Possibilistic typicality matrix.
        """
        if not hasattr(self, 'cluster_centers_'):
            raise ValueError("Model must be fitted before computing typicality")
        
        X = np.asarray(X, dtype=np.float64)
        distances = self._compute_distances(X, self.cluster_centers_)
        typicality = np.zeros((X.shape[0], self.n_clusters))
        
        # Compute ni for new data (simplified estimation)
        ni = np.zeros(self.n_clusters)
        for j in range(self.n_clusters):
            ni[j] = np.mean(distances[:, j]) if np.any(distances[:, j] > 0) else 1e-10
        
        # Compute typicality
        for i in range(X.shape[0]):
            for j in range(self.n_clusters):
                if distances[i, j] > 0:
                    typicality[i, j] = 1.0 / (1.0 + (self.b / ni[j]) * distances[i, j] ** (1.0 / (self.nc - 1.0)))
                else:
                    typicality[i, j] = 1.0
        
        return typicality

# Backward compatibility function
def pfcm(data, c, expo=2, max_iter=1000, min_impro=0.005, a=1, b=4, nc=3, 
         init_method='random', init_centers=None):
    """
    Possibilistic Fuzzy C-Means clustering algorithm (Legacy function interface).
    
    This function provides backward compatibility with the original PFCM implementation.
    For new code, use the PFCM class instead.
    
    Parameters
    ----------
    data : array-like of shape (n_samples, n_features)
        Input data to cluster.
    c : int
        Number of clusters to form.
    expo : float, default=2
        Fuzzy exponent (m) controlling the fuzziness of the fuzzy membership.
    max_iter : int, default=1000
        Maximum number of iterations.
    min_impro : float, default=0.005
        Minimum improvement threshold for convergence.
    a : float, default=1
        Weight for fuzzy membership term in objective function.
    b : float, default=4
        Weight for possibilistic membership term in objective function.
    nc : float, default=3
        Possibilistic exponent controlling the typicality.
    init_method : str, default='random'
        Initialization method. Options: 'random', 'manual'.
    init_centers : array-like of shape (c, n_features), optional
        Initial cluster centers. Required when init_method='manual'.
        
    Returns
    -------
    cntr : ndarray of shape (c, n_features)
        Final cluster centers.
    U : ndarray of shape (c, n_samples)
        Final fuzzy membership matrix.
    T : ndarray of shape (c, n_samples)
        Final possibilistic membership matrix.
    obj_fcn : ndarray of shape (max_iter, 1)
        Objective function values for each iteration.
    """
    init = 'random' if init_method == 'random' else init_centers
    model = PFCM(n_clusters=c, m=expo, a=a, b=b, nc=nc, 
                 max_iter=max_iter, tol=min_impro, init=init)
    model.fit(data)
    cntr = model.cluster_centers_
    U = model.membership_.T
    T = model.typicality_.T
    obj_fcn = np.zeros((max_iter, 1))
    obj_fcn[0] = model.inertia_
    return cntr, U, T, obj_fcn

def initf(c, data_n):
    """
    Initialize membership matrices with random values.
    
    Creates random membership matrices for both fuzzy and possibilistic
    memberships, ensuring that each column (sample) sums to 1 for fuzzy
    membership initialization.
    
    Parameters
    ----------
    c : int
        Number of clusters.
    data_n : int
        Number of data samples.
        
    Returns
    -------
    A : ndarray of shape (c, data_n)
        Random membership matrix normalized so each column sums to 1.
    """
    A = np.random.random(size=(c, data_n))
    col_sum = np.sum(A, axis=0)
    return A / col_sum

def pdistfcm(cntr, data):
    """
    Compute pairwise distances between cluster centers and data points.
    
    Calculates Euclidean distances between each cluster center and each
    data point, with a small epsilon added to prevent division by zero.
    
    Parameters
    ----------
    cntr : array-like of shape (c, n_features)
        Cluster centers.
    data : array-like of shape (n_samples, n_features)
        Data points.
        
    Returns
    -------
    out : ndarray of shape (c, n_samples)
        Distance matrix where out[k, i] is the distance from cluster k
        to data point i.
    """
    out = np.zeros(shape=(cntr.shape[0], data.shape[0]))
    for k in range(cntr.shape[0]):
        out[k] = np.sqrt(np.sum((np.power(data - cntr[k], 2)).T, axis=0)) + 1e-10
    return out

def pstepfcm(data, cntr, U, T, expo, a, b, nc, ni):
    """
    Perform one iteration of the PFCM algorithm.
    
    This function updates cluster centers, fuzzy memberships, possibilistic
    memberships, and computes the objective function value for one iteration.
    
    Parameters
    ----------
    data : array-like of shape (n_samples, n_features)
        Input data.
    cntr : array-like of shape (c, n_features)
        Current cluster centers.
    U : array-like of shape (c, n_samples)
        Current fuzzy membership matrix.
    T : array-like of shape (c, n_samples)
        Current possibilistic membership matrix.
    expo : float
        Fuzzy exponent (m).
    a : float
        Weight for fuzzy membership term.
    b : float
        Weight for possibilistic membership term.
    nc : float
        Possibilistic exponent (n).
    ni : array-like of shape (c, n_samples)
        Noise penalty values.
        
    Returns
    -------
    U : ndarray of shape (c, n_samples)
        Updated fuzzy membership matrix.
    T : ndarray of shape (c, n_samples)
        Updated possibilistic membership matrix.
    cntr : ndarray of shape (c, n_features)
        Updated cluster centers.
    obj_fcn : float
        Current objective function value.
    ni : ndarray of shape (c, n_samples)
        Updated noise penalty values.
    """
    mf = np.power(U, expo)
    tf = np.power(T, nc)
    tfo = np.power((1 - T), nc)
    cntr = (np.dot(a * mf + b * tf, data).T / np.sum(a * mf + b * tf, axis=1).T).T
    dist = pdistfcm(cntr, data)
    obj_fcn = np.sum(np.sum(np.power(dist, 2) * (a * mf + b * tf), axis=0)) + np.sum(ni * np.sum(tfo, axis=0))
    ni = mf * np.power(dist, 2) / (np.sum(mf, axis=0))
    tmp = np.power(dist, (-2 / (expo - 1)))
    U = tmp / (np.sum(tmp, axis=0))
    tmpt = np.power((b / ni) * np.power(dist, 2), (1 / (nc - 1)))
    T = 1 / (1 + tmpt)
    return U, T, cntr, obj_fcn, ni